/* Attention for 2 to 16 tokens at once, with the matrix instruction (WMMA)
 *
 * This is for guesses that are checked together, and for the end of a prompt. The keys are cut into
 * parts, as in flash_attn_*_splitk in attention.cl, and flash_attn_splitk_reduce_gated_q8 puts the parts
 * together. A group does one part for 4 heads that share keys and values, one head per wave. It takes 16
 * keys at a time: the queries times the keys, one step of the softmax for each token, and then the weights
 * times the values. All of them are 16-bit floats, so the queries keep the precision that they have for a
 * single token.
 *   window: 1 for the last 2048 tokens, from the ring, 0 for all tokens, from the pages
 *   Grid: (8 * 128, 1, n_splits), groups of 128 */

typedef float float8_v __attribute__((ext_vector_type(8)));
typedef half  half16_v __attribute__((ext_vector_type(16)));

static inline float swap16_f32(float v) {
    return __builtin_bit_cast(float, swap16_u32(__builtin_bit_cast(uint32_t, v)));
}

/* Each half of the wave has 8 of the 16 weights, the even or the odd ones. Every lane gets all 16,
 * in order, as 16-bit floats. */
static inline half16_v pack_p8_to_half16(const float p[8], uint32_t hi16) {
    union { uint32_t u[8]; half16_v h; } out;
    #pragma unroll
    for (uint32_t i = 0; i < 4u; i++) {
        uint32_t mine = (uint32_t)f32_to_f16(p[2u * i]) | ((uint32_t)f32_to_f16(p[2u * i + 1u]) << 16), other = swap16_u32(mine);
        uint32_t even = hi16 ? other : mine, odd = hi16 ? mine : other;
        out.u[2u * i]      = (even & 0xFFFFu) | (odd << 16);
        out.u[2u * i + 1u] = (even >> 16)     | (odd & 0xFFFF0000u);
    }
    return out.h;
}

/* 4 signed bytes times a scale */
static inline half4 bytes_to_half4(uint32_t w, float s) {
    return (half4)((half)((float)(int8_t)w * s), (half)((float)(int8_t)(w >> 8) * s),
                   (half)((float)(int8_t)(w >> 16) * s), (half)((float)(int8_t)(w >> 24) * s));
}

__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void flash_attn_few_wmma(
    __global const float *Q,       /* [B, 32, 128] */
    __global const void  *kv,      /* the ring, or the addresses of the pages */
    __global float       *part_o,  /* [B, 32, n_splits, 128] */
    __global float2_t    *part_ml, /* [B, 32, n_splits] */
    uint32_t slot,
    uint32_t pos0,
    uint32_t B,
    uint32_t n_splits,
    uint32_t window)
{
    uint32_t grp = wg_x(), hkv = grp >> 2, sp = wg_z();
    uint32_t lid = lid_x(), wave = __builtin_amdgcn_readfirstlane(lid >> 5), lane = lid & 31u;
    uint32_t id16 = lane & 15u, hi16 = lane >> 4;
    uint32_t h = grp * 4u + wave;

    /* The keys that any of the tokens sees */
    uint32_t end   = pos0 + B;
    uint32_t begin = (window && pos0 > 2047u) ? pos0 - 2047u : 0u;
    uint32_t chunk = ((end - begin + n_splits - 1u) / n_splits + 15u) & ~15u;
    uint32_t k_beg = begin + sp * chunk;
    uint32_t k_end = (k_beg + chunk < end) ? k_beg + chunk : end;
    if (k_beg >= end) {
        if (hi16 == 0u && id16 < B) part_ml[((uint64_t)id16 * 32u + h) * n_splits + sp] = (float2_t)(-1e30f, 0.0f);
        return;
    }

    /* 128 values are 8 times 16 */
    __local half16_v l_Q[4][8][16];  /* [head][8][token] */
    __local half4    l_K[8][16][4];  /* [8][key] */
    __local half     l_V[8][16][16]; /* [8][value][key] */

    #pragma unroll
    for (uint32_t i = 0; i < 4u; i++) {
        /* a wave has 4 * 16 tokens and values to do per 32 of them */
        uint32_t t = id16, at = hi16 * 64u + i * 16u;
        half16_v q = (half16_v)(0.0f);
        if (t < B) {
            const __global float4_t *p = (const __global float4_t *)(Q + ((uint64_t)t * 32u + h) * 128u + at);
            float4_t a = p[0], b = p[1], c = p[2], d = p[3];
            const float s = 0.08838834764831845f; /* 1 / sqrt(128) */
            float v[16] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, c.x, c.y, c.z, c.w, d.x, d.y, d.z, d.w };
            #pragma unroll
            for (uint32_t j = 0; j < 16u; j++) q[j] = (half)(v[j] * s);
        }
        l_Q[wave][at >> 4][t] = q;
    }

    float    best = -1e30f, sum = 0.0f; /* the largest score so far, and the sum of the weights, for token id16 */
    float8_v o[8];
    #pragma unroll
    for (int d = 0; d < 8; d++) o[d] = (float8_v)(0.0f);

    #pragma clang loop unroll(disable)
    for (uint32_t b0 = k_beg; b0 < k_end; b0 += 16u) {
        uint32_t bn = (k_end - b0 < 16u) ? (k_end - b0) : 16u;
        {
            uint32_t k = lid >> 3, d = lid & 7u;
            half4 kh[4], vh[4];
            #pragma unroll
            for (uint32_t i = 0; i < 4u; i++) kh[i] = vh[i] = (half4)(0.0f);
            if (k < bn) {
                /* The parts start at a multiple of 16 in the pages, so that 16 keys are in the same page */
                uint64_t base = window ? (uint64_t)kv + (uint64_t)slot * MUSE_SWA_LAYER_STRIDE
                                       : ((const __global uint64_t *)kv)[b0 >> MUSE_KV_PAGE_SHIFT] + (uint64_t)slot * MUSE_KV_LAYER_STRIDE;
                uint32_t row  = ((b0 + k) & (window ? MUSE_SWA_RING_MASK : MUSE_KV_PAGE_MASK)) * 2u + hkv;
                uint4_t  kw   = ((const __global uint4_t *)base)[row * 8u + d];
                uint4_t  vw   = ((const __global uint4_t *)(base + (window ? MUSE_SWA_OFF_V_DATA : MUSE_KV_OFF_V_DATA)))[row * 8u + d];
                float    ks   = f16_to_f32(((const __global uint16_t *)(base + (window ? MUSE_SWA_OFF_K_SCALE : MUSE_KV_OFF_K_SCALE)))[row * 4u + (d >> 1)]);
                float    vs   = f16_to_f32(((const __global uint16_t *)(base + (window ? MUSE_SWA_OFF_V_SCALE : MUSE_KV_OFF_V_SCALE)))[row * 4u + (d >> 1)]);
                #pragma unroll
                for (uint32_t i = 0; i < 4u; i++) { kh[i] = bytes_to_half4(kw[i], ks); vh[i] = bytes_to_half4(vw[i], vs); }
            }
            /* The waves are done with the last 16 keys */
            if (b0 != k_beg) wg_barrier();
            #pragma unroll
            for (uint32_t i = 0; i < 4u; i++) {
                l_K[d][k][i] = kh[i];
                #pragma unroll
                for (uint32_t j = 0; j < 4u; j++) l_V[d][i * 4u + j][k] = vh[i][j];
            }
        }
        wg_barrier();

        float8_v score = (float8_v)(0.0f); /* of the keys hi16, hi16 + 2, ... for token id16 */
        #pragma unroll
        for (uint32_t d = 0; d < 8u; d++)
            score = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(*(const __local half16_v *)l_K[d][id16], l_Q[wave][d][id16], score);
        float top = -1e30f;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            uint32_t k = hi16 + (uint32_t)(i * 2), at = b0 + k, pos = pos0 + id16;
            if (k < bn && at <= pos && (!window || pos - at <= 2047u)) {
                if (score[i] > top) top = score[i];
            } else {
                score[i] = -1e30f;
            }
        }
        float other = swap16_f32(top);
        if (other > top) top = other;
        /* A token that sees none of these keys keeps what it has: all weights are 0 then */
        float now = (top > best) ? top : best, down = fast_expf(best - now), p[8], here = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            p[i] = (score[i] > -1e20f) ? fast_expf(score[i] - now) : 0.0f;
            here += p[i];
        }
        sum  = sum * down + here + swap16_f32(here);
        best = now;
        half16_v w = pack_p8_to_half16(p, hi16);
        #pragma unroll
        for (uint32_t d = 0; d < 8u; d++) {
            o[d] *= down;
            o[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(*(const __local half16_v *)l_V[d][id16], w, o[d]);
        }
    }

    if (id16 >= B) return;
    uint64_t at = ((uint64_t)id16 * 32u + h) * n_splits + sp;
    if (hi16 == 0u) part_ml[at] = (float2_t)(best, sum);
    #pragma unroll
    for (uint32_t d = 0; d < 8u; d++)
        #pragma unroll
        for (uint32_t i = 0; i < 8u; i++) part_o[at * 128u + d * 16u + hi16 + i * 2u] = o[d][i];
}
