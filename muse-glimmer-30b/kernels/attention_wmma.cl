/* Attention for more than 16 tokens at once, with the matrix instruction (WMMA)
 *
 * A group does up to 8 tokens and the 16 heads that share keys and values. A wave does one token. It
 * takes 16 keys at a time: 8-bit queries times 8-bit keys, one step of the softmax, and then the
 * weights times the values as 16-bit floats.
 *   Grid: (2 * 256, ceil(B / 8), 1), groups of 256 */

typedef float    float8_v __attribute__((ext_vector_type(8)));
typedef half     half16_v __attribute__((ext_vector_type(16)));
static inline float swap16_f32(float v) {
    union { float f; uint32_t u; } a; a.f = v;
    a.u = swap16_u32(a.u);
    return a.f;
}

/* Each half of the wave has 8 of the 16 weights, the even or the odd ones. Every lane gets all 16,
 * in order, as 16-bit floats. */
static inline half16_v pack_p8_to_half16(const float p[8], uint32_t hi16) {
    uint32_t pk0 = (uint32_t)f32_to_f16(p[0]) | ((uint32_t)f32_to_f16(p[1]) << 16);
    uint32_t pk1 = (uint32_t)f32_to_f16(p[2]) | ((uint32_t)f32_to_f16(p[3]) << 16);
    uint32_t pk2 = (uint32_t)f32_to_f16(p[4]) | ((uint32_t)f32_to_f16(p[5]) << 16);
    uint32_t pk3 = (uint32_t)f32_to_f16(p[6]) | ((uint32_t)f32_to_f16(p[7]) << 16);
    uint32_t o0 = swap16_u32(pk0), o1 = swap16_u32(pk1);
    uint32_t o2 = swap16_u32(pk2), o3 = swap16_u32(pk3);
    uint32_t e0 = hi16 ? o0 : pk0, d0 = hi16 ? pk0 : o0;
    uint32_t e1 = hi16 ? o1 : pk1, d1 = hi16 ? pk1 : o1;
    uint32_t e2 = hi16 ? o2 : pk2, d2 = hi16 ? pk2 : o2;
    uint32_t e3 = hi16 ? o3 : pk3, d3 = hi16 ? pk3 : o3;
    union { uint32_t u[8]; half16_v h; } out;
    out.u[0] = (e0 & 0xFFFFu) | ((d0 & 0xFFFFu) << 16);
    out.u[1] = (e0 >> 16)     | (d0 & 0xFFFF0000u);
    out.u[2] = (e1 & 0xFFFFu) | ((d1 & 0xFFFFu) << 16);
    out.u[3] = (e1 >> 16)     | (d1 & 0xFFFF0000u);
    out.u[4] = (e2 & 0xFFFFu) | ((d2 & 0xFFFFu) << 16);
    out.u[5] = (e2 >> 16)     | (d2 & 0xFFFF0000u);
    out.u[6] = (e3 & 0xFFFFu) | ((d3 & 0xFFFFu) << 16);
    out.u[7] = (e3 >> 16)     | (d3 & 0xFFFF0000u);
    return out.h;
}

/* Divides 64 values of 16 heads by the sum of the weights, applies the gate and stores them as
 * act_q8_64. gr says which half of the 128 values. */
static inline void wmma_attn_store_grp4(
    float8_v v0, float8_v v1, float8_v v2, float8_v v3,
    float inv_l, __global const float *attn_gate, __global act_q8_64 *out_q8,
    uint32_t t, uint32_t h, uint32_t hi16, uint32_t gr)
{
    const __global float *gp = attn_gate + (uint64_t)t * 4096u + h * 128u + gr * 64u;
    float amax_loc = 0.0f, sum_loc = 0.0f;
    #define ATTN_GATE_V(V, DD) \
        _Pragma("unroll") \
        for (uint32_t _i = 0; _i < 8u; _i++) { \
            float _v = ((V)[_i] * inv_l) * fast_sigmoid(gp[(DD) * 16u + hi16 + _i * 2u]); \
            (V)[_i] = _v; \
            float _av = fast_fabsf(_v); \
            if (_av > amax_loc) amax_loc = _av; \
            sum_loc += _v; \
        }
    ATTN_GATE_V(v0, 0u); ATTN_GATE_V(v1, 1u); ATTN_GATE_V(v2, 2u); ATTN_GATE_V(v3, 3u);
    #undef ATTN_GATE_V

    float amax_o = swap16_f32(amax_loc);
    float amax = (amax_loc > amax_o) ? amax_loc : amax_o;
    float sum  = sum_loc + swap16_f32(sum_loc);
    float sc   = amax * (1.0f / 127.0f);
    float inv  = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    __global act_q8_64 *qdst = out_q8 + (uint64_t)t * 64u + h * 2u + gr;
    if (hi16 == 0u) { qdst->scale = sc; qdst->sum_x = sum; }
    __global int8_t *qbytes = (__global int8_t *)qdst->qs;

    #define ATTN_QUANT_V(V, DD) \
        _Pragma("unroll") \
        for (uint32_t _i = 0; _i < 8u; _i++) { \
            float _v = (V)[_i]; \
            int _q = (int)(_v * inv + (_v >= 0.0f ? 0.5f : -0.5f)); \
            if (_q > 127) _q = 127; else if (_q < -127) _q = -127; \
            qbytes[(DD) * 16u + hi16 + _i * 2u] = (int8_t)_q; \
        }
    ATTN_QUANT_V(v0, 0u); ATTN_QUANT_V(v1, 1u); ATTN_QUANT_V(v2, 2u); ATTN_QUANT_V(v3, 3u);
    #undef ATTN_QUANT_V
}

/* All tokens so far, from the pages */
__attribute__((reqd_work_group_size(256, 1, 1), amdgpu_waves_per_eu(8, 16)))
__kernel void flash_attn_global_prefill_wmma_q8(
    __global const float    *Q,
    __global const float    *attn_gate,
    __global const uint64_t *kv_pages,
    __global act_q8_64      *out_q8,
    uint32_t global_idx,
    uint32_t pos0,
    uint32_t B)
{
    uint32_t hkv  = wg_x();
    uint32_t t0   = wg_y() * 8u;
    if (t0 >= B) return;
    uint32_t cn   = (B - t0 < 8u) ? (B - t0) : 8u;
    uint32_t lid  = lid_x();
    uint32_t wave = __builtin_amdgcn_readfirstlane(lid >> 5);
    uint32_t lane = lid & 31u;
    uint32_t id16 = lane & 15u, hi16 = lane >> 4;
    uint32_t t    = t0 + wave;
    bool active   = (wave < cn);
    uint32_t cur_pos = pos0 + t;

    __local uint4_t l_Q[8][8][16];
    __local float   l_Qsc[8][16];
    __local uint4_t l_K[8][16];
    __local float   l_Ksc[4][16];
    __local half    l_V[8][16][16];

    if (active) {
        #pragma clang loop unroll(disable)
        for (uint32_t h_lo = 0; h_lo < 16u; h_lo++) {
            uint32_t h = hkv * 16u + h_lo;
            float4_t q4 = ((const __global float4_t *)(Q + ((uint64_t)t * 32u + h) * 128u + lane * 4u))[0];
            float qsc;
            uint32_t qq = attn_quant_q4_pack(q4, &qsc);
            ((__local uint32_t *)&l_Q[wave][lane >> 2][h_lo])[lane & 3u] = qq;
            if (lane == 0u) l_Qsc[wave][h_lo] = qsc;
        }
    }
    __asm__ __volatile__("s_waitcnt lgkmcnt(0)" ::: "memory");
    float q_sc = active ? l_Qsc[wave][id16] : 0.0f;

    float m_max = -1e30f, l_sum = 0.0f;
    float8_v o0 = (float8_v)(0.0f), o1 = (float8_v)(0.0f), o2 = (float8_v)(0.0f), o3 = (float8_v)(0.0f);
    float8_v o4 = (float8_v)(0.0f), o5 = (float8_v)(0.0f), o6 = (float8_v)(0.0f), o7 = (float8_v)(0.0f);

    uint32_t k_end = pos0 + t0 + cn;

    #pragma clang loop unroll(disable)
    for (uint32_t b0 = 0; b0 < k_end; b0 += 16u) {
        uint32_t bn = (k_end - b0 < 16u) ? (k_end - b0) : 16u;
        uint64_t lbase = kv_pages[b0 >> MUSE_KV_PAGE_SHIFT] + (uint64_t)global_idx * MUSE_KV_LAYER_STRIDE;
        uint32_t off0  = b0 & MUSE_KV_PAGE_MASK;

        if (lid < 128u) {
            uint32_t k = lid >> 3, c8 = lid & 7u;
            if (k < bn) {
                uint64_t ridx = (uint64_t)(off0 + k) * 2u + hkv;
                l_K[c8][k] = ((const __global uint4_t *)(lbase + MUSE_KV_OFF_K_DATA))[ridx * 8u + c8];
            } else {
                l_K[c8][k] = (uint4_t)(0u, 0u, 0u, 0u);
            }
        }
        if (lid < 64u) {
            uint32_t k = lid >> 2, g = lid & 3u;
            if (k < bn) {
                uint64_t ridx = (uint64_t)(off0 + k) * 2u + hkv;
                l_Ksc[g][k] = f16_to_f32(((const __global uint16_t *)(lbase + MUSE_KV_OFF_K_SCALE))[ridx * 4u + g]);
            } else {
                l_Ksc[g][k] = 0.0f;
            }
        }
        {
            uint32_t k = lid >> 4, sub = lid & 15u;
            uint32_t d_blk = sub >> 1, d_base = (sub & 1u) * 8u, g = sub >> 2;
            if (k < bn) {
                uint64_t ridx = (uint64_t)(off0 + k) * 2u + hkv;
                uint2_t vw = ((const __global uint2_t *)(lbase + MUSE_KV_OFF_V_DATA))[ridx * 16u + sub];
                float   sv = f16_to_f32(((const __global uint16_t *)(lbase + MUSE_KV_OFF_V_SCALE))[ridx * 4u + g]);
                l_V[d_blk][d_base + 0u][k] = (half)((float)(int8_t)(vw.x)       * sv);
                l_V[d_blk][d_base + 1u][k] = (half)((float)(int8_t)(vw.x >> 8)  * sv);
                l_V[d_blk][d_base + 2u][k] = (half)((float)(int8_t)(vw.x >> 16) * sv);
                l_V[d_blk][d_base + 3u][k] = (half)((float)(int8_t)(vw.x >> 24) * sv);
                l_V[d_blk][d_base + 4u][k] = (half)((float)(int8_t)(vw.y)       * sv);
                l_V[d_blk][d_base + 5u][k] = (half)((float)(int8_t)(vw.y >> 8)  * sv);
                l_V[d_blk][d_base + 6u][k] = (half)((float)(int8_t)(vw.y >> 16) * sv);
                l_V[d_blk][d_base + 7u][k] = (half)((float)(int8_t)(vw.y >> 24) * sv);
            } else {
                #pragma unroll
                for (uint32_t j = 0; j < 8u; j++) l_V[d_blk][d_base + j][k] = (half)0.0f;
            }
        }
        wg_barrier();

        if (active && b0 <= cur_pos) {
            float8_v sv = (float8_v)(0.0f);
            #pragma unroll
            for (uint32_t g = 0; g < 4u; g++) {
                int8_v c = {0,0,0,0,0,0,0,0};
                int4_v ka = __builtin_bit_cast(int4_v, l_K[g * 2u + 0u][id16]);
                int4_v qa = __builtin_bit_cast(int4_v, l_Q[wave][g * 2u + 0u][id16]);
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, ka, 1, qa, c, 0);
                int4_v kb = __builtin_bit_cast(int4_v, l_K[g * 2u + 1u][id16]);
                int4_v qb = __builtin_bit_cast(int4_v, l_Q[wave][g * 2u + 1u][id16]);
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, kb, 1, qb, c, 0);
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    sv[i] += (float)c[i] * l_Ksc[g][hi16 + (uint32_t)(i * 2)];
                }
            }
            float m_loc = -1e30f;
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                uint32_t k = hi16 + (uint32_t)(i * 2);
                if (k < bn && (b0 + k) <= cur_pos) {
                    sv[i] *= q_sc;
                    if (sv[i] > m_loc) m_loc = sv[i];
                } else {
                    sv[i] = -1e30f;
                }
            }
            float m_oth  = swap16_f32(m_loc);
            float m_tile = (m_loc > m_oth) ? m_loc : m_oth;
            if (m_tile > -1e20f) {
                float m_new  = (m_tile > m_max) ? m_tile : m_max;
                float alpha  = fast_expf(m_max - m_new);
                float p[8];
                float l_loc = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    float pv = (sv[i] > -1e20f) ? fast_expf(sv[i] - m_new) : 0.0f;
                    p[i] = pv;
                    l_loc += pv;
                }
                float l_tile = l_loc + swap16_f32(l_loc);
                l_sum = l_sum * alpha + l_tile;
                m_max = m_new;
                if (__builtin_amdgcn_ballot_w32(alpha != 1.0f) != 0u) {
                    o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
                    o4 *= alpha; o5 *= alpha; o6 *= alpha; o7 *= alpha;
                }
                half16_v bp = pack_p8_to_half16(p, hi16);
                o0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(*((const __local half16_v *)l_V[0][id16]), bp, o0);
                o1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(*((const __local half16_v *)l_V[1][id16]), bp, o1);
                o2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(*((const __local half16_v *)l_V[2][id16]), bp, o2);
                o3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(*((const __local half16_v *)l_V[3][id16]), bp, o3);
                o4 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(*((const __local half16_v *)l_V[4][id16]), bp, o4);
                o5 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(*((const __local half16_v *)l_V[5][id16]), bp, o5);
                o6 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(*((const __local half16_v *)l_V[6][id16]), bp, o6);
                o7 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(*((const __local half16_v *)l_V[7][id16]), bp, o7);
            }
        }
        if (b0 + 16u < k_end) wg_barrier();
    }

    if (active) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        uint32_t h = hkv * 16u + id16;
        wmma_attn_store_grp4(o0, o1, o2, o3, inv_l, attn_gate, out_q8, t, h, hi16, 0u);
        wmma_attn_store_grp4(o4, o5, o6, o7, inv_l, attn_gate, out_q8, t, h, hi16, 1u);
    }
}

/* The last 2048 tokens, from the ring */
__attribute__((reqd_work_group_size(256, 1, 1), amdgpu_waves_per_eu(8, 16)))
__kernel void flash_attn_swa_prefill_wmma_q8(
    __global const float   *Q,
    __global const float   *attn_gate,
    __global const uint8_t *swa_kv_base,
    __global act_q8_64     *out_q8,
    uint32_t swa_idx,
    uint32_t pos0,
    uint32_t B)
{
    uint32_t hkv  = wg_x();
    uint32_t t0   = wg_y() * 8u;
    if (t0 >= B) return;
    uint32_t cn   = (B - t0 < 8u) ? (B - t0) : 8u;
    uint32_t lid  = lid_x();
    uint32_t wave = __builtin_amdgcn_readfirstlane(lid >> 5);
    uint32_t lane = lid & 31u;
    uint32_t id16 = lane & 15u, hi16 = lane >> 4;
    uint32_t t    = t0 + wave;
    bool active   = (wave < cn);
    uint32_t cur_pos = pos0 + t;

    __local uint4_t l_Q[8][8][16];
    __local float   l_Qsc[8][16];
    __local uint4_t l_K[8][16];
    __local float   l_Ksc[4][16];
    __local half    l_V[8][16][16];

    if (active) {
        #pragma clang loop unroll(disable)
        for (uint32_t h_lo = 0; h_lo < 16u; h_lo++) {
            uint32_t h = hkv * 16u + h_lo;
            float4_t q4 = ((const __global float4_t *)(Q + ((uint64_t)t * 32u + h) * 128u + lane * 4u))[0];
            float qsc;
            uint32_t qq = attn_quant_q4_pack(q4, &qsc);
            ((__local uint32_t *)&l_Q[wave][lane >> 2][h_lo])[lane & 3u] = qq;
            if (lane == 0u) l_Qsc[wave][h_lo] = qsc;
        }
    }
    __asm__ __volatile__("s_waitcnt lgkmcnt(0)" ::: "memory");
    float q_sc = active ? l_Qsc[wave][id16] : 0.0f;

    float m_max = -1e30f, l_sum = 0.0f;
    float8_v o0 = (float8_v)(0.0f), o1 = (float8_v)(0.0f), o2 = (float8_v)(0.0f), o3 = (float8_v)(0.0f);
    float8_v o4 = (float8_v)(0.0f), o5 = (float8_v)(0.0f), o6 = (float8_v)(0.0f), o7 = (float8_v)(0.0f);

    uint32_t k_beg = (pos0 + t0 >= 2047u) ? (pos0 + t0 - 2047u) : 0u;
    uint32_t k_end = pos0 + t0 + cn;
    uint64_t lbase = (uint64_t)(swa_kv_base + (uint64_t)swa_idx * MUSE_SWA_LAYER_STRIDE);

    #pragma clang loop unroll(disable)
    for (uint32_t b0 = k_beg; b0 < k_end; b0 += 16u) {
        uint32_t bn = (k_end - b0 < 16u) ? (k_end - b0) : 16u;

        if (lid < 128u) {
            uint32_t k = lid >> 3, c8 = lid & 7u;
            if (k < bn) {
                uint32_t off = (b0 + k) & MUSE_SWA_RING_MASK;
                uint64_t ridx = (uint64_t)off * 2u + hkv;
                l_K[c8][k] = ((const __global uint4_t *)(lbase + MUSE_SWA_OFF_K_DATA))[ridx * 8u + c8];
            } else {
                l_K[c8][k] = (uint4_t)(0u, 0u, 0u, 0u);
            }
        }
        if (lid < 64u) {
            uint32_t k = lid >> 2, g = lid & 3u;
            if (k < bn) {
                uint32_t off = (b0 + k) & MUSE_SWA_RING_MASK;
                uint64_t ridx = (uint64_t)off * 2u + hkv;
                l_Ksc[g][k] = f16_to_f32(((const __global uint16_t *)(lbase + MUSE_SWA_OFF_K_SCALE))[ridx * 4u + g]);
            } else {
                l_Ksc[g][k] = 0.0f;
            }
        }
        {
            uint32_t k = lid >> 4, sub = lid & 15u;
            uint32_t d_blk = sub >> 1, d_base = (sub & 1u) * 8u, g = sub >> 2;
            if (k < bn) {
                uint32_t off = (b0 + k) & MUSE_SWA_RING_MASK;
                uint64_t ridx = (uint64_t)off * 2u + hkv;
                uint2_t vw = ((const __global uint2_t *)(lbase + MUSE_SWA_OFF_V_DATA))[ridx * 16u + sub];
                float   sv = f16_to_f32(((const __global uint16_t *)(lbase + MUSE_SWA_OFF_V_SCALE))[ridx * 4u + g]);
                l_V[d_blk][d_base + 0u][k] = (half)((float)(int8_t)(vw.x)       * sv);
                l_V[d_blk][d_base + 1u][k] = (half)((float)(int8_t)(vw.x >> 8)  * sv);
                l_V[d_blk][d_base + 2u][k] = (half)((float)(int8_t)(vw.x >> 16) * sv);
                l_V[d_blk][d_base + 3u][k] = (half)((float)(int8_t)(vw.x >> 24) * sv);
                l_V[d_blk][d_base + 4u][k] = (half)((float)(int8_t)(vw.y)       * sv);
                l_V[d_blk][d_base + 5u][k] = (half)((float)(int8_t)(vw.y >> 8)  * sv);
                l_V[d_blk][d_base + 6u][k] = (half)((float)(int8_t)(vw.y >> 16) * sv);
                l_V[d_blk][d_base + 7u][k] = (half)((float)(int8_t)(vw.y >> 24) * sv);
            } else {
                #pragma unroll
                for (uint32_t j = 0; j < 8u; j++) l_V[d_blk][d_base + j][k] = (half)0.0f;
            }
        }
        wg_barrier();

        if (active && b0 <= cur_pos) {
            float8_v sv = (float8_v)(0.0f);
            #pragma unroll
            for (uint32_t g = 0; g < 4u; g++) {
                int8_v c = {0,0,0,0,0,0,0,0};
                int4_v ka = __builtin_bit_cast(int4_v, l_K[g * 2u + 0u][id16]);
                int4_v qa = __builtin_bit_cast(int4_v, l_Q[wave][g * 2u + 0u][id16]);
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, ka, 1, qa, c, 0);
                int4_v kb = __builtin_bit_cast(int4_v, l_K[g * 2u + 1u][id16]);
                int4_v qb = __builtin_bit_cast(int4_v, l_Q[wave][g * 2u + 1u][id16]);
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, kb, 1, qb, c, 0);
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    sv[i] += (float)c[i] * l_Ksc[g][hi16 + (uint32_t)(i * 2)];
                }
            }
            float m_loc = -1e30f;
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                uint32_t k = hi16 + (uint32_t)(i * 2);
                uint32_t kv_pos = b0 + k;
                if (k < bn && kv_pos <= cur_pos && (cur_pos - kv_pos) <= 2047u) {
                    sv[i] *= q_sc;
                    if (sv[i] > m_loc) m_loc = sv[i];
                } else {
                    sv[i] = -1e30f;
                }
            }
            float m_oth  = swap16_f32(m_loc);
            float m_tile = (m_loc > m_oth) ? m_loc : m_oth;
            if (m_tile > -1e20f) {
                float m_new  = (m_tile > m_max) ? m_tile : m_max;
                float alpha  = fast_expf(m_max - m_new);
                float p[8];
                float l_loc = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    float pv = (sv[i] > -1e20f) ? fast_expf(sv[i] - m_new) : 0.0f;
                    p[i] = pv;
                    l_loc += pv;
                }
                float l_tile = l_loc + swap16_f32(l_loc);
                l_sum = l_sum * alpha + l_tile;
                m_max = m_new;
                if (__builtin_amdgcn_ballot_w32(alpha != 1.0f) != 0u) {
                    o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
                    o4 *= alpha; o5 *= alpha; o6 *= alpha; o7 *= alpha;
                }
                half16_v bp = pack_p8_to_half16(p, hi16);
                o0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(*((const __local half16_v *)l_V[0][id16]), bp, o0);
                o1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(*((const __local half16_v *)l_V[1][id16]), bp, o1);
                o2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(*((const __local half16_v *)l_V[2][id16]), bp, o2);
                o3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(*((const __local half16_v *)l_V[3][id16]), bp, o3);
                o4 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(*((const __local half16_v *)l_V[4][id16]), bp, o4);
                o5 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(*((const __local half16_v *)l_V[5][id16]), bp, o5);
                o6 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(*((const __local half16_v *)l_V[6][id16]), bp, o6);
                o7 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(*((const __local half16_v *)l_V[7][id16]), bp, o7);
            }
        }
        if (b0 + 16u < k_end) wg_barrier();
    }

    if (active) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        uint32_t h = hkv * 16u + id16;
        wmma_attn_store_grp4(o0, o1, o2, o3, inv_l, attn_gate, out_q8, t, h, hi16, 0u);
        wmma_attn_store_grp4(o4, o5, o6, o7, inv_l, attn_gate, out_q8, t, h, hi16, 1u);
    }
}
