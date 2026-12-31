/* Full attention for 16 or more tokens at once, with the matrix instruction (WMMA)
 *
 * Sixteen neighbouring tokens (a tile) share one list of 4-token pools: the union of what the indexer
 * selected for each of them. Every key and value is loaded once per tile, and a 16-bit mask per pool says
 * which of the tokens selected it, so each token still attends to exactly its own selection.
 *
 * The method (union with masks, transposed products, values and next keys loaded during the products) is
 * that of qwen4_qsa_union.comp and qwen4_qsa_fa.comp in shifter-780m (Apache-2.0), rewritten in OpenCL for
 * the Q8 pages of this engine. See THIRD_PARTY_NOTICES.md. */

typedef half  half16_v __attribute__((ext_vector_type(16)));
typedef half  half4_v  __attribute__((ext_vector_type(4)));
typedef float float8_v __attribute__((ext_vector_type(8)));

static inline uint32_t swap16_u32(uint32_t v) {
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
}
static inline float swap16_f32(float v) {
    union { float f; uint32_t u; } a; a.f = v;
    a.u = swap16_u32(a.u);
    return a.f;
}

/* Queries as 16-bit floats, with the factor 1/sqrt(256) and log2(e) in them. Grid: (4 * 256, B), groups of 256 */
__kernel void attn_prompt_q16(
    __global const float4_t *Q,    /* [B, 16, 256] */
    __global uint2_t        *Q16,  /* [B, 16, 256] fp16 */
    uint32_t B)
{
    uint32_t t = wg_y();
    if (t >= B) return;
    uint32_t i = t * 1024u + wg_x() * 256u + lid_x();
    float4_t v = Q[i] * (0.0625f * 1.4426950408889634f);
    Q16[i] = (uint2_t)((uint32_t)f32_to_f16(v.x) | ((uint32_t)f32_to_f16(v.y) << 16),
                       (uint32_t)f32_to_f16(v.z) | ((uint32_t)f32_to_f16(v.w) << 16));
}

/* The union of the selected pools of each tile, in order of position.
 * An entry has the address of the pool's page and layer, its place in the page | mask << 16, and its number.
 * The pool at the end that is not complete yet is added for the tokens that see a part of it.
 *   Grid: (tiles * 256, 1), groups of 256 */
__kernel void attn_prompt_union(
    __global const int32_t  *sel_cells, /* [B, 2064] from qsa_select_top_cells: 512 pools of 4 cells, then the tail */
    __global const uint64_t *kv_pages,
    __global uint4_t        *list,      /* [tiles, max_union] */
    __global uint32_t       *count,     /* [tiles] */
    uint32_t layer_ai,
    uint32_t pos0,
    uint32_t B,
    uint32_t max_union)
{
    uint32_t tile = wg_x();
    uint32_t lid  = lid_x(), wave = lid >> 5, lane = lid & 31u;
    uint32_t t0   = tile * 16u;
    if (t0 >= B) return;
    uint32_t rows   = (B - t0 < 16u) ? (B - t0) : 16u;
    uint32_t n_pool = ((pos0 + t0 + rows - 1u) >> 2) + 1u;

    __local uint32_t l_mask[4096]; /* 8192 pools at a time, 16 bits each */
    __local uint32_t l_cnt[8];
    __global uint4_t *out = list + (uint64_t)tile * max_union;
    uint32_t base = 0u;

    for (uint32_t w0 = 0u; w0 < n_pool; w0 += 8192u) {
        uint32_t wn = (n_pool - w0 < 8192u) ? (n_pool - w0) : 8192u;
        for (uint32_t i = lid; i < ((wn + 1u) >> 1); i += 256u) l_mask[i] = 0u;
        wg_barrier();
        for (uint32_t i = lid; i < rows * 512u; i += 256u) {
            uint32_t q = i >> 9;
            int32_t cell = sel_cells[(uint64_t)(t0 + q) * 2064u + (i & 511u) * 4u];
            uint32_t rel = ((uint32_t)cell >> 2) - w0;
            if (cell >= 0 && rel < wn)
                __atomic_fetch_or(&l_mask[rel >> 1], (1u << q) << ((rel & 1u) * 16u), __ATOMIC_RELAXED);
        }
        if (lid < rows) {
            uint32_t seen = pos0 + t0 + lid + 1u;
            uint32_t rel  = (seen >> 2) - w0;
            if ((seen & 3u) != 0u && rel < wn)
                __atomic_fetch_or(&l_mask[rel >> 1], (1u << lid) << ((rel & 1u) * 16u), __ATOMIC_RELAXED);
        }
        wg_barrier();
        for (uint32_t o = 0u; o < wn; o += 256u) {
            uint32_t rel = o + lid, m = 0u;
            if (rel < wn) m = (l_mask[rel >> 1] >> ((rel & 1u) * 16u)) & 0xFFFFu;
            uint32_t bal = __builtin_amdgcn_ballot_w32(m != 0u);
            if (lane == 0u) l_cnt[wave] = (uint32_t)__builtin_popcount(bal);
            wg_barrier();
            uint32_t before = 0u, tot = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; w++) {
                uint32_t c = l_cnt[w];
                if (w < wave) before += c;
                tot += c;
            }
            if (m != 0u) {
                uint32_t pool = w0 + rel;
                uint64_t la = kv_pages[pool >> (Q4_KV_PAGE_SHIFT - 2u)] + (uint64_t)layer_ai * Q4_KV_LAYER_STRIDE;
                out[base + before + __builtin_amdgcn_mbcnt_lo(bal, 0u)] =
                    (uint4_t)((uint32_t)la, (uint32_t)(la >> 32), ((pool << 2) & Q4_KV_PAGE_MASK) | (m << 16), pool);
            }
            base += tot;
            wg_barrier();
        }
    }
    if (lid == 0u) count[tile] = base;
}

/* The compiler must see v as a new value here. Otherwise it takes loaded words apart long before they are used,
 * and there are no registers for that. */
#define IN_ORDER() __asm__ __volatile__("" ::: "memory") /* no load or store moves across this */
#define OPAQUE(v) __asm__ __volatile__("" : "+v"(v))

/* 8 bits times a scale, as 16-bit floats */
static inline half q8_to_half(uint32_t w, uint32_t byte, float sc) {
    return (half)((float)(int8_t)(w >> (8u * byte)) * sc);
}

/* Each half of the wave has 8 of the 16 weights, the even or the odd ones. Every lane gets all 16, in order. */
static inline half16_v pack_p8_to_half16(const float p[8], uint32_t hi16) {
    union { uint32_t u[8]; half16_v h; } out;
    #pragma unroll
    for (uint32_t i = 0; i < 8u; i++) {
        uint32_t a = (uint32_t)f32_to_f16(p[i]), b = swap16_u32(a);
        out.u[i] = hi16 ? (b | (a << 16)) : (a | (b << 16));
    }
    return out.h;
}

/* A group does 16 tokens and the 8 heads that share keys and values, one head per wave.
 *   Grid: (tiles * 256, 2), groups of 256. Without a list (list == 0) all tokens so far are used, in page 0 only. */
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void flash_attn_prompt_wmma_q8(
    __global const half16_v *Q16,       /* [B, 16, 256] */
    __global const float    *gate_sig,  /* [B, 4096] */
    __global const uint64_t *kv_pages,
    __global const uint4_t  *list,
    __global const uint32_t *count,
    __global act_q8_64      *out_q8,    /* [B, 64] */
    uint32_t layer_ai,
    uint32_t pos0,
    uint32_t B,
    uint32_t max_union)
{
    uint32_t tile = wg_x(), hkv = wg_y();
    uint32_t t0   = tile * 16u;
    if (t0 >= B) return;
    uint32_t lid  = lid_x();
    uint32_t wave = __builtin_amdgcn_readfirstlane(lid >> 5);
    uint32_t lane = lid & 31u, id16 = lane & 15u, hi16 = lane >> 4;
    uint32_t h    = hkv * 8u + wave;
    uint32_t rows = (B - t0 < 16u) ? (B - t0) : 16u;
    uint32_t last = pos0 + t0 + rows - 1u;
    bool     q_ok = id16 < rows;
    uint32_t qpos = pos0 + t0 + id16;

    /* A block has 8 pools, 32 keys, in two halves of 16.
     * keys: [half][16 blocks of dims][key][dim]; values: [half][16 blocks of dims][dim][key] */
    __local half16_v l_kv[2][16][16];
    __local uint4_t  l_ent[2][8];
    __local uint32_t l_vs[32][4]; /* scales of the values, two in each */

    uint32_t n   = (list != 0) ? count[tile] : (last >> 2) + 1u;
    uint32_t nb  = (n + 7u) >> 3;
    uint64_t la0 = (list != 0) ? 0ULL : kv_pages[0] + (uint64_t)layer_ai * Q4_KV_LAYER_STRIDE;
    __global const uint4_t *lp = list + (uint64_t)tile * max_union;

    /* An entry past the end of the list repeats an address that can be read, with an empty mask */
    #define PUT_ENTRIES(BUF, BLK) \
        if (lid < 8u) { \
            uint32_t _i = (BLK) * 8u + lid; \
            uint4_t _e; \
            if (list != 0) { \
                _e = lp[(_i < n) ? _i : n - 1u]; \
                if (_i >= n) _e.z &= 0xFFFFu; \
            } else { \
                uint32_t _p = (_i < n) ? _i : n - 1u; \
                _e = (uint4_t)((uint32_t)la0, (uint32_t)(la0 >> 32), (_p << 2) | ((_i < n) ? 0xFFFF0000u : 0u), _p); \
            } \
            l_ent[BUF][lid] = _e; \
        }
    PUT_ENTRIES(0u, 0u)
    wg_barrier();

    const uint32_t k_row = wave * 2u + hi16; /* this thread loads 16 dims (id16) of key k_row in each half */
    uint4_t kd[2]; uint32_t ks[2], vs2 = 0u;
    #define LOAD_KEYS(BUF) \
        _Pragma("unroll") \
        for (uint32_t _s = 0; _s < 2u; _s++) { \
            IN_ORDER(); \
            uint4_t _e = l_ent[BUF][_s * 4u + (k_row >> 2)]; \
            uint64_t _la = (uint64_t)_e.x | ((uint64_t)_e.y << 32); \
            uint32_t _r = ((_e.z & 0xFFFFu) + (k_row & 3u)) * 2u + hkv; \
            kd[_s] = ((const __global uint4_t *)(_la + Q4_KV_OFF_K_DATA))[_r * 16u + id16]; \
            ks[_s] = ((const __global uint16_t *)(_la + Q4_KV_OFF_K_SCALE))[_r * 8u + (id16 >> 1)]; \
        } \
        if (lid < 128u) { \
            uint4_t _e = l_ent[BUF][lid >> 4]; \
            uint64_t _la = (uint64_t)_e.x | ((uint64_t)_e.y << 32); \
            uint32_t _r = ((_e.z & 0xFFFFu) + ((lid >> 2) & 3u)) * 2u + hkv; \
            vs2 = ((const __global uint32_t *)(_la + Q4_KV_OFF_V_SCALE))[_r * 4u + (lid & 3u)]; \
        }
    LOAD_KEYS(0u)

    float m = -1e30f, l_sum = 0.0f;
    float8_v o[16];
    #pragma unroll
    for (uint32_t d = 0; d < 16u; d++) o[d] = (float8_v)(0.0f);
    __global const half16_v *qp = Q16 + ((uint64_t)(t0 + id16) * 16u + h) * 16u;

    #pragma clang loop unroll(disable)
    for (uint32_t b = 0; b < nb; b++) {
        uint32_t cur = b & 1u, nxt = cur ^ 1u;

        #pragma unroll
        for (uint32_t s = 0; s < 2u; s++) {
            IN_ORDER();
            uint32_t kw[4] = { kd[s].x, kd[s].y, kd[s].z, kd[s].w }, ksc = ks[s];
            OPAQUE(ksc);
            float sc = f16_to_f32((uint16_t)ksc);
            half16_v v;
            #pragma unroll
            for (uint32_t i = 0; i < 16u; i++) {
                if ((i & 3u) == 0u) OPAQUE(kw[i >> 2]);
                v[i] = q8_to_half(kw[i >> 2], i & 3u, sc);
            }
            l_kv[s][id16][k_row] = v;
        }
        /* a cell after the last token has no value yet */
        if (lid < 128u) l_vs[lid >> 2][lid & 3u] = (l_ent[cur][lid >> 4].w * 4u + ((lid >> 2) & 3u) <= last) ? vs2 : 0u;
        if (b + 1u < nb) { PUT_ENTRIES(nxt, b + 1u) }
        wg_barrier();

        /* The values arrive while the scores are calculated: 8 dims (lane) of 4 keys (wave) */
        uint2_t vd[4];
        #pragma unroll
        for (uint32_t j = 0; j < 4u; j++) {
            uint4_t e = l_ent[cur][wave];
            uint64_t la = (uint64_t)e.x | ((uint64_t)e.y << 32);
            uint32_t r  = ((e.z & 0xFFFFu) + j) * 2u + hkv;
            vd[j] = ((const __global uint2_t *)(la + Q4_KV_OFF_V_DATA))[r * 32u + lane];
        }

        IN_ORDER();
        float8_v s[2];
        #pragma unroll
        for (uint32_t g = 0; g < 2u; g++) s[g] = (float8_v)(0.0f);
        #pragma unroll
        for (uint32_t d = 0; d < 16u; d++) {
            IN_ORDER(); /* keeps the loads in this order, or they need too many registers */
            half16_v q = qp[d];
            #pragma unroll
            for (uint32_t g = 0; g < 2u; g++) {
                s[g] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(l_kv[g][d][id16], q, s[g]);
            }
        }

        float mx = -1e30f;
        #pragma unroll
        for (uint32_t g = 0; g < 2u; g++) {
            IN_ORDER();
            #pragma unroll
            for (uint32_t i = 0; i < 8u; i++) {
                uint2_t e = l_ent[cur][g * 4u + (i >> 1)].zw;
                bool ok = q_ok && ((e.x >> (16u + id16)) & 1u) != 0u && e.y * 4u + ((i * 2u + hi16) & 3u) <= qpos;
                float v = ok ? s[g][i] : -1e30f;
                s[g][i] = v;
                mx = __builtin_elementwise_max(mx, v);
            }
        }
        mx = __builtin_elementwise_max(mx, swap16_f32(mx));
        float mn    = __builtin_elementwise_max(m, mx);
        float alpha = __builtin_elementwise_exp2(m - mn);
        float loc   = 0.0f;
        half16_v pb[2];
        #pragma unroll
        for (uint32_t g = 0; g < 2u; g++) {
            float p[8];
            #pragma unroll
            for (uint32_t i = 0; i < 8u; i++) {
                p[i] = (s[g][i] > -1e29f) ? __builtin_elementwise_exp2(s[g][i] - mn) : 0.0f;
                loc += p[i];
            }
            pb[g] = pack_p8_to_half16(p, hi16);
            IN_ORDER();
        }
        l_sum = l_sum * alpha + loc + swap16_f32(loc);
        m = mn;
        if (__builtin_amdgcn_ballot_w32(alpha != 1.0f) != 0u) {
            #pragma unroll
            for (uint32_t d = 0; d < 16u; d++) o[d] *= alpha;
        }
        wg_barrier(); /* all waves have read the keys */

        float vf[4];
        #pragma unroll
        for (uint32_t j = 0; j < 4u; j++)
            vf[j] = f16_to_f32((uint16_t)(l_vs[wave * 4u + j][lane >> 3] >> ((lane & 4u) * 4u)));
        #pragma unroll
        for (uint32_t i = 0; i < 8u; i++) {
            half4_v v;
            #pragma unroll
            for (uint32_t j = 0; j < 4u; j++) {
                uint32_t w = vd[j][i >> 2];
                OPAQUE(w);
                v[j] = q8_to_half(w, i & 3u, vf[j]);
            }
            ((__local half4_v *)&l_kv[wave >> 2][lane >> 1][(lane & 1u) * 8u + i])[wave & 3u] = v;
        }
        wg_barrier();
        if (b + 1u < nb) { LOAD_KEYS(nxt) }

        #pragma unroll
        for (uint32_t d = 0; d < 16u; d++) {
            #pragma unroll
            for (uint32_t g = 0; g < 2u; g++) {
                if (g == 0u && (d & 1u) == 0u) IN_ORDER();
                o[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(l_kv[g][d][id16], pb[g], o[d]);
            }
        }
        wg_barrier();
    }
    #undef PUT_ENTRIES
    #undef LOAD_KEYS

    /* Divide by the sum of the weights, gate, and store as act_q8_64 */
    if (!q_ok) return;
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const __global float *gp = gate_sig + (uint64_t)(t0 + id16) * 4096u + h * 256u + hi16;
    __global act_q8_64 *qd = out_q8 + (uint64_t)(t0 + id16) * 64u + h * 4u;
    #pragma unroll
    for (uint32_t g = 0; g < 4u; g++) {
        float amax = 0.0f, sum = 0.0f;
        #pragma unroll
        for (uint32_t d = 0; d < 4u; d++) {
            IN_ORDER(); /* or all gates are loaded at once, for which there are no registers */
            #pragma unroll
            for (uint32_t i = 0; i < 8u; i++) {
                float v = (o[g * 4u + d][i] * inv_l) * gp[(g * 4u + d) * 16u + i * 2u];
                o[g * 4u + d][i] = v;
                amax = __builtin_elementwise_max(amax, fast_fabsf(v));
                sum += v;
            }
        }
        amax = __builtin_elementwise_max(amax, swap16_f32(amax));
        sum += swap16_f32(sum);
        float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        if (hi16 == 0u) { qd[g].scale = amax * (1.0f / 127.0f); qd[g].sum_x = sum; }
        __global int8_t *qb = (__global int8_t *)qd[g].qs + hi16;
        #pragma unroll
        for (uint32_t d = 0; d < 4u; d++) {
            #pragma unroll
            for (uint32_t i = 0; i < 8u; i++) {
                float v = o[g * 4u + d][i];
                int q = (int)(v * inv + (v >= 0.0f ? 0.5f : -0.5f));
                if (q > 127) q = 127; else if (q < -127) q = -127;
                qb[d * 16u + i * 2u] = (int8_t)q;
            }
        }
    }
}
