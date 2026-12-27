/* Attention for 2 to 16 tokens with more than 256 keys: like flash_attn_*_splitk in attention.cl, but
 * a group reads the keys and values once for all its tokens. The queries are first rounded to 8 bits,
 * so that the products with the keys are whole numbers. flash_attn_splitk_reduce_gated_q8 puts the
 * parts together.
 *   Grid: (4 * 256, ceil(B / 8), n_splits), groups of 256: 8 heads and up to 8 tokens per group */

/* One head of a query (128 values) as 8-bit numbers. *out_qsc includes the 1 / sqrt(128). */
static inline uint32_t attn_quant_q4_pack(float4_t q4, float *out_qsc) {
    float amax = fast_fabsf(q4.x);
    float a1 = fast_fabsf(q4.y), a2 = fast_fabsf(q4.z), a3 = fast_fabsf(q4.w);
    if (a1 > amax) amax = a1;
    if (a2 > amax) amax = a2;
    if (a3 > amax) amax = a3;
    amax = wave32_max(amax);
    float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    *out_qsc = amax * (0.08838834764831845f / 127.0f); /* includes 1/sqrt(128) */
    int i0 = (int)(q4.x * inv + (q4.x >= 0.0f ? 0.5f : -0.5f));
    int i1 = (int)(q4.y * inv + (q4.y >= 0.0f ? 0.5f : -0.5f));
    int i2 = (int)(q4.z * inv + (q4.z >= 0.0f ? 0.5f : -0.5f));
    int i3 = (int)(q4.w * inv + (q4.w >= 0.0f ? 0.5f : -0.5f));
    if (i0 > 127) i0 = 127; else if (i0 < -127) i0 = -127;
    if (i1 > 127) i1 = 127; else if (i1 < -127) i1 = -127;
    if (i2 > 127) i2 = 127; else if (i2 < -127) i2 = -127;
    if (i3 > 127) i3 = 127; else if (i3 < -127) i3 = -127;
    return ((uint32_t)(uint8_t)(int8_t)i0)
         | ((uint32_t)(uint8_t)(int8_t)i1 << 8)
         | ((uint32_t)(uint8_t)(int8_t)i2 << 16)
         | ((uint32_t)(uint8_t)(int8_t)i3 << 24);
}

#define ATTN_LOAD_Q_TOK(TI, QQ, QSC) \
    if ((TI) < cn) { \
        float4_t _q4 = ((const __global float4_t *)(Q + ((uint64_t)(t0 + (TI)) * 32u + h) * 128u + lane * 4u))[0]; \
        (QQ) = attn_quant_q4_pack(_q4, &(QSC)); \
    }

#define ATTN_STEP_TOK_GLOBAL(TI, QQ, QSC, M, L, O0, O1, O2, O3) \
    if ((TI) < cn && kv_pos <= (pos0 + t0 + (TI))) { \
        float _sc = wave32_sum((float)sdot4_ss((QQ), kw, 0) * sk) * (QSC); \
        float _mn = (_sc > (M)) ? _sc : (M); \
        float _al = fast_expf((M) - _mn); \
        float _p  = fast_expf(_sc - _mn); \
        (L)  = (L)  * _al + _p; \
        (O0) = (O0) * _al + _p * v0; (O1) = (O1) * _al + _p * v1; \
        (O2) = (O2) * _al + _p * v2; (O3) = (O3) * _al + _p * v3; \
        (M)  = _mn; \
    }

#define ATTN_STEP_TOK_SWA(TI, QQ, QSC, M, L, O0, O1, O2, O3) \
    if ((TI) < cn) { \
        uint32_t _cp = pos0 + t0 + (TI); \
        if (kv_pos <= _cp && (_cp - kv_pos) <= 2047u) { \
            float _sc = wave32_sum((float)sdot4_ss((QQ), kw, 0) * sk) * (QSC); \
            float _mn = (_sc > (M)) ? _sc : (M); \
            float _al = fast_expf((M) - _mn); \
            float _p  = fast_expf(_sc - _mn); \
            (L)  = (L)  * _al + _p; \
            (O0) = (O0) * _al + _p * v0; (O1) = (O1) * _al + _p * v1; \
            (O2) = (O2) * _al + _p * v2; (O3) = (O3) * _al + _p * v3; \
            (M)  = _mn; \
        } \
    }

#define ATTN_STORE_PART_TOK(TI, M, L, O0, O1, O2, O3) \
    if ((TI) < cn) { \
        uint64_t _si = ((uint64_t)(t0 + (TI)) * 32u + h) * n_splits + sp; \
        if (lane == 0u) part_ml[_si] = (float2_t)((M), (L)); \
        if ((L) > 0.0f) { \
            ((__global float4_t *)(part_o + _si * 128u + lane * 4u))[0] = (float4_t)((O0), (O1), (O2), (O3)); \
        } \
    }

/* The last 2048 tokens, from the ring */
__kernel void flash_attn_swa_splitk_b8(
    __global const float   *Q,
    __global const uint8_t *swa_kv_base,
    __global float         *part_o,
    __global float2_t      *part_ml,
    uint32_t swa_idx,
    uint32_t pos0,
    uint32_t B,
    uint32_t n_splits)
{
    uint32_t grp  = wg_x();
    uint32_t hkv  = grp >> 1;
    uint32_t t0   = wg_y() * 8u;
    uint32_t sp   = wg_z();
    if (t0 >= B || sp >= n_splits) return;
    uint32_t cn   = (B - t0 < 8u) ? (B - t0) : 8u;
    uint32_t lid  = lid_x(), wave = lid >> 5, lane = lid & 31u, g = lane >> 3;
    uint32_t h    = grp * 8u + wave;

    uint32_t w_beg = (pos0 + t0 >= 2047u) ? (pos0 + t0 - 2047u) : 0u;
    uint32_t w_end = pos0 + t0 + cn;
    uint32_t w_len = w_end - w_beg;
    uint32_t chunk = ((w_len + n_splits - 1u) / n_splits + 15u) & ~15u;
    uint32_t k_beg = w_beg + sp * chunk;
    uint32_t k_end = k_beg + chunk;
    if (k_end > w_end) k_end = w_end;

    if (k_beg >= w_end) {
        if (lane == 0u) {
            for (uint32_t ti = 0; ti < cn; ti++) {
                part_ml[((uint64_t)(t0 + ti) * 32u + h) * n_splits + sp] = (float2_t)(-1e30f, 0.0f);
            }
        }
        return;
    }

    uint32_t qq0=0,qq1=0,qq2=0,qq3=0,qq4=0,qq5=0,qq6=0,qq7=0;
    float qs0=0,qs1=0,qs2=0,qs3=0,qs4=0,qs5=0,qs6=0,qs7=0;
    ATTN_LOAD_Q_TOK(0u, qq0, qs0); ATTN_LOAD_Q_TOK(1u, qq1, qs1);
    ATTN_LOAD_Q_TOK(2u, qq2, qs2); ATTN_LOAD_Q_TOK(3u, qq3, qs3);
    ATTN_LOAD_Q_TOK(4u, qq4, qs4); ATTN_LOAD_Q_TOK(5u, qq5, qs5);
    ATTN_LOAD_Q_TOK(6u, qq6, qs6); ATTN_LOAD_Q_TOK(7u, qq7, qs7);

    float m0=-1e30f,m1=-1e30f,m2=-1e30f,m3=-1e30f,m4=-1e30f,m5=-1e30f,m6=-1e30f,m7=-1e30f;
    float l0=0,l1=0,l2=0,l3=0,l4=0,l5=0,l6=0,l7=0;
    float o0a=0,o0b=0,o0c=0,o0d=0, o1a=0,o1b=0,o1c=0,o1d=0;
    float o2a=0,o2b=0,o2c=0,o2d=0, o3a=0,o3b=0,o3c=0,o3d=0;
    float o4a=0,o4b=0,o4c=0,o4d=0, o5a=0,o5b=0,o5c=0,o5d=0;
    float o6a=0,o6b=0,o6c=0,o6d=0, o7a=0,o7b=0,o7c=0,o7d=0;

    __local uint32_t l_K[16][32];
    __local uint16_t l_Ksc[16][4];
    __local uint32_t l_V[16][32];
    __local uint16_t l_Vsc[16][4];

    uint64_t lbase = (uint64_t)(swa_kv_base + (uint64_t)swa_idx * MUSE_SWA_LAYER_STRIDE);

    #pragma clang loop unroll(disable)
    for (uint32_t b0 = k_beg; b0 < k_end; b0 += 16u) {
        uint32_t bn = (k_end - b0 < 16u) ? (k_end - b0) : 16u;
        for (uint32_t pass = 0; pass < 2u; pass++) {
            uint32_t k = pass * 8u + wave;
            if (k < bn) {
                uint32_t off  = (b0 + k) & MUSE_SWA_RING_MASK;
                uint64_t ridx = (uint64_t)off * 2u + hkv;
                l_K[k][lane] = ((const __global uint32_t *)(lbase + MUSE_SWA_OFF_K_DATA))[ridx * 32u + lane];
                l_V[k][lane] = ((const __global uint32_t *)(lbase + MUSE_SWA_OFF_V_DATA))[ridx * 32u + lane];
                if (lane < 4u) {
                    l_Ksc[k][lane] = ((const __global uint16_t *)(lbase + MUSE_SWA_OFF_K_SCALE))[ridx * 4u + lane];
                    l_Vsc[k][lane] = ((const __global uint16_t *)(lbase + MUSE_SWA_OFF_V_SCALE))[ridx * 4u + lane];
                }
            }
        }
        wg_barrier();
        #pragma clang loop unroll(disable)
        for (uint32_t k = 0; k < bn; k++) {
            uint32_t kv_pos = b0 + k;
            uint32_t kw = l_K[k][lane];
            float sk = f16_to_f32(l_Ksc[k][g]);
            uint32_t vw = l_V[k][lane];
            float sv = f16_to_f32(l_Vsc[k][g]);
            float v0 = (float)(int8_t)(vw)       * sv;
            float v1 = (float)(int8_t)(vw >> 8)  * sv;
            float v2 = (float)(int8_t)(vw >> 16) * sv;
            float v3 = (float)(int8_t)(vw >> 24) * sv;
            ATTN_STEP_TOK_SWA(0u, qq0, qs0, m0, l0, o0a, o0b, o0c, o0d);
            ATTN_STEP_TOK_SWA(1u, qq1, qs1, m1, l1, o1a, o1b, o1c, o1d);
            ATTN_STEP_TOK_SWA(2u, qq2, qs2, m2, l2, o2a, o2b, o2c, o2d);
            ATTN_STEP_TOK_SWA(3u, qq3, qs3, m3, l3, o3a, o3b, o3c, o3d);
            ATTN_STEP_TOK_SWA(4u, qq4, qs4, m4, l4, o4a, o4b, o4c, o4d);
            ATTN_STEP_TOK_SWA(5u, qq5, qs5, m5, l5, o5a, o5b, o5c, o5d);
            ATTN_STEP_TOK_SWA(6u, qq6, qs6, m6, l6, o6a, o6b, o6c, o6d);
            ATTN_STEP_TOK_SWA(7u, qq7, qs7, m7, l7, o7a, o7b, o7c, o7d);
        }
        if (b0 + 16u < k_end) wg_barrier();
    }

    ATTN_STORE_PART_TOK(0u, m0, l0, o0a, o0b, o0c, o0d);
    ATTN_STORE_PART_TOK(1u, m1, l1, o1a, o1b, o1c, o1d);
    ATTN_STORE_PART_TOK(2u, m2, l2, o2a, o2b, o2c, o2d);
    ATTN_STORE_PART_TOK(3u, m3, l3, o3a, o3b, o3c, o3d);
    ATTN_STORE_PART_TOK(4u, m4, l4, o4a, o4b, o4c, o4d);
    ATTN_STORE_PART_TOK(5u, m5, l5, o5a, o5b, o5c, o5d);
    ATTN_STORE_PART_TOK(6u, m6, l6, o6a, o6b, o6c, o6d);
    ATTN_STORE_PART_TOK(7u, m7, l7, o7a, o7b, o7c, o7d);
}

/* All tokens so far, from the pages */
__kernel void flash_attn_global_splitk_b8(
    __global const float    *Q,
    __global const uint64_t *kv_pages,
    __global float          *part_o,
    __global float2_t       *part_ml,
    uint32_t global_idx,
    uint32_t pos0,
    uint32_t B,
    uint32_t n_splits)
{
    uint32_t grp  = wg_x();
    uint32_t hkv  = grp >> 1;
    uint32_t t0   = wg_y() * 8u;
    uint32_t sp   = wg_z();
    if (t0 >= B || sp >= n_splits) return;
    uint32_t cn   = (B - t0 < 8u) ? (B - t0) : 8u;
    uint32_t lid  = lid_x(), wave = lid >> 5, lane = lid & 31u, g = lane >> 3;
    uint32_t h    = grp * 8u + wave;

    uint32_t limit = pos0 + t0 + cn;
    uint32_t chunk = ((limit + n_splits - 1u) / n_splits + 15u) & ~15u;
    uint32_t k_beg = sp * chunk;
    uint32_t k_end = k_beg + chunk;
    if (k_end > limit) k_end = limit;

    if (k_beg >= limit) {
        if (lane == 0u) {
            for (uint32_t ti = 0; ti < cn; ti++) {
                part_ml[((uint64_t)(t0 + ti) * 32u + h) * n_splits + sp] = (float2_t)(-1e30f, 0.0f);
            }
        }
        return;
    }

    uint32_t qq0=0,qq1=0,qq2=0,qq3=0,qq4=0,qq5=0,qq6=0,qq7=0;
    float qs0=0,qs1=0,qs2=0,qs3=0,qs4=0,qs5=0,qs6=0,qs7=0;
    ATTN_LOAD_Q_TOK(0u, qq0, qs0); ATTN_LOAD_Q_TOK(1u, qq1, qs1);
    ATTN_LOAD_Q_TOK(2u, qq2, qs2); ATTN_LOAD_Q_TOK(3u, qq3, qs3);
    ATTN_LOAD_Q_TOK(4u, qq4, qs4); ATTN_LOAD_Q_TOK(5u, qq5, qs5);
    ATTN_LOAD_Q_TOK(6u, qq6, qs6); ATTN_LOAD_Q_TOK(7u, qq7, qs7);

    float m0=-1e30f,m1=-1e30f,m2=-1e30f,m3=-1e30f,m4=-1e30f,m5=-1e30f,m6=-1e30f,m7=-1e30f;
    float l0=0,l1=0,l2=0,l3=0,l4=0,l5=0,l6=0,l7=0;
    float o0a=0,o0b=0,o0c=0,o0d=0, o1a=0,o1b=0,o1c=0,o1d=0;
    float o2a=0,o2b=0,o2c=0,o2d=0, o3a=0,o3b=0,o3c=0,o3d=0;
    float o4a=0,o4b=0,o4c=0,o4d=0, o5a=0,o5b=0,o5c=0,o5d=0;
    float o6a=0,o6b=0,o6c=0,o6d=0, o7a=0,o7b=0,o7c=0,o7d=0;

    __local uint32_t l_K[16][32];
    __local uint16_t l_Ksc[16][4];
    __local uint32_t l_V[16][32];
    __local uint16_t l_Vsc[16][4];

    #pragma clang loop unroll(disable)
    for (uint32_t b0 = k_beg; b0 < k_end; b0 += 16u) {
        uint32_t bn = (k_end - b0 < 16u) ? (k_end - b0) : 16u;
        for (uint32_t pass = 0; pass < 2u; pass++) {
            uint32_t k = pass * 8u + wave;
            if (k < bn) {
                uint32_t kv_pos = b0 + k;
                uint32_t pg  = kv_pos >> MUSE_KV_PAGE_SHIFT;
                uint32_t off = kv_pos & MUSE_KV_PAGE_MASK;
                uint64_t lbase = kv_pages[pg] + (uint64_t)global_idx * MUSE_KV_LAYER_STRIDE;
                uint64_t ridx  = (uint64_t)off * 2u + hkv;
                l_K[k][lane] = ((const __global uint32_t *)(lbase + MUSE_KV_OFF_K_DATA))[ridx * 32u + lane];
                l_V[k][lane] = ((const __global uint32_t *)(lbase + MUSE_KV_OFF_V_DATA))[ridx * 32u + lane];
                if (lane < 4u) {
                    l_Ksc[k][lane] = ((const __global uint16_t *)(lbase + MUSE_KV_OFF_K_SCALE))[ridx * 4u + lane];
                    l_Vsc[k][lane] = ((const __global uint16_t *)(lbase + MUSE_KV_OFF_V_SCALE))[ridx * 4u + lane];
                }
            }
        }
        wg_barrier();
        #pragma clang loop unroll(disable)
        for (uint32_t k = 0; k < bn; k++) {
            uint32_t kv_pos = b0 + k;
            uint32_t kw = l_K[k][lane];
            float sk = f16_to_f32(l_Ksc[k][g]);
            uint32_t vw = l_V[k][lane];
            float sv = f16_to_f32(l_Vsc[k][g]);
            float v0 = (float)(int8_t)(vw)       * sv;
            float v1 = (float)(int8_t)(vw >> 8)  * sv;
            float v2 = (float)(int8_t)(vw >> 16) * sv;
            float v3 = (float)(int8_t)(vw >> 24) * sv;
            ATTN_STEP_TOK_GLOBAL(0u, qq0, qs0, m0, l0, o0a, o0b, o0c, o0d);
            ATTN_STEP_TOK_GLOBAL(1u, qq1, qs1, m1, l1, o1a, o1b, o1c, o1d);
            ATTN_STEP_TOK_GLOBAL(2u, qq2, qs2, m2, l2, o2a, o2b, o2c, o2d);
            ATTN_STEP_TOK_GLOBAL(3u, qq3, qs3, m3, l3, o3a, o3b, o3c, o3d);
            ATTN_STEP_TOK_GLOBAL(4u, qq4, qs4, m4, l4, o4a, o4b, o4c, o4d);
            ATTN_STEP_TOK_GLOBAL(5u, qq5, qs5, m5, l5, o5a, o5b, o5c, o5d);
            ATTN_STEP_TOK_GLOBAL(6u, qq6, qs6, m6, l6, o6a, o6b, o6c, o6d);
            ATTN_STEP_TOK_GLOBAL(7u, qq7, qs7, m7, l7, o7a, o7b, o7c, o7d);
        }
        if (b0 + 16u < k_end) wg_barrier();
    }

    ATTN_STORE_PART_TOK(0u, m0, l0, o0a, o0b, o0c, o0d);
    ATTN_STORE_PART_TOK(1u, m1, l1, o1a, o1b, o1c, o1d);
    ATTN_STORE_PART_TOK(2u, m2, l2, o2a, o2b, o2c, o2d);
    ATTN_STORE_PART_TOK(3u, m3, l3, o3a, o3b, o3c, o3d);
    ATTN_STORE_PART_TOK(4u, m4, l4, o4a, o4b, o4c, o4d);
    ATTN_STORE_PART_TOK(5u, m5, l5, o5a, o5b, o5c, o5d);
    ATTN_STORE_PART_TOK(6u, m6, l6, o6a, o6b, o6c, o6d);
    ATTN_STORE_PART_TOK(7u, m7, l7, o7a, o7b, o7c, o7d);
}

#undef ATTN_LOAD_Q_TOK
#undef ATTN_STEP_TOK_GLOBAL
#undef ATTN_STEP_TOK_SWA
#undef ATTN_STORE_PART_TOK
