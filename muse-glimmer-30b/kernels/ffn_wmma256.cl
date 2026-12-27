/* The feed-forward part of a layer for 97 to 256 tokens, for the formats IQ2_XXS, IQ2_S, IQ3_XXS and
 * IQ3_S of ggml. Inputs and helpers are those of gemm_wmma256.cl.
 *
 * dense_wmma256_s256_ffn_gu_T: Y_mid[B, N] = SiLU(Wg[N, K] * X) * (Wu[N, K] * X), as 16-bit floats
 *   A group does 16 rows of both matrices and up to 256 tokens. Values too large for a 16-bit float
 *   become the largest one.
 *   Grid: (ceil(N / 16) * 256, ceil(B / 256), 1), groups of 256
 *
 * quant_f16_to_q8_256: turns Y_mid into the inputs of the next matrix, in the order of gemm_wmma256.cl
 *   Grid: ((K / 256) * 64, B, 1), groups of 64: one group per 256 values */

static inline half f32_to_f16_clamped(float x) {
    if (x >  65504.0f) x =  65504.0f;
    if (x < -65504.0f) x = -65504.0f;
    return (half)x;
}

/* IQ2_XXS, IQ3_XXS and IQ3_S: one scale per 32 weights */
#define DEFINE_WMMA256_FFN_GU_1SC(SUFFIX, BLK_BYTES, BLK_U32, BLK_U32_PAD, DEC16_AL, DS_MUL, GRID_T, GRID_SRC, GRID_N) \
__attribute__((reqd_work_group_size(256, 1, 1))) \
__kernel void dense_wmma256_s256_ffn_gu_##SUFFIX( \
    __global const uint8_t *Wg, \
    __global const uint8_t *Wu, \
    __global const uint4_t *X_qs, \
    __global const float   *X_sc, \
    __global half          *Y_mid, \
    uint32_t N, uint32_t K, uint32_t B) \
{ \
    uint32_t lid  = lid_x(), wave = __builtin_amdgcn_readfirstlane(lid >> 5), lane = lid & 31u; \
    uint32_t id16 = lane & 15u, hi16 = lane >> 4; \
    uint32_t w_r  = wave & 1u, w_t = wave >> 1; \
    uint32_t grp  = wg_x(); \
    uint32_t b0   = wg_y() * 256u; \
    if (b0 >= B) return; \
    uint32_t cn   = (B - b0 < 256u) ? (B - b0) : 256u; \
    uint32_t r_me = w_r * 16u + id16; \
    uint32_t row  = grp * 16u + id16; \
    uint32_t tb   = w_t * 64u; \
    bool do_t0 = (tb < cn), do_t1 = (tb + 16u < cn), do_t2 = (tb + 32u < cn), do_t3 = (tb + 48u < cn); \
    uint32_t nb   = K >> 8; \
    __local GRID_T   l_grid[GRID_N]; \
    __local uint32_t l_wblk[32][BLK_U32_PAD]; \
    __local float    l_ds[32]; \
    __local uint4_t  l_w[4][32]; \
    __local int32_t  l_sc[2][32]; \
    __local uint4_t  l_xq[4][256]; \
    __local float    l_xs[256]; \
    for (uint32_t i = lid; i < (uint32_t)(GRID_N); i += 256u) l_grid[i] = GRID_SRC[i]; \
    uint32_t gr0 = __builtin_amdgcn_readfirstlane(grp * 16u + wave); \
    uint32_t gr1 = gr0 + 8u; \
    uint64_t row_bytes = (uint64_t)nb * (uint64_t)(BLK_BYTES); \
    const __global uint8_t *pg0 = Wg + (uint64_t)(gr0 < N ? gr0 : 0u) * row_bytes; \
    const __global uint8_t *pg1 = Wg + (uint64_t)(gr1 < N ? gr1 : 0u) * row_bytes; \
    const __global uint8_t *pu0 = Wu + (uint64_t)(gr0 < N ? gr0 : 0u) * row_bytes; \
    const __global uint8_t *pu1 = Wu + (uint64_t)(gr1 < N ? gr1 : 0u) * row_bytes; \
    float acc0[8] = {0,0,0,0,0,0,0,0}; \
    float acc1[8] = {0,0,0,0,0,0,0,0}; \
    float acc2[8] = {0,0,0,0,0,0,0,0}; \
    float acc3[8] = {0,0,0,0,0,0,0,0}; \
    _Pragma("clang loop unroll(disable)") \
    for (uint32_t bi = 0; bi < nb; bi++) { \
        if (lane < (uint32_t)(BLK_U32)) { \
            uint32_t v0 = ((const __global u32_a2 *)(pg0 + 2u))[lane]; \
            uint32_t v1 = ((const __global u32_a2 *)(pg1 + 2u))[lane]; \
            uint32_t v2 = ((const __global u32_a2 *)(pu0 + 2u))[lane]; \
            uint32_t v3 = ((const __global u32_a2 *)(pu1 + 2u))[lane]; \
            l_wblk[wave      ][lane] = v0; \
            l_wblk[wave +  8u][lane] = v1; \
            l_wblk[wave + 16u][lane] = v2; \
            l_wblk[wave + 24u][lane] = v3; \
        } \
        if (lane == 0u) { \
            uint16_t d0 = *(const __global uint16_t *)pg0; \
            uint16_t d1 = *(const __global uint16_t *)pg1; \
            uint16_t d2 = *(const __global uint16_t *)pu0; \
            uint16_t d3 = *(const __global uint16_t *)pu1; \
            l_ds[wave      ] = f16_to_f32(d0) * (DS_MUL); \
            l_ds[wave +  8u] = f16_to_f32(d1) * (DS_MUL); \
            l_ds[wave + 16u] = f16_to_f32(d2) * (DS_MUL); \
            l_ds[wave + 24u] = f16_to_f32(d3) * (DS_MUL); \
        } \
        l_xs[lid] = (lid < cn) ? X_sc[(uint64_t)bi * B + (b0 + lid)] : 0.0f; \
        pg0 += (uint64_t)(BLK_BYTES); pg1 += (uint64_t)(BLK_BYTES); \
        pu0 += (uint64_t)(BLK_BYTES); pu1 += (uint64_t)(BLK_BYTES); \
        wg_barrier(); \
        float ds = l_ds[r_me]; \
        int32_t iacc0[8] = {0,0,0,0,0,0,0,0}; \
        int32_t iacc1[8] = {0,0,0,0,0,0,0,0}; \
        int32_t iacc2[8] = {0,0,0,0,0,0,0,0}; \
        int32_t iacc3[8] = {0,0,0,0,0,0,0,0}; \
        _Pragma("clang loop unroll(disable)") \
        for (uint32_t gi = 0; gi < 4u; gi++) { \
            uint4_t x0 = (uint4_t)(0u,0u,0u,0u), x1 = (uint4_t)(0u,0u,0u,0u); \
            uint4_t x2 = (uint4_t)(0u,0u,0u,0u), x3 = (uint4_t)(0u,0u,0u,0u); \
            if (lid < cn) { \
                uint64_t xb = ((uint64_t)(bi * 4u + gi) * 4u) * B + (b0 + lid); \
                x0 = X_qs[xb + 0u * (uint64_t)B]; \
                x1 = X_qs[xb + 1u * (uint64_t)B]; \
                x2 = X_qs[xb + 2u * (uint64_t)B]; \
                x3 = X_qs[xb + 3u * (uint64_t)B]; \
            } \
            if (lid < 128u) { \
                uint32_t rw = lid & 31u, q4 = lid >> 5, hi = q4 >> 1, part = q4 & 1u; \
                int32_t sc_i; \
                l_w[q4][rw] = DEC16_AL(l_wblk[rw], gi * 2u + hi, part, l_grid, &sc_i); \
                if (part == 0u) l_sc[hi][rw] = sc_i; \
            } \
            l_xq[0][lid] = x0; l_xq[1][lid] = x1; l_xq[2][lid] = x2; l_xq[3][lid] = x3; \
            wg_barrier(); \
            if (do_t0) { \
                _Pragma("clang loop unroll(disable)") \
                for (uint32_t _hi = 0; _hi < 2u; _hi++) { \
                    int4_v bwa = __builtin_bit_cast(int4_v, l_w[_hi * 2u + 0u][r_me]); \
                    int4_v bwb = __builtin_bit_cast(int4_v, l_w[_hi * 2u + 1u][r_me]); \
                    int32_t sc = l_sc[_hi][r_me]; \
                    WMMA256_S256_1SC(_hi, tb,       iacc0); \
                    if (do_t1) WMMA256_S256_1SC(_hi, tb + 16u, iacc1); \
                    if (do_t2) WMMA256_S256_1SC(_hi, tb + 32u, iacc2); \
                    if (do_t3) WMMA256_S256_1SC(_hi, tb + 48u, iacc3); \
                } \
            } \
            if (gi < 3u) wg_barrier(); \
        } \
        if (do_t0) { \
            _Pragma("unroll") \
            for (int _i = 0; _i < 8; _i++) acc0[_i] += (ds * l_xs[tb + 0u  + hi16 + (uint32_t)(_i * 2)]) * (float)iacc0[_i]; \
            if (do_t1) { _Pragma("unroll") for (int _i = 0; _i < 8; _i++) acc1[_i] += (ds * l_xs[tb + 16u + hi16 + (uint32_t)(_i * 2)]) * (float)iacc1[_i]; } \
            if (do_t2) { _Pragma("unroll") for (int _i = 0; _i < 8; _i++) acc2[_i] += (ds * l_xs[tb + 32u + hi16 + (uint32_t)(_i * 2)]) * (float)iacc2[_i]; } \
            if (do_t3) { _Pragma("unroll") for (int _i = 0; _i < 8; _i++) acc3[_i] += (ds * l_xs[tb + 48u + hi16 + (uint32_t)(_i * 2)]) * (float)iacc3[_i]; } \
        } \
        if (bi + 1u < nb) wg_barrier(); \
    } \
    wg_barrier(); \
    __local float *l_gate = (__local float *)l_xq; \
    if (w_r == 0u && do_t0) { \
        for (int _i = 0; _i < 8; _i++) { \
            l_gate[(tb +  0u + hi16 + (uint32_t)(_i * 2)) * 16u + id16] = acc0[_i]; \
            if (do_t1) l_gate[(tb + 16u + hi16 + (uint32_t)(_i * 2)) * 16u + id16] = acc1[_i]; \
            if (do_t2) l_gate[(tb + 32u + hi16 + (uint32_t)(_i * 2)) * 16u + id16] = acc2[_i]; \
            if (do_t3) l_gate[(tb + 48u + hi16 + (uint32_t)(_i * 2)) * 16u + id16] = acc3[_i]; \
        } \
    } \
    wg_barrier(); \
    if (w_r == 1u && row < N && do_t0) { \
        for (int _i = 0; _i < 8; _i++) { \
            uint32_t t0 = tb +  0u + hi16 + (uint32_t)(_i * 2); \
            if (t0 < cn) Y_mid[(uint64_t)(b0 + t0) * N + row] = f32_to_f16_clamped(fast_silu(l_gate[t0 * 16u + id16]) * acc0[_i]); \
            if (do_t1) { uint32_t t1 = tb + 16u + hi16 + (uint32_t)(_i * 2); if (t1 < cn) Y_mid[(uint64_t)(b0 + t1) * N + row] = f32_to_f16_clamped(fast_silu(l_gate[t1 * 16u + id16]) * acc1[_i]); } \
            if (do_t2) { uint32_t t2 = tb + 32u + hi16 + (uint32_t)(_i * 2); if (t2 < cn) Y_mid[(uint64_t)(b0 + t2) * N + row] = f32_to_f16_clamped(fast_silu(l_gate[t2 * 16u + id16]) * acc2[_i]); } \
            if (do_t3) { uint32_t t3 = tb + 48u + hi16 + (uint32_t)(_i * 2); if (t3 < cn) Y_mid[(uint64_t)(b0 + t3) * N + row] = f32_to_f16_clamped(fast_silu(l_gate[t3 * 16u + id16]) * acc3[_i]); } \
        } \
    } \
}

/* IQ2_S: two scales per 32 weights */
#define DEFINE_WMMA256_FFN_GU_2SC(SUFFIX, BLK_BYTES, BLK_U32, BLK_U32_PAD, DEC16_AL, DS_MUL, GRID_T, GRID_SRC, GRID_N) \
__attribute__((reqd_work_group_size(256, 1, 1))) \
__kernel void dense_wmma256_s256_ffn_gu_##SUFFIX( \
    __global const uint8_t *Wg, \
    __global const uint8_t *Wu, \
    __global const uint4_t *X_qs, \
    __global const float   *X_sc, \
    __global half          *Y_mid, \
    uint32_t N, uint32_t K, uint32_t B) \
{ \
    uint32_t lid  = lid_x(), wave = __builtin_amdgcn_readfirstlane(lid >> 5), lane = lid & 31u; \
    uint32_t id16 = lane & 15u, hi16 = lane >> 4; \
    uint32_t w_r  = wave & 1u, w_t = wave >> 1; \
    uint32_t grp  = wg_x(); \
    uint32_t b0   = wg_y() * 256u; \
    if (b0 >= B) return; \
    uint32_t cn   = (B - b0 < 256u) ? (B - b0) : 256u; \
    uint32_t r_me = w_r * 16u + id16; \
    uint32_t row  = grp * 16u + id16; \
    uint32_t tb   = w_t * 64u; \
    bool do_t0 = (tb < cn), do_t1 = (tb + 16u < cn), do_t2 = (tb + 32u < cn), do_t3 = (tb + 48u < cn); \
    uint32_t nb   = K >> 8; \
    __local GRID_T   l_grid[GRID_N]; \
    __local uint32_t l_wblk[32][BLK_U32_PAD]; \
    __local float    l_ds[32]; \
    __local uint4_t  l_w[4][32]; \
    __local int32_t  l_sc[4][32]; \
    __local uint4_t  l_xq[4][256]; \
    __local float    l_xs[256]; \
    for (uint32_t i = lid; i < (uint32_t)(GRID_N); i += 256u) l_grid[i] = GRID_SRC[i]; \
    uint32_t gr0 = __builtin_amdgcn_readfirstlane(grp * 16u + wave); \
    uint32_t gr1 = gr0 + 8u; \
    uint64_t row_bytes = (uint64_t)nb * (uint64_t)(BLK_BYTES); \
    const __global uint8_t *pg0 = Wg + (uint64_t)(gr0 < N ? gr0 : 0u) * row_bytes; \
    const __global uint8_t *pg1 = Wg + (uint64_t)(gr1 < N ? gr1 : 0u) * row_bytes; \
    const __global uint8_t *pu0 = Wu + (uint64_t)(gr0 < N ? gr0 : 0u) * row_bytes; \
    const __global uint8_t *pu1 = Wu + (uint64_t)(gr1 < N ? gr1 : 0u) * row_bytes; \
    float acc0[8] = {0,0,0,0,0,0,0,0}; \
    float acc1[8] = {0,0,0,0,0,0,0,0}; \
    float acc2[8] = {0,0,0,0,0,0,0,0}; \
    float acc3[8] = {0,0,0,0,0,0,0,0}; \
    _Pragma("clang loop unroll(disable)") \
    for (uint32_t bi = 0; bi < nb; bi++) { \
        if (lane < (uint32_t)(BLK_U32)) { \
            uint32_t v0 = ((const __global u32_a2 *)(pg0 + 2u))[lane]; \
            uint32_t v1 = ((const __global u32_a2 *)(pg1 + 2u))[lane]; \
            uint32_t v2 = ((const __global u32_a2 *)(pu0 + 2u))[lane]; \
            uint32_t v3 = ((const __global u32_a2 *)(pu1 + 2u))[lane]; \
            l_wblk[wave      ][lane] = v0; \
            l_wblk[wave +  8u][lane] = v1; \
            l_wblk[wave + 16u][lane] = v2; \
            l_wblk[wave + 24u][lane] = v3; \
        } \
        if (lane == 0u) { \
            uint16_t d0 = *(const __global uint16_t *)pg0; \
            uint16_t d1 = *(const __global uint16_t *)pg1; \
            uint16_t d2 = *(const __global uint16_t *)pu0; \
            uint16_t d3 = *(const __global uint16_t *)pu1; \
            l_ds[wave      ] = f16_to_f32(d0) * (DS_MUL); \
            l_ds[wave +  8u] = f16_to_f32(d1) * (DS_MUL); \
            l_ds[wave + 16u] = f16_to_f32(d2) * (DS_MUL); \
            l_ds[wave + 24u] = f16_to_f32(d3) * (DS_MUL); \
        } \
        l_xs[lid] = (lid < cn) ? X_sc[(uint64_t)bi * B + (b0 + lid)] : 0.0f; \
        pg0 += (uint64_t)(BLK_BYTES); pg1 += (uint64_t)(BLK_BYTES); \
        pu0 += (uint64_t)(BLK_BYTES); pu1 += (uint64_t)(BLK_BYTES); \
        wg_barrier(); \
        float ds = l_ds[r_me]; \
        int32_t iacc0[8] = {0,0,0,0,0,0,0,0}; \
        int32_t iacc1[8] = {0,0,0,0,0,0,0,0}; \
        int32_t iacc2[8] = {0,0,0,0,0,0,0,0}; \
        int32_t iacc3[8] = {0,0,0,0,0,0,0,0}; \
        _Pragma("clang loop unroll(disable)") \
        for (uint32_t gi = 0; gi < 4u; gi++) { \
            uint4_t x0 = (uint4_t)(0u,0u,0u,0u), x1 = (uint4_t)(0u,0u,0u,0u); \
            uint4_t x2 = (uint4_t)(0u,0u,0u,0u), x3 = (uint4_t)(0u,0u,0u,0u); \
            if (lid < cn) { \
                uint64_t xb = ((uint64_t)(bi * 4u + gi) * 4u) * B + (b0 + lid); \
                x0 = X_qs[xb + 0u * (uint64_t)B]; \
                x1 = X_qs[xb + 1u * (uint64_t)B]; \
                x2 = X_qs[xb + 2u * (uint64_t)B]; \
                x3 = X_qs[xb + 3u * (uint64_t)B]; \
            } \
            if (lid < 128u) { \
                uint32_t rw = lid & 31u, q4 = lid >> 5, hi = q4 >> 1, part = q4 & 1u; \
                int32_t sc_i; \
                l_w[q4][rw] = DEC16_AL(l_wblk[rw], gi * 2u + hi, part, l_grid, &sc_i); \
                l_sc[q4][rw] = sc_i; \
            } \
            l_xq[0][lid] = x0; l_xq[1][lid] = x1; l_xq[2][lid] = x2; l_xq[3][lid] = x3; \
            wg_barrier(); \
            if (do_t0) { \
                _Pragma("clang loop unroll(disable)") \
                for (uint32_t _hi = 0; _hi < 2u; _hi++) { \
                    int4_v bwa = __builtin_bit_cast(int4_v, l_w[_hi * 2u + 0u][r_me]); \
                    int4_v bwb = __builtin_bit_cast(int4_v, l_w[_hi * 2u + 1u][r_me]); \
                    int32_t sca = l_sc[_hi * 2u + 0u][r_me]; \
                    int32_t scb = l_sc[_hi * 2u + 1u][r_me]; \
                    WMMA256_S256_2SC(_hi, tb,       iacc0); \
                    if (do_t1) WMMA256_S256_2SC(_hi, tb + 16u, iacc1); \
                    if (do_t2) WMMA256_S256_2SC(_hi, tb + 32u, iacc2); \
                    if (do_t3) WMMA256_S256_2SC(_hi, tb + 48u, iacc3); \
                } \
            } \
            if (gi < 3u) wg_barrier(); \
        } \
        if (do_t0) { \
            _Pragma("unroll") \
            for (int _i = 0; _i < 8; _i++) acc0[_i] += (ds * l_xs[tb + 0u  + hi16 + (uint32_t)(_i * 2)]) * (float)iacc0[_i]; \
            if (do_t1) { _Pragma("unroll") for (int _i = 0; _i < 8; _i++) acc1[_i] += (ds * l_xs[tb + 16u + hi16 + (uint32_t)(_i * 2)]) * (float)iacc1[_i]; } \
            if (do_t2) { _Pragma("unroll") for (int _i = 0; _i < 8; _i++) acc2[_i] += (ds * l_xs[tb + 32u + hi16 + (uint32_t)(_i * 2)]) * (float)iacc2[_i]; } \
            if (do_t3) { _Pragma("unroll") for (int _i = 0; _i < 8; _i++) acc3[_i] += (ds * l_xs[tb + 48u + hi16 + (uint32_t)(_i * 2)]) * (float)iacc3[_i]; } \
        } \
        if (bi + 1u < nb) wg_barrier(); \
    } \
    wg_barrier(); \
    __local float *l_gate = (__local float *)l_xq; \
    if (w_r == 0u && do_t0) { \
        for (int _i = 0; _i < 8; _i++) { \
            l_gate[(tb +  0u + hi16 + (uint32_t)(_i * 2)) * 16u + id16] = acc0[_i]; \
            if (do_t1) l_gate[(tb + 16u + hi16 + (uint32_t)(_i * 2)) * 16u + id16] = acc1[_i]; \
            if (do_t2) l_gate[(tb + 32u + hi16 + (uint32_t)(_i * 2)) * 16u + id16] = acc2[_i]; \
            if (do_t3) l_gate[(tb + 48u + hi16 + (uint32_t)(_i * 2)) * 16u + id16] = acc3[_i]; \
        } \
    } \
    wg_barrier(); \
    if (w_r == 1u && row < N && do_t0) { \
        for (int _i = 0; _i < 8; _i++) { \
            uint32_t t0 = tb +  0u + hi16 + (uint32_t)(_i * 2); \
            if (t0 < cn) Y_mid[(uint64_t)(b0 + t0) * N + row] = f32_to_f16_clamped(fast_silu(l_gate[t0 * 16u + id16]) * acc0[_i]); \
            if (do_t1) { uint32_t t1 = tb + 16u + hi16 + (uint32_t)(_i * 2); if (t1 < cn) Y_mid[(uint64_t)(b0 + t1) * N + row] = f32_to_f16_clamped(fast_silu(l_gate[t1 * 16u + id16]) * acc1[_i]); } \
            if (do_t2) { uint32_t t2 = tb + 32u + hi16 + (uint32_t)(_i * 2); if (t2 < cn) Y_mid[(uint64_t)(b0 + t2) * N + row] = f32_to_f16_clamped(fast_silu(l_gate[t2 * 16u + id16]) * acc2[_i]); } \
            if (do_t3) { uint32_t t3 = tb + 48u + hi16 + (uint32_t)(_i * 2); if (t3 < cn) Y_mid[(uint64_t)(b0 + t3) * N + row] = f32_to_f16_clamped(fast_silu(l_gate[t3 * 16u + id16]) * acc3[_i]); } \
        } \
    } \
}

DEFINE_WMMA256_FFN_GU_1SC(iq2xxs,  66, 16, 17, decode_iq2xxs_16_al_int, 0.125f, uint64_t, iq2xxs_grid,  256)
DEFINE_WMMA256_FFN_GU_1SC(iq3xxs,  98, 24, 25, decode_iq3xxs_16_al_int, 0.25f,  uint32_t, iq3xxs_grid,  256)
DEFINE_WMMA256_FFN_GU_1SC(iq3s,   110, 27, 27, decode_iq3s_16_al_int,   1.0f,   uint32_t, iq3s_grid,    512)
DEFINE_WMMA256_FFN_GU_2SC(iq2s,    82, 20, 21, decode_iq2s_16_al_int,   0.125f, uint64_t, iq2s_grid,   1024)

__kernel void quant_f16_to_q8_256(
    __global const half *mid_f16,
    __global uint4_t    *out_qs,
    __global float      *out_sc,
    uint32_t K,
    uint32_t B)
{
    uint32_t bi   = wg_x();
    uint32_t t    = wg_y();
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    if (bi >= (K >> 8) || t >= B) return;

    __local float    l_max[2];
    __local uint32_t l_q[64];

    uint64_t off = (uint64_t)t * K + (uint64_t)bi * 256u + lid * 4u;
    float v0 = (float)mid_f16[off + 0u];
    float v1 = (float)mid_f16[off + 1u];
    float v2 = (float)mid_f16[off + 2u];
    float v3 = (float)mid_f16[off + 3u];

    float amax = fast_fabsf(v0);
    float a1 = fast_fabsf(v1), a2 = fast_fabsf(v2), a3 = fast_fabsf(v3);
    if (a1 > amax) amax = a1;
    if (a2 > amax) amax = a2;
    if (a3 > amax) amax = a3;
    amax = wave32_max(amax);
    if (lane == 0u) l_max[wave] = amax;
    wg_barrier();
    amax = (l_max[0] > l_max[1]) ? l_max[0] : l_max[1];

    float scale = amax * (1.0f / 127.0f);
    float inv   = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    int q0 = (int)(v0 * inv + (v0 >= 0.0f ? 0.5f : -0.5f));
    int q1 = (int)(v1 * inv + (v1 >= 0.0f ? 0.5f : -0.5f));
    int q2 = (int)(v2 * inv + (v2 >= 0.0f ? 0.5f : -0.5f));
    int q3 = (int)(v3 * inv + (v3 >= 0.0f ? 0.5f : -0.5f));
    if (q0 > 127) q0 = 127; else if (q0 < -127) q0 = -127;
    if (q1 > 127) q1 = 127; else if (q1 < -127) q1 = -127;
    if (q2 > 127) q2 = 127; else if (q2 < -127) q2 = -127;
    if (q3 > 127) q3 = 127; else if (q3 < -127) q3 = -127;

    l_q[lid] = ((uint32_t)(uint8_t)(int8_t)q0)
             | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
             | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
             | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
    wg_barrier();

    if (lid < 16u) {
        out_qs[(uint64_t)(bi * 16u + lid) * B + t] = (uint4_t)(
            l_q[lid * 4u + 0u], l_q[lid * 4u + 1u],
            l_q[lid * 4u + 2u], l_q[lid * 4u + 3u]);
        if (lid == 0u) out_sc[(uint64_t)bi * B + t] = scale;
    }
}
