/* A matrix times the inputs of 17 to 96 tokens at once, for the formats IQ2_XXS, IQ2_XS, IQ2_S,
 * IQ3_XXS, IQ3_S, IQ1_S, IQ4_XS, Q4_K and Q5_K of ggml: the middle part of a prompt, or its last part.
 *
 * dense_wmma128_T: Y[B, N] = W[N, K] * X_q8[B, K]
 *   The matrix instruction (WMMA) multiplies 16 rows by 16 tokens, 16 weights at a time. A group does
 *   64 rows and up to 128 tokens. It unpacks 32 weights of each row and copies the matching inputs to
 *   local memory; then every wave multiplies 32 rows by 32 tokens.
 *   Grid: (ceil(N / 64) * 256, ceil(B / 128), 1), groups of 256 */

static inline uint16_t l_rd_u16(__local const uint8_t *p) {
    return *(const __local uint16_t *)p;
}
static inline uint32_t l_rd_u32(__local const uint8_t *p) {
    const __local uint16_t *q = (const __local uint16_t *)p;
    return (uint32_t)q[0] | ((uint32_t)q[1] << 16);
}

/* Like the decoders in ../common/iq_decode.cl, for a block in local memory */
static inline void decode_iq2xxs_32_ll(__local const uint8_t *blk, uint32_t ib32,
                                       __local const uint64_t *l_grid, uint32_t w8[8], float *db_out)
{
    float d_super = f16_to_f32(l_rd_u16(blk));
    __local const uint8_t *p = blk + 2u + ib32 * 8u;
    uint32_t a0 = l_rd_u32(p), a1 = l_rd_u32(p + 4u);
    *db_out = d_super * (0.5f + (float)(a1 >> 28)) * 0.25f;
    uint64_t g0 = l_grid[(a0      ) & 0xFFu];
    uint64_t g1 = l_grid[(a0 >>  8) & 0xFFu];
    uint64_t g2 = l_grid[(a0 >> 16) & 0xFFu];
    uint64_t g3 = l_grid[(a0 >> 24) & 0xFFu];
    uint8_t  s0 = fast_ksign_iq2xs((a1      ) & 127u);
    uint8_t  s1 = fast_ksign_iq2xs((a1 >>  7) & 127u);
    uint8_t  s2 = fast_ksign_iq2xs((a1 >> 14) & 127u);
    uint8_t  s3 = fast_ksign_iq2xs((a1 >> 21) & 127u);
    w8[0] = apply_sgn4_s8((uint32_t)g0, s0 & 15u); w8[1] = apply_sgn4_s8((uint32_t)(g0 >> 32), s0 >> 4);
    w8[2] = apply_sgn4_s8((uint32_t)g1, s1 & 15u); w8[3] = apply_sgn4_s8((uint32_t)(g1 >> 32), s1 >> 4);
    w8[4] = apply_sgn4_s8((uint32_t)g2, s2 & 15u); w8[5] = apply_sgn4_s8((uint32_t)(g2 >> 32), s2 >> 4);
    w8[6] = apply_sgn4_s8((uint32_t)g3, s3 & 15u); w8[7] = apply_sgn4_s8((uint32_t)(g3 >> 32), s3 >> 4);
}

static inline void decode_iq2s_32_ll(__local const uint8_t *blk, uint32_t ib32,
                                     __local const uint64_t *l_grid, uint32_t w8[8], float *db0_out, float *db1_out)
{
    float d_super = f16_to_f32(l_rd_u16(blk));
    __local const uint8_t *qs    = blk + 2u + ib32 * 4u;
    __local const uint8_t *signs = blk + 34u + ib32 * 4u;
    uint8_t qh = blk[66u + ib32];
    uint8_t sc = blk[74u + ib32];
    *db0_out = d_super * (0.5f + (float)(sc & 0xFu)) * 0.25f;
    *db1_out = d_super * (0.5f + (float)(sc >> 4))   * 0.25f;
    #pragma unroll
    for (int l = 0; l < 4; l++) {
        uint32_t gidx = (uint32_t)qs[l] | (((uint32_t)qh << (8 - 2 * l)) & 0x300u);
        uint64_t g    = l_grid[gidx];
        uint8_t sgn   = signs[l];
        w8[2 * l + 0] = apply_sgn4_s8((uint32_t)g,         sgn & 15u);
        w8[2 * l + 1] = apply_sgn4_s8((uint32_t)(g >> 32), sgn >> 4);
    }
}

static inline void decode_iq3xxs_32_ll(__local const uint8_t *blk, uint32_t ib32,
                                       __local const uint32_t *l_grid, uint32_t w8[8], float *db_out)
{
    float d_super = f16_to_f32(l_rd_u16(blk));
    __local const uint8_t *qs = blk + 2u + ib32 * 8u;
    uint32_t aux = l_rd_u32(blk + 66u + ib32 * 4u);
    *db_out = d_super * (0.5f + (float)(aux >> 28)) * 0.5f;
    #pragma unroll
    for (int l = 0; l < 4; l++) {
        uint8_t  sgn = fast_ksign_iq2xs((aux >> (7 * l)) & 127u);
        uint32_t g1  = l_grid[qs[2 * l + 0]];
        uint32_t g2  = l_grid[qs[2 * l + 1]];
        w8[2 * l + 0] = apply_sgn4_s8(g1, sgn & 15u);
        w8[2 * l + 1] = apply_sgn4_s8(g2, sgn >> 4);
    }
}

static inline void decode_iq3s_32_ll(__local const uint8_t *blk, uint32_t ib32,
                                     __local const uint32_t *l_grid, uint32_t w8[8], float *db_out)
{
    float d_super = f16_to_f32(l_rd_u16(blk));
    __local const uint8_t *qs    = blk + 2u + ib32 * 8u;
    uint8_t qh                   = blk[66u + ib32];
    __local const uint8_t *signs = blk + 74u + ib32 * 4u;
    uint8_t sc                   = blk[106u + (ib32 >> 1)];
    *db_out = d_super * (float)(1 + 2 * ((ib32 & 1u) ? (sc >> 4) : (sc & 0xFu)));
    #pragma unroll
    for (int l = 0; l < 4; l++) {
        uint32_t g1  = l_grid[(uint32_t)qs[2 * l + 0] | (((uint32_t)qh << (8 - 2 * l)) & 256u)];
        uint32_t g2  = l_grid[(uint32_t)qs[2 * l + 1] | (((uint32_t)qh << (7 - 2 * l)) & 256u)];
        uint8_t  sgn = signs[l];
        w8[2 * l + 0] = apply_sgn4_s8(g1, sgn & 15u);
        w8[2 * l + 1] = apply_sgn4_s8(g2, sgn >> 4);
    }
}

static inline void decode_iq2xs_32_ll(__local const uint8_t *blk, uint32_t ib32,
                                      __local const uint64_t *l_grid, uint32_t w8[8], float *db0_out, float *db1_out)
{
    float d_super = f16_to_f32(l_rd_u16(blk)) * 0.125f;
    uint8_t sc = blk[66u + ib32];
    *db0_out = d_super * (float)(1 + 2 * (sc & 0xFu));
    *db1_out = d_super * (float)(1 + 2 * (sc >> 4));
    #pragma unroll
    for (int l = 0; l < 4; l++) {
        uint32_t q  = l_rd_u16(blk + 2u + ib32 * 8u + (uint32_t)l * 2u);
        uint64_t g  = l_grid[q & 511u];
        uint8_t sgn = fast_ksign_iq2xs(q >> 9);
        w8[2 * l + 0] = apply_sgn4_s8((uint32_t)g,         sgn & 15u);
        w8[2 * l + 1] = apply_sgn4_s8((uint32_t)(g >> 32), sgn >> 4);
    }
}

static inline void decode_iq1s_32_ll(__local const uint8_t *blk, uint32_t ib32,
                                     __local const uint32_t *l_grid, uint32_t w8[8], float *db_out)
{
    uint32_t qh = l_rd_u16(blk + 34u + ib32 * 2u), neg = qh >> 15;
    *db_out = f16_to_f32(l_rd_u16(blk)) * 0.125f * (float)(1u + 2u * ((qh >> 12) & 7u));
    #pragma unroll
    for (int l = 0; l < 4; l++) {
        uint32_t g = l_grid[(uint32_t)blk[2u + ib32 * 4u + (uint32_t)l] | (((qh >> (3 * l)) & 7u) << 8)];
        w8[2 * l + 0] = mt_iq1_half(g & 0x0F0F0F0Fu, neg);
        w8[2 * l + 1] = mt_iq1_half((g >> 4) & 0x0F0F0F0Fu, neg);
    }
}

static inline void decode_iq4xs_32_ll(__local const uint8_t *blk, uint32_t ib32,
                                      __local const uint32_t *l_grid, uint32_t w8[8], float *db_out)
{
    uint32_t lo = ((uint32_t)blk[4u + (ib32 >> 1)] >> (4u * (ib32 & 1u))) & 15u, hi = ((uint32_t)l_rd_u16(blk + 2u) >> (2u * ib32)) & 3u;
    *db_out = f16_to_f32(l_rd_u16(blk)) * (float)((int32_t)(lo | (hi << 4)) - 32);
    #pragma unroll
    for (int l = 0; l < 4; l++) {
        uint32_t q = l_rd_u32(blk + 8u + ib32 * 16u + (uint32_t)l * 4u);
        w8[l]     = mt_iq4_look(q, l_grid);
        w8[l + 4] = mt_iq4_look(q >> 4, l_grid);
    }
}

/* IQ2_XXS, IQ3_XXS, IQ3_S, IQ1_S and IQ4_XS: one scale per 32 weights */
#define DEFINE_WMMA128_1SC(SUFFIX, BLK_BYTES, BLK_U16, BLK_U16_PAD, DEC_LL, GRID_T, GRID_SRC, GRID_N) \
__kernel void dense_wmma128_##SUFFIX( \
    __global const uint8_t   *W, \
    __global const act_q8_64 *X_q8, \
    __global float           *Y, \
    uint32_t N, uint32_t K, uint32_t B) \
{ \
    uint32_t lid  = lid_x(), wave = lid >> 5, lane = lid & 31u; \
    uint32_t id16 = lane & 15u, hi16 = lane >> 4; \
    uint32_t w_r  = wave & 1u, w_t = wave >> 1; \
    uint32_t grp  = wg_x(); \
    uint32_t b0   = wg_y() * 128u; \
    if (b0 >= B) return; \
    uint32_t cn   = (B - b0 < 128u) ? (B - b0) : 128u; \
    uint32_t r0   = w_r * 32u + id16, r1 = r0 + 16u; \
    uint32_t tb0  = w_t * 32u, tb1 = tb0 + 16u; \
    bool do_t0    = (tb0 < cn), do_t1 = (tb1 < cn); \
    uint32_t nb   = K >> 8, ng = K >> 6; \
    __local GRID_T   l_grid[GRID_N]; \
    __local uint16_t l_wblk[64][BLK_U16_PAD]; \
    __local uint32_t l_w[64][9]; \
    __local float    l_db[64]; \
    __local uint32_t l_xq[128][9]; \
    __local float    l_xs[128]; \
    for (uint32_t i = lid; i < (uint32_t)(GRID_N); i += 256u) l_grid[i] = GRID_SRC[i]; \
    wg_barrier(); \
    float acc00[8] = {0,0,0,0,0,0,0,0}; \
    float acc01[8] = {0,0,0,0,0,0,0,0}; \
    float acc10[8] = {0,0,0,0,0,0,0,0}; \
    float acc11[8] = {0,0,0,0,0,0,0,0}; \
    _Pragma("clang loop unroll(disable)") \
    for (uint32_t bi = 0; bi < nb; bi++) { \
        for (uint32_t r = wave; r < 64u; r += 8u) { \
            uint32_t gr = grp * 64u + r; \
            if (gr < N) { \
                const __global uint16_t *src = (const __global uint16_t *)(W + ((uint64_t)gr * nb + bi) * (uint64_t)(BLK_BYTES)); \
                for (uint32_t u = lane; u < (uint32_t)(BLK_U16); u += 32u) l_wblk[r][u] = src[u]; \
            } \
        } \
        wg_barrier(); \
        _Pragma("clang loop unroll(disable)") \
        for (uint32_t ib = 0; ib < 8u; ib++) { \
            if (lid < 64u) { \
                uint32_t w8[8]; float db; \
                DEC_LL((__local const uint8_t *)l_wblk[lid], ib, l_grid, w8, &db); \
                l_w[lid][0] = w8[0]; l_w[lid][1] = w8[1]; l_w[lid][2] = w8[2]; l_w[lid][3] = w8[3]; \
                l_w[lid][4] = w8[4]; l_w[lid][5] = w8[5]; l_w[lid][6] = w8[6]; l_w[lid][7] = w8[7]; \
                l_db[lid] = db; \
            } else if (lid >= 128u) { \
                uint32_t tt = lid - 128u; \
                if (tt < cn) { \
                    const __global act_q8_64 *ag = X_q8 + (uint64_t)(b0 + tt) * ng + (bi * 4u + (ib >> 1)); \
                    const __global uint32_t *xp = ag->qs + (ib & 1u) * 8u; \
                    l_xq[tt][0] = xp[0]; l_xq[tt][1] = xp[1]; l_xq[tt][2] = xp[2]; l_xq[tt][3] = xp[3]; \
                    l_xq[tt][4] = xp[4]; l_xq[tt][5] = xp[5]; l_xq[tt][6] = xp[6]; l_xq[tt][7] = xp[7]; \
                    l_xs[tt] = ag->scale; \
                } else { \
                    for (int k = 0; k < 8; k++) l_xq[tt][k] = 0u; \
                    l_xs[tt] = 0.0f; \
                } \
            } \
            wg_barrier(); \
            if (do_t0) { \
                int4_v bw0a = (int4_v)((int32_t)l_w[r0][0], (int32_t)l_w[r0][1], (int32_t)l_w[r0][2], (int32_t)l_w[r0][3]); \
                int4_v bw0b = (int4_v)((int32_t)l_w[r0][4], (int32_t)l_w[r0][5], (int32_t)l_w[r0][6], (int32_t)l_w[r0][7]); \
                int4_v bw1a = (int4_v)((int32_t)l_w[r1][0], (int32_t)l_w[r1][1], (int32_t)l_w[r1][2], (int32_t)l_w[r1][3]); \
                int4_v bw1b = (int4_v)((int32_t)l_w[r1][4], (int32_t)l_w[r1][5], (int32_t)l_w[r1][6], (int32_t)l_w[r1][7]); \
                float db0 = l_db[r0], db1 = l_db[r1]; \
                int4_v ax0a = (int4_v)((int32_t)l_xq[tb0+id16][0], (int32_t)l_xq[tb0+id16][1], (int32_t)l_xq[tb0+id16][2], (int32_t)l_xq[tb0+id16][3]); \
                int4_v ax0b = (int4_v)((int32_t)l_xq[tb0+id16][4], (int32_t)l_xq[tb0+id16][5], (int32_t)l_xq[tb0+id16][6], (int32_t)l_xq[tb0+id16][7]); \
                int8_v c = {0,0,0,0,0,0,0,0}; \
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, ax0a, 1, bw0a, c, 0); \
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, ax0b, 1, bw0b, c, 0); \
                for (int i = 0; i < 8; i++) acc00[i] += db0 * l_xs[tb0 + hi16 + (uint32_t)(i * 2)] * (float)c[i]; \
                c = (int8_v){0,0,0,0,0,0,0,0}; \
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, ax0a, 1, bw1a, c, 0); \
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, ax0b, 1, bw1b, c, 0); \
                for (int i = 0; i < 8; i++) acc01[i] += db1 * l_xs[tb0 + hi16 + (uint32_t)(i * 2)] * (float)c[i]; \
                if (do_t1) { \
                    int4_v ax1a = (int4_v)((int32_t)l_xq[tb1+id16][0], (int32_t)l_xq[tb1+id16][1], (int32_t)l_xq[tb1+id16][2], (int32_t)l_xq[tb1+id16][3]); \
                    int4_v ax1b = (int4_v)((int32_t)l_xq[tb1+id16][4], (int32_t)l_xq[tb1+id16][5], (int32_t)l_xq[tb1+id16][6], (int32_t)l_xq[tb1+id16][7]); \
                    c = (int8_v){0,0,0,0,0,0,0,0}; \
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, ax1a, 1, bw0a, c, 0); \
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, ax1b, 1, bw0b, c, 0); \
                    for (int i = 0; i < 8; i++) acc10[i] += db0 * l_xs[tb1 + hi16 + (uint32_t)(i * 2)] * (float)c[i]; \
                    c = (int8_v){0,0,0,0,0,0,0,0}; \
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, ax1a, 1, bw1a, c, 0); \
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, ax1b, 1, bw1b, c, 0); \
                    for (int i = 0; i < 8; i++) acc11[i] += db1 * l_xs[tb1 + hi16 + (uint32_t)(i * 2)] * (float)c[i]; \
                } \
            } \
            wg_barrier(); \
        } \
    } \
    uint32_t gr0 = grp * 64u + r0, gr1 = grp * 64u + r1; \
    if (do_t0) { \
        for (int i = 0; i < 8; i++) { \
            uint32_t t0 = tb0 + hi16 + (uint32_t)(i * 2); \
            if (t0 < cn) { \
                if (gr0 < N) Y[(uint64_t)(b0 + t0) * N + gr0] = acc00[i]; \
                if (gr1 < N) Y[(uint64_t)(b0 + t0) * N + gr1] = acc01[i]; \
            } \
            if (do_t1) { \
                uint32_t t1 = tb1 + hi16 + (uint32_t)(i * 2); \
                if (t1 < cn) { \
                    if (gr0 < N) Y[(uint64_t)(b0 + t1) * N + gr0] = acc10[i]; \
                    if (gr1 < N) Y[(uint64_t)(b0 + t1) * N + gr1] = acc11[i]; \
                } \
            } \
        } \
    } \
}

/* IQ2_S and IQ2_XS: two scales per 32 weights */
#define DEFINE_WMMA128_2SC(SUFFIX, BLK_BYTES, BLK_U16, BLK_U16_PAD, DEC_LL, GRID_T, GRID_SRC, GRID_N) \
__kernel void dense_wmma128_##SUFFIX( \
    __global const uint8_t   *W, \
    __global const act_q8_64 *X_q8, \
    __global float           *Y, \
    uint32_t N, uint32_t K, uint32_t B) \
{ \
    uint32_t lid  = lid_x(), wave = lid >> 5, lane = lid & 31u; \
    uint32_t id16 = lane & 15u, hi16 = lane >> 4; \
    uint32_t w_r  = wave & 1u, w_t = wave >> 1; \
    uint32_t grp  = wg_x(); \
    uint32_t b0   = wg_y() * 128u; \
    if (b0 >= B) return; \
    uint32_t cn   = (B - b0 < 128u) ? (B - b0) : 128u; \
    uint32_t r0   = w_r * 32u + id16, r1 = r0 + 16u; \
    uint32_t tb0  = w_t * 32u, tb1 = tb0 + 16u; \
    bool do_t0    = (tb0 < cn), do_t1 = (tb1 < cn); \
    uint32_t nb   = K >> 8, ng = K >> 6; \
    __local GRID_T   l_grid[GRID_N]; \
    __local uint16_t l_wblk[64][BLK_U16_PAD]; \
    __local uint32_t l_w[64][9]; \
    __local float    l_db0[64], l_db1[64]; \
    __local uint32_t l_xq[128][9]; \
    __local float    l_xs[128]; \
    for (uint32_t i = lid; i < (uint32_t)(GRID_N); i += 256u) l_grid[i] = GRID_SRC[i]; \
    wg_barrier(); \
    float acc00[8] = {0,0,0,0,0,0,0,0}; \
    float acc01[8] = {0,0,0,0,0,0,0,0}; \
    float acc10[8] = {0,0,0,0,0,0,0,0}; \
    float acc11[8] = {0,0,0,0,0,0,0,0}; \
    _Pragma("clang loop unroll(disable)") \
    for (uint32_t bi = 0; bi < nb; bi++) { \
        for (uint32_t r = wave; r < 64u; r += 8u) { \
            uint32_t gr = grp * 64u + r; \
            if (gr < N) { \
                const __global uint16_t *src = (const __global uint16_t *)(W + ((uint64_t)gr * nb + bi) * (uint64_t)(BLK_BYTES)); \
                for (uint32_t u = lane; u < (uint32_t)(BLK_U16); u += 32u) l_wblk[r][u] = src[u]; \
            } \
        } \
        wg_barrier(); \
        _Pragma("clang loop unroll(disable)") \
        for (uint32_t ib = 0; ib < 8u; ib++) { \
            if (lid < 64u) { \
                uint32_t w8[8]; float db0, db1; \
                DEC_LL((__local const uint8_t *)l_wblk[lid], ib, l_grid, w8, &db0, &db1); \
                l_w[lid][0] = w8[0]; l_w[lid][1] = w8[1]; l_w[lid][2] = w8[2]; l_w[lid][3] = w8[3]; \
                l_w[lid][4] = w8[4]; l_w[lid][5] = w8[5]; l_w[lid][6] = w8[6]; l_w[lid][7] = w8[7]; \
                l_db0[lid] = db0; l_db1[lid] = db1; \
            } else if (lid >= 128u) { \
                uint32_t tt = lid - 128u; \
                if (tt < cn) { \
                    const __global act_q8_64 *ag = X_q8 + (uint64_t)(b0 + tt) * ng + (bi * 4u + (ib >> 1)); \
                    const __global uint32_t *xp = ag->qs + (ib & 1u) * 8u; \
                    l_xq[tt][0] = xp[0]; l_xq[tt][1] = xp[1]; l_xq[tt][2] = xp[2]; l_xq[tt][3] = xp[3]; \
                    l_xq[tt][4] = xp[4]; l_xq[tt][5] = xp[5]; l_xq[tt][6] = xp[6]; l_xq[tt][7] = xp[7]; \
                    l_xs[tt] = ag->scale; \
                } else { \
                    for (int k = 0; k < 8; k++) l_xq[tt][k] = 0u; \
                    l_xs[tt] = 0.0f; \
                } \
            } \
            wg_barrier(); \
            if (do_t0) { \
                int4_v bw0a = (int4_v)((int32_t)l_w[r0][0], (int32_t)l_w[r0][1], (int32_t)l_w[r0][2], (int32_t)l_w[r0][3]); \
                int4_v bw0b = (int4_v)((int32_t)l_w[r0][4], (int32_t)l_w[r0][5], (int32_t)l_w[r0][6], (int32_t)l_w[r0][7]); \
                int4_v bw1a = (int4_v)((int32_t)l_w[r1][0], (int32_t)l_w[r1][1], (int32_t)l_w[r1][2], (int32_t)l_w[r1][3]); \
                int4_v bw1b = (int4_v)((int32_t)l_w[r1][4], (int32_t)l_w[r1][5], (int32_t)l_w[r1][6], (int32_t)l_w[r1][7]); \
                float db0_a = l_db0[r0], db0_b = l_db1[r0], db1_a = l_db0[r1], db1_b = l_db1[r1]; \
                int4_v ax0a = (int4_v)((int32_t)l_xq[tb0+id16][0], (int32_t)l_xq[tb0+id16][1], (int32_t)l_xq[tb0+id16][2], (int32_t)l_xq[tb0+id16][3]); \
                int4_v ax0b = (int4_v)((int32_t)l_xq[tb0+id16][4], (int32_t)l_xq[tb0+id16][5], (int32_t)l_xq[tb0+id16][6], (int32_t)l_xq[tb0+id16][7]); \
                int8_v ca = {0,0,0,0,0,0,0,0}, cb = {0,0,0,0,0,0,0,0}; \
                ca = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, ax0a, 1, bw0a, ca, 0); \
                cb = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, ax0b, 1, bw0b, cb, 0); \
                for (int i = 0; i < 8; i++) acc00[i] += (db0_a * (float)ca[i] + db0_b * (float)cb[i]) * l_xs[tb0 + hi16 + (uint32_t)(i * 2)]; \
                ca = (int8_v){0,0,0,0,0,0,0,0}; cb = (int8_v){0,0,0,0,0,0,0,0}; \
                ca = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, ax0a, 1, bw1a, ca, 0); \
                cb = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, ax0b, 1, bw1b, cb, 0); \
                for (int i = 0; i < 8; i++) acc01[i] += (db1_a * (float)ca[i] + db1_b * (float)cb[i]) * l_xs[tb0 + hi16 + (uint32_t)(i * 2)]; \
                if (do_t1) { \
                    int4_v ax1a = (int4_v)((int32_t)l_xq[tb1+id16][0], (int32_t)l_xq[tb1+id16][1], (int32_t)l_xq[tb1+id16][2], (int32_t)l_xq[tb1+id16][3]); \
                    int4_v ax1b = (int4_v)((int32_t)l_xq[tb1+id16][4], (int32_t)l_xq[tb1+id16][5], (int32_t)l_xq[tb1+id16][6], (int32_t)l_xq[tb1+id16][7]); \
                    ca = (int8_v){0,0,0,0,0,0,0,0}; cb = (int8_v){0,0,0,0,0,0,0,0}; \
                    ca = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, ax1a, 1, bw0a, ca, 0); \
                    cb = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, ax1b, 1, bw0b, cb, 0); \
                    for (int i = 0; i < 8; i++) acc10[i] += (db0_a * (float)ca[i] + db0_b * (float)cb[i]) * l_xs[tb1 + hi16 + (uint32_t)(i * 2)]; \
                    ca = (int8_v){0,0,0,0,0,0,0,0}; cb = (int8_v){0,0,0,0,0,0,0,0}; \
                    ca = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, ax1a, 1, bw1a, ca, 0); \
                    cb = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, ax1b, 1, bw1b, cb, 0); \
                    for (int i = 0; i < 8; i++) acc11[i] += (db1_a * (float)ca[i] + db1_b * (float)cb[i]) * l_xs[tb1 + hi16 + (uint32_t)(i * 2)]; \
                } \
            } \
            wg_barrier(); \
        } \
    } \
    uint32_t gr0 = grp * 64u + r0, gr1 = grp * 64u + r1; \
    if (do_t0) { \
        for (int i = 0; i < 8; i++) { \
            uint32_t t0 = tb0 + hi16 + (uint32_t)(i * 2); \
            if (t0 < cn) { \
                if (gr0 < N) Y[(uint64_t)(b0 + t0) * N + gr0] = acc00[i]; \
                if (gr1 < N) Y[(uint64_t)(b0 + t0) * N + gr1] = acc01[i]; \
            } \
            if (do_t1) { \
                uint32_t t1 = tb1 + hi16 + (uint32_t)(i * 2); \
                if (t1 < cn) { \
                    if (gr0 < N) Y[(uint64_t)(b0 + t1) * N + gr0] = acc10[i]; \
                    if (gr1 < N) Y[(uint64_t)(b0 + t1) * N + gr1] = acc11[i]; \
                } \
            } \
        } \
    } \
}

DEFINE_WMMA128_1SC(iq2xxs,  66, 33, 34, decode_iq2xxs_32_ll, uint64_t, iq2xxs_grid,  256)
DEFINE_WMMA128_1SC(iq3xxs,  98, 49, 50, decode_iq3xxs_32_ll, uint32_t, iq3xxs_grid,  256)
DEFINE_WMMA128_1SC(iq3s,   110, 55, 56, decode_iq3s_32_ll,   uint32_t, iq3s_grid,    512)
DEFINE_WMMA128_1SC(iq1s,    50, 25, 26, decode_iq1s_32_ll,   uint32_t, iq1s_grid_gpu, 2048)
DEFINE_WMMA128_1SC(iq4xs,  136, 68, 68, decode_iq4xs_32_ll,  uint32_t, mt_iq4_grid,    16)
DEFINE_WMMA128_2SC(iq2xs,   74, 37, 38, decode_iq2xs_32_ll,  uint64_t, iq2xs_grid,   512)
DEFINE_WMMA128_2SC(iq2s,    82, 41, 42, decode_iq2s_32_ll,   uint64_t, iq2s_grid,   1024)

/* Four weights of a block in local memory: number k (0 to 7) of half h of its 64 weights gi */
static inline uint32_t k_weights_q4k(__local const uint32_t *w, uint32_t gi, uint32_t h, uint32_t k) {
    return (w[4u + gi * 8u + k] >> (h * 4u)) & 0x0F0F0F0Fu;
}
static inline uint32_t k_weights_q5k(__local const uint32_t *w, uint32_t gi, uint32_t h, uint32_t k) {
    return ((w[12u + gi * 8u + k] >> (h * 4u)) & 0x0F0F0F0Fu) | (((w[4u + k] >> (gi * 2u + h)) & 0x01010101u) << 4);
}

/* Q4_K and Q5_K: weights without a sign, with a scale and an offset per 32 */
#define DEFINE_WMMA128_K(SUFFIX, WORDS, WEIGHTS4) \
__kernel void dense_wmma128_##SUFFIX( \
    __global const uint8_t   *W, \
    __global const act_q8_64 *X_q8, \
    __global float           *Y, \
    uint32_t N, uint32_t K, uint32_t B) \
{ \
    uint32_t lid  = lid_x(), wave = lid >> 5, lane = lid & 31u; \
    uint32_t id16 = lane & 15u, hi16 = lane >> 4; \
    uint32_t w_r  = wave & 1u, w_t = wave >> 1; \
    uint32_t grp  = wg_x(); \
    uint32_t b0   = wg_y() * 128u; \
    if (b0 >= B) return; \
    uint32_t cn   = (B - b0 < 128u) ? (B - b0) : 128u; \
    uint32_t r0   = w_r * 32u + id16, r1 = r0 + 16u; \
    uint32_t tb0  = w_t * 32u, tb1 = tb0 + 16u; \
    bool do_t0    = (tb0 < cn), do_t1 = (tb1 < cn); \
    uint32_t nb   = K >> 8, ng = K >> 6; \
 \
    __local uint32_t l_wblk[64][WORDS]; \
    __local uint32_t l_w[64][9]; \
    __local float    l_d[64], l_m[64]; \
    __local uint32_t l_xq[128][9]; \
    __local float    l_xs[128], l_sq[128]; \
 \
    float acc00[8] = {0,0,0,0,0,0,0,0}; \
    float acc01[8] = {0,0,0,0,0,0,0,0}; \
    float acc10[8] = {0,0,0,0,0,0,0,0}; \
    float acc11[8] = {0,0,0,0,0,0,0,0}; \
 \
    _Pragma("clang loop unroll(disable)") \
    for (uint32_t bi = 0; bi < nb; bi++) { \
        for (uint32_t r = wave; r < 64u; r += 8u) { \
            uint32_t gr = grp * 64u + r; \
            if (gr < N) { \
                const __global uint32_t *src = (const __global uint32_t *)(W + ((uint64_t)gr * nb + bi) * (uint64_t)((WORDS) * 4u)); \
                for (uint32_t u = lane; u < (uint32_t)(WORDS); u += 32u) l_wblk[r][u] = src[u]; \
            } \
        } \
        wg_barrier(); \
        _Pragma("clang loop unroll(disable)") \
        for (uint32_t ib = 0; ib < 8u; ib++) { \
            uint32_t gi = ib >> 1, half_i = ib & 1u; \
            if (lid < 64u) { \
                float d1, m1, d2, m2; \
                decode_q4k_dm(l_wblk[lid][0], l_wblk[lid][1], l_wblk[lid][2], l_wblk[lid][3], gi, &d1, &m1, &d2, &m2); \
                l_d[lid] = half_i ? d2 : d1; \
                l_m[lid] = half_i ? m2 : m1; \
                for (uint32_t k = 0; k < 8u; k++) l_w[lid][k] = WEIGHTS4(l_wblk[lid], gi, half_i, k); \
            } else if (lid >= 128u) { \
                uint32_t tt = lid - 128u; \
                if (tt < cn) { \
                    const __global act_q8_64 *ag = X_q8 + (uint64_t)(b0 + tt) * ng + (bi * 4u + gi); \
                    const __global uint4_t *xp = (const __global uint4_t *)(ag->qs + half_i * 8u); \
                    uint4_t x0 = xp[0], x1 = xp[1]; \
                    l_xq[tt][0] = x0.x; l_xq[tt][1] = x0.y; l_xq[tt][2] = x0.z; l_xq[tt][3] = x0.w; \
                    l_xq[tt][4] = x1.x; l_xq[tt][5] = x1.y; l_xq[tt][6] = x1.z; l_xq[tt][7] = x1.w; \
                    l_xs[tt] = ag->scale; \
                    l_sq[tt] = (float)sum_q8_32(x0, x1); \
                } else { \
                    for (int k = 0; k < 8; k++) l_xq[tt][k] = 0u; \
                    l_xs[tt] = 0.0f; l_sq[tt] = 0.0f; \
                } \
            } \
            wg_barrier(); \
            if (do_t0) { \
                int4_v bw0a = (int4_v)((int32_t)l_w[r0][0], (int32_t)l_w[r0][1], (int32_t)l_w[r0][2], (int32_t)l_w[r0][3]); \
                int4_v bw0b = (int4_v)((int32_t)l_w[r0][4], (int32_t)l_w[r0][5], (int32_t)l_w[r0][6], (int32_t)l_w[r0][7]); \
                int4_v bw1a = (int4_v)((int32_t)l_w[r1][0], (int32_t)l_w[r1][1], (int32_t)l_w[r1][2], (int32_t)l_w[r1][3]); \
                int4_v bw1b = (int4_v)((int32_t)l_w[r1][4], (int32_t)l_w[r1][5], (int32_t)l_w[r1][6], (int32_t)l_w[r1][7]); \
                float d0 = l_d[r0], m0 = l_m[r0], d1 = l_d[r1], m1 = l_m[r1]; \
                int4_v ax0a = (int4_v)((int32_t)l_xq[tb0+id16][0], (int32_t)l_xq[tb0+id16][1], (int32_t)l_xq[tb0+id16][2], (int32_t)l_xq[tb0+id16][3]); \
                int4_v ax0b = (int4_v)((int32_t)l_xq[tb0+id16][4], (int32_t)l_xq[tb0+id16][5], (int32_t)l_xq[tb0+id16][6], (int32_t)l_xq[tb0+id16][7]); \
                int8_v c = {0,0,0,0,0,0,0,0}; \
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, ax0a, 0, bw0a, c, 0); \
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, ax0b, 0, bw0b, c, 0); \
                for (int i = 0; i < 8; i++) { uint32_t t0 = tb0 + hi16 + (uint32_t)(i * 2); acc00[i] += (d0 * (float)c[i] - m0 * l_sq[t0]) * l_xs[t0]; } \
                c = (int8_v){0,0,0,0,0,0,0,0}; \
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, ax0a, 0, bw1a, c, 0); \
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, ax0b, 0, bw1b, c, 0); \
                for (int i = 0; i < 8; i++) { uint32_t t0 = tb0 + hi16 + (uint32_t)(i * 2); acc01[i] += (d1 * (float)c[i] - m1 * l_sq[t0]) * l_xs[t0]; } \
                if (do_t1) { \
                    int4_v ax1a = (int4_v)((int32_t)l_xq[tb1+id16][0], (int32_t)l_xq[tb1+id16][1], (int32_t)l_xq[tb1+id16][2], (int32_t)l_xq[tb1+id16][3]); \
                    int4_v ax1b = (int4_v)((int32_t)l_xq[tb1+id16][4], (int32_t)l_xq[tb1+id16][5], (int32_t)l_xq[tb1+id16][6], (int32_t)l_xq[tb1+id16][7]); \
                    c = (int8_v){0,0,0,0,0,0,0,0}; \
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, ax1a, 0, bw0a, c, 0); \
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, ax1b, 0, bw0b, c, 0); \
                    for (int i = 0; i < 8; i++) { uint32_t t1 = tb1 + hi16 + (uint32_t)(i * 2); acc10[i] += (d0 * (float)c[i] - m0 * l_sq[t1]) * l_xs[t1]; } \
                    c = (int8_v){0,0,0,0,0,0,0,0}; \
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, ax1a, 0, bw1a, c, 0); \
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, ax1b, 0, bw1b, c, 0); \
                    for (int i = 0; i < 8; i++) { uint32_t t1 = tb1 + hi16 + (uint32_t)(i * 2); acc11[i] += (d1 * (float)c[i] - m1 * l_sq[t1]) * l_xs[t1]; } \
                } \
            } \
            wg_barrier(); \
        } \
    } \
    uint32_t gr0 = grp * 64u + r0, gr1 = grp * 64u + r1; \
    if (do_t0) { \
        for (int i = 0; i < 8; i++) { \
            uint32_t t0 = tb0 + hi16 + (uint32_t)(i * 2); \
            if (t0 < cn) { \
                if (gr0 < N) Y[(uint64_t)(b0 + t0) * N + gr0] = acc00[i]; \
                if (gr1 < N) Y[(uint64_t)(b0 + t0) * N + gr1] = acc01[i]; \
            } \
            if (do_t1) { \
                uint32_t t1 = tb1 + hi16 + (uint32_t)(i * 2); \
                if (t1 < cn) { \
                    if (gr0 < N) Y[(uint64_t)(b0 + t1) * N + gr0] = acc10[i]; \
                    if (gr1 < N) Y[(uint64_t)(b0 + t1) * N + gr1] = acc11[i]; \
                } \
            } \
        } \
    } \
}

DEFINE_WMMA128_K(q4k, 36, k_weights_q4k)
DEFINE_WMMA128_K(q5k, 44, k_weights_q5k)
