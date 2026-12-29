/* A matrix times the inputs of 97 to 256 tokens at once, for the formats IQ2_XXS, IQ2_XS, IQ2_S,
 * IQ3_XXS, IQ3_S, IQ1_S, IQ4_XS, Q4_K and Q5_K of ggml: most of a long prompt.
 *
 * The inputs are first put in another order, so that a group reads the same weights position of all
 * its tokens in one go. One scale covers 256 values instead of 64:
 *   X_qs[K / 16][B]   16 signed bytes each
 *   X_sc[K / 256][B]  scales
 *
 * repack_q8_64_to_256: the 8-bit format of ../common/kernel_common.cl -> this format
 * dense_wmma256_s256_T: Y[B, N] = W[N, K] * X[B, K]
 *   A group does 32 rows and up to 256 tokens. Every wave multiplies 16 rows by 64 tokens. The sums
 *   stay whole numbers for 256 weights.
 *   Grid: (ceil(N / 32) * 256, ceil(B / 256), 1), groups of 256 */

static inline int32_t mad_i24(int32_t a, int32_t b, int32_t c) {
    int32_t out;
    __asm__("v_mad_i32_i24 %0, %1, %2, %3" : "=v"(out) : "v"(a), "v"(b), "v"(c));
    return out;
}

static inline int8_v wmma_ss_z(int4_v a, int4_v b) {
    int8_v out;
    __asm__("v_wmma_i32_16x16x16_iu8 %0, %1, %2, 0 neg_lo:[1,1,0]" : "=v"(out) : "v"(a), "v"(b));
    return out;
}

static inline int8_v wmma_su_z(int4_v a, int4_v b) {
    int8_v out;
    __asm__("v_wmma_i32_16x16x16_iu8 %0, %1, %2, 0 neg_lo:[1,0,0]" : "=v"(out) : "v"(a), "v"(b));
    return out;
}

/* 16 weights of a block in local memory, without its first 2 bytes: half `part` of group ib32.
 * The weights are the result times *sc_out and the scale of the block. */
static inline uint4_t decode_iq2xxs_16_al_int(__local const uint32_t *w32, uint32_t ib32, uint32_t part,
                                              __local const uint64_t *l_grid, int32_t *sc_out)
{
    uint32_t a0 = w32[ib32 * 2u];
    uint32_t a1 = w32[ib32 * 2u + 1u];
    *sc_out = (int32_t)(1u + 2u * (a1 >> 28));
    uint32_t a0_p = part ? (a0 >> 16) : (a0 & 0xFFFFu);
    uint64_t g0 = l_grid[a0_p & 0xFFu];
    uint64_t g1 = l_grid[a0_p >> 8];
    uint32_t sh = part * 14u;
    uint8_t  s0 = fast_ksign_iq2xs((a1 >> sh) & 127u);
    uint8_t  s1 = fast_ksign_iq2xs((a1 >> (sh + 7u)) & 127u);
    return (uint4_t)(
        apply_sgn4_s8((uint32_t)g0,         s0 & 15u),
        apply_sgn4_s8((uint32_t)(g0 >> 32), s0 >> 4),
        apply_sgn4_s8((uint32_t)g1,         s1 & 15u),
        apply_sgn4_s8((uint32_t)(g1 >> 32), s1 >> 4));
}

static inline uint4_t decode_iq2s_16_al_int(__local const uint32_t *w32, uint32_t ib32, uint32_t part,
                                            __local const uint64_t *l_grid, int32_t *sc_out)
{
    uint32_t qsw  = w32[ib32];
    uint32_t sgw  = w32[8u + ib32];
    uint32_t qs16 = part ? (qsw >> 16) : (qsw & 0xFFFFu);
    uint32_t sg16 = part ? (sgw >> 16) : (sgw & 0xFFFFu);
    uint32_t qh   = (w32[16u + (ib32 >> 2)] >> ((ib32 & 3u) * 8u)) & 0xFFu;
    uint32_t sc   = (w32[18u + (ib32 >> 2)] >> ((ib32 & 3u) * 8u)) & 0xFFu;
    uint32_t qh_p = qh >> (part * 4u);
    *sc_out = (int32_t)(1u + 2u * (part ? (sc >> 4) : (sc & 0xFu)));
    uint64_t g0 = l_grid[(qs16 & 0xFFu) | ((qh_p << 8) & 0x300u)];
    uint64_t g1 = l_grid[(qs16 >> 8)    | ((qh_p << 6) & 0x300u)];
    uint32_t s0 = sg16 & 0xFFu, s1 = sg16 >> 8;
    return (uint4_t)(
        apply_sgn4_s8((uint32_t)g0,         s0 & 15u),
        apply_sgn4_s8((uint32_t)(g0 >> 32), s0 >> 4),
        apply_sgn4_s8((uint32_t)g1,         s1 & 15u),
        apply_sgn4_s8((uint32_t)(g1 >> 32), s1 >> 4));
}

static inline uint4_t decode_iq3xxs_16_al_int(__local const uint32_t *w32, uint32_t ib32, uint32_t part,
                                              __local const uint32_t *l_grid, int32_t *sc_out)
{
    uint32_t q4  = w32[ib32 * 2u + part];
    uint32_t aux = w32[16u + ib32];
    *sc_out = (int32_t)(1u + 2u * (aux >> 28));
    uint32_t sh = part * 14u;
    uint8_t  s0 = fast_ksign_iq2xs((aux >> sh) & 127u);
    uint8_t  s1 = fast_ksign_iq2xs((aux >> (sh + 7u)) & 127u);
    uint32_t g0 = l_grid[(q4      ) & 0xFFu];
    uint32_t g1 = l_grid[(q4 >>  8) & 0xFFu];
    uint32_t g2 = l_grid[(q4 >> 16) & 0xFFu];
    uint32_t g3 = l_grid[(q4 >> 24) & 0xFFu];
    return (uint4_t)(
        apply_sgn4_s8(g0, s0 & 15u),
        apply_sgn4_s8(g1, s0 >> 4),
        apply_sgn4_s8(g2, s1 & 15u),
        apply_sgn4_s8(g3, s1 >> 4));
}

static inline uint4_t decode_iq3s_16_al_int(__local const uint32_t *w32, uint32_t ib32, uint32_t part,
                                            __local const uint32_t *l_grid, int32_t *sc_out)
{
    uint32_t q4   = w32[ib32 * 2u + part];
    uint32_t sgw  = w32[18u + ib32];
    uint32_t sg16 = part ? (sgw >> 16) : (sgw & 0xFFFFu);
    uint32_t qh   = (w32[16u + (ib32 >> 2)] >> ((ib32 & 3u) * 8u)) & 0xFFu;
    uint32_t qh_p = qh >> (part * 4u);
    uint32_t sc4  = (w32[26u] >> (ib32 * 4u)) & 0xFu;
    *sc_out = (int32_t)(1u + 2u * sc4);
    uint32_t g0 = l_grid[((q4      ) & 0xFFu) | ((qh_p << 8) & 256u)];
    uint32_t g1 = l_grid[((q4 >>  8) & 0xFFu) | ((qh_p << 7) & 256u)];
    uint32_t g2 = l_grid[((q4 >> 16) & 0xFFu) | ((qh_p << 6) & 256u)];
    uint32_t g3 = l_grid[((q4 >> 24) & 0xFFu) | ((qh_p << 5) & 256u)];
    uint32_t s0 = sg16 & 0xFFu, s1 = sg16 >> 8;
    return (uint4_t)(
        apply_sgn4_s8(g0, s0 & 15u),
        apply_sgn4_s8(g1, s0 >> 4),
        apply_sgn4_s8(g2, s1 & 15u),
        apply_sgn4_s8(g3, s1 >> 4));
}

static inline uint4_t decode_iq2xs_16_al_int(__local const uint32_t *w32, uint32_t ib32, uint32_t part,
                                             __local const uint64_t *l_grid, int32_t *sc_out)
{
    uint32_t q = w32[ib32 * 2u + part], sc = w32[16u + (ib32 >> 2)] >> ((ib32 & 3u) * 8u + part * 4u);
    *sc_out = (int32_t)(1u + 2u * (sc & 0xFu));
    uint64_t g0 = l_grid[q & 511u], g1 = l_grid[(q >> 16) & 511u];
    uint8_t  s0 = fast_ksign_iq2xs((q >> 9) & 127u), s1 = fast_ksign_iq2xs(q >> 25);
    return (uint4_t)(
        apply_sgn4_s8((uint32_t)g0,         s0 & 15u),
        apply_sgn4_s8((uint32_t)(g0 >> 32), s0 >> 4),
        apply_sgn4_s8((uint32_t)g1,         s1 & 15u),
        apply_sgn4_s8((uint32_t)(g1 >> 32), s1 >> 4));
}

static inline uint4_t decode_iq1s_16_al_int(__local const uint32_t *w32, uint32_t ib32, uint32_t part,
                                            __local const uint32_t *l_grid, int32_t *sc_out)
{
    const uint32_t M = 0x0F0F0F0Fu;
    uint32_t q  = w32[ib32] >> (part * 16u);
    uint32_t qh = (w32[8u + (ib32 >> 1)] >> ((ib32 & 1u) * 16u)) & 0xFFFFu, neg = qh >> 15;
    uint32_t h  = qh >> (part * 6u);
    *sc_out = (int32_t)(1u + 2u * ((qh >> 12) & 7u));
    uint32_t g0 = l_grid[(q & 0xFFu) | ((h & 7u) << 8)], g1 = l_grid[((q >> 8) & 0xFFu) | (((h >> 3) & 7u) << 8)];
    return (uint4_t)(mt_iq1_half(g0 & M, neg), mt_iq1_half((g0 >> 4) & M, neg),
                     mt_iq1_half(g1 & M, neg), mt_iq1_half((g1 >> 4) & M, neg));
}

/* As decode_q4k_dm in ../common/iq_decode.cl, but the scales and offsets stay whole numbers */
static inline void decode_q4k_int(uint32_t s0, uint32_t s1, uint32_t s2, uint32_t gi,
                                  int32_t *sc0, int32_t *mm0, int32_t *sc1, int32_t *mm1)
{
    if (gi == 0u) {
        *sc0 = (int32_t)(s0 & 63u);          *mm0 = (int32_t)(s1 & 63u);
        *sc1 = (int32_t)((s0 >> 8) & 63u);   *mm1 = (int32_t)((s1 >> 8) & 63u);
    } else if (gi == 1u) {
        *sc0 = (int32_t)((s0 >> 16) & 63u);  *mm0 = (int32_t)((s1 >> 16) & 63u);
        *sc1 = (int32_t)((s0 >> 24) & 63u);  *mm1 = (int32_t)((s1 >> 24) & 63u);
    } else if (gi == 2u) {
        *sc0 = (int32_t)((s2 & 0xFu)         | (((s0 >>  6) & 3u) << 4));
        *mm0 = (int32_t)(((s2 >>  4) & 0xFu) | (((s1 >>  6) & 3u) << 4));
        *sc1 = (int32_t)(((s2 >>  8) & 0xFu) | (((s0 >> 14) & 3u) << 4));
        *mm1 = (int32_t)(((s2 >> 12) & 0xFu) | (((s1 >> 14) & 3u) << 4));
    } else {
        *sc0 = (int32_t)(((s2 >> 16) & 0xFu) | (((s0 >> 22) & 3u) << 4));
        *mm0 = (int32_t)(((s2 >> 20) & 0xFu) | (((s1 >> 22) & 3u) << 4));
        *sc1 = (int32_t)(((s2 >> 24) & 0xFu) | (((s0 >> 30) & 3u) << 4));
        *mm1 = (int32_t)(((s2 >> 28) & 0xFu) | (((s1 >> 30) & 3u) << 4));
    }
}

static inline uint32_t rescale_s8x4(uint32_t w, float r) {
    float f0 = (float)(int8_t)(w)       * r;
    float f1 = (float)(int8_t)(w >> 8)  * r;
    float f2 = (float)(int8_t)(w >> 16) * r;
    float f3 = (float)(int8_t)(w >> 24) * r;
    int q0 = (int)(f0 + (f0 >= 0.0f ? 0.5f : -0.5f));
    int q1 = (int)(f1 + (f1 >= 0.0f ? 0.5f : -0.5f));
    int q2 = (int)(f2 + (f2 >= 0.0f ? 0.5f : -0.5f));
    int q3 = (int)(f3 + (f3 >= 0.0f ? 0.5f : -0.5f));
    return ((uint32_t)(uint8_t)(int8_t)q0)
         | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
         | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
         | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
}

/* Grid: (ceil(B / 32) * 32, K / 256, 1), groups of 32 */
__kernel void repack_q8_64_to_256(
    __global const act_q8_64 *in_q8,
    __global uint4_t         *out_qs,
    __global float           *out_sc,
    uint32_t K,
    uint32_t B)
{
    uint32_t t  = wg_x() * 32u + lid_x();
    uint32_t bi = wg_y();
    uint32_t nb = K >> 8;
    if (t >= B || bi >= nb) return;

    uint32_t ng = K >> 6;
    const __global act_q8_64 *ag = in_q8 + (uint64_t)t * ng + bi * 4u;
    float s0 = ag[0].scale, s1 = ag[1].scale, s2 = ag[2].scale, s3 = ag[3].scale;
    float sm = s0;
    if (s1 > sm) sm = s1;
    if (s2 > sm) sm = s2;
    if (s3 > sm) sm = s3;
    out_sc[(uint64_t)bi * B + t] = sm;
    float inv = (sm > 1e-30f) ? (1.0f / sm) : 0.0f;
    float scs[4] = { s0, s1, s2, s3 };

    for (uint32_t gi = 0; gi < 4u; gi++) {
        float r = scs[gi] * inv;
        const __global uint4_t *xp = (const __global uint4_t *)ag[gi].qs;
        uint64_t base = ((uint64_t)(bi * 4u + gi) * 4u) * B + t;
        if (r >= 0.999999f) {
            out_qs[base + 0u * (uint64_t)B] = xp[0];
            out_qs[base + 1u * (uint64_t)B] = xp[1];
            out_qs[base + 2u * (uint64_t)B] = xp[2];
            out_qs[base + 3u * (uint64_t)B] = xp[3];
        } else {
            for (uint32_t c4 = 0; c4 < 4u; c4++) {
                uint4_t v = xp[c4];
                out_qs[base + c4 * (uint64_t)B] = (uint4_t)(
                    rescale_s8x4(v.x, r), rescale_s8x4(v.y, r),
                    rescale_s8x4(v.z, r), rescale_s8x4(v.w, r));
            }
        }
    }
}

#define WMMA256_S256_1SC(HI, TB, IACC) \
    do { \
        uint32_t _tk = (TB) + id16; \
        int4_v _axa = __builtin_bit_cast(int4_v, l_xq[(HI) * 2u + 0u][_tk]); \
        int4_v _axb = __builtin_bit_cast(int4_v, l_xq[(HI) * 2u + 1u][_tk]); \
        int8_v _c = wmma_ss_z(_axa, bwa); \
        _c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, _axb, 1, bwb, _c, 0); \
        _Pragma("unroll") \
        for (int _i = 0; _i < 8; _i++) { \
            (IACC)[_i] = mad_i24(sc, _c[_i], (IACC)[_i]); \
        } \
    } while (0)

#define WMMA256_S256_2SC(HI, TB, IACC) \
    do { \
        uint32_t _tk = (TB) + id16; \
        int4_v _axa = __builtin_bit_cast(int4_v, l_xq[(HI) * 2u + 0u][_tk]); \
        int4_v _axb = __builtin_bit_cast(int4_v, l_xq[(HI) * 2u + 1u][_tk]); \
        int8_v _ca = wmma_ss_z(_axa, bwa); \
        int8_v _cb = wmma_ss_z(_axb, bwb); \
        _Pragma("unroll") \
        for (int _i = 0; _i < 8; _i++) { \
            (IACC)[_i] = mad_i24(sca, _ca[_i], (IACC)[_i]); \
            (IACC)[_i] = mad_i24(scb, _cb[_i], (IACC)[_i]); \
        } \
    } while (0)

/* FIRST and SGN: for weights with or without a sign. MIN: the weights have an offset. */
#define WMMA256_S256_K(HI, TB, IACC, ACC, FIRST, SGN, MIN) \
    do { \
        uint32_t _tk = (TB) + id16; \
        int4_v _axa = __builtin_bit_cast(int4_v, l_xq[(HI) * 2u + 0u][_tk]); \
        int4_v _axb = __builtin_bit_cast(int4_v, l_xq[(HI) * 2u + 1u][_tk]); \
        int8_v _c = FIRST(_axa, bwa); \
        _c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, _axb, (SGN), bwb, _c, 0); \
        _Pragma("unroll") \
        for (int _i = 0; _i < 8; _i++) { \
            (IACC)[_i] = mad_i24(sc, _c[_i], (IACC)[_i]); \
            if (MIN) (ACC)[_i] += mf * l_sqf[(HI)][(TB) + hi16 + (uint32_t)(_i * 2)]; \
        } \
    } while (0)

#define WMMA64_STORE_TILE(TB, ACC) \
    do { \
        for (int _i = 0; _i < 8; _i++) { \
            uint32_t _t0 = (TB) + hi16 + (uint32_t)(_i * 2); \
            if (_t0 < cn) Y[(uint64_t)(b0 + _t0) * N + row] = (ACC)[_i]; \
        } \
    } while (0)

/* IQ2_XXS, IQ3_XXS, IQ3_S and IQ1_S: one scale per 32 weights */
#define DEFINE_WMMA256_S256_1SC(SUFFIX, BLK_BYTES, BLK_U32, BLK_U32_PAD, DEC16_AL, DS_MUL, GRID_T, GRID_SRC, GRID_N) \
__attribute__((reqd_work_group_size(256, 1, 1))) \
__kernel void dense_wmma256_s256_##SUFFIX( \
    __global const uint8_t *W, \
    __global const uint4_t *X_qs, \
    __global const float   *X_sc, \
    __global float         *Y, \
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
    uint32_t row  = grp * 32u + r_me; \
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
    uint32_t gr0 = __builtin_amdgcn_readfirstlane(grp * 32u + wave); \
    uint32_t gr1 = gr0 + 8u, gr2 = gr0 + 16u, gr3 = gr0 + 24u; \
    uint64_t row_bytes = (uint64_t)nb * (uint64_t)(BLK_BYTES); \
    const __global uint8_t *p0 = W + (uint64_t)(gr0 < N ? gr0 : 0u) * row_bytes; \
    const __global uint8_t *p1 = W + (uint64_t)(gr1 < N ? gr1 : 0u) * row_bytes; \
    const __global uint8_t *p2 = W + (uint64_t)(gr2 < N ? gr2 : 0u) * row_bytes; \
    const __global uint8_t *p3 = W + (uint64_t)(gr3 < N ? gr3 : 0u) * row_bytes; \
    float acc0[8] = {0,0,0,0,0,0,0,0}; \
    float acc1[8] = {0,0,0,0,0,0,0,0}; \
    float acc2[8] = {0,0,0,0,0,0,0,0}; \
    float acc3[8] = {0,0,0,0,0,0,0,0}; \
    _Pragma("clang loop unroll(disable)") \
    for (uint32_t bi = 0; bi < nb; bi++) { \
        if (lane < (uint32_t)(BLK_U32)) { \
            uint32_t v0 = ((const __global u32_a2 *)(p0 + 2u))[lane]; \
            uint32_t v1 = ((const __global u32_a2 *)(p1 + 2u))[lane]; \
            uint32_t v2 = ((const __global u32_a2 *)(p2 + 2u))[lane]; \
            uint32_t v3 = ((const __global u32_a2 *)(p3 + 2u))[lane]; \
            l_wblk[wave      ][lane] = v0; \
            l_wblk[wave +  8u][lane] = v1; \
            l_wblk[wave + 16u][lane] = v2; \
            l_wblk[wave + 24u][lane] = v3; \
        } \
        if (lane == 0u) { \
            uint16_t d0 = *(const __global uint16_t *)p0; \
            uint16_t d1 = *(const __global uint16_t *)p1; \
            uint16_t d2 = *(const __global uint16_t *)p2; \
            uint16_t d3 = *(const __global uint16_t *)p3; \
            l_ds[wave      ] = f16_to_f32(d0) * (DS_MUL); \
            l_ds[wave +  8u] = f16_to_f32(d1) * (DS_MUL); \
            l_ds[wave + 16u] = f16_to_f32(d2) * (DS_MUL); \
            l_ds[wave + 24u] = f16_to_f32(d3) * (DS_MUL); \
        } \
        l_xs[lid] = (lid < cn) ? X_sc[(uint64_t)bi * B + (b0 + lid)] : 0.0f; \
        p0 += (uint64_t)(BLK_BYTES); p1 += (uint64_t)(BLK_BYTES); \
        p2 += (uint64_t)(BLK_BYTES); p3 += (uint64_t)(BLK_BYTES); \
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
    if (row < N && do_t0) { \
        WMMA64_STORE_TILE(tb, acc0); \
        if (do_t1) WMMA64_STORE_TILE(tb + 16u, acc1); \
        if (do_t2) WMMA64_STORE_TILE(tb + 32u, acc2); \
        if (do_t3) WMMA64_STORE_TILE(tb + 48u, acc3); \
    } \
}

/* IQ2_S and IQ2_XS: two scales per 32 weights */
#define DEFINE_WMMA256_S256_2SC(SUFFIX, BLK_BYTES, BLK_U32, BLK_U32_PAD, DEC16_AL, DS_MUL, GRID_T, GRID_SRC, GRID_N) \
__attribute__((reqd_work_group_size(256, 1, 1))) \
__kernel void dense_wmma256_s256_##SUFFIX( \
    __global const uint8_t *W, \
    __global const uint4_t *X_qs, \
    __global const float   *X_sc, \
    __global float         *Y, \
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
    uint32_t row  = grp * 32u + r_me; \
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
    uint32_t gr0 = __builtin_amdgcn_readfirstlane(grp * 32u + wave); \
    uint32_t gr1 = gr0 + 8u, gr2 = gr0 + 16u, gr3 = gr0 + 24u; \
    uint64_t row_bytes = (uint64_t)nb * (uint64_t)(BLK_BYTES); \
    const __global uint8_t *p0 = W + (uint64_t)(gr0 < N ? gr0 : 0u) * row_bytes; \
    const __global uint8_t *p1 = W + (uint64_t)(gr1 < N ? gr1 : 0u) * row_bytes; \
    const __global uint8_t *p2 = W + (uint64_t)(gr2 < N ? gr2 : 0u) * row_bytes; \
    const __global uint8_t *p3 = W + (uint64_t)(gr3 < N ? gr3 : 0u) * row_bytes; \
    float acc0[8] = {0,0,0,0,0,0,0,0}; \
    float acc1[8] = {0,0,0,0,0,0,0,0}; \
    float acc2[8] = {0,0,0,0,0,0,0,0}; \
    float acc3[8] = {0,0,0,0,0,0,0,0}; \
    _Pragma("clang loop unroll(disable)") \
    for (uint32_t bi = 0; bi < nb; bi++) { \
        if (lane < (uint32_t)(BLK_U32)) { \
            uint32_t v0 = ((const __global u32_a2 *)(p0 + 2u))[lane]; \
            uint32_t v1 = ((const __global u32_a2 *)(p1 + 2u))[lane]; \
            uint32_t v2 = ((const __global u32_a2 *)(p2 + 2u))[lane]; \
            uint32_t v3 = ((const __global u32_a2 *)(p3 + 2u))[lane]; \
            l_wblk[wave      ][lane] = v0; \
            l_wblk[wave +  8u][lane] = v1; \
            l_wblk[wave + 16u][lane] = v2; \
            l_wblk[wave + 24u][lane] = v3; \
        } \
        if (lane == 0u) { \
            uint16_t d0 = *(const __global uint16_t *)p0; \
            uint16_t d1 = *(const __global uint16_t *)p1; \
            uint16_t d2 = *(const __global uint16_t *)p2; \
            uint16_t d3 = *(const __global uint16_t *)p3; \
            l_ds[wave      ] = f16_to_f32(d0) * (DS_MUL); \
            l_ds[wave +  8u] = f16_to_f32(d1) * (DS_MUL); \
            l_ds[wave + 16u] = f16_to_f32(d2) * (DS_MUL); \
            l_ds[wave + 24u] = f16_to_f32(d3) * (DS_MUL); \
        } \
        l_xs[lid] = (lid < cn) ? X_sc[(uint64_t)bi * B + (b0 + lid)] : 0.0f; \
        p0 += (uint64_t)(BLK_BYTES); p1 += (uint64_t)(BLK_BYTES); \
        p2 += (uint64_t)(BLK_BYTES); p3 += (uint64_t)(BLK_BYTES); \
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
    if (row < N && do_t0) { \
        WMMA64_STORE_TILE(tb, acc0); \
        if (do_t1) WMMA64_STORE_TILE(tb + 16u, acc1); \
        if (do_t2) WMMA64_STORE_TILE(tb + 32u, acc2); \
        if (do_t3) WMMA64_STORE_TILE(tb + 48u, acc3); \
    } \
}

DEFINE_WMMA256_S256_1SC(iq2xxs,  66, 16, 17, decode_iq2xxs_16_al_int, 0.125f, uint64_t, iq2xxs_grid,  256)
DEFINE_WMMA256_S256_1SC(iq3xxs,  98, 24, 25, decode_iq3xxs_16_al_int, 0.25f,  uint32_t, iq3xxs_grid,  256)
DEFINE_WMMA256_S256_1SC(iq3s,   110, 27, 27, decode_iq3s_16_al_int,   1.0f,   uint32_t, iq3s_grid,    512)
DEFINE_WMMA256_S256_2SC(iq2s,    82, 20, 21, decode_iq2s_16_al_int,   0.125f, uint64_t, iq2s_grid,   1024)
DEFINE_WMMA256_S256_1SC(iq1s,    50, 12, 13, decode_iq1s_16_al_int,   0.125f, uint32_t, iq1s_grid_gpu, 2048)
DEFINE_WMMA256_S256_2SC(iq2xs,   74, 18, 19, decode_iq2xs_16_al_int,  0.125f, uint64_t, iq2xs_grid,   512)

/* 16 weights of a block in local memory: half `part` of the 32 weights 2 * gi + hi */
static inline uint4_t k_16_q4k(__local const uint32_t *w, uint32_t gi, uint32_t hi, uint32_t part, __local const uint32_t *grid) {
    const uint32_t M4 = 0x0F0F0F0Fu;
    uint32_t sh = hi * 4u, base = 4u + gi * 8u + part * 4u;
    return (uint4_t)((w[base + 0u] >> sh) & M4, (w[base + 1u] >> sh) & M4, (w[base + 2u] >> sh) & M4, (w[base + 3u] >> sh) & M4);
}
static inline uint4_t k_16_q5k(__local const uint32_t *w, uint32_t gi, uint32_t hi, uint32_t part, __local const uint32_t *grid) {
    const uint32_t H = 0x01010101u;
    uint32_t bit = gi * 2u + hi, at = 4u + part * 4u;
    uint4_t high = (uint4_t)((w[at + 0u] >> bit) & H, (w[at + 1u] >> bit) & H, (w[at + 2u] >> bit) & H, (w[at + 3u] >> bit) & H);
    return k_16_q4k(w + 8, gi, hi, part, grid) | (high << 4);
}
static inline uint4_t k_16_iq4xs(__local const uint32_t *w, uint32_t gi, uint32_t hi, uint32_t part, __local const uint32_t *grid) {
    uint32_t sh = part * 4u, base = 2u + gi * 8u + hi * 4u;
    return (uint4_t)(mt_iq4_look(w[base + 0u] >> sh, grid), mt_iq4_look(w[base + 1u] >> sh, grid),
                     mt_iq4_look(w[base + 2u] >> sh, grid), mt_iq4_look(w[base + 3u] >> sh, grid));
}

/* Their scale and offset as whole numbers */
static inline void k_scales_q4k(__local const uint32_t *w, uint32_t gi, uint32_t hi, int32_t *sc, int32_t *mm) {
    int32_t sc0, mm0, sc1, mm1;
    decode_q4k_int(w[1], w[2], w[3], gi, &sc0, &mm0, &sc1, &mm1);
    *sc = hi ? sc1 : sc0;
    *mm = hi ? mm1 : mm0;
}
static inline void k_scales_iq4xs(__local const uint32_t *w, uint32_t gi, uint32_t hi, int32_t *sc, int32_t *mm) {
    uint32_t ib = gi * 2u + hi;
    *sc = (int32_t)(((w[1] >> (ib * 4u)) & 15u) | (((w[0] >> (16u + ib * 2u)) & 3u) << 4)) - 32;
    *mm = 0;
}

/* Q4_K, Q5_K and IQ4_XS: blocks of more than 128 bytes, WORDS times 4 */
#define DEFINE_WMMA256_S256_K(SUFFIX, WORDS, WEIGHTS16, SCALES, FIRST, SGN, MIN, GRID_SRC, GRID_N) \
__attribute__((reqd_work_group_size(256, 1, 1))) \
__kernel void dense_wmma256_s256_##SUFFIX( \
    __global const uint8_t *W, \
    __global const uint4_t *X_qs, \
    __global const float   *X_sc, \
    __global float         *Y, \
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
    uint32_t row  = grp * 32u + r_me; \
    uint32_t tb   = w_t * 64u; \
    bool do_t0 = (tb < cn), do_t1 = (tb + 16u < cn), do_t2 = (tb + 32u < cn), do_t3 = (tb + 48u < cn); \
    uint32_t nb   = K >> 8; \
 \
    __local uint32_t l_grid[GRID_N]; \
    __local uint32_t l_wblk[32][WORDS]; \
    __local uint4_t  l_w[4][32]; \
    __local int32_t  l_sc[2][32], l_mm[2][32]; \
    __local uint4_t  l_xq[4][256]; \
    __local float    l_xs[256], l_sqf[2][256]; \
 \
    if ((GRID_N) > 1) for (uint32_t i = lid; i < (uint32_t)(GRID_N); i += 256u) l_grid[i] = GRID_SRC[i]; \
    float acc0[8] = {0,0,0,0,0,0,0,0}; \
    float acc1[8] = {0,0,0,0,0,0,0,0}; \
    float acc2[8] = {0,0,0,0,0,0,0,0}; \
    float acc3[8] = {0,0,0,0,0,0,0,0}; \
 \
    _Pragma("clang loop unroll(disable)") \
    for (uint32_t bi = 0; bi < nb; bi++) { \
        for (uint32_t r = wave; r < 32u; r += 8u) { \
            uint32_t gr = grp * 32u + r; \
            if (gr < N) { \
                const __global uint32_t *src = (const __global uint32_t *)(W + ((uint64_t)gr * nb + bi) * (uint64_t)((WORDS) * 4u)); \
                l_wblk[r][lane] = src[lane]; \
                if (lane < (uint32_t)(WORDS) - 32u) l_wblk[r][32u + lane] = src[32u + lane]; \
            } \
        } \
        l_xs[lid] = (lid < cn) ? X_sc[(uint64_t)bi * B + (b0 + lid)] : 0.0f; \
        wg_barrier(); \
        uint32_t hdr0 = l_wblk[r_me][0]; \
        float d_r  = f16_to_f32((uint16_t)(hdr0 & 0xFFFFu)); \
        float dm_r = f16_to_f32((uint16_t)(hdr0 >> 16)); \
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
                l_w[q4][rw] = WEIGHTS16(l_wblk[rw], gi, hi, part, l_grid); \
                if (part == 0u) { \
                    int32_t sc, mm; \
                    SCALES(l_wblk[rw], gi, hi, &sc, &mm); \
                    l_sc[hi][rw] = sc; \
                    l_mm[hi][rw] = mm; \
                } \
            } \
            l_xq[0][lid] = x0; l_xq[1][lid] = x1; l_xq[2][lid] = x2; l_xq[3][lid] = x3; \
            float xs = l_xs[lid]; \
            l_sqf[0][lid] = (lid < cn) ? ((float)sum_q8_32(x0, x1) * xs) : 0.0f; \
            l_sqf[1][lid] = (lid < cn) ? ((float)sum_q8_32(x2, x3) * xs) : 0.0f; \
            wg_barrier(); \
            if (do_t0) { \
                _Pragma("clang loop unroll(disable)") \
                for (uint32_t _hi = 0; _hi < 2u; _hi++) { \
                    int4_v bwa = __builtin_bit_cast(int4_v, l_w[_hi * 2u + 0u][r_me]); \
                    int4_v bwb = __builtin_bit_cast(int4_v, l_w[_hi * 2u + 1u][r_me]); \
                    int32_t sc = l_sc[_hi][r_me]; \
                    float mf = -(dm_r * (float)l_mm[_hi][r_me]); \
                    WMMA256_S256_K(_hi, tb,       iacc0, acc0, FIRST, SGN, MIN); \
                    if (do_t1) WMMA256_S256_K(_hi, tb + 16u, iacc1, acc1, FIRST, SGN, MIN); \
                    if (do_t2) WMMA256_S256_K(_hi, tb + 32u, iacc2, acc2, FIRST, SGN, MIN); \
                    if (do_t3) WMMA256_S256_K(_hi, tb + 48u, iacc3, acc3, FIRST, SGN, MIN); \
                } \
            } \
            if (gi < 3u) wg_barrier(); \
        } \
        if (do_t0) { \
            _Pragma("unroll") \
            for (int _i = 0; _i < 8; _i++) acc0[_i] += (d_r * l_xs[tb + 0u  + hi16 + (uint32_t)(_i * 2)]) * (float)iacc0[_i]; \
            if (do_t1) { _Pragma("unroll") for (int _i = 0; _i < 8; _i++) acc1[_i] += (d_r * l_xs[tb + 16u + hi16 + (uint32_t)(_i * 2)]) * (float)iacc1[_i]; } \
            if (do_t2) { _Pragma("unroll") for (int _i = 0; _i < 8; _i++) acc2[_i] += (d_r * l_xs[tb + 32u + hi16 + (uint32_t)(_i * 2)]) * (float)iacc2[_i]; } \
            if (do_t3) { _Pragma("unroll") for (int _i = 0; _i < 8; _i++) acc3[_i] += (d_r * l_xs[tb + 48u + hi16 + (uint32_t)(_i * 2)]) * (float)iacc3[_i]; } \
        } \
        if (bi + 1u < nb) wg_barrier(); \
    } \
    if (row < N && do_t0) { \
        WMMA64_STORE_TILE(tb, acc0); \
        if (do_t1) WMMA64_STORE_TILE(tb + 16u, acc1); \
        if (do_t2) WMMA64_STORE_TILE(tb + 32u, acc2); \
        if (do_t3) WMMA64_STORE_TILE(tb + 48u, acc3); \
    } \
}

DEFINE_WMMA256_S256_K(q4k,   36, k_16_q4k,   k_scales_q4k,   wmma_su_z, 0, 1, mt_no_grid,   1)
DEFINE_WMMA256_S256_K(q5k,   44, k_16_q5k,   k_scales_q4k,   wmma_su_z, 0, 1, mt_no_grid,   1)
DEFINE_WMMA256_S256_K(iq4xs, 34, k_16_iq4xs, k_scales_iq4xs, wmma_ss_z, 1, 0, mt_iq4_grid, 16)
