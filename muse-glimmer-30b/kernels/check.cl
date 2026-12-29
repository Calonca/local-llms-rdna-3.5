/* A matrix times the inputs of 2 to 16 tokens at once, for the formats IQ2_XXS, IQ2_XS, IQ2_S,
 * IQ3_XXS, IQ3_S, IQ1_S and IQ4_XS of ggml: short prompts, and the last part of longer ones.
 *
 * dense_check_b8_T and dense_check_b16_T: Y[B, N] = W[N, K] * X[B, K], for up to 8 and up to 16 tokens
 *   They use the matrix instruction (WMMA). The inputs for one block of 256 weights are loaded once
 *   and used for ROWS times 16 rows. A lane loads its half of a block with a few wide reads. Four
 *   waves share the weights of a row, and add up their parts at the end.
 *   Grid: (ceil(N / (32 * ROWS)) * 256, 1, 1), groups of 256. ROWS is 4 for b8 and 2 for b16.
 *
 * Every format has two functions:
 *   ck_ld_T(b, h, r)                  loads half h of block b into r
 *   ck_dec_T(r, o, grid, sgn, &sc)    unpacks its weights o * 16 to o * 16 + 15 as signed bytes
 * The weights are these bytes times sc times r[0]. The sums stay whole numbers for 64 weights. */

typedef uint4_t ck_u4_a2 __attribute__((aligned(2)));

static inline uint32_t ck_f(float f) { return __builtin_bit_cast(uint32_t, f); }
static inline float    ck_u(uint32_t u) { return __builtin_bit_cast(float, u); }
#define CK_LD4(R, AT, P) do { uint4_t _v = *(const __global ck_u4_a2 *)(P); \
    (R)[(AT)] = _v.x; (R)[(AT) + 1] = _v.y; (R)[(AT) + 2] = _v.z; (R)[(AT) + 3] = _v.w; } while (0)

/* The signs come from a table in local memory: 8 bytes of 0x00 or 0xFF per 8 signs. */
static inline uint64_t ck_mask8(uint32_t s) {
    uint32_t a = spread4_to_b01(s & 15u), b = spread4_to_b01(s >> 4);
    return (uint64_t)(a * 255u) | ((uint64_t)(b * 255u) << 32);
}
static inline uint32_t ck_neg(uint32_t g, uint32_t m) { return (g ^ m) + (m & 0x01010101u); }
static inline uint4_t ck_sgn16(uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint64_t m0, uint64_t m1) {
    return (uint4_t)(ck_neg(a, (uint32_t)m0), ck_neg(b, (uint32_t)(m0 >> 32)), ck_neg(c, (uint32_t)m1), ck_neg(d, (uint32_t)(m1 >> 32)));
}

/* IQ2_XXS (66): d, 8 x (4 grid bytes, 4 x 7 signs + 4 scale bits) */
static inline void ck_ld_iq2xxs(const __global uint8_t *b, uint32_t h, uint32_t *r) {
    r[0] = ck_f(f16_to_f32(rd_u16(b)) * 0.125f);
    CK_LD4(r, 1, b + 2u + 32u * h); CK_LD4(r, 5, b + 18u + 32u * h);
}
static inline uint4_t ck_dec_iq2xxs(const uint32_t *r, uint32_t o, __local const uint64_t *grid, __local const uint64_t *sgn, int32_t *sc) {
    uint32_t q = r[1u + (o & 6u)] >> (16u * (o & 1u)), a = r[2u + (o & 6u)], s = a >> (14u * (o & 1u));
    *sc = (int32_t)(2u * (a >> 28) + 1u);
    uint64_t g0 = grid[q & 255u], g1 = grid[(q >> 8) & 255u];
    return ck_sgn16((uint32_t)g0, (uint32_t)(g0 >> 32), (uint32_t)g1, (uint32_t)(g1 >> 32), sgn[s & 127u], sgn[(s >> 7) & 127u]);
}

/* IQ2_S (82): d, 32 grid bytes, 32 sign bytes, 32 x 2 grid bits, 16 scale nibbles */
static inline void ck_ld_iq2s(const __global uint8_t *b, uint32_t h, uint32_t *r) {
    r[0] = ck_f(f16_to_f32(rd_u16(b)) * 0.125f);
    CK_LD4(r, 1, b + 2u + 16u * h); CK_LD4(r, 5, b + 34u + 16u * h);
    r[9] = mt_u32(b + 66u + 4u * h); r[10] = mt_u32(b + 74u + 4u * h);
}
static inline uint4_t ck_dec_iq2s(const uint32_t *r, uint32_t o, __local const uint64_t *grid, __local const uint64_t *sgn, int32_t *sc) {
    uint32_t sh = 16u * (o & 1u), q = r[1u + (o >> 1)] >> sh, s = r[5u + (o >> 1)] >> sh, qh = r[9] >> (4u * o);
    *sc = (int32_t)(2u * ((r[10] >> (4u * o)) & 15u) + 1u);
    uint64_t g0 = grid[(q & 255u) | ((qh & 3u) << 8)], g1 = grid[((q >> 8) & 255u) | ((qh & 12u) << 6)];
    return ck_sgn16((uint32_t)g0, (uint32_t)(g0 >> 32), (uint32_t)g1, (uint32_t)(g1 >> 32), sgn[s & 255u], sgn[(s >> 8) & 255u]);
}

/* IQ3_XXS (98): d, 64 grid bytes, 8 x (4 x 7 signs + 4 scale bits) */
static inline void ck_ld_iq3xxs(const __global uint8_t *b, uint32_t h, uint32_t *r) {
    r[0] = ck_f(f16_to_f32(rd_u16(b)) * 0.25f);
    CK_LD4(r, 1, b + 2u + 32u * h); CK_LD4(r, 5, b + 18u + 32u * h); CK_LD4(r, 9, b + 66u + 16u * h);
}
static inline uint4_t ck_dec_iq3xxs(const uint32_t *r, uint32_t o, __local const uint32_t *grid, __local const uint64_t *sgn, int32_t *sc) {
    uint32_t q = r[1u + o], a = r[9u + (o >> 1)], s = a >> (14u * (o & 1u));
    *sc = (int32_t)(2u * (a >> 28) + 1u);
    return ck_sgn16(grid[q & 255u], grid[(q >> 8) & 255u], grid[(q >> 16) & 255u], grid[q >> 24], sgn[s & 127u], sgn[(s >> 7) & 127u]);
}

/* IQ3_S (110): d, 64 grid bytes, 64 grid bits, 32 sign bytes, 8 scale nibbles */
static inline void ck_ld_iq3s(const __global uint8_t *b, uint32_t h, uint32_t *r) {
    r[0] = ck_f(f16_to_f32(rd_u16(b)));
    CK_LD4(r, 1, b + 2u + 32u * h); CK_LD4(r, 5, b + 18u + 32u * h); CK_LD4(r, 10, b + 74u + 16u * h);
    r[9] = mt_u32(b + 66u + 4u * h); r[14] = rd_u16(b + 106u + 2u * h);
}
static inline uint4_t ck_dec_iq3s(const uint32_t *r, uint32_t o, __local const uint32_t *grid, __local const uint64_t *sgn, int32_t *sc) {
    uint32_t q = r[1u + o], qh = r[9] >> (4u * o), s = r[10u + (o >> 1)] >> (16u * (o & 1u));
    *sc = (int32_t)(2u * ((r[14] >> (4u * (o >> 1))) & 15u) + 1u);
    return ck_sgn16(grid[(q & 255u) | ((qh & 1u) << 8)], grid[((q >> 8) & 255u) | ((qh & 2u) << 7)],
                    grid[((q >> 16) & 255u) | ((qh & 4u) << 6)], grid[(q >> 24) | ((qh & 8u) << 5)], sgn[s & 255u], sgn[(s >> 8) & 255u]);
}

/* IQ2_XS (74): d, 32 x (9 grid bits + 7 signs), 16 scale nibbles */
static inline void ck_ld_iq2xs(const __global uint8_t *b, uint32_t h, uint32_t *r) {
    r[0] = ck_f(f16_to_f32(rd_u16(b)) * 0.125f);
    CK_LD4(r, 1, b + 2u + 32u * h); CK_LD4(r, 5, b + 18u + 32u * h);
    r[9] = mt_u32(b + 66u + 4u * h);
}
static inline uint4_t ck_dec_iq2xs(const uint32_t *r, uint32_t o, __local const uint64_t *grid, __local const uint64_t *sgn, int32_t *sc) {
    uint32_t q = r[1u + o];
    *sc = (int32_t)(2u * ((r[9] >> (4u * o)) & 15u) + 1u);
    uint64_t g0 = grid[q & 511u], g1 = grid[(q >> 16) & 511u];
    return ck_sgn16((uint32_t)g0, (uint32_t)(g0 >> 32), (uint32_t)g1, (uint32_t)(g1 >> 32), sgn[(q >> 9) & 127u], sgn[q >> 25]);
}

/* IQ1_S (50): d, 32 grid bytes, 8 x (4 x 3 grid bits + 3 scale bits + 1 bit for the shift). See
 * more_types.cl for the shift. */
static inline void ck_ld_iq1s(const __global uint8_t *b, uint32_t h, uint32_t *r) {
    r[0] = ck_f(f16_to_f32(rd_u16(b)) * 0.125f);
    CK_LD4(r, 1, b + 2u + 16u * h);
    r[5] = mt_u32(b + 34u + 8u * h); r[6] = mt_u32(b + 38u + 8u * h);
}
static inline uint4_t ck_dec_iq1s(const uint32_t *r, uint32_t o, __local const uint32_t *grid, __local const uint64_t *sgn, int32_t *sc) {
    const uint32_t M = 0x0F0F0F0Fu;
    uint32_t q = r[1u + (o >> 1)] >> (16u * (o & 1u)), a = r[5u + (o >> 2)] >> (16u * ((o >> 1) & 1u));
    uint32_t h = a >> (6u * (o & 1u)), neg = (a >> 15) & 1u;
    *sc = (int32_t)(2u * ((a >> 12) & 7u) + 1u);
    uint32_t g0 = grid[(q & 255u) | ((h & 7u) << 8)], g1 = grid[((q >> 8) & 255u) | (((h >> 3) & 7u) << 8)];
    return (uint4_t)(mt_iq1_half(g0 & M, neg), mt_iq1_half((g0 >> 4) & M, neg), mt_iq1_half(g1 & M, neg), mt_iq1_half((g1 >> 4) & M, neg));
}

/* IQ4_XS (136): d, 8 x 2 high scale bits, 8 low scale nibbles, 128 bytes of 4 bits */
static inline void ck_ld_iq4xs(const __global uint8_t *b, uint32_t h, uint32_t *r) {
    r[0] = ck_f(f16_to_f32(rd_u16(b)));
    CK_LD4(r, 1, b + 8u + 64u * h); CK_LD4(r, 5, b + 24u + 64u * h); CK_LD4(r, 9, b + 40u + 64u * h); CK_LD4(r, 13, b + 56u + 64u * h);
    r[17] = rd_u16(b + 4u + 2u * h) | (((uint32_t)rd_u16(b + 2u) >> (8u * h)) << 16);
}
static inline uint4_t ck_dec_iq4xs(const uint32_t *r, uint32_t o, __local const uint32_t *grid, __local const uint64_t *sgn, int32_t *sc) {
    uint32_t i = o >> 1, sh = 4u * (o & 1u);
    *sc = (int32_t)(((r[17] >> (4u * i)) & 15u) | (((r[17] >> (16u + 2u * i)) & 3u) << 4)) - 32;
    return (uint4_t)(mt_iq4_look(r[1u + i * 4u] >> sh, grid), mt_iq4_look(r[2u + i * 4u] >> sh, grid),
                     mt_iq4_look(r[3u + i * 4u] >> sh, grid), mt_iq4_look(r[4u + i * 4u] >> sh, grid));
}

/* Weights o of both halves of a block, times their inputs */
#define CK_STEP(T, NACC, O) do { \
    int32_t _s; \
    uint4_t _w = ck_dec_##T(r, (O), l_grid, l_sgn, &_s); \
    uint4_t _p = (uint4_t)(swap16_u32(_w.x), swap16_u32(_w.y), swap16_u32(_w.z), swap16_u32(_w.w)); \
    int32_t _q = (int32_t)swap16_u32((uint32_t)_s); \
    int8_v _ca = wmma_ss_z(__builtin_bit_cast(int4_v, x[(O)]),      __builtin_bit_cast(int4_v, hi16 ? _p : _w)); \
    int8_v _cb = wmma_ss_z(__builtin_bit_cast(int4_v, x[(O) + 8u]), __builtin_bit_cast(int4_v, hi16 ? _w : _p)); \
    int32_t _sa = hi16 ? _q : _s, _sb = hi16 ? _s : _q; \
    _Pragma("unroll") \
    for (int _i = 0; _i < (NACC); _i++) { ia[_i] = mad_i24(_ca[_i], _sa, ia[_i]); ib[_i] = mad_i24(_cb[_i], _sb, ib[_i]); } \
    } while (0)

/* 64 weights of each half, which have one input scale */
#define CK_64(T, NACC, G) do { \
    int32_t ia[NACC], ib[NACC]; \
    _Pragma("unroll") \
    for (int _i = 0; _i < (NACC); _i++) ia[_i] = ib[_i] = 0; \
    CK_STEP(T, NACC, (G) * 4u + 0u); CK_STEP(T, NACC, (G) * 4u + 1u); \
    CK_STEP(T, NACC, (G) * 4u + 2u); CK_STEP(T, NACC, (G) * 4u + 3u); \
    float _d = ck_u(r[0]); \
    _Pragma("unroll") \
    for (int _i = 0; _i < (NACC); _i++) \
        a[_i] += _d * xs[(G)][_i] * (float)ia[_i] + _d * xs[2u + (G)][_i] * (float)ib[_i]; \
    } while (0)

#define DEFINE_CK(T, BYTES, REGS, NSGN, GRID_T, GRID_SRC, GRID_N, TAG, NACC, ROWS) \
__attribute__((reqd_work_group_size(256, 1, 1))) \
__kernel void dense_check_##TAG##_##T( \
    __global const uint8_t *W, __global const act_q8_64 *X_q8, __global float *Y, \
    uint32_t N, uint32_t K, uint32_t B) \
{ \
    uint32_t lid  = lid_x(), wave = __builtin_amdgcn_readfirstlane(lid >> 5), lane = lid & 31u; \
    uint32_t id16 = lane & 15u, hi16 = lane >> 4; \
    uint32_t w_r  = wave & 1u, wk = wave >> 1; \
    uint32_t row0 = wg_x() * (32u * (ROWS)) + w_r * 16u + id16; \
    uint32_t nb   = K >> 8, ng = K >> 6; \
    __local GRID_T l_grid[GRID_N]; \
    __local uint64_t l_sgn[NSGN]; \
    __local float  l_acc[8][ROWS][NACC][32]; \
    for (uint32_t i = lid; i < (uint32_t)(GRID_N); i += 256u) l_grid[i] = GRID_SRC[i]; \
    if (lid < (uint32_t)(NSGN)) l_sgn[lid] = ck_mask8((NSGN) == 128 ? fast_ksign_iq2xs(lid) : lid); \
    _Pragma("unroll") \
    for (uint32_t rs = 0; rs < (ROWS); rs++) _Pragma("unroll") for (int i = 0; i < (NACC); i++) l_acc[wave][rs][i][lane] = 0.0f; \
    wg_barrier(); \
    uint64_t stride = (uint64_t)nb * (uint64_t)(BYTES); \
    _Pragma("clang loop unroll(disable)") \
    for (uint32_t bi = wk; bi < nb; bi += 4u) { \
        uint4_t x[16]; float xm[4], xs[4][NACC]; \
        const __global act_q8_64 *ag = X_q8 + (uint64_t)(id16 < B ? id16 : 0u) * ng + bi * 4u; \
        _Pragma("unroll") \
        for (uint32_t g = 0; g < 4u; g++) { \
            const __global uint4_t *xp = (const __global uint4_t *)ag[g].qs; \
            _Pragma("unroll") \
            for (uint32_t c = 0; c < 4u; c++) x[g * 4u + c] = xp[c]; \
            xm[g] = ag[g].scale; \
            _Pragma("unroll") \
            for (int i = 0; i < (NACC); i++) { \
                float e = readlane_f32(xm[g], (uint32_t)(i * 2)), d = readlane_f32(xm[g], (uint32_t)(i * 2 + 1)); \
                xs[g][i] = hi16 ? d : e; \
            } \
        } \
        _Pragma("clang loop unroll(disable)") \
        for (uint32_t rs = 0; rs < (ROWS); rs++) { \
            uint32_t row = row0 + rs * 32u; \
            const __global uint8_t *blk = W + (uint64_t)(row < N ? row : 0u) * stride + (uint64_t)bi * (uint64_t)(BYTES); \
            uint32_t r[REGS]; float a[NACC]; \
            ck_ld_##T(blk, hi16, r); \
            _Pragma("unroll") \
            for (int i = 0; i < (NACC); i++) a[i] = l_acc[wave][rs][i][lane]; \
            CK_64(T, NACC, 0u); CK_64(T, NACC, 1u); \
            _Pragma("unroll") \
            for (int i = 0; i < (NACC); i++) l_acc[wave][rs][i][lane] = a[i]; \
        } \
    } \
    wg_barrier(); \
    if (wk != 0u) return; \
    for (uint32_t rs = 0; rs < (ROWS); rs++) { \
        uint32_t row = row0 + rs * 32u; \
        if (row < N) for (int i = 0; i < (NACC); i++) { \
            uint32_t t = hi16 + (uint32_t)(i * 2); \
            if (t < B) Y[(uint64_t)t * N + row] = l_acc[w_r][rs][i][lane] + l_acc[2u + w_r][rs][i][lane] \
                                                + l_acc[4u + w_r][rs][i][lane] + l_acc[6u + w_r][rs][i][lane]; \
        } \
    } \
}

/*            format  bytes regs signs  grid */
#define DEFINE_CK_ALL(T, BYTES, REGS, NSGN, GRID_T, GRID_SRC, GRID_N) \
    DEFINE_CK(T, BYTES, REGS, NSGN, GRID_T, GRID_SRC, GRID_N, b8, 4, 4) \
    DEFINE_CK(T, BYTES, REGS, NSGN, GRID_T, GRID_SRC, GRID_N, b16, 8, 2)
DEFINE_CK_ALL(iq2xxs, 66,  9, 128, uint64_t, iq2xxs_grid, 256)
DEFINE_CK_ALL(iq2s,   82, 11, 256, uint64_t, iq2s_grid,  1024)
DEFINE_CK_ALL(iq3xxs, 98, 13, 128, uint32_t, iq3xxs_grid, 256)
DEFINE_CK_ALL(iq3s,  110, 15, 256, uint32_t, iq3s_grid,   512)
DEFINE_CK_ALL(iq2xs, 74, 10, 128, uint64_t, iq2xs_grid,  512)
DEFINE_CK_ALL(iq1s,  50,  7,   1, uint32_t, iq1s_grid_gpu, 2048)
DEFINE_CK_ALL(iq4xs, 136, 18,  1, uint32_t, mt_iq4_grid,  16)
