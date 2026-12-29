/* dense_gemv_T, as in gemv_decode.cl, for more weight formats of ggml: IQ2_XS, Q2_K, Q2_0, IQ1_S,
 * IQ1_M, IQ4_XS, Q5_K and Q8_0.
 *
 * Two functions describe a format. Both work on 256 weights:
 *   hdr_T(blk, ib32, &d, &dm)                  scales of the 32-weight group ib32
 *   dec16_T(blk, ib32, part, grid, &sc, &mn)   16 signed weights of its half `part`
 * A weight is d * sc * w - dm * mn. */

static inline uint32_t mt_u32(__global const uint8_t *p) { return *(const __global u32_a2 *)p; }

static inline int32_t sum_q8_16(uint4_t x) {
    int32_t s = 0;
    s = sdot4_us(0x01010101u, x.x, s); s = sdot4_us(0x01010101u, x.y, s);
    s = sdot4_us(0x01010101u, x.z, s); s = sdot4_us(0x01010101u, x.w, s);
    return s;
}

static inline int32_t dot_s8_16(uint4_t w, uint4_t x) {
    int32_t a = 0;
    a = sdot4_ss(w.x, x.x, a); a = sdot4_ss(w.y, x.y, a);
    a = sdot4_ss(w.z, x.z, a); a = sdot4_ss(w.w, x.w, a);
    return a;
}

static __constant const uint32_t mt_no_grid[1] = { 0u };
static __constant const uint32_t mt_iq4_grid[16] = {
    0x81u, 0x98u, 0xADu, 0xBFu, 0xCFu, 0xDDu, 0xEAu, 0xF6u,
    0x01u, 0x0Du, 0x19u, 0x26u, 0x35u, 0x45u, 0x59u, 0x71u };

/* ---- IQ2_XS: 74 bytes. d, 32 x u16 (9-bit grid index + 7 signs), 8 scale bytes ---- */
static inline void hdr_iq2xs(__global const uint8_t *b, uint32_t ib, float *d, float *dm) {
    *d = f16_to_f32(rd_u16(b)) * 0.125f; *dm = 0.0f;
}
static inline uint4_t dec16_iq2xs(__global const uint8_t *b, uint32_t ib, uint32_t part,
                                  __local const uint64_t *grid, int32_t *sc, int32_t *mn) {
    uint32_t q = mt_u32(b + 2u + (ib * 2u + part) * 4u);
    uint64_t g0 = grid[q & 511u], g1 = grid[(q >> 16) & 511u];
    uint32_t s0 = fast_ksign_iq2xs((q >> 9) & 127u), s1 = fast_ksign_iq2xs(q >> 25);
    *sc = (int32_t)(2u * (((uint32_t)b[66u + ib] >> (4u * part)) & 15u) + 1u); *mn = 0;
    return (uint4_t)(apply_sgn4_s8((uint32_t)g0, s0 & 15u), apply_sgn4_s8((uint32_t)(g0 >> 32), s0 >> 4),
                     apply_sgn4_s8((uint32_t)g1, s1 & 15u), apply_sgn4_s8((uint32_t)(g1 >> 32), s1 >> 4));
}

/* ---- Q2_K: 84 bytes. 16 scale/min bytes, 64 bytes of 2-bit values, d, dmin ---- */
static inline void hdr_q2k(__global const uint8_t *b, uint32_t ib, float *d, float *dm) {
    uint32_t h = mt_u32(b + 80u);
    *d = f16_to_f32((uint16_t)(h & 0xFFFFu)); *dm = f16_to_f32((uint16_t)(h >> 16));
}
static inline uint4_t dec16_q2k(__global const uint8_t *b, uint32_t ib, uint32_t part,
                                __local const uint32_t *grid, int32_t *sc, int32_t *mn) {
    const uint32_t M = 0x03030303u;
    uint32_t s = b[ib * 2u + part], sh = (ib & 3u) * 2u;
    uint4_t q = rd_u4_u16(b + 16u + (ib >> 2) * 32u + part * 16u);
    *sc = (int32_t)(s & 15u); *mn = (int32_t)(s >> 4);
    return (uint4_t)((q.x >> sh) & M, (q.y >> sh) & M, (q.z >> sh) & M, (q.w >> sh) & M);
}

/* ---- Q2_0: 4 blocks of 18 bytes. d, 64 x 2 bits, value - 1 ---- */
static inline void hdr_q20(__global const uint8_t *b, uint32_t ib, float *d, float *dm) {
    *d = f16_to_f32(rd_u16(b + (ib >> 1) * 18u)); *dm = 0.0f;
}
static inline uint32_t mt_q20_spread(uint32_t v) {
    v = (v | (v << 12)) & 0x000F000Fu;
    v = (v | (v << 6)) & 0x03030303u;
    return (v + 0x7F7F7F7Fu) ^ 0x80808080u;
}
static inline uint4_t dec16_q20(__global const uint8_t *b, uint32_t ib, uint32_t part,
                                __local const uint32_t *grid, int32_t *sc, int32_t *mn) {
    uint32_t q = mt_u32(b + (ib >> 1) * 18u + 2u + (ib & 1u) * 8u + part * 4u);
    *sc = 1; *mn = 0;
    return (uint4_t)(mt_q20_spread(q & 0xFFu), mt_q20_spread((q >> 8) & 0xFFu),
                     mt_q20_spread((q >> 16) & 0xFFu), mt_q20_spread(q >> 24));
}

/* ---- IQ1: ternary grid plus a shift of +-1/8. Stored as 8 * grid +- 1, scale / 8 ---- */
static inline uint32_t mt_iq1_half(uint32_t nib, uint32_t neg) {
    return ((nib << 3) + (neg ? 0x77777777u : 0x79797979u)) ^ 0x80808080u;
}
static inline void hdr_iq1s(__global const uint8_t *b, uint32_t ib, float *d, float *dm) {
    *d = f16_to_f32(rd_u16(b)) * 0.125f; *dm = 0.0f;
}
static inline uint4_t dec16_iq1s(__global const uint8_t *b, uint32_t ib, uint32_t part,
                                 __local const uint32_t *grid, int32_t *sc, int32_t *mn) {
    const uint32_t M = 0x0F0F0F0Fu;
    uint32_t qh = rd_u16(b + 34u + ib * 2u), qs = rd_u16(b + 2u + ib * 4u + part * 2u);
    uint32_t h = qh >> (part * 6u), neg = qh >> 15;
    uint32_t g0 = grid[(qs & 0xFFu) | ((h & 7u) << 8)], g1 = grid[(qs >> 8) | (((h >> 3) & 7u) << 8)];
    *sc = (int32_t)(2u * ((qh >> 12) & 7u) + 1u); *mn = 0;
    return (uint4_t)(mt_iq1_half(g0 & M, neg), mt_iq1_half((g0 >> 4) & M, neg),
                     mt_iq1_half(g1 & M, neg), mt_iq1_half((g1 >> 4) & M, neg));
}
static inline void hdr_iq1m(__global const uint8_t *b, uint32_t ib, float *d, float *dm) {
    uint32_t a = mt_u32(b + 48u), c = mt_u32(b + 52u);
    uint32_t s0 = a & 0xFFFFu, s1 = a >> 16, s2 = c & 0xFFFFu, s3 = c >> 16;
    *d = f16_to_f32((uint16_t)((s0 >> 12) | ((s1 >> 8) & 0xF0u) | ((s2 >> 4) & 0xF00u) | (s3 & 0xF000u))) * 0.125f;
    *dm = 0.0f;
}
static inline uint4_t dec16_iq1m(__global const uint8_t *b, uint32_t ib, uint32_t part,
                                 __local const uint32_t *grid, int32_t *sc, int32_t *mn) {
    const uint32_t M = 0x0F0F0F0Fu;
    uint32_t qh = b[32u + ib * 2u + part], qs = rd_u16(b + ib * 4u + part * 2u);
    uint32_t s = rd_u16(b + 48u + (ib >> 1) * 2u);
    uint32_t g0 = grid[(qs & 0xFFu) | ((qh & 7u) << 8)], g1 = grid[(qs >> 8) | (((qh >> 4) & 7u) << 8)];
    uint32_t n0 = (qh >> 3) & 1u, n1 = (qh >> 7) & 1u;
    *sc = (int32_t)(2u * ((s >> (6u * (ib & 1u) + 3u * part)) & 7u) + 1u); *mn = 0;
    return (uint4_t)(mt_iq1_half(g0 & M, n0), mt_iq1_half((g0 >> 4) & M, n0),
                     mt_iq1_half(g1 & M, n1), mt_iq1_half((g1 >> 4) & M, n1));
}

/* ---- IQ4_XS: 136 bytes. d, 16 high scale bits, 4 low scale bytes, 128 bytes of 4 bits ---- */
static inline void hdr_iq4xs(__global const uint8_t *b, uint32_t ib, float *d, float *dm) {
    *d = f16_to_f32(rd_u16(b)); *dm = 0.0f;
}
static inline uint32_t mt_iq4_look(uint32_t q, __local const uint32_t *grid) {
    return grid[q & 15u] | (grid[(q >> 8) & 15u] << 8) | (grid[(q >> 16) & 15u] << 16) | (grid[(q >> 24) & 15u] << 24);
}
static inline uint4_t dec16_iq4xs(__global const uint8_t *b, uint32_t ib, uint32_t part,
                                  __local const uint32_t *grid, int32_t *sc, int32_t *mn) {
    uint32_t lo = ((uint32_t)b[4u + (ib >> 1)] >> (4u * (ib & 1u))) & 15u;
    uint32_t hi = ((uint32_t)rd_u16(b + 2u) >> (2u * ib)) & 3u, sh = part * 4u;
    uint4_t q = rd_u4_u16(b + 8u + ib * 16u);
    *sc = (int32_t)(lo | (hi << 4)) - 32; *mn = 0;
    return (uint4_t)(mt_iq4_look(q.x >> sh, grid), mt_iq4_look(q.y >> sh, grid),
                     mt_iq4_look(q.z >> sh, grid), mt_iq4_look(q.w >> sh, grid));
}

/* ---- Q5_K: 176 bytes. d, dmin, 12 bytes of scales and mins, 32 bytes of high bits, 128 bytes of 4 bits ---- */
static inline void hdr_q5k(__global const uint8_t *b, uint32_t ib, float *d, float *dm) {
    uint32_t h = mt_u32(b);
    *d = f16_to_f32((uint16_t)(h & 0xFFFFu)); *dm = f16_to_f32((uint16_t)(h >> 16));
}
static inline uint4_t dec16_q5k(__global const uint8_t *b, uint32_t ib, uint32_t part,
                                __local const uint32_t *grid, int32_t *sc, int32_t *mn) {
    const uint32_t M = 0x0F0F0F0Fu, H = 0x01010101u;
    uint32_t s = b[4u + (ib & 3u)], m = b[8u + (ib & 3u)], sh = (ib & 1u) * 4u;
    if (ib < 4u) { *sc = (int32_t)(s & 63u); *mn = (int32_t)(m & 63u); }
    else {
        uint32_t lo = b[12u + (ib & 3u)];
        *sc = (int32_t)((lo & 15u) | ((s >> 6) << 4)); *mn = (int32_t)((lo >> 4) | ((m >> 6) << 4));
    }
    uint4_t q = rd_u4_u16(b + 48u + (ib >> 1) * 32u + part * 16u), h = rd_u4_u16(b + 16u + part * 16u);
    return (uint4_t)(((q.x >> sh) & M) | (((h.x >> ib) & H) << 4), ((q.y >> sh) & M) | (((h.y >> ib) & H) << 4),
                     ((q.z >> sh) & M) | (((h.z >> ib) & H) << 4), ((q.w >> sh) & M) | (((h.w >> ib) & H) << 4));
}

/* ---- Q8_0: 8 blocks of 34 bytes ---- */
static inline void hdr_q80(__global const uint8_t *b, uint32_t ib, float *d, float *dm) {
    *d = f16_to_f32(rd_u16(b + ib * 34u)); *dm = 0.0f;
}
static inline uint4_t dec16_q80(__global const uint8_t *b, uint32_t ib, uint32_t part,
                                __local const uint32_t *grid, int32_t *sc, int32_t *mn) {
    *sc = 1; *mn = 0;
    return rd_u4_u16(b + ib * 34u + 2u + part * 16u);
}

/* Grid: (ceil(N / 8) * 256, 1, 1), groups of 256: 8 rows, one wave per row. sparse_thresh is not used. */
#define DEFINE_MT_GEMV(T, BYTES, HAS_MIN, GRID_T, GRID_SRC, GRID_N) \
__attribute__((reqd_work_group_size(256, 1, 1))) \
__kernel void dense_gemv_##T( \
    __global const uint8_t *W, __global const act_q8_64 *X, __global float *Y, \
    uint32_t N, uint32_t K, float sparse_thresh) \
{ \
    uint32_t lid = lid_x(), wave = lid >> 5, lane = lid & 31u; \
    uint32_t row = wg_x() * 8u + wave; \
    __local GRID_T l_grid[GRID_N]; \
    for (uint32_t i = lid; i < (uint32_t)(GRID_N); i += 256u) l_grid[i] = GRID_SRC[i]; \
    if ((GRID_N) > 1) wg_barrier(); \
    if (row >= N) return; \
    uint32_t ng = K >> 6; \
    uint64_t row_off = (uint64_t)row * (uint64_t)(K >> 8) * (uint64_t)(BYTES); \
    float acc = 0.0f; \
    _Pragma("clang loop unroll(disable)") \
    for (uint32_t g = lane; g < ng; g += 32u) { \
        const __global act_q8_64 *ag = X + g; \
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs; \
        const __global uint8_t *blk = W + row_off + (uint64_t)(g >> 2) * (uint64_t)(BYTES); \
        float sum = 0.0f; \
        _Pragma("unroll") \
        for (uint32_t h = 0; h < 2u; h++) { \
            uint32_t ib = (g & 3u) * 2u + h; \
            uint4_t xa = xp[h * 2u], xb = xp[h * 2u + 1u]; \
            float d, dm; int32_t s0, s1, m0, m1; \
            hdr_##T(blk, ib, &d, &dm); \
            uint4_t wa = dec16_##T(blk, ib, 0u, l_grid, &s0, &m0); \
            uint4_t wb = dec16_##T(blk, ib, 1u, l_grid, &s1, &m1); \
            sum += d * (float)(s0 * dot_s8_16(wa, xa) + s1 * dot_s8_16(wb, xb)); \
            if (HAS_MIN) sum -= dm * (float)(m0 * sum_q8_16(xa) + m1 * sum_q8_16(xb)); \
        } \
        acc += sum * ag->scale; \
    } \
    float s = wave32_sum(acc); \
    if (lane == 0u) Y[row] = s; \
}

DEFINE_MT_GEMV(iq2xs,  74, 0, uint64_t, iq2xs_grid,     512)
DEFINE_MT_GEMV(q2k,    84, 1, uint32_t, mt_no_grid,       1)
DEFINE_MT_GEMV(q20,    72, 0, uint32_t, mt_no_grid,       1)
DEFINE_MT_GEMV(iq1s,   50, 0, uint32_t, iq1s_grid_gpu, 2048)
DEFINE_MT_GEMV(iq1m,   56, 0, uint32_t, iq1s_grid_gpu, 2048)
DEFINE_MT_GEMV(iq4xs, 136, 0, uint32_t, mt_iq4_grid,     16)
DEFINE_MT_GEMV(q80,   272, 0, uint32_t, mt_no_grid,       1)
DEFINE_MT_GEMV(q5k,   176, 1, uint32_t, mt_no_grid,       1)
