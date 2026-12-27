/* Decoders for the IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S and Q4_K weight formats of ggml, for all models.
 * The block layouts and the grids follow ggml (see THIRD_PARTY_NOTICES.md).
 *
 * decode_T_32_lds unpacks 32 weights of a block of 256: group ib32 (0 to 7). The weights are
 * w8 (32 signed bytes) times *db_out. IQ2_S has two scales, one per 16 weights. l_grid is a copy
 * of the format's grid in local memory. */

/* 4 bytes of a grid and 4 sign bits -> 4 signed bytes. The grids have no zero byte, so the sum
 * never carries into the next byte. */
static inline uint32_t apply_sgn4_s8(uint32_t g4, uint32_t sgn4) {
    uint32_t ones = spread4_to_b01(sgn4);
    uint32_t m = ones * 0xFFu;
    return (g4 ^ m) + ones;
}

/* 7 sign bits -> 8, the last one from their parity. Same as the table ksigns_iq2xs of ggml. */
static inline uint8_t fast_ksign_iq2xs(uint32_t idx) {
    return (uint8_t)(idx | ((__builtin_popcount(idx) & 1u) << 7));
}

static inline float iq_block_d_std(__global const uint8_t *blk) {
    return f16_to_f32(rd_u16(blk));
}

static inline int32_t dot_s8_8(const uint32_t w8[8], uint4_t xa, uint4_t xb) {
    int32_t a = 0;
    a = sdot4_ss(w8[0], xa.x, a); a = sdot4_ss(w8[1], xa.y, a);
    a = sdot4_ss(w8[2], xa.z, a); a = sdot4_ss(w8[3], xa.w, a);
    a = sdot4_ss(w8[4], xb.x, a); a = sdot4_ss(w8[5], xb.y, a);
    a = sdot4_ss(w8[6], xb.z, a); a = sdot4_ss(w8[7], xb.w, a);
    return a;
}

static inline float dot_s8_8_2sc(const uint32_t w[8], float db0, float db1, uint4_t xa, uint4_t xb) {
    int32_t a0 = 0, a1 = 0;
    a0 = sdot4_ss(w[0], xa.x, a0); a0 = sdot4_ss(w[1], xa.y, a0);
    a0 = sdot4_ss(w[2], xa.z, a0); a0 = sdot4_ss(w[3], xa.w, a0);
    a1 = sdot4_ss(w[4], xb.x, a1); a1 = sdot4_ss(w[5], xb.y, a1);
    a1 = sdot4_ss(w[6], xb.z, a1); a1 = sdot4_ss(w[7], xb.w, a1);
    return db0 * (float)a0 + db1 * (float)a1;
}

static inline int32_t sum_q8_32(uint4_t x0, uint4_t x1) {
    int32_t s = 0;
    s = sdot4_us(0x01010101u, x0.x, s); s = sdot4_us(0x01010101u, x0.y, s);
    s = sdot4_us(0x01010101u, x0.z, s); s = sdot4_us(0x01010101u, x0.w, s);
    s = sdot4_us(0x01010101u, x1.x, s); s = sdot4_us(0x01010101u, x1.y, s);
    s = sdot4_us(0x01010101u, x1.z, s); s = sdot4_us(0x01010101u, x1.w, s);
    return s;
}

static inline void decode_iq2xxs_32_lds(__global const uint8_t *blk, uint32_t ib32, float d_super,
                                        __local const uint64_t *l_grid, uint32_t w8[8], float *db_out)
{
    __global const uint8_t *p = blk + 2u + ib32 * 8u;
    uint32_t a0 = rd_u32(p), a1 = rd_u32(p + 4u);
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

static inline void decode_iq2s_32_lds(__global const uint8_t *blk, uint32_t ib32, float d_super,
                                      __local const uint64_t *l_grid, uint32_t w8[8], float *db0_out, float *db1_out)
{
    __global const uint8_t *qs    = blk + 2u + ib32 * 4u;
    __global const uint8_t *signs = blk + 34u + ib32 * 4u;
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

static inline void decode_iq3xxs_32_lds(__global const uint8_t *blk, uint32_t ib32, float d_super,
                                        __local const uint32_t *l_grid, uint32_t w8[8], float *db_out)
{
    __global const uint8_t *qs = blk + 2u + ib32 * 8u;
    uint32_t aux = rd_u32(blk + 66u + ib32 * 4u);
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

static inline void decode_iq3s_32_lds(__global const uint8_t *blk, uint32_t ib32, float d_super,
                                      __local const uint32_t *l_grid, uint32_t w8[8], float *db_out)
{
    __global const uint8_t *qs    = blk + 2u + ib32 * 8u;
    uint8_t qh                    = blk[66u + ib32];
    __global const uint8_t *signs = blk + 74u + ib32 * 4u;
    uint8_t sc                    = blk[106u + (ib32 >> 1)];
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

/* Scales and offsets of the 64 weights gi (0 to 3) of a Q4_K block, from its first 16 bytes */
static inline void decode_q4k_dm(uint32_t hdr0, uint32_t s0, uint32_t s1, uint32_t s2, uint32_t gi,
                                 float *d1, float *m1, float *d2, float *m2)
{
    float d  = f16_to_f32((uint16_t)(hdr0 & 0xFFFFu));
    float dm = f16_to_f32((uint16_t)(hdr0 >> 16));
    uint32_t sc0, mm0, sc1, mm1;
    if (gi == 0u) {
        sc0 = s0 & 63u;         mm0 = s1 & 63u;
        sc1 = (s0 >> 8) & 63u;  mm1 = (s1 >> 8) & 63u;
    } else if (gi == 1u) {
        sc0 = (s0 >> 16) & 63u; mm0 = (s1 >> 16) & 63u;
        sc1 = (s0 >> 24) & 63u; mm1 = (s1 >> 24) & 63u;
    } else if (gi == 2u) {
        sc0 = (s2 & 0xFu)        | (((s0 >>  6) & 3u) << 4);
        mm0 = ((s2 >>  4) & 0xFu)| (((s1 >>  6) & 3u) << 4);
        sc1 = ((s2 >>  8) & 0xFu)| (((s0 >> 14) & 3u) << 4);
        mm1 = ((s2 >> 12) & 0xFu)| (((s1 >> 14) & 3u) << 4);
    } else {
        sc0 = ((s2 >> 16) & 0xFu)| (((s0 >> 22) & 3u) << 4);
        mm0 = ((s2 >> 20) & 0xFu)| (((s1 >> 22) & 3u) << 4);
        sc1 = ((s2 >> 24) & 0xFu)| (((s0 >> 30) & 3u) << 4);
        mm1 = ((s2 >> 28) & 0xFu)| (((s1 >> 30) & 3u) << 4);
    }
    *d1 = d * (float)sc0; *m1 = dm * (float)mm0;
    *d2 = d * (float)sc1; *m2 = dm * (float)mm1;
}
