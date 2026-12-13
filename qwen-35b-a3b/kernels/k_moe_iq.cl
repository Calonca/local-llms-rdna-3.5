/* Native IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, and IQ3_S MoE decoders and scalar/LDS kernels. */

/* ============================================================================
 * 9. Native v_dot4_i32_iu8 IQ1/IQ2/IQ3 MoE kernels
 *    Exact IQ lattice values (no re-quantization),
 *    specialized per quant type (low VGPRs -> high occupancy),
 *    dotting directly against L1/L2-cached act_q8_64 with v_dot4_i32_iu8
 * ============================================================================ */

/* LUT-free: Convert 4 unsigned non-zero IQ grid bytes [1..62] + 4-bit sign mask -> 4 packed signed int8
 * Because NO IQ grid table contains a zero byte, (g4 ^ m) + ones NEVER overflows/carries */
static inline uint32_t apply_sgn4_s8(uint32_t g4, uint32_t sgn4) {
    uint32_t ones = spread4_to_b01(sgn4);
    uint32_t m = ones * 0xFFu;
    return (g4 ^ m) + ones;
}

/* Dot 4 unsigned grid bytes (with 4-bit sign mask) against 4 signed int8 activations in ONE sdot4_ss */
static inline int32_t dot4_grid_sgn(uint32_t g4, uint32_t sgn4, uint32_t x4, int32_t acc) {
    return sdot4_ss(apply_sgn4_s8(g4, sgn4), x4, acc);
}

/* Specialized v_dot4 sub-block (32 weights = 8 uint32 x-words) for each IQ type */
static inline float dot_iq2xxs_sub32(__global const uint8_t *blk, uint32_t ib32, float d_super, const uint32_t *x8, float x_scale) {
    __global const uint8_t *p = blk + 2u + ib32 * 8u;
    uint32_t w0 = rd_u32(p);
    uint32_t w1 = rd_u32(p + 4u);
    float db = d_super * (0.5f + (float)(w1 >> 28)) * 0.25f * x_scale;
    int32_t acc = 0;
    #pragma unroll
    for (int l = 0; l < 4; l++) {
        uint64_t g = iq2xxs_grid[(w0 >> (8 * l)) & 0xFFu];
        uint8_t sgn = ksigns_iq2xs[(w1 >> (7 * l)) & 127u];
        acc = dot4_grid_sgn((uint32_t)g,         sgn & 15u, x8[2*l + 0], acc);
        acc = dot4_grid_sgn((uint32_t)(g >> 32), sgn >> 4,  x8[2*l + 1], acc);
    }
    return db * (float)acc;
}

static inline float dot_iq2xs_sub32(__global const uint8_t *blk, uint32_t ib32, float d_super, const uint32_t *x8, float x_scale) {
    __global const uint8_t *p = blk + 2u + ib32 * 8u;
    uint8_t sc = blk[66u + ib32];
    float db0 = d_super * (0.5f + (float)(sc & 0xFu)) * 0.25f * x_scale;
    float db1 = d_super * (0.5f + (float)(sc >> 4))   * 0.25f * x_scale;
    int32_t a0 = 0, a1 = 0;
    #pragma unroll
    for (int l = 0; l < 4; l++) {
        uint16_t q = rd_u16(p + l * 2);
        uint64_t g = iq2xs_grid[q & 511u];
        uint8_t sgn = ksigns_iq2xs[q >> 9];
        int32_t t = dot4_grid_sgn((uint32_t)g, sgn & 15u, x8[2*l + 0], 0);
        t = dot4_grid_sgn((uint32_t)(g >> 32), sgn >> 4,  x8[2*l + 1], t);
        if (l < 2) a0 += t; else a1 += t;
    }
    return db0 * (float)a0 + db1 * (float)a1;
}

static inline float dot_iq2s_sub32(__global const uint8_t *blk, uint32_t ib32, float d_super, const uint32_t *x8, float x_scale) {
    __global const uint8_t *qs    = blk + 2u + ib32 * 4u;
    __global const uint8_t *signs = blk + 34u + ib32 * 4u;
    uint8_t qh = blk[66u + ib32];
    uint8_t sc = blk[74u + ib32];
    float db0 = d_super * (0.5f + (float)(sc & 0xFu)) * 0.25f * x_scale;
    float db1 = d_super * (0.5f + (float)(sc >> 4))   * 0.25f * x_scale;
    int32_t a0 = 0, a1 = 0;
    #pragma unroll
    for (int l = 0; l < 4; l++) {
        uint32_t gidx = (uint32_t)qs[l] | (((uint32_t)qh << (8 - 2*l)) & 0x300u);
        uint64_t g = iq2s_grid[gidx];
        uint8_t sgn = signs[l];
        int32_t t = dot4_grid_sgn((uint32_t)g, sgn & 15u, x8[2*l + 0], 0);
        t = dot4_grid_sgn((uint32_t)(g >> 32), sgn >> 4,  x8[2*l + 1], t);
        if (l < 2) a0 += t; else a1 += t;
    }
    return db0 * (float)a0 + db1 * (float)a1;
}

static inline float dot_iq3xxs_sub32(__global const uint8_t *blk, uint32_t ib32, float d_super, const uint32_t *x8, float x_scale) {
    __global const uint8_t *qs = blk + 2u + ib32 * 8u;
    uint32_t aux = rd_u32(blk + 66u + ib32 * 4u);
    float db = d_super * (0.5f + (float)(aux >> 28)) * 0.5f * x_scale;
    int32_t acc = 0;
    #pragma unroll
    for (int l = 0; l < 4; l++) {
        uint8_t sgn = ksigns_iq2xs[(aux >> (7 * l)) & 127u];
        uint32_t g1 = iq3xxs_grid[qs[2*l + 0]];
        uint32_t g2 = iq3xxs_grid[qs[2*l + 1]];
        acc = dot4_grid_sgn(g1, sgn & 15u, x8[2*l + 0], acc);
        acc = dot4_grid_sgn(g2, sgn >> 4,  x8[2*l + 1], acc);
    }
    return db * (float)acc;
}

static inline float dot_iq3s_sub32(__global const uint8_t *blk, uint32_t ib32, float d_super, const uint32_t *x8, float x_scale) {
    __global const uint8_t *qs    = blk + 2u + ib32 * 8u;
    uint8_t qh                    = blk[66u + ib32];
    __global const uint8_t *signs = blk + 74u + ib32 * 4u;
    uint8_t sc                    = blk[106u + (ib32 >> 1)];
    float db = d_super * (float)(1 + 2 * ((ib32 & 1u) ? (sc >> 4) : (sc & 0xFu))) * x_scale;
    int32_t acc = 0;
    #pragma unroll
    for (int l = 0; l < 4; l++) {
        uint32_t g1 = iq3s_grid[(uint32_t)qs[2*l + 0] | (((uint32_t)qh << (8 - 2*l)) & 256u)];
        uint32_t g2 = iq3s_grid[(uint32_t)qs[2*l + 1] | (((uint32_t)qh << (7 - 2*l)) & 256u)];
        uint8_t sgn = signs[l];
        acc = dot4_grid_sgn(g1, sgn & 15u, x8[2*l + 0], acc);
        acc = dot4_grid_sgn(g2, sgn >> 4,  x8[2*l + 1], acc);
    }
    return db * (float)acc;
}

static inline float dot_iq1s_sub32(__global const uint8_t *blk, uint32_t ib32, float d_super, const uint32_t *x8, float x_scale) {
    __global const uint8_t *qs = blk + 2u + ib32 * 4u;
    uint16_t qh = rd_u16(blk + 34u + ib32 * 2u);
    float dl = d_super * (float)(2 * ((qh >> 12) & 7u) + 1) * x_scale;
    float delta = (qh & 0x8000u) ? -IQ1S_DELTA : IQ1S_DELTA;
    int32_t acc = 0, xsum = 0;
    #pragma unroll
    for (int l = 0; l < 4; l++) {
        uint32_t gidx = (uint32_t)qs[l] | ((((uint32_t)qh >> (3 * l)) & 7u) << 8);
        uint64_t g = iq1s_grid[gidx];
        acc = sdot4_ss((uint32_t)g,         x8[2*l + 0], acc);
        acc = sdot4_ss((uint32_t)(g >> 32), x8[2*l + 1], acc);
        xsum = sdot4_us(0x01010101u, x8[2*l + 0], xsum);
        xsum = sdot4_us(0x01010101u, x8[2*l + 1], xsum);
    }
    return dl * ((float)acc + delta * (float)xsum);
}

static inline float dot_iq1m_sub32(__global const uint8_t *blk, uint32_t ib32, float d_super, const uint32_t *x8, float x_scale) {
    __global const uint8_t *qs = blk + ib32 * 4u;
    __global const uint8_t *qh = blk + 32u + ib32 * 2u;
    uint16_t sc_w = rd_u16(blk + 48u + (ib32 >> 1) * 2u);
    uint32_t sh = 6u * (ib32 & 1u);
    float dl1 = d_super * (float)(2 * ((sc_w >> (sh + 0u)) & 7u) + 1) * x_scale;
    float dl2 = d_super * (float)(2 * ((sc_w >> (sh + 3u)) & 7u) + 1) * x_scale;
    uint32_t idxs[4] = {
        (uint32_t)qs[0] | (((uint32_t)qh[0] << 8) & 0x700u),
        (uint32_t)qs[1] | (((uint32_t)qh[0] << 4) & 0x700u),
        (uint32_t)qs[2] | (((uint32_t)qh[1] << 8) & 0x700u),
        (uint32_t)qs[3] | (((uint32_t)qh[1] << 4) & 0x700u)
    };
    float dels[4] = {
        (qh[0] & 0x08u) ? -IQ1S_DELTA : IQ1S_DELTA,
        (qh[0] & 0x80u) ? -IQ1S_DELTA : IQ1S_DELTA,
        (qh[1] & 0x08u) ? -IQ1S_DELTA : IQ1S_DELTA,
        (qh[1] & 0x80u) ? -IQ1S_DELTA : IQ1S_DELTA
    };
    float s0 = 0.0f, s1 = 0.0f;
    #pragma unroll
    for (int l = 0; l < 4; l++) {
        uint64_t g = iq1s_grid[idxs[l]];
        int32_t a = sdot4_ss((uint32_t)g, x8[2*l + 0], 0);
        a = sdot4_ss((uint32_t)(g >> 32), x8[2*l + 1], a);
        int32_t xs = sdot4_us(0x01010101u, x8[2*l + 0], 0);
        xs = sdot4_us(0x01010101u, x8[2*l + 1], xs);
        float val = (float)a + dels[l] * (float)xs;
        if (l < 2) s0 += val; else s1 += val;
    }
    return dl1 * s0 + dl2 * s1;
}

static inline float iq_block_d_iq1m(__global const uint8_t *blk) {
    uint16_t s0 = rd_u16(blk + 48u), s1 = rd_u16(blk + 50u);
    uint16_t s2 = rd_u16(blk + 52u), s3 = rd_u16(blk + 54u);
    uint16_t u  = (s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u);
    return f16_to_f32(u);
}
static inline float iq_block_d_std(__global const uint8_t *blk) {
    return f16_to_f32(rd_u16(blk));
}

static inline int32_t dot_s8_8_loc(const uint32_t w[8], uint4_t xa, uint4_t xb) {
    int32_t acc = 0;
    acc = sdot4_ss(w[0], xa.x, acc); acc = sdot4_ss(w[1], xa.y, acc);
    acc = sdot4_ss(w[2], xa.z, acc); acc = sdot4_ss(w[3], xa.w, acc);
    acc = sdot4_ss(w[4], xb.x, acc); acc = sdot4_ss(w[5], xb.y, acc);
    acc = sdot4_ss(w[6], xb.z, acc); acc = sdot4_ss(w[7], xb.w, acc);
    return acc;
}

static inline float dot_s8_8_2sc(const uint32_t w[8], float db0, float db1, uint4_t xa, uint4_t xb) {
    int32_t a0 = 0, a1 = 0;
    a0 = sdot4_ss(w[0], xa.x, a0); a0 = sdot4_ss(w[1], xa.y, a0);
    a0 = sdot4_ss(w[2], xa.z, a0); a0 = sdot4_ss(w[3], xa.w, a0);
    a1 = sdot4_ss(w[4], xb.x, a1); a1 = sdot4_ss(w[5], xb.y, a1);
    a1 = sdot4_ss(w[6], xb.z, a1); a1 = sdot4_ss(w[7], xb.w, a1);
    return db0 * (float)a0 + db1 * (float)a1;
}

/* 1-cycle zero-memory parity sign mask (exact bit-for-bit match to ksigns_iq2xs[0..127]) */
static inline uint8_t fast_ksign_iq2xs(uint32_t idx) {
    return (uint8_t)(idx | ((__builtin_popcount(idx) & 1u) << 7));
}

/* 32-weight sub-block decoders using LDS-resident IQ LUTs + 1-cycle popcnt signs (avoids VMEM LUT thrashing) */
static inline void decode_iq2xs_32_lds(__global const uint8_t *blk, uint32_t ib32, float d_super,
                                       __local const uint64_t *l_grid, uint32_t w8[8], float *db0_out, float *db1_out)
{
    __global const uint8_t *p = blk + 2u + ib32 * 8u;
    uint8_t sc = blk[66u + ib32];
    *db0_out = d_super * (0.5f + (float)(sc & 0xFu)) * 0.25f;
    *db1_out = d_super * (0.5f + (float)(sc >> 4))   * 0.25f;
    #pragma unroll
    for (int l = 0; l < 4; l++) {
        uint16_t q  = rd_u16(p + l * 2);
        uint64_t g  = l_grid[q & 511u];
        uint8_t sgn = fast_ksign_iq2xs(q >> 9);
        w8[2 * l + 0] = apply_sgn4_s8((uint32_t)g,         sgn & 15u);
        w8[2 * l + 1] = apply_sgn4_s8((uint32_t)(g >> 32), sgn >> 4);
    }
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

/* Keep non-LDS versions for indirect/WMMA callers */
static inline void decode_iq2xs_32(__global const uint8_t *blk, uint32_t ib32, float d_super,
                                   uint32_t w8[8], float *db0_out, float *db1_out)
{
    __global const uint8_t *p = blk + 2u + ib32 * 8u;
    uint8_t sc = blk[66u + ib32];
    *db0_out = d_super * (0.5f + (float)(sc & 0xFu)) * 0.25f;
    *db1_out = d_super * (0.5f + (float)(sc >> 4))   * 0.25f;
    #pragma unroll
    for (int l = 0; l < 4; l++) {
        uint16_t q  = rd_u16(p + l * 2);
        uint64_t g  = iq2xs_grid[q & 511u];
        uint8_t sgn = fast_ksign_iq2xs(q >> 9);
        w8[2 * l + 0] = apply_sgn4_s8((uint32_t)g,         sgn & 15u);
        w8[2 * l + 1] = apply_sgn4_s8((uint32_t)(g >> 32), sgn >> 4);
    }
}

static inline void decode_iq2s_32(__global const uint8_t *blk, uint32_t ib32, float d_super,
                                  uint32_t w8[8], float *db0_out, float *db1_out)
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
        uint64_t g    = iq2s_grid[gidx];
        uint8_t sgn   = signs[l];
        w8[2 * l + 0] = apply_sgn4_s8((uint32_t)g,         sgn & 15u);
        w8[2 * l + 1] = apply_sgn4_s8((uint32_t)(g >> 32), sgn >> 4);
    }
}

static inline void decode_iq3xxs_32(__global const uint8_t *blk, uint32_t ib32, float d_super,
                                    uint32_t w8[8], float *db_out)
{
    __global const uint8_t *qs = blk + 2u + ib32 * 8u;
    uint32_t aux = rd_u32(blk + 66u + ib32 * 4u);
    *db_out = d_super * (0.5f + (float)(aux >> 28)) * 0.5f;
    #pragma unroll
    for (int l = 0; l < 4; l++) {
        uint8_t  sgn = fast_ksign_iq2xs((aux >> (7 * l)) & 127u);
        uint32_t g1  = iq3xxs_grid[qs[2 * l + 0]];
        uint32_t g2  = iq3xxs_grid[qs[2 * l + 1]];
        w8[2 * l + 0] = apply_sgn4_s8(g1, sgn & 15u);
        w8[2 * l + 1] = apply_sgn4_s8(g2, sgn >> 4);
    }
}

static inline void decode_iq3s_32(__global const uint8_t *blk, uint32_t ib32, float d_super,
                                  uint32_t w8[8], float *db_out)
{
    __global const uint8_t *qs    = blk + 2u + ib32 * 8u;
    uint8_t qh                    = blk[66u + ib32];
    __global const uint8_t *signs = blk + 74u + ib32 * 4u;
    uint8_t sc                    = blk[106u + (ib32 >> 1)];
    *db_out = d_super * (float)(1 + 2 * ((ib32 & 1u) ? (sc >> 4) : (sc & 0xFu)));
    #pragma unroll
    for (int l = 0; l < 4; l++) {
        uint32_t g1  = iq3s_grid[(uint32_t)qs[2 * l + 0] | (((uint32_t)qh << (8 - 2 * l)) & 256u)];
        uint32_t g2  = iq3s_grid[(uint32_t)qs[2 * l + 1] | (((uint32_t)qh << (7 - 2 * l)) & 256u)];
        uint8_t  sgn = signs[l];
        w8[2 * l + 0] = apply_sgn4_s8(g1, sgn & 15u);
        w8[2 * l + 1] = apply_sgn4_s8(g2, sgn >> 4);
    }
}

/* Fused 64-row/WG MoE GU->Q8 + 256-row/WG MoE DN with LDS-cached IQ LUT + 8-token LDS tiling (1-scale: IQ3_XXS, IQ3_S) */
#define DEFINE_MOE_IQ_FUSED_1SC(SUFFIX, BLK_BYTES, DEC_FN, GRID_T, GRID_SRC, GRID_N) \
__kernel void moe_gu_##SUFFIX( \
    __global const uint8_t   *W_gate, \
    __global const uint8_t   *W_up, \
    __global const act_q8_64 *X_q8, \
    __global const uint32_t  *n_uniq_ptr, \
    __global const uint32_t  *uniq_exp_id, \
    __global const uint32_t  *uniq_tok_cnt, \
    __global const uint32_t  *uniq_exp_off, \
    __global const uint32_t  *uniq_tok_idx, \
    __global const uint32_t  *uniq_tok_slot, \
    __global act_q8_64       *moe_hid_q8) \
{ \
    uint32_t u = wg_y(); \
    if (u >= n_uniq_ptr[0]) return; \
    uint32_t lid = lid_x(), wave = lid >> 5, lane = lid & 31u, grp = wg_x(); \
    uint32_t exp_id = uniq_exp_id[u], cnt = uniq_tok_cnt[u], exp_off = uniq_exp_off[u]; \
    uint32_t bi = lane >> 2, ib0 = (lane & 3u) * 2u; \
    __local GRID_T  l_grid[GRID_N]; \
    __local float   l_xs[8][32]; \
    __local uint4_t l_xq[8][4][32]; \
    __local float   l_out[8][64]; \
    for (uint32_t gi = lid; gi < (GRID_N); gi += 256u) l_grid[gi] = (GRID_SRC)[gi]; \
    if (cnt == 1u) { \
        wg_barrier(); \
        uint32_t tok = uniq_tok_idx[exp_off], slot = uniq_tok_slot[exp_off]; \
        const __global act_q8_64 *ag = X_q8 + (uint64_t)tok * 32u + lane; \
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs; \
        uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3]; \
        float xs = ag->scale; \
        _Pragma("clang loop unroll(disable)") \
        for (uint32_t r = 0; r < 8u; r++) { \
            uint32_t row = grp * 64u + r * 8u + wave; \
            uint64_t off = ((uint64_t)exp_id * 512u + row) * ((uint64_t)(BLK_BYTES) * 8u) + (uint64_t)bi * (BLK_BYTES); \
            uint32_t w8[8]; float db0, db1; \
            float dg = iq_block_d_std(W_gate + off); \
            DEC_FN(W_gate + off, ib0,      dg, l_grid, w8, &db0); int32_t ag0 = dot_s8_8_loc(w8, x0, x1); \
            DEC_FN(W_gate + off, ib0 + 1u, dg, l_grid, w8, &db1); int32_t ag1 = dot_s8_8_loc(w8, x2, x3); \
            float sg = wave32_sum((db0 * (float)ag0 + db1 * (float)ag1) * xs); \
            float du = iq_block_d_std(W_up + off); \
            DEC_FN(W_up + off, ib0,      du, l_grid, w8, &db0); int32_t au0 = dot_s8_8_loc(w8, x0, x1); \
            DEC_FN(W_up + off, ib0 + 1u, du, l_grid, w8, &db1); int32_t au1 = dot_s8_8_loc(w8, x2, x3); \
            float su = wave32_sum((db0 * (float)au0 + db1 * (float)au1) * xs); \
            if (lane == 0u) l_out[0][r * 8u + wave] = fast_silu(sg) * su; \
        } \
        wg_barrier(); \
        if (wave == 0u) quant_l64_to_act_q8(l_out[0], moe_hid_q8 + (uint64_t)slot * 8u + grp, lane); \
        return; \
    } \
    for (uint32_t c0 = 0; c0 < cnt; c0 += 8u) { \
        uint32_t cn = (cnt - c0 < 8u) ? (cnt - c0) : 8u; \
        if (wave < cn) { \
            uint32_t tok = uniq_tok_idx[exp_off + c0 + wave]; \
            const __global act_q8_64 *ag = X_q8 + (uint64_t)tok * 32u + lane; \
            l_xs[wave][lane]    = ag->scale; \
            l_xq[wave][0][lane] = *((const __global uint4_t *)&ag->qs[0]); \
            l_xq[wave][1][lane] = *((const __global uint4_t *)&ag->qs[4]); \
            l_xq[wave][2][lane] = *((const __global uint4_t *)&ag->qs[8]); \
            l_xq[wave][3][lane] = *((const __global uint4_t *)&ag->qs[12]); \
        } \
        wg_barrier(); \
        _Pragma("clang loop unroll(disable)") \
        for (uint32_t r = 0; r < 8u; r++) { \
            uint32_t row = grp * 64u + r * 8u + wave; \
            uint64_t off = ((uint64_t)exp_id * 512u + row) * ((uint64_t)(BLK_BYTES) * 8u) + (uint64_t)bi * (BLK_BYTES); \
            uint32_t w8[8]; float db; float p_arr[8]; \
            float dg = iq_block_d_std(W_gate + off); \
            DEC_FN(W_gate + off, ib0, dg, l_grid, w8, &db); \
            for (uint32_t ci = 0; ci < cn; ci++) p_arr[ci] = db * (float)dot_s8_8_loc(w8, l_xq[ci][0][lane], l_xq[ci][1][lane]); \
            DEC_FN(W_gate + off, ib0 + 1u, dg, l_grid, w8, &db); \
            for (uint32_t ci = 0; ci < cn; ci++) { \
                float sg = wave32_sum((p_arr[ci] + db * (float)dot_s8_8_loc(w8, l_xq[ci][2][lane], l_xq[ci][3][lane])) * l_xs[ci][lane]); \
                if (lane == 0u) l_out[ci][r * 8u + wave] = fast_silu(sg); \
            } \
            float du = iq_block_d_std(W_up + off); \
            DEC_FN(W_up + off, ib0, du, l_grid, w8, &db); \
            for (uint32_t ci = 0; ci < cn; ci++) p_arr[ci] = db * (float)dot_s8_8_loc(w8, l_xq[ci][0][lane], l_xq[ci][1][lane]); \
            DEC_FN(W_up + off, ib0 + 1u, du, l_grid, w8, &db); \
            for (uint32_t ci = 0; ci < cn; ci++) { \
                float su = wave32_sum((p_arr[ci] + db * (float)dot_s8_8_loc(w8, l_xq[ci][2][lane], l_xq[ci][3][lane])) * l_xs[ci][lane]); \
                if (lane == 0u) l_out[ci][r * 8u + wave] *= su; \
            } \
        } \
        wg_barrier(); \
        if (wave < cn) { \
            uint32_t slot = uniq_tok_slot[exp_off + c0 + wave]; \
            quant_l64_to_act_q8(l_out[wave], moe_hid_q8 + (uint64_t)slot * 8u + grp, lane); \
        } \
        if (c0 + 8u < cnt) wg_barrier(); \
    } \
} \
__kernel void moe_dn_##SUFFIX( \
    __global const uint8_t   *W_down, \
    __global const act_q8_64 *moe_hid_q8, \
    __global const uint32_t  *n_uniq_ptr, \
    __global const uint32_t  *uniq_exp_id, \
    __global const uint32_t  *uniq_tok_cnt, \
    __global const uint32_t  *uniq_exp_off, \
    __global const uint32_t  *uniq_tok_slot, \
    __global const float     *uniq_tok_w, \
    __global float           *moe_part) \
{ \
    uint32_t u = wg_y(); \
    if (u >= n_uniq_ptr[0]) return; \
    uint32_t lid = lid_x(), row_in_w = lid >> 3, slane = lid & 7u, grp = wg_x(); \
    uint32_t exp_id = uniq_exp_id[u], cnt = uniq_tok_cnt[u], exp_off = uniq_exp_off[u]; \
    uint32_t bi = slane >> 2, ib0 = (slane & 3u) * 2u; \
    __local GRID_T   l_grid[GRID_N]; \
    __local float    l_xs[8][8]; \
    __local uint4_t  l_xq[8][4][8]; \
    __local uint32_t l_slot[8]; \
    __local float    l_rw[8]; \
    for (uint32_t gi = lid; gi < (GRID_N); gi += 256u) l_grid[gi] = (GRID_SRC)[gi]; \
    if (cnt == 1u) { \
        wg_barrier(); \
        uint32_t slot = uniq_tok_slot[exp_off]; float rw = uniq_tok_w[exp_off]; \
        const __global act_q8_64 *ag = moe_hid_q8 + (uint64_t)slot * 8u + slane; \
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs; \
        uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3]; \
        float xs = ag->scale; \
        _Pragma("clang loop unroll(disable)") \
        for (uint32_t r = 0; r < 8u; r++) { \
            uint32_t row = grp * 256u + r * 32u + row_in_w; \
            __global const uint8_t *bd = W_down + ((uint64_t)exp_id * 2048u + row) * ((uint64_t)(BLK_BYTES) * 2u) + (uint64_t)bi * (BLK_BYTES); \
            uint32_t w8[8]; float db0, db1; \
            float ds = iq_block_d_std(bd); \
            DEC_FN(bd, ib0,      ds, l_grid, w8, &db0); int32_t a0 = dot_s8_8_loc(w8, x0, x1); \
            DEC_FN(bd, ib0 + 1u, ds, l_grid, w8, &db1); int32_t a1 = dot_s8_8_loc(w8, x2, x3); \
            float s = wave_sub_sum((db0 * (float)a0 + db1 * (float)a1) * xs, 8u); \
            if (slane == 0u) moe_part[(uint64_t)slot * 2048u + row] = s * rw; \
        } \
        return; \
    } \
    for (uint32_t c0 = 0; c0 < cnt; c0 += 8u) { \
        uint32_t cn = (cnt - c0 < 8u) ? (cnt - c0) : 8u; \
        if (lid < cn * 8u) { \
            uint32_t ci = lid >> 3, g = lid & 7u; \
            uint32_t slot = uniq_tok_slot[exp_off + c0 + ci]; \
            if (g == 0u) { l_slot[ci] = slot; l_rw[ci] = uniq_tok_w[exp_off + c0 + ci]; } \
            const __global act_q8_64 *ag = moe_hid_q8 + (uint64_t)slot * 8u + g; \
            l_xs[ci][g]    = ag->scale; \
            l_xq[ci][0][g] = *((const __global uint4_t *)&ag->qs[0]); \
            l_xq[ci][1][g] = *((const __global uint4_t *)&ag->qs[4]); \
            l_xq[ci][2][g] = *((const __global uint4_t *)&ag->qs[8]); \
            l_xq[ci][3][g] = *((const __global uint4_t *)&ag->qs[12]); \
        } \
        wg_barrier(); \
        _Pragma("clang loop unroll(disable)") \
        for (uint32_t r = 0; r < 8u; r++) { \
            uint32_t row = grp * 256u + r * 32u + row_in_w; \
            __global const uint8_t *bd = W_down + ((uint64_t)exp_id * 2048u + row) * ((uint64_t)(BLK_BYTES) * 2u) + (uint64_t)bi * (BLK_BYTES); \
            uint32_t w8[8]; float db; float p_arr[8]; \
            float ds = iq_block_d_std(bd); \
            DEC_FN(bd, ib0, ds, l_grid, w8, &db); \
            for (uint32_t ci = 0; ci < cn; ci++) p_arr[ci] = db * (float)dot_s8_8_loc(w8, l_xq[ci][0][slane], l_xq[ci][1][slane]); \
            DEC_FN(bd, ib0 + 1u, ds, l_grid, w8, &db); \
            for (uint32_t ci = 0; ci < cn; ci++) { \
                float s = wave_sub_sum((p_arr[ci] + db * (float)dot_s8_8_loc(w8, l_xq[ci][2][slane], l_xq[ci][3][slane])) * l_xs[ci][slane], 8u); \
                if (slane == 0u) moe_part[(uint64_t)l_slot[ci] * 2048u + row] = s * l_rw[ci]; \
            } \
        } \
        if (c0 + 8u < cnt) wg_barrier(); \
    } \
}

/* Fused 64-row/WG MoE GU->Q8 + 256-row/WG MoE DN with LDS-cached IQ LUT + 8-token LDS tiling (2-scale: IQ2_XS, IQ2_S) */
#define DEFINE_MOE_IQ_FUSED_2SC(SUFFIX, BLK_BYTES, DEC_FN, GRID_T, GRID_SRC, GRID_N) \
__kernel void moe_gu_##SUFFIX( \
    __global const uint8_t   *W_gate, \
    __global const uint8_t   *W_up, \
    __global const act_q8_64 *X_q8, \
    __global const uint32_t  *n_uniq_ptr, \
    __global const uint32_t  *uniq_exp_id, \
    __global const uint32_t  *uniq_tok_cnt, \
    __global const uint32_t  *uniq_exp_off, \
    __global const uint32_t  *uniq_tok_idx, \
    __global const uint32_t  *uniq_tok_slot, \
    __global act_q8_64       *moe_hid_q8) \
{ \
    uint32_t u = wg_y(); \
    if (u >= n_uniq_ptr[0]) return; \
    uint32_t lid = lid_x(), wave = lid >> 5, lane = lid & 31u, grp = wg_x(); \
    uint32_t exp_id = uniq_exp_id[u], cnt = uniq_tok_cnt[u], exp_off = uniq_exp_off[u]; \
    uint32_t bi = lane >> 2, ib0 = (lane & 3u) * 2u; \
    __local GRID_T  l_grid[GRID_N]; \
    __local float   l_xs[8][32]; \
    __local uint4_t l_xq[8][4][32]; \
    __local float   l_out[8][64]; \
    for (uint32_t gi = lid; gi < (GRID_N); gi += 256u) l_grid[gi] = (GRID_SRC)[gi]; \
    if (cnt == 1u) { \
        wg_barrier(); \
        uint32_t tok = uniq_tok_idx[exp_off], slot = uniq_tok_slot[exp_off]; \
        const __global act_q8_64 *ag = X_q8 + (uint64_t)tok * 32u + lane; \
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs; \
        uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3]; \
        float xs = ag->scale; \
        _Pragma("clang loop unroll(disable)") \
        for (uint32_t r = 0; r < 8u; r++) { \
            uint32_t row = grp * 64u + r * 8u + wave; \
            uint64_t off = ((uint64_t)exp_id * 512u + row) * ((uint64_t)(BLK_BYTES) * 8u) + (uint64_t)bi * (BLK_BYTES); \
            uint32_t w8[8]; float d0, d1; \
            float dg = iq_block_d_std(W_gate + off); \
            DEC_FN(W_gate + off, ib0,      dg, l_grid, w8, &d0, &d1); float fg = dot_s8_8_2sc(w8, d0, d1, x0, x1); \
            DEC_FN(W_gate + off, ib0 + 1u, dg, l_grid, w8, &d0, &d1); fg += dot_s8_8_2sc(w8, d0, d1, x2, x3); \
            float sg = wave32_sum(fg * xs); \
            float du = iq_block_d_std(W_up + off); \
            DEC_FN(W_up + off, ib0,      du, l_grid, w8, &d0, &d1); float fu = dot_s8_8_2sc(w8, d0, d1, x0, x1); \
            DEC_FN(W_up + off, ib0 + 1u, du, l_grid, w8, &d0, &d1); fu += dot_s8_8_2sc(w8, d0, d1, x2, x3); \
            float su = wave32_sum(fu * xs); \
            if (lane == 0u) l_out[0][r * 8u + wave] = fast_silu(sg) * su; \
        } \
        wg_barrier(); \
        if (wave == 0u) quant_l64_to_act_q8(l_out[0], moe_hid_q8 + (uint64_t)slot * 8u + grp, lane); \
        return; \
    } \
    for (uint32_t c0 = 0; c0 < cnt; c0 += 8u) { \
        uint32_t cn = (cnt - c0 < 8u) ? (cnt - c0) : 8u; \
        if (wave < cn) { \
            uint32_t tok = uniq_tok_idx[exp_off + c0 + wave]; \
            const __global act_q8_64 *ag = X_q8 + (uint64_t)tok * 32u + lane; \
            l_xs[wave][lane]    = ag->scale; \
            l_xq[wave][0][lane] = *((const __global uint4_t *)&ag->qs[0]); \
            l_xq[wave][1][lane] = *((const __global uint4_t *)&ag->qs[4]); \
            l_xq[wave][2][lane] = *((const __global uint4_t *)&ag->qs[8]); \
            l_xq[wave][3][lane] = *((const __global uint4_t *)&ag->qs[12]); \
        } \
        wg_barrier(); \
        _Pragma("clang loop unroll(disable)") \
        for (uint32_t r = 0; r < 8u; r++) { \
            uint32_t row = grp * 64u + r * 8u + wave; \
            uint64_t off = ((uint64_t)exp_id * 512u + row) * ((uint64_t)(BLK_BYTES) * 8u) + (uint64_t)bi * (BLK_BYTES); \
            uint32_t w8[8]; float d0, d1; float p_arr[8]; \
            float dg = iq_block_d_std(W_gate + off); \
            DEC_FN(W_gate + off, ib0, dg, l_grid, w8, &d0, &d1); \
            for (uint32_t ci = 0; ci < cn; ci++) p_arr[ci] = dot_s8_8_2sc(w8, d0, d1, l_xq[ci][0][lane], l_xq[ci][1][lane]); \
            DEC_FN(W_gate + off, ib0 + 1u, dg, l_grid, w8, &d0, &d1); \
            for (uint32_t ci = 0; ci < cn; ci++) { \
                float sg = wave32_sum((p_arr[ci] + dot_s8_8_2sc(w8, d0, d1, l_xq[ci][2][lane], l_xq[ci][3][lane])) * l_xs[ci][lane]); \
                if (lane == 0u) l_out[ci][r * 8u + wave] = fast_silu(sg); \
            } \
            float du = iq_block_d_std(W_up + off); \
            DEC_FN(W_up + off, ib0, du, l_grid, w8, &d0, &d1); \
            for (uint32_t ci = 0; ci < cn; ci++) p_arr[ci] = dot_s8_8_2sc(w8, d0, d1, l_xq[ci][0][lane], l_xq[ci][1][lane]); \
            DEC_FN(W_up + off, ib0 + 1u, du, l_grid, w8, &d0, &d1); \
            for (uint32_t ci = 0; ci < cn; ci++) { \
                float su = wave32_sum((p_arr[ci] + dot_s8_8_2sc(w8, d0, d1, l_xq[ci][2][lane], l_xq[ci][3][lane])) * l_xs[ci][lane]); \
                if (lane == 0u) l_out[ci][r * 8u + wave] *= su; \
            } \
        } \
        wg_barrier(); \
        if (wave < cn) { \
            uint32_t slot = uniq_tok_slot[exp_off + c0 + wave]; \
            quant_l64_to_act_q8(l_out[wave], moe_hid_q8 + (uint64_t)slot * 8u + grp, lane); \
        } \
        if (c0 + 8u < cnt) wg_barrier(); \
    } \
} \
__kernel void moe_dn_##SUFFIX( \
    __global const uint8_t   *W_down, \
    __global const act_q8_64 *moe_hid_q8, \
    __global const uint32_t  *n_uniq_ptr, \
    __global const uint32_t  *uniq_exp_id, \
    __global const uint32_t  *uniq_tok_cnt, \
    __global const uint32_t  *uniq_exp_off, \
    __global const uint32_t  *uniq_tok_slot, \
    __global const float     *uniq_tok_w, \
    __global float           *moe_part) \
{ \
    uint32_t u = wg_y(); \
    if (u >= n_uniq_ptr[0]) return; \
    uint32_t lid = lid_x(), row_in_w = lid >> 3, slane = lid & 7u, grp = wg_x(); \
    uint32_t exp_id = uniq_exp_id[u], cnt = uniq_tok_cnt[u], exp_off = uniq_exp_off[u]; \
    uint32_t bi = slane >> 2, ib0 = (slane & 3u) * 2u; \
    __local GRID_T   l_grid[GRID_N]; \
    __local float    l_xs[8][8]; \
    __local uint4_t  l_xq[8][4][8]; \
    __local uint32_t l_slot[8]; \
    __local float    l_rw[8]; \
    for (uint32_t gi = lid; gi < (GRID_N); gi += 256u) l_grid[gi] = (GRID_SRC)[gi]; \
    if (cnt == 1u) { \
        wg_barrier(); \
        uint32_t slot = uniq_tok_slot[exp_off]; float rw = uniq_tok_w[exp_off]; \
        const __global act_q8_64 *ag = moe_hid_q8 + (uint64_t)slot * 8u + slane; \
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs; \
        uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3]; \
        float xs = ag->scale; \
        _Pragma("clang loop unroll(disable)") \
        for (uint32_t r = 0; r < 8u; r++) { \
            uint32_t row = grp * 256u + r * 32u + row_in_w; \
            __global const uint8_t *bd = W_down + ((uint64_t)exp_id * 2048u + row) * ((uint64_t)(BLK_BYTES) * 2u) + (uint64_t)bi * (BLK_BYTES); \
            uint32_t w8[8]; float d0, d1; \
            float ds = iq_block_d_std(bd); \
            DEC_FN(bd, ib0,      ds, l_grid, w8, &d0, &d1); float f = dot_s8_8_2sc(w8, d0, d1, x0, x1); \
            DEC_FN(bd, ib0 + 1u, ds, l_grid, w8, &d0, &d1); f += dot_s8_8_2sc(w8, d0, d1, x2, x3); \
            float s = wave_sub_sum(f * xs, 8u); \
            if (slane == 0u) moe_part[(uint64_t)slot * 2048u + row] = s * rw; \
        } \
        return; \
    } \
    for (uint32_t c0 = 0; c0 < cnt; c0 += 8u) { \
        uint32_t cn = (cnt - c0 < 8u) ? (cnt - c0) : 8u; \
        if (lid < cn * 8u) { \
            uint32_t ci = lid >> 3, g = lid & 7u; \
            uint32_t slot = uniq_tok_slot[exp_off + c0 + ci]; \
            if (g == 0u) { l_slot[ci] = slot; l_rw[ci] = uniq_tok_w[exp_off + c0 + ci]; } \
            const __global act_q8_64 *ag = moe_hid_q8 + (uint64_t)slot * 8u + g; \
            l_xs[ci][g]    = ag->scale; \
            l_xq[ci][0][g] = *((const __global uint4_t *)&ag->qs[0]); \
            l_xq[ci][1][g] = *((const __global uint4_t *)&ag->qs[4]); \
            l_xq[ci][2][g] = *((const __global uint4_t *)&ag->qs[8]); \
            l_xq[ci][3][g] = *((const __global uint4_t *)&ag->qs[12]); \
        } \
        wg_barrier(); \
        _Pragma("clang loop unroll(disable)") \
        for (uint32_t r = 0; r < 8u; r++) { \
            uint32_t row = grp * 256u + r * 32u + row_in_w; \
            __global const uint8_t *bd = W_down + ((uint64_t)exp_id * 2048u + row) * ((uint64_t)(BLK_BYTES) * 2u) + (uint64_t)bi * (BLK_BYTES); \
            uint32_t w8[8]; float d0, d1; float p_arr[8]; \
            float ds = iq_block_d_std(bd); \
            DEC_FN(bd, ib0, ds, l_grid, w8, &d0, &d1); \
            for (uint32_t ci = 0; ci < cn; ci++) p_arr[ci] = dot_s8_8_2sc(w8, d0, d1, l_xq[ci][0][slane], l_xq[ci][1][slane]); \
            DEC_FN(bd, ib0 + 1u, ds, l_grid, w8, &d0, &d1); \
            for (uint32_t ci = 0; ci < cn; ci++) { \
                float s = wave_sub_sum((p_arr[ci] + dot_s8_8_2sc(w8, d0, d1, l_xq[ci][2][slane], l_xq[ci][3][slane])) * l_xs[ci][slane], 8u); \
                if (slane == 0u) moe_part[(uint64_t)l_slot[ci] * 2048u + row] = s * l_rw[ci]; \
            } \
        } \
        if (c0 + 8u < cnt) wg_barrier(); \
    } \
}

DEFINE_MOE_IQ_FUSED_2SC(iq2xs,  74,  decode_iq2xs_32_lds,  uint64_t, iq2xs_grid,  512)
DEFINE_MOE_IQ_FUSED_2SC(iq2s,   82,  decode_iq2s_32_lds,   uint64_t, iq2s_grid,  1024)
DEFINE_MOE_IQ_FUSED_1SC(iq3xxs, 98,  decode_iq3xxs_32_lds, uint32_t, iq3xxs_grid, 256)
DEFINE_MOE_IQ_FUSED_1SC(iq3s,   110, decode_iq3s_32_lds,   uint32_t, iq3s_grid,   512)

/* LOW-VGPR STREAMING IQ1_S (<= 56 VGPRs, hoisted x-sums) */
static inline int32_t sum_q8_32(uint4_t x0, uint4_t x1) {
    int32_t s = 0;
    s = sdot4_us(0x01010101u, x0.x, s); s = sdot4_us(0x01010101u, x0.y, s);
    s = sdot4_us(0x01010101u, x0.z, s); s = sdot4_us(0x01010101u, x0.w, s);
    s = sdot4_us(0x01010101u, x1.x, s); s = sdot4_us(0x01010101u, x1.y, s);
    s = sdot4_us(0x01010101u, x1.z, s); s = sdot4_us(0x01010101u, x1.w, s);
    return s;
}

static inline float dot_iq1s_64_stream(__global const uint8_t *blk, uint32_t ib0, float d_super,
                                       uint4_t x0, uint4_t x1, uint4_t x2, uint4_t x3,
                                       float s0f, float s1f, float xs)
{
    __global const uint8_t *qs0 = blk + 2u + ib0 * 4u;
    uint16_t qh0 = rd_u16(blk + 34u + ib0 * 2u);
    float dl0  = d_super * (float)(2 * ((qh0 >> 12) & 7u) + 1);
    float del0 = (qh0 & 0x8000u) ? -IQ1S_DELTA : IQ1S_DELTA;
    int32_t a0 = 0;
    {
        uint64_t g = iq1s_grid[(uint32_t)qs0[0] | (((uint32_t)qh0 & 7u) << 8)];
        a0 = sdot4_ss((uint32_t)g, x0.x, a0); a0 = sdot4_ss((uint32_t)(g >> 32), x0.y, a0);
        g = iq1s_grid[(uint32_t)qs0[1] | ((((uint32_t)qh0 >> 3) & 7u) << 8)];
        a0 = sdot4_ss((uint32_t)g, x0.z, a0); a0 = sdot4_ss((uint32_t)(g >> 32), x0.w, a0);
        g = iq1s_grid[(uint32_t)qs0[2] | ((((uint32_t)qh0 >> 6) & 7u) << 8)];
        a0 = sdot4_ss((uint32_t)g, x1.x, a0); a0 = sdot4_ss((uint32_t)(g >> 32), x1.y, a0);
        g = iq1s_grid[(uint32_t)qs0[3] | ((((uint32_t)qh0 >> 9) & 7u) << 8)];
        a0 = sdot4_ss((uint32_t)g, x1.z, a0); a0 = sdot4_ss((uint32_t)(g >> 32), x1.w, a0);
    }
    __global const uint8_t *qs1 = blk + 2u + (ib0 + 1u) * 4u;
    uint16_t qh1 = rd_u16(blk + 34u + (ib0 + 1u) * 2u);
    float dl1  = d_super * (float)(2 * ((qh1 >> 12) & 7u) + 1);
    float del1 = (qh1 & 0x8000u) ? -IQ1S_DELTA : IQ1S_DELTA;
    int32_t a1 = 0;
    {
        uint64_t g = iq1s_grid[(uint32_t)qs1[0] | (((uint32_t)qh1 & 7u) << 8)];
        a1 = sdot4_ss((uint32_t)g, x2.x, a1); a1 = sdot4_ss((uint32_t)(g >> 32), x2.y, a1);
        g = iq1s_grid[(uint32_t)qs1[1] | ((((uint32_t)qh1 >> 3) & 7u) << 8)];
        a1 = sdot4_ss((uint32_t)g, x2.z, a1); a1 = sdot4_ss((uint32_t)(g >> 32), x2.w, a1);
        g = iq1s_grid[(uint32_t)qs1[2] | ((((uint32_t)qh1 >> 6) & 7u) << 8)];
        a1 = sdot4_ss((uint32_t)g, x3.x, a1); a1 = sdot4_ss((uint32_t)(g >> 32), x3.y, a1);
        g = iq1s_grid[(uint32_t)qs1[3] | ((((uint32_t)qh1 >> 9) & 7u) << 8)];
        a1 = sdot4_ss((uint32_t)g, x3.z, a1); a1 = sdot4_ss((uint32_t)(g >> 32), x3.w, a1);
    }
    return (dl0 * ((float)a0 + del0 * s0f) + dl1 * ((float)a1 + del1 * s1f)) * xs;
}

static inline void decode_iq1s_32(__global const uint8_t *blk, uint32_t ib32, float d_super,
                                  uint32_t w8[8], float *dl_out, float *del_out)
{
    __global const uint8_t *qs = blk + 2u + ib32 * 4u;
    uint16_t qh = rd_u16(blk + 34u + ib32 * 2u);
    *dl_out  = d_super * (float)(2 * ((qh >> 12) & 7u) + 1);
    *del_out = (qh & 0x8000u) ? -IQ1S_DELTA : IQ1S_DELTA;
    #pragma unroll
    for (int l = 0; l < 4; l++) {
        uint64_t g = iq1s_grid[(uint32_t)qs[l] | ((((uint32_t)qh >> (3 * l)) & 7u) << 8)];
        w8[2*l + 0] = (uint32_t)g;
        w8[2*l + 1] = (uint32_t)(g >> 32);
    }
}

static inline int32_t dot_s8_8(const uint32_t w8[8], uint4_t xa, uint4_t xb) {
    int32_t a = 0;
    a = sdot4_ss(w8[0], xa.x, a); a = sdot4_ss(w8[1], xa.y, a);
    a = sdot4_ss(w8[2], xa.z, a); a = sdot4_ss(w8[3], xa.w, a);
    a = sdot4_ss(w8[4], xb.x, a); a = sdot4_ss(w8[5], xb.y, a);
    a = sdot4_ss(w8[6], xb.z, a); a = sdot4_ss(w8[7], xb.w, a);
    return a;
}

/* 64-row/WG FUSED LOW-VGPR IQ1_S MoE Gate+Up+SiLU -> DIRECT act_q8_64 */
__kernel void moe_gu_iq1s(
    __global const uint8_t   *W_gate,
    __global const uint8_t   *W_up,
    __global const act_q8_64 *X_q8,
    __global const uint32_t  *n_uniq_ptr,
    __global const uint32_t  *uniq_exp_id,
    __global const uint32_t  *uniq_tok_cnt,
    __global const uint32_t  *uniq_exp_off,
    __global const uint32_t  *uniq_tok_idx,
    __global const uint32_t  *uniq_tok_slot,
    __global act_q8_64       *moe_hid_q8)
{
    uint32_t u = wg_y();
    if (u >= n_uniq_ptr[0]) return;
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    uint32_t grp  = wg_x();
    uint32_t exp_id  = uniq_exp_id[u];
    uint32_t cnt     = uniq_tok_cnt[u];
    uint32_t exp_off = uniq_exp_off[u];
    uint32_t bi     = lane >> 2;
    uint32_t ib0    = (lane & 3u) * 2u;

    __local float   l_xs[8][32];
    __local float2_t l_s01[8][32];
    __local uint4_t l_xq[8][4][32];
    __local float   l_out[8][64];

    if (cnt == 1u) {
        uint32_t tok  = uniq_tok_idx[exp_off];
        uint32_t slot = uniq_tok_slot[exp_off];
        const __global act_q8_64 *ag = X_q8 + (uint64_t)tok * 32u + lane;
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
        uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float xs = ag->scale;
        float s0f = (float)sum_q8_32(x0, x1);
        float s1f = (float)sum_q8_32(x2, x3);
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 8u; r++) {
            uint32_t row = grp * 64u + r * 8u + wave;
            uint64_t off = ((uint64_t)exp_id * 512u + row) * (50u * 8u) + (uint64_t)bi * 50u;
            float sg = wave32_sum(dot_iq1s_64_stream(W_gate + off, ib0, iq_block_d_std(W_gate + off), x0, x1, x2, x3, s0f, s1f, xs));
            float su = wave32_sum(dot_iq1s_64_stream(W_up   + off, ib0, iq_block_d_std(W_up   + off), x0, x1, x2, x3, s0f, s1f, xs));
            if (lane == 0u) l_out[0][r * 8u + wave] = fast_silu(sg) * su;
        }
        wg_barrier();
        if (wave == 0u) quant_l64_to_act_q8(l_out[0], moe_hid_q8 + (uint64_t)slot * 8u + grp, lane);
        return;
    }

    for (uint32_t c0 = 0; c0 < cnt; c0 += 8u) {
        uint32_t cn = (cnt - c0 < 8u) ? (cnt - c0) : 8u;
        if (wave < cn) {
            uint32_t tok = uniq_tok_idx[exp_off + c0 + wave];
            const __global act_q8_64 *ag = X_q8 + (uint64_t)tok * 32u + lane;
            uint4_t x0 = *((const __global uint4_t *)&ag->qs[0]);
            uint4_t x1 = *((const __global uint4_t *)&ag->qs[4]);
            uint4_t x2 = *((const __global uint4_t *)&ag->qs[8]);
            uint4_t x3 = *((const __global uint4_t *)&ag->qs[12]);
            l_xs[wave][lane] = ag->scale;
            l_s01[wave][lane] = (float2_t)((float)sum_q8_32(x0, x1), (float)sum_q8_32(x2, x3));
            l_xq[wave][0][lane] = x0; l_xq[wave][1][lane] = x1;
            l_xq[wave][2][lane] = x2; l_xq[wave][3][lane] = x3;
        }
        wg_barrier();
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 8u; r++) {
            uint32_t row = grp * 64u + r * 8u + wave;
            uint64_t off = ((uint64_t)exp_id * 512u + row) * (50u * 8u) + (uint64_t)bi * 50u;
            uint32_t w8[8]; float dl, del;
            float sg_arr[8];
            float dg_sup = iq_block_d_std(W_gate + off);
            decode_iq1s_32(W_gate + off, ib0, dg_sup, w8, &dl, &del);
            for (uint32_t ci = 0; ci < cn; ci++) {
                int32_t a0 = dot_s8_8(w8, l_xq[ci][0][lane], l_xq[ci][1][lane]);
                sg_arr[ci] = dl * ((float)a0 + del * l_s01[ci][lane].x);
            }
            decode_iq1s_32(W_gate + off, ib0 + 1u, dg_sup, w8, &dl, &del);
            for (uint32_t ci = 0; ci < cn; ci++) {
                int32_t a1 = dot_s8_8(w8, l_xq[ci][2][lane], l_xq[ci][3][lane]);
                sg_arr[ci] = wave32_sum((sg_arr[ci] + dl * ((float)a1 + del * l_s01[ci][lane].y)) * l_xs[ci][lane]);
            }
            float su_arr[8];
            float du_sup = iq_block_d_std(W_up + off);
            decode_iq1s_32(W_up + off, ib0, du_sup, w8, &dl, &del);
            for (uint32_t ci = 0; ci < cn; ci++) {
                int32_t a0 = dot_s8_8(w8, l_xq[ci][0][lane], l_xq[ci][1][lane]);
                su_arr[ci] = dl * ((float)a0 + del * l_s01[ci][lane].x);
            }
            decode_iq1s_32(W_up + off, ib0 + 1u, du_sup, w8, &dl, &del);
            for (uint32_t ci = 0; ci < cn; ci++) {
                int32_t a1 = dot_s8_8(w8, l_xq[ci][2][lane], l_xq[ci][3][lane]);
                float su = wave32_sum((su_arr[ci] + dl * ((float)a1 + del * l_s01[ci][lane].y)) * l_xs[ci][lane]);
                if (lane == 0u) l_out[ci][r * 8u + wave] = fast_silu(sg_arr[ci]) * su;
            }
        }
        wg_barrier();
        if (wave < cn) {
            uint32_t slot = uniq_tok_slot[exp_off + c0 + wave];
            quant_l64_to_act_q8(l_out[wave], moe_hid_q8 + (uint64_t)slot * 8u + grp, lane);
        }
        if (c0 + 8u < cnt) wg_barrier();
    }
}

/* 256-row/WG LOW-VGPR IQ1_S MoE Down */
__kernel void moe_dn_iq1s(
    __global const uint8_t   *W_down,
    __global const act_q8_64 *moe_hid_q8,
    __global const uint32_t  *n_uniq_ptr,
    __global const uint32_t  *uniq_exp_id,
    __global const uint32_t  *uniq_tok_cnt,
    __global const uint32_t  *uniq_exp_off,
    __global const uint32_t  *uniq_tok_slot,
    __global const float     *uniq_tok_w,
    __global float           *moe_part)
{
    uint32_t u = wg_y();
    if (u >= n_uniq_ptr[0]) return;
    uint32_t lid      = lid_x();
    uint32_t row_in_w = lid >> 3;
    uint32_t slane    = lid & 7u;
    uint32_t grp      = wg_x();
    uint32_t exp_id  = uniq_exp_id[u];
    uint32_t cnt     = uniq_tok_cnt[u];
    uint32_t exp_off = uniq_exp_off[u];
    uint32_t bi     = slane >> 2;
    uint32_t ib0    = (slane & 3u) * 2u;

    if (cnt == 1u) {
        uint32_t slot = uniq_tok_slot[exp_off];
        float    rw   = uniq_tok_w[exp_off];
        const __global act_q8_64 *ag = moe_hid_q8 + (uint64_t)slot * 8u + slane;
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
        uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float xs = ag->scale;
        float s0f = (float)sum_q8_32(x0, x1);
        float s1f = (float)sum_q8_32(x2, x3);
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 8u; r++) {
            uint32_t row = grp * 256u + r * 32u + row_in_w;
            __global const uint8_t *bd = W_down + ((uint64_t)exp_id * 2048u + row) * (50u * 2u) + (uint64_t)bi * 50u;
            float s = wave_sub_sum(dot_iq1s_64_stream(bd, ib0, iq_block_d_std(bd), x0, x1, x2, x3, s0f, s1f, xs), 8u);
            if (slane == 0u) moe_part[(uint64_t)slot * 2048u + row] = s * rw;
        }
        return;
    }

    __local float    l_xs[8][8];
    __local float2_t l_s01[8][8];
    __local uint4_t  l_xq[8][4][8];
    __local uint32_t l_slot[8];
    __local float    l_rw[8];
    for (uint32_t c0 = 0; c0 < cnt; c0 += 8u) {
        uint32_t cn = (cnt - c0 < 8u) ? (cnt - c0) : 8u;
        if (lid < cn * 8u) {
            uint32_t ci = lid >> 3, g = lid & 7u;
            uint32_t slot = uniq_tok_slot[exp_off + c0 + ci];
            if (g == 0u) { l_slot[ci] = slot; l_rw[ci] = uniq_tok_w[exp_off + c0 + ci]; }
            const __global act_q8_64 *ag = moe_hid_q8 + (uint64_t)slot * 8u + g;
            uint4_t x0 = *((const __global uint4_t *)&ag->qs[0]);
            uint4_t x1 = *((const __global uint4_t *)&ag->qs[4]);
            uint4_t x2 = *((const __global uint4_t *)&ag->qs[8]);
            uint4_t x3 = *((const __global uint4_t *)&ag->qs[12]);
            l_xs[ci][g]  = ag->scale;
            l_s01[ci][g] = (float2_t)((float)sum_q8_32(x0, x1), (float)sum_q8_32(x2, x3));
            l_xq[ci][0][g] = x0; l_xq[ci][1][g] = x1;
            l_xq[ci][2][g] = x2; l_xq[ci][3][g] = x3;
        }
        wg_barrier();
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 8u; r++) {
            uint32_t row = grp * 256u + r * 32u + row_in_w;
            __global const uint8_t *bd = W_down + ((uint64_t)exp_id * 2048u + row) * (50u * 2u) + (uint64_t)bi * 50u;
            uint32_t w8[8]; float dl, del;
            float p_arr[8];
            float ds = iq_block_d_std(bd);
            decode_iq1s_32(bd, ib0, ds, w8, &dl, &del);
            for (uint32_t ci = 0; ci < cn; ci++) {
                int32_t a0 = dot_s8_8(w8, l_xq[ci][0][slane], l_xq[ci][1][slane]);
                p_arr[ci] = dl * ((float)a0 + del * l_s01[ci][slane].x);
            }
            decode_iq1s_32(bd, ib0 + 1u, ds, w8, &dl, &del);
            for (uint32_t ci = 0; ci < cn; ci++) {
                int32_t a1 = dot_s8_8(w8, l_xq[ci][2][slane], l_xq[ci][3][slane]);
                float s = wave_sub_sum((p_arr[ci] + dl * ((float)a1 + del * l_s01[ci][slane].y)) * l_xs[ci][slane], 8u);
                if (slane == 0u) moe_part[(uint64_t)l_slot[ci] * 2048u + row] = s * l_rw[ci];
            }
        }
        if (c0 + 8u < cnt) wg_barrier();
    }
}

/* LOW-VGPR STREAMING IQ1_M (<= 58 VGPRs) */
static inline float dot_iq1m_32_stream(__global const uint8_t *blk, uint32_t ib32, float d_super,
                                       uint4_t xa, uint4_t xb)
{
    __global const uint8_t *qs = blk + ib32 * 4u;
    __global const uint8_t *qh = blk + 32u + ib32 * 2u;
    uint16_t sc_w = rd_u16(blk + 48u + (ib32 >> 1) * 2u);
    uint32_t sh = 6u * (ib32 & 1u);
    float dl0 = d_super * (float)(2 * ((sc_w >> (sh + 0u)) & 7u) + 1);
    float dl1 = d_super * (float)(2 * ((sc_w >> (sh + 3u)) & 7u) + 1);

    float tot = 0.0f;
    {
        uint64_t g0 = iq1s_grid[(uint32_t)qs[0] | (((uint32_t)qh[0] << 8) & 0x700u)];
        int32_t a0 = sdot4_ss((uint32_t)g0, xa.x, 0); a0 = sdot4_ss((uint32_t)(g0 >> 32), xa.y, a0);
        int32_t s0 = sdot4_us(0x01010101u, xa.x, 0);  s0 = sdot4_us(0x01010101u, xa.y, s0);
        float d0 = (qh[0] & 0x08u) ? -IQ1S_DELTA : IQ1S_DELTA;

        uint64_t g1 = iq1s_grid[(uint32_t)qs[1] | (((uint32_t)qh[0] << 4) & 0x700u)];
        int32_t a1 = sdot4_ss((uint32_t)g1, xa.z, 0); a1 = sdot4_ss((uint32_t)(g1 >> 32), xa.w, a1);
        int32_t s1 = sdot4_us(0x01010101u, xa.z, 0);  s1 = sdot4_us(0x01010101u, xa.w, s1);
        float d1 = (qh[0] & 0x80u) ? -IQ1S_DELTA : IQ1S_DELTA;
        tot += dl0 * (((float)a0 + d0 * (float)s0) + ((float)a1 + d1 * (float)s1));
    }
    {
        uint64_t g2 = iq1s_grid[(uint32_t)qs[2] | (((uint32_t)qh[1] << 8) & 0x700u)];
        int32_t a2 = sdot4_ss((uint32_t)g2, xb.x, 0); a2 = sdot4_ss((uint32_t)(g2 >> 32), xb.y, a2);
        int32_t s2 = sdot4_us(0x01010101u, xb.x, 0);  s2 = sdot4_us(0x01010101u, xb.y, s2);
        float d2 = (qh[1] & 0x08u) ? -IQ1S_DELTA : IQ1S_DELTA;

        uint64_t g3 = iq1s_grid[(uint32_t)qs[3] | (((uint32_t)qh[1] << 4) & 0x700u)];
        int32_t a3 = sdot4_ss((uint32_t)g3, xb.z, 0); a3 = sdot4_ss((uint32_t)(g3 >> 32), xb.w, a3);
        int32_t s3 = sdot4_us(0x01010101u, xb.z, 0);  s3 = sdot4_us(0x01010101u, xb.w, s3);
        float d3 = (qh[1] & 0x80u) ? -IQ1S_DELTA : IQ1S_DELTA;
        tot += dl1 * (((float)a2 + d2 * (float)s2) + ((float)a3 + d3 * (float)s3));
    }
    return tot;
}

static inline float dot_iq1m_64_stream(__global const uint8_t *blk, uint32_t ib0, float d_super,
                                       uint4_t x0, uint4_t x1, uint4_t x2, uint4_t x3, float xs)
{
    return (dot_iq1m_32_stream(blk, ib0, d_super, x0, x1) +
            dot_iq1m_32_stream(blk, ib0 + 1u, d_super, x2, x3)) * xs;
}

static inline void decode_iq1m_32(__global const uint8_t *blk, uint32_t ib32, float d_super,
                                  uint32_t w8[8], float *dl0_out, float *dl1_out, uint32_t *dm_out)
{
    __global const uint8_t *qs = blk + ib32 * 4u;
    __global const uint8_t *qh = blk + 32u + ib32 * 2u;
    uint16_t sc_w = rd_u16(blk + 48u + (ib32 >> 1) * 2u);
    uint32_t sh = 6u * (ib32 & 1u);
    *dl0_out = d_super * (float)(2 * ((sc_w >> (sh + 0u)) & 7u) + 1);
    *dl1_out = d_super * (float)(2 * ((sc_w >> (sh + 3u)) & 7u) + 1);
    uint32_t dm = 0u;
    if (qh[0] & 0x08u) dm |= 1u;
    if (qh[0] & 0x80u) dm |= 2u;
    if (qh[1] & 0x08u) dm |= 4u;
    if (qh[1] & 0x80u) dm |= 8u;
    *dm_out = dm;
    uint32_t idxs[4] = {
        (uint32_t)qs[0] | (((uint32_t)qh[0] << 8) & 0x700u),
        (uint32_t)qs[1] | (((uint32_t)qh[0] << 4) & 0x700u),
        (uint32_t)qs[2] | (((uint32_t)qh[1] << 8) & 0x700u),
        (uint32_t)qs[3] | (((uint32_t)qh[1] << 4) & 0x700u)
    };
    #pragma unroll
    for (int l = 0; l < 4; l++) {
        uint64_t g = iq1s_grid[idxs[l]];
        w8[2*l + 0] = (uint32_t)g;
        w8[2*l + 1] = (uint32_t)(g >> 32);
    }
}

static inline float dot_iq1m_32_hoisted(const uint32_t w8[8], float dl0, float dl1, uint32_t dm,
                                        uint4_t xa, uint4_t xb)
{
    int32_t a0 = sdot4_ss(w8[0], xa.x, 0); a0 = sdot4_ss(w8[1], xa.y, a0);
    int32_t s0 = sdot4_us(0x01010101u, xa.x, 0); s0 = sdot4_us(0x01010101u, xa.y, s0);
    float d0 = (dm & 1u) ? -IQ1S_DELTA : IQ1S_DELTA;
    int32_t a1 = sdot4_ss(w8[2], xa.z, 0); a1 = sdot4_ss(w8[3], xa.w, a1);
    int32_t s1 = sdot4_us(0x01010101u, xa.z, 0); s1 = sdot4_us(0x01010101u, xa.w, s1);
    float d1 = (dm & 2u) ? -IQ1S_DELTA : IQ1S_DELTA;

    int32_t a2 = sdot4_ss(w8[4], xb.x, 0); a2 = sdot4_ss(w8[5], xb.y, a2);
    int32_t s2 = sdot4_us(0x01010101u, xb.x, 0); s2 = sdot4_us(0x01010101u, xb.y, s2);
    float d2 = (dm & 4u) ? -IQ1S_DELTA : IQ1S_DELTA;
    int32_t a3 = sdot4_ss(w8[6], xb.z, 0); a3 = sdot4_ss(w8[7], xb.w, a3);
    int32_t s3 = sdot4_us(0x01010101u, xb.z, 0); s3 = sdot4_us(0x01010101u, xb.w, s3);
    float d3 = (dm & 8u) ? -IQ1S_DELTA : IQ1S_DELTA;

    return dl0 * (((float)a0 + d0 * (float)s0) + ((float)a1 + d1 * (float)s1)) +
           dl1 * (((float)a2 + d2 * (float)s2) + ((float)a3 + d3 * (float)s3));
}

/* 64-row/WG FUSED LOW-VGPR IQ1_M MoE Gate+Up+SiLU -> DIRECT act_q8_64 */
__kernel void moe_gu_iq1m(
    __global const uint8_t   *W_gate,
    __global const uint8_t   *W_up,
    __global const act_q8_64 *X_q8,
    __global const uint32_t  *n_uniq_ptr,
    __global const uint32_t  *uniq_exp_id,
    __global const uint32_t  *uniq_tok_cnt,
    __global const uint32_t  *uniq_exp_off,
    __global const uint32_t  *uniq_tok_idx,
    __global const uint32_t  *uniq_tok_slot,
    __global act_q8_64       *moe_hid_q8)
{
    uint32_t u = wg_y();
    if (u >= n_uniq_ptr[0]) return;
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    uint32_t grp  = wg_x();
    uint32_t exp_id  = uniq_exp_id[u];
    uint32_t cnt     = uniq_tok_cnt[u];
    uint32_t exp_off = uniq_exp_off[u];
    uint32_t bi     = lane >> 2;
    uint32_t ib0    = (lane & 3u) * 2u;

    __local float   l_xs[4][32];
    __local uint4_t l_xq[4][4][32];
    __local float   l_out[4][64];

    if (cnt == 1u) {
        uint32_t tok  = uniq_tok_idx[exp_off];
        uint32_t slot = uniq_tok_slot[exp_off];
        const __global act_q8_64 *ag = X_q8 + (uint64_t)tok * 32u + lane;
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
        uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float xs = ag->scale;
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 8u; r++) {
            uint32_t row = grp * 64u + r * 8u + wave;
            uint64_t off = ((uint64_t)exp_id * 512u + row) * (56u * 8u) + (uint64_t)bi * 56u;
            float sg = wave32_sum(dot_iq1m_64_stream(W_gate + off, ib0, iq_block_d_iq1m(W_gate + off), x0, x1, x2, x3, xs));
            float su = wave32_sum(dot_iq1m_64_stream(W_up   + off, ib0, iq_block_d_iq1m(W_up   + off), x0, x1, x2, x3, xs));
            if (lane == 0u) l_out[0][r * 8u + wave] = fast_silu(sg) * su;
        }
        wg_barrier();
        if (wave == 0u) quant_l64_to_act_q8(l_out[0], moe_hid_q8 + (uint64_t)slot * 8u + grp, lane);
        return;
    }

    for (uint32_t c0 = 0; c0 < cnt; c0 += 4u) {
        uint32_t cn = (cnt - c0 < 4u) ? (cnt - c0) : 4u;
        if (wave < cn) {
            uint32_t tok = uniq_tok_idx[exp_off + c0 + wave];
            const __global act_q8_64 *ag = X_q8 + (uint64_t)tok * 32u + lane;
            l_xs[wave][lane] = ag->scale;
            l_xq[wave][0][lane] = *((const __global uint4_t *)&ag->qs[0]);
            l_xq[wave][1][lane] = *((const __global uint4_t *)&ag->qs[4]);
            l_xq[wave][2][lane] = *((const __global uint4_t *)&ag->qs[8]);
            l_xq[wave][3][lane] = *((const __global uint4_t *)&ag->qs[12]);
        }
        wg_barrier();
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 8u; r++) {
            uint32_t row = grp * 64u + r * 8u + wave;
            uint64_t off = ((uint64_t)exp_id * 512u + row) * (56u * 8u) + (uint64_t)bi * 56u;
            uint32_t w8[8]; float dl0, dl1; uint32_t dm;
            float p_arr[4];
            float dg = iq_block_d_iq1m(W_gate + off);
            decode_iq1m_32(W_gate + off, ib0, dg, w8, &dl0, &dl1, &dm);
            for (uint32_t ci = 0; ci < cn; ci++) p_arr[ci] = dot_iq1m_32_hoisted(w8, dl0, dl1, dm, l_xq[ci][0][lane], l_xq[ci][1][lane]);
            decode_iq1m_32(W_gate + off, ib0 + 1u, dg, w8, &dl0, &dl1, &dm);
            for (uint32_t ci = 0; ci < cn; ci++) {
                float sg = wave32_sum((p_arr[ci] + dot_iq1m_32_hoisted(w8, dl0, dl1, dm, l_xq[ci][2][lane], l_xq[ci][3][lane])) * l_xs[ci][lane]);
                if (lane == 0u) l_out[ci][r * 8u + wave] = fast_silu(sg);
            }
            float du = iq_block_d_iq1m(W_up + off);
            decode_iq1m_32(W_up + off, ib0, du, w8, &dl0, &dl1, &dm);
            for (uint32_t ci = 0; ci < cn; ci++) p_arr[ci] = dot_iq1m_32_hoisted(w8, dl0, dl1, dm, l_xq[ci][0][lane], l_xq[ci][1][lane]);
            decode_iq1m_32(W_up + off, ib0 + 1u, du, w8, &dl0, &dl1, &dm);
            for (uint32_t ci = 0; ci < cn; ci++) {
                float su = wave32_sum((p_arr[ci] + dot_iq1m_32_hoisted(w8, dl0, dl1, dm, l_xq[ci][2][lane], l_xq[ci][3][lane])) * l_xs[ci][lane]);
                if (lane == 0u) l_out[ci][r * 8u + wave] *= su;
            }
        }
        wg_barrier();
        if (wave < cn) {
            uint32_t slot = uniq_tok_slot[exp_off + c0 + wave];
            quant_l64_to_act_q8(l_out[wave], moe_hid_q8 + (uint64_t)slot * 8u + grp, lane);
        }
        if (c0 + 4u < cnt) wg_barrier();
    }
}

/* 256-row/WG LOW-VGPR IQ1_M MoE Down */
__kernel void moe_dn_iq1m(
    __global const uint8_t   *W_down,
    __global const act_q8_64 *moe_hid_q8,
    __global const uint32_t  *n_uniq_ptr,
    __global const uint32_t  *uniq_exp_id,
    __global const uint32_t  *uniq_tok_cnt,
    __global const uint32_t  *uniq_exp_off,
    __global const uint32_t  *uniq_tok_slot,
    __global const float     *uniq_tok_w,
    __global float           *moe_part)
{
    uint32_t u = wg_y();
    if (u >= n_uniq_ptr[0]) return;
    uint32_t lid      = lid_x();
    uint32_t row_in_w = lid >> 3;
    uint32_t slane    = lid & 7u;
    uint32_t grp      = wg_x();
    uint32_t exp_id  = uniq_exp_id[u];
    uint32_t cnt     = uniq_tok_cnt[u];
    uint32_t exp_off = uniq_exp_off[u];
    uint32_t bi     = slane >> 2;
    uint32_t ib0    = (slane & 3u) * 2u;

    if (cnt == 1u) {
        uint32_t slot = uniq_tok_slot[exp_off];
        float    rw   = uniq_tok_w[exp_off];
        const __global act_q8_64 *ag = moe_hid_q8 + (uint64_t)slot * 8u + slane;
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
        uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float xs = ag->scale;
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 8u; r++) {
            uint32_t row = grp * 256u + r * 32u + row_in_w;
            __global const uint8_t *bd = W_down + ((uint64_t)exp_id * 2048u + row) * (56u * 2u) + (uint64_t)bi * 56u;
            float s = wave_sub_sum(dot_iq1m_64_stream(bd, ib0, iq_block_d_iq1m(bd), x0, x1, x2, x3, xs), 8u);
            if (slane == 0u) moe_part[(uint64_t)slot * 2048u + row] = s * rw;
        }
        return;
    }

    __local float    l_xs[8][8];
    __local uint4_t  l_xq[8][4][8];
    __local uint32_t l_slot[8];
    __local float    l_rw[8];
    for (uint32_t c0 = 0; c0 < cnt; c0 += 8u) {
        uint32_t cn = (cnt - c0 < 8u) ? (cnt - c0) : 8u;
        if (lid < cn * 8u) {
            uint32_t ci = lid >> 3, g = lid & 7u;
            uint32_t slot = uniq_tok_slot[exp_off + c0 + ci];
            if (g == 0u) { l_slot[ci] = slot; l_rw[ci] = uniq_tok_w[exp_off + c0 + ci]; }
            const __global act_q8_64 *ag = moe_hid_q8 + (uint64_t)slot * 8u + g;
            l_xs[ci][g]    = ag->scale;
            l_xq[ci][0][g] = *((const __global uint4_t *)&ag->qs[0]);
            l_xq[ci][1][g] = *((const __global uint4_t *)&ag->qs[4]);
            l_xq[ci][2][g] = *((const __global uint4_t *)&ag->qs[8]);
            l_xq[ci][3][g] = *((const __global uint4_t *)&ag->qs[12]);
        }
        wg_barrier();
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 8u; r++) {
            uint32_t row = grp * 256u + r * 32u + row_in_w;
            __global const uint8_t *bd = W_down + ((uint64_t)exp_id * 2048u + row) * (56u * 2u) + (uint64_t)bi * 56u;
            uint32_t w8[8]; float dl0, dl1; uint32_t dm;
            float p_arr[8];
            float ds = iq_block_d_iq1m(bd);
            decode_iq1m_32(bd, ib0, ds, w8, &dl0, &dl1, &dm);
            for (uint32_t ci = 0; ci < cn; ci++) p_arr[ci] = dot_iq1m_32_hoisted(w8, dl0, dl1, dm, l_xq[ci][0][slane], l_xq[ci][1][slane]);
            decode_iq1m_32(bd, ib0 + 1u, ds, w8, &dl0, &dl1, &dm);
            for (uint32_t ci = 0; ci < cn; ci++) {
                float s = wave_sub_sum((p_arr[ci] + dot_iq1m_32_hoisted(w8, dl0, dl1, dm, l_xq[ci][2][slane], l_xq[ci][3][slane])) * l_xs[ci][slane], 8u);
                if (slane == 0u) moe_part[(uint64_t)l_slot[ci] * 2048u + row] = s * l_rw[ci];
            }
        }
        if (c0 + 8u < cnt) wg_barrier();
    }
}

/* 2-half batched IQ2_XXS with LDS-cached 2KB iq2xxs_grid + 1-cycle popcnt signs */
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

static inline void decode_iq2xxs_32(__global const uint8_t *blk, uint32_t ib32, float d_super,
                                    uint32_t w8[8], float *db_out)
{
    __global const uint8_t *p = blk + 2u + ib32 * 8u;
    uint32_t a0 = rd_u32(p), a1 = rd_u32(p + 4u);
    *db_out = d_super * (0.5f + (float)(a1 >> 28)) * 0.25f;
    uint64_t g0 = iq2xxs_grid[(a0      ) & 0xFFu];
    uint64_t g1 = iq2xxs_grid[(a0 >>  8) & 0xFFu];
    uint64_t g2 = iq2xxs_grid[(a0 >> 16) & 0xFFu];
    uint64_t g3 = iq2xxs_grid[(a0 >> 24) & 0xFFu];
    uint8_t  s0 = fast_ksign_iq2xs((a1      ) & 127u);
    uint8_t  s1 = fast_ksign_iq2xs((a1 >>  7) & 127u);
    uint8_t  s2 = fast_ksign_iq2xs((a1 >> 14) & 127u);
    uint8_t  s3 = fast_ksign_iq2xs((a1 >> 21) & 127u);
    w8[0] = apply_sgn4_s8((uint32_t)g0, s0 & 15u); w8[1] = apply_sgn4_s8((uint32_t)(g0 >> 32), s0 >> 4);
    w8[2] = apply_sgn4_s8((uint32_t)g1, s1 & 15u); w8[3] = apply_sgn4_s8((uint32_t)(g1 >> 32), s1 >> 4);
    w8[4] = apply_sgn4_s8((uint32_t)g2, s2 & 15u); w8[5] = apply_sgn4_s8((uint32_t)(g2 >> 32), s2 >> 4);
    w8[6] = apply_sgn4_s8((uint32_t)g3, s3 & 15u); w8[7] = apply_sgn4_s8((uint32_t)(g3 >> 32), s3 >> 4);
}

static inline float dot_iq2xxs_64_batched_lds(__global const uint8_t *blk, uint32_t ib0, float d_super,
                                              __local const uint64_t *l_grid,
                                              uint4_t x0, uint4_t x1, uint4_t x2, uint4_t x3, float xs)
{
    uint32_t w8[8]; float db0, db1;
    decode_iq2xxs_32_lds(blk, ib0, d_super, l_grid, w8, &db0);
    int32_t acc0 = dot_s8_8(w8, x0, x1);
    decode_iq2xxs_32_lds(blk, ib0 + 1u, d_super, l_grid, w8, &db1);
    int32_t acc1 = dot_s8_8(w8, x2, x3);
    return (db0 * (float)acc0 + db1 * (float)acc1) * xs;
}

/* 64-row/WG FUSED LOW-VGPR IQ2_XXS MoE Gate+Up+SiLU -> DIRECT act_q8_64 (82 VGPRs, 1-cycle popcnt signs) */
__kernel void moe_gu_iq2xxs(
    __global const uint8_t   *W_gate,
    __global const uint8_t   *W_up,
    __global const act_q8_64 *X_q8,
    __global const uint32_t  *n_uniq_ptr,
    __global const uint32_t  *uniq_exp_id,
    __global const uint32_t  *uniq_tok_cnt,
    __global const uint32_t  *uniq_exp_off,
    __global const uint32_t  *uniq_tok_idx,
    __global const uint32_t  *uniq_tok_slot,
    __global act_q8_64       *moe_hid_q8)
{
    uint32_t u = wg_y();
    if (u >= n_uniq_ptr[0]) return;
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    uint32_t grp  = wg_x();
    uint32_t exp_id  = uniq_exp_id[u];
    uint32_t cnt     = uniq_tok_cnt[u];
    uint32_t exp_off = uniq_exp_off[u];
    uint32_t bi     = lane >> 2;
    uint32_t ib0    = (lane & 3u) * 2u;

    __local float    l_xs[8][32];
    __local uint4_t  l_xq[8][4][32];
    __local float    l_out[8][64];

    if (cnt == 1u) {
        uint32_t tok  = uniq_tok_idx[exp_off];
        uint32_t slot = uniq_tok_slot[exp_off];
        const __global act_q8_64 *ag = X_q8 + (uint64_t)tok * 32u + lane;
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
        uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float xs = ag->scale;
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 8u; r++) {
            uint32_t row = grp * 64u + r * 8u + wave;
            uint64_t off = ((uint64_t)exp_id * 512u + row) * (66u * 8u) + (uint64_t)bi * 66u;
            uint32_t w8[8]; float db0, db1;
            float dg = iq_block_d_std(W_gate + off);
            decode_iq2xxs_32(W_gate + off, ib0,      dg, w8, &db0); int32_t ag0 = dot_s8_8(w8, x0, x1);
            decode_iq2xxs_32(W_gate + off, ib0 + 1u, dg, w8, &db1); int32_t ag1 = dot_s8_8(w8, x2, x3);
            float sg = wave32_sum((db0 * (float)ag0 + db1 * (float)ag1) * xs);
            float du = iq_block_d_std(W_up + off);
            decode_iq2xxs_32(W_up + off, ib0,      du, w8, &db0); int32_t au0 = dot_s8_8(w8, x0, x1);
            decode_iq2xxs_32(W_up + off, ib0 + 1u, du, w8, &db1); int32_t au1 = dot_s8_8(w8, x2, x3);
            float su = wave32_sum((db0 * (float)au0 + db1 * (float)au1) * xs);
            if (lane == 0u) l_out[0][r * 8u + wave] = fast_silu(sg) * su;
        }
        wg_barrier();
        if (wave == 0u) quant_l64_to_act_q8(l_out[0], moe_hid_q8 + (uint64_t)slot * 8u + grp, lane);
        return;
    }

    for (uint32_t c0 = 0; c0 < cnt; c0 += 8u) {
        uint32_t cn = (cnt - c0 < 8u) ? (cnt - c0) : 8u;
        if (wave < cn) {
            uint32_t tok = uniq_tok_idx[exp_off + c0 + wave];
            const __global act_q8_64 *ag = X_q8 + (uint64_t)tok * 32u + lane;
            l_xs[wave][lane] = ag->scale;
            l_xq[wave][0][lane] = *((const __global uint4_t *)&ag->qs[0]);
            l_xq[wave][1][lane] = *((const __global uint4_t *)&ag->qs[4]);
            l_xq[wave][2][lane] = *((const __global uint4_t *)&ag->qs[8]);
            l_xq[wave][3][lane] = *((const __global uint4_t *)&ag->qs[12]);
        }
        wg_barrier();
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 8u; r++) {
            uint32_t row = grp * 64u + r * 8u + wave;
            uint64_t off = ((uint64_t)exp_id * 512u + row) * (66u * 8u) + (uint64_t)bi * 66u;
            uint32_t w8[8]; float db;
            float p_arr[8];
            float dg = iq_block_d_std(W_gate + off);
            decode_iq2xxs_32(W_gate + off, ib0, dg, w8, &db);
            for (uint32_t ci = 0; ci < cn; ci++) p_arr[ci] = db * (float)dot_s8_8(w8, l_xq[ci][0][lane], l_xq[ci][1][lane]);
            decode_iq2xxs_32(W_gate + off, ib0 + 1u, dg, w8, &db);
            for (uint32_t ci = 0; ci < cn; ci++) {
                float sg = wave32_sum((p_arr[ci] + db * (float)dot_s8_8(w8, l_xq[ci][2][lane], l_xq[ci][3][lane])) * l_xs[ci][lane]);
                if (lane == 0u) l_out[ci][r * 8u + wave] = fast_silu(sg);
            }
            float du = iq_block_d_std(W_up + off);
            decode_iq2xxs_32(W_up + off, ib0, du, w8, &db);
            for (uint32_t ci = 0; ci < cn; ci++) p_arr[ci] = db * (float)dot_s8_8(w8, l_xq[ci][0][lane], l_xq[ci][1][lane]);
            decode_iq2xxs_32(W_up + off, ib0 + 1u, du, w8, &db);
            for (uint32_t ci = 0; ci < cn; ci++) {
                float su = wave32_sum((p_arr[ci] + db * (float)dot_s8_8(w8, l_xq[ci][2][lane], l_xq[ci][3][lane])) * l_xs[ci][lane]);
                if (lane == 0u) l_out[ci][r * 8u + wave] *= su;
            }
        }
        wg_barrier();
        if (wave < cn) {
            uint32_t slot = uniq_tok_slot[exp_off + c0 + wave];
            quant_l64_to_act_q8(l_out[wave], moe_hid_q8 + (uint64_t)slot * 8u + grp, lane);
        }
        if (c0 + 8u < cnt) wg_barrier();
    }
}

/* 256-row/WG LOW-VGPR IQ2_XXS MoE Down (LDS-cached 2KB LUT + 8-tok tile) */
__kernel void moe_dn_iq2xxs(
    __global const uint8_t   *W_down,
    __global const act_q8_64 *moe_hid_q8,
    __global const uint32_t  *n_uniq_ptr,
    __global const uint32_t  *uniq_exp_id,
    __global const uint32_t  *uniq_tok_cnt,
    __global const uint32_t  *uniq_exp_off,
    __global const uint32_t  *uniq_tok_slot,
    __global const float     *uniq_tok_w,
    __global float           *moe_part)
{
    uint32_t u = wg_y();
    if (u >= n_uniq_ptr[0]) return;
    uint32_t lid      = lid_x();
    uint32_t row_in_w = lid >> 3;
    uint32_t slane    = lid & 7u;
    uint32_t grp      = wg_x();
    uint32_t exp_id  = uniq_exp_id[u];
    uint32_t cnt     = uniq_tok_cnt[u];
    uint32_t exp_off = uniq_exp_off[u];
    uint32_t bi     = slane >> 2;
    uint32_t ib0    = (slane & 3u) * 2u;

    __local uint64_t l_grid[256];
    __local float    l_xs[8][8];
    __local uint4_t  l_xq[8][4][8];
    __local uint32_t l_slot[8];
    __local float    l_rw[8];

    l_grid[lid] = iq2xxs_grid[lid];

    if (cnt == 1u) {
        wg_barrier();
        uint32_t slot = uniq_tok_slot[exp_off];
        float    rw   = uniq_tok_w[exp_off];
        const __global act_q8_64 *ag = moe_hid_q8 + (uint64_t)slot * 8u + slane;
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
        uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float xs = ag->scale;
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 8u; r++) {
            uint32_t row = grp * 256u + r * 32u + row_in_w;
            __global const uint8_t *bd = W_down + ((uint64_t)exp_id * 2048u + row) * (66u * 2u) + (uint64_t)bi * 66u;
            float s = wave_sub_sum(dot_iq2xxs_64_batched_lds(bd, ib0, iq_block_d_std(bd), l_grid, x0, x1, x2, x3, xs), 8u);
            if (slane == 0u) moe_part[(uint64_t)slot * 2048u + row] = s * rw;
        }
        return;
    }

    for (uint32_t c0 = 0; c0 < cnt; c0 += 8u) {
        uint32_t cn = (cnt - c0 < 8u) ? (cnt - c0) : 8u;
        if (lid < cn * 8u) {
            uint32_t ci = lid >> 3, g = lid & 7u;
            uint32_t slot = uniq_tok_slot[exp_off + c0 + ci];
            if (g == 0u) { l_slot[ci] = slot; l_rw[ci] = uniq_tok_w[exp_off + c0 + ci]; }
            const __global act_q8_64 *ag = moe_hid_q8 + (uint64_t)slot * 8u + g;
            l_xs[ci][g]    = ag->scale;
            l_xq[ci][0][g] = *((const __global uint4_t *)&ag->qs[0]);
            l_xq[ci][1][g] = *((const __global uint4_t *)&ag->qs[4]);
            l_xq[ci][2][g] = *((const __global uint4_t *)&ag->qs[8]);
            l_xq[ci][3][g] = *((const __global uint4_t *)&ag->qs[12]);
        }
        wg_barrier();
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 8u; r++) {
            uint32_t row = grp * 256u + r * 32u + row_in_w;
            __global const uint8_t *bd = W_down + ((uint64_t)exp_id * 2048u + row) * (66u * 2u) + (uint64_t)bi * 66u;
            uint32_t w8[8]; float db;
            float p_arr[8];
            float ds = iq_block_d_std(bd);
            decode_iq2xxs_32_lds(bd, ib0, ds, l_grid, w8, &db);
            for (uint32_t ci = 0; ci < cn; ci++) p_arr[ci] = db * (float)dot_s8_8(w8, l_xq[ci][0][slane], l_xq[ci][1][slane]);
            decode_iq2xxs_32_lds(bd, ib0 + 1u, ds, l_grid, w8, &db);
            for (uint32_t ci = 0; ci < cn; ci++) {
                float s = wave_sub_sum((p_arr[ci] + db * (float)dot_s8_8(w8, l_xq[ci][2][slane], l_xq[ci][3][slane])) * l_xs[ci][slane], 8u);
                if (slane == 0u) moe_part[(uint64_t)l_slot[ci] * 2048u + row] = s * l_rw[ci];
            }
        }
        if (c0 + 8u < cnt) wg_barrier();
    }
}
