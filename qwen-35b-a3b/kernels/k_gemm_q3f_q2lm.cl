/* Q2LM (2.25 bpw symmetric) and Q3F / Q3F_v2 (3.50 bpw) GEMM, HC mixer, shared expert, and MoE kernels. */

/* ============================================================================
 * LUT-free Q2SYM (2.25 bpw symmetric {-3,-1,+1,+3} = 2*q - 3) MoE + DRAFT HEAD
 *   72 B/256 weights, no LUT lookups, only 5 VGPRs per matrix -> single-pass fused gate+up
 * ============================================================================ */
static inline float dot_q2sym_64_x(uint2_t qlo, uint2_t qhi, float dw,
                                   uint4_t x0, uint4_t x1, uint4_t x2, uint4_t x3,
                                   float xs, float sx)
{
    int32_t acc = 0;
    acc = sdot4_us( qlo.x       & 0x03030303u, x0.x, acc);
    acc = sdot4_us((qlo.x >> 2) & 0x03030303u, x0.y, acc);
    acc = sdot4_us((qlo.x >> 4) & 0x03030303u, x0.z, acc);
    acc = sdot4_us((qlo.x >> 6) & 0x03030303u, x0.w, acc);
    acc = sdot4_us( qlo.y       & 0x03030303u, x1.x, acc);
    acc = sdot4_us((qlo.y >> 2) & 0x03030303u, x1.y, acc);
    acc = sdot4_us((qlo.y >> 4) & 0x03030303u, x1.z, acc);
    acc = sdot4_us((qlo.y >> 6) & 0x03030303u, x1.w, acc);
    acc = sdot4_us( qhi.x       & 0x03030303u, x2.x, acc);
    acc = sdot4_us((qhi.x >> 2) & 0x03030303u, x2.y, acc);
    acc = sdot4_us((qhi.x >> 4) & 0x03030303u, x2.z, acc);
    acc = sdot4_us((qhi.x >> 6) & 0x03030303u, x2.w, acc);
    acc = sdot4_us( qhi.y       & 0x03030303u, x3.x, acc);
    acc = sdot4_us((qhi.y >> 2) & 0x03030303u, x3.y, acc);
    acc = sdot4_us((qhi.y >> 4) & 0x03030303u, x3.z, acc);
    acc = sdot4_us((qhi.y >> 6) & 0x03030303u, x3.w, acc);
    return dw * (2.0f * xs * (float)acc - 3.0f * sx);
}

static inline float dot_q2sym_64_sc(uint4_t qw, float dw,
                                    uint4_t x0, uint4_t x1, uint4_t x2, uint4_t x3,
                                    float2_t sc)
{
    int32_t acc = 0;
    acc = sdot4_us( qw.x       & 0x03030303u, x0.x, acc);
    acc = sdot4_us((qw.x >> 2) & 0x03030303u, x0.y, acc);
    acc = sdot4_us((qw.x >> 4) & 0x03030303u, x0.z, acc);
    acc = sdot4_us((qw.x >> 6) & 0x03030303u, x0.w, acc);
    acc = sdot4_us( qw.y       & 0x03030303u, x1.x, acc);
    acc = sdot4_us((qw.y >> 2) & 0x03030303u, x1.y, acc);
    acc = sdot4_us((qw.y >> 4) & 0x03030303u, x1.z, acc);
    acc = sdot4_us((qw.y >> 6) & 0x03030303u, x1.w, acc);
    acc = sdot4_us( qw.z       & 0x03030303u, x2.x, acc);
    acc = sdot4_us((qw.z >> 2) & 0x03030303u, x2.y, acc);
    acc = sdot4_us((qw.z >> 4) & 0x03030303u, x2.z, acc);
    acc = sdot4_us((qw.z >> 6) & 0x03030303u, x2.w, acc);
    acc = sdot4_us( qw.w       & 0x03030303u, x3.x, acc);
    acc = sdot4_us((qw.w >> 2) & 0x03030303u, x3.y, acc);
    acc = sdot4_us((qw.w >> 4) & 0x03030303u, x3.z, acc);
    acc = sdot4_us((qw.w >> 6) & 0x03030303u, x3.w, acc);
    return dw * (sc.x * (float)acc + sc.y);
}

/* 64-row/WG FUSED LUT-free Q2SYM MoE Gate+Up+SiLU -> DIRECT act_q8_64
 *   Grid: (512/64 = 8, max_u), WG: (256, 1) -> 8x fewer X_q8 LDS loads + ZERO buf_moe_hid + ZERO quant launch */
__kernel void moe_gu_q2lm(
    __global const blk_q2lm  *W_gate,
    __global const blk_q2lm  *W_up,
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
    uint32_t gi     = lane & 3u;

    __local float2_t l_sc[8][32];
    __local uint4_t  l_xq[8][4][32];
    __local float    l_out[8][64];

    if (cnt == 1u) {
        uint32_t tok  = uniq_tok_idx[exp_off];
        uint32_t slot = uniq_tok_slot[exp_off];
        const __global act_q8_64 *ag = X_q8 + (uint64_t)tok * 32u + lane;
        float2_t sc = (float2_t)(2.0f * ag->scale, -3.0f * ag->sum_x);
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
        uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 8u; r++) {
            uint32_t row = grp * 64u + r * 8u + wave;
            uint64_t off = ((uint64_t)exp_id * 512u + row) * 8u + (lane >> 2);
            const __global blk_q2lm *bg = W_gate + off;
            const __global blk_q2lm *bu = W_up   + off;
            float   dg  = f16_to_f32(bg->d[gi]);
            uint4_t qwg = *((const __global uint4_t *)&bg->qs[gi * 4u]);
            float sg = wave32_sum(dot_q2sym_64_sc(qwg, dg, x0, x1, x2, x3, sc));
            float   du  = f16_to_f32(bu->d[gi]);
            uint4_t qwu = *((const __global uint4_t *)&bu->qs[gi * 4u]);
            float su = wave32_sum(dot_q2sym_64_sc(qwu, du, x0, x1, x2, x3, sc));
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
            l_sc[wave][lane] = (float2_t)(2.0f * ag->scale, -3.0f * ag->sum_x);
            l_xq[wave][0][lane] = *((const __global uint4_t *)&ag->qs[0]);
            l_xq[wave][1][lane] = *((const __global uint4_t *)&ag->qs[4]);
            l_xq[wave][2][lane] = *((const __global uint4_t *)&ag->qs[8]);
            l_xq[wave][3][lane] = *((const __global uint4_t *)&ag->qs[12]);
        }
        wg_barrier();

        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 8u; r++) {
            uint32_t row = grp * 64u + r * 8u + wave;
            uint64_t off = ((uint64_t)exp_id * 512u + row) * 8u + (lane >> 2);
            const __global blk_q2lm *bg = W_gate + off;
            const __global blk_q2lm *bu = W_up   + off;
            float   dg  = f16_to_f32(bg->d[gi]);
            uint4_t qwg = *((const __global uint4_t *)&bg->qs[gi * 4u]);
            float   du  = f16_to_f32(bu->d[gi]);
            uint4_t qwu = *((const __global uint4_t *)&bu->qs[gi * 4u]);
            for (uint32_t ci = 0; ci < cn; ci++) {
                __asm__ __volatile__("" : "+v"(qwg), "+v"(qwu));
                uint4_t x0 = l_xq[ci][0][lane], x1 = l_xq[ci][1][lane];
                uint4_t x2 = l_xq[ci][2][lane], x3 = l_xq[ci][3][lane];
                float2_t sc = l_sc[ci][lane];
                float sg = wave32_sum(dot_q2sym_64_sc(qwg, dg, x0, x1, x2, x3, sc));
                float su = wave32_sum(dot_q2sym_64_sc(qwu, du, x0, x1, x2, x3, sc));
                if (lane == 0u) l_out[ci][r * 8u + wave] = fast_silu(sg) * su;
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

/* 256-row/WG (8 rows/subgroup, grid_x=8) LDS-cached LUT-free Q2SYM MoE Down */
__kernel void moe_dn_q2lm(
    __global const blk_q2lm  *W_down,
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
    uint32_t gi     = slane & 3u;

    if (cnt == 1u) {
        uint32_t slot = uniq_tok_slot[exp_off];
        float    rw   = uniq_tok_w[exp_off];
        const __global act_q8_64 *ag = moe_hid_q8 + (uint64_t)slot * 8u + slane;
        float2_t sc = (float2_t)(2.0f * ag->scale, -3.0f * ag->sum_x);
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
        uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 8u; r++) {
            uint32_t row = grp * 256u + r * 32u + row_in_w;
            const __global blk_q2lm *bd = W_down + ((uint64_t)exp_id * 2048u + row) * 2u + (slane >> 2);
            float   dw = f16_to_f32(bd->d[gi]);
            uint4_t qw = *((const __global uint4_t *)&bd->qs[gi * 4u]);
            float s = wave_sub_sum(dot_q2sym_64_sc(qw, dw, x0, x1, x2, x3, sc), 8u);
            if (slane == 0u) moe_part[(uint64_t)slot * 2048u + row] = s * rw;
        }
        return;
    }

    __local float2_t l_sc[8][8];
    __local uint4_t  l_xq[8][4][8];
    __local uint32_t l_slot[8];
    __local float    l_rw[8];

    for (uint32_t c0 = 0; c0 < cnt; c0 += 8u) {
        uint32_t cn = (cnt - c0 < 8u) ? (cnt - c0) : 8u;
        if (lid < cn * 8u) {
            uint32_t ci = lid >> 3;
            uint32_t g  = lid & 7u;
            uint32_t slot = uniq_tok_slot[exp_off + c0 + ci];
            if (g == 0u) { l_slot[ci] = slot; l_rw[ci] = uniq_tok_w[exp_off + c0 + ci]; }
            const __global act_q8_64 *ag = moe_hid_q8 + (uint64_t)slot * 8u + g;
            l_sc[ci][g]    = (float2_t)(2.0f * ag->scale, -3.0f * ag->sum_x);
            l_xq[ci][0][g] = *((const __global uint4_t *)&ag->qs[0]);
            l_xq[ci][1][g] = *((const __global uint4_t *)&ag->qs[4]);
            l_xq[ci][2][g] = *((const __global uint4_t *)&ag->qs[8]);
            l_xq[ci][3][g] = *((const __global uint4_t *)&ag->qs[12]);
        }
        wg_barrier();
        #pragma clang loop unroll(disable)
        for (uint32_t r2 = 0; r2 < 4u; r2++) {
            uint32_t row0 = grp * 256u + (r2 * 2u + 0u) * 32u + row_in_w;
            uint32_t row1 = row0 + 32u;
            const __global blk_q2lm *b0 = W_down + ((uint64_t)exp_id * 2048u + row0) * 2u + (slane >> 2);
            const __global blk_q2lm *b1 = W_down + ((uint64_t)exp_id * 2048u + row1) * 2u + (slane >> 2);
            float   d0 = f16_to_f32(b0->d[gi]); uint4_t q0 = *((const __global uint4_t *)&b0->qs[gi * 4u]);
            float   d1 = f16_to_f32(b1->d[gi]); uint4_t q1 = *((const __global uint4_t *)&b1->qs[gi * 4u]);
            for (uint32_t ci = 0; ci < cn; ci++) {
                __asm__ __volatile__("" : "+v"(q0), "+v"(q1));
                uint4_t x0 = l_xq[ci][0][slane], x1 = l_xq[ci][1][slane];
                uint4_t x2 = l_xq[ci][2][slane], x3 = l_xq[ci][3][slane];
                float2_t sc = l_sc[ci][slane];
                float s0 = wave_sub_sum(dot_q2sym_64_sc(q0, d0, x0, x1, x2, x3, sc), 8u);
                float s1 = wave_sub_sum(dot_q2sym_64_sc(q1, d1, x0, x1, x2, x3, sc), 8u);
                if (slane == 0u) {
                    uint64_t base = (uint64_t)l_slot[ci] * 2048u;
                    float rw = l_rw[ci];
                    moe_part[base + row0] = s0 * rw;
                    moe_part[base + row1] = s1 * rw;
                }
            }
        }
        if (c0 + 8u < cnt) wg_barrier();
    }
}

/* Keep legacy 4-wave alias for standalone microbenches */
__kernel void gemm_q2lm_k2048(
    __global const blk_q2lm  *W,
    __global const act_q8_64 *X,
    __global float           *Y,
    uint32_t N,
    uint32_t B)
{
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    uint32_t row  = wg_x() * 4u + wave;
    if (row >= N) return;
    const __global blk_q2lm *blk = W + (uint64_t)row * 8u + (lane >> 2);
    uint32_t gi = lane & 3u;
    float   dw  = f16_to_f32(blk->d[gi]);
    uint2_t qlo = *((const __global uint2_t *)&blk->qs[gi * 4u + 0u]);
    uint2_t qhi = *((const __global uint2_t *)&blk->qs[gi * 4u + 2u]);
    for (uint32_t b = 0; b < B; b++) {
        const __global act_q8_64 *ag = X + (uint64_t)b * 32u + lane;
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
        float v = wave32_sum(dot_q2sym_64_x(qlo, qhi, dw, xp[0], xp[1], xp[2], xp[3], ag->scale, ag->sum_x));
        if (lane == 0u) Y[(uint64_t)b * N + row] = v;
    }
}

/* ============================================================================
 * Q3F (3.50 bpw, 16-byte aligned) dense and blk.39 MoE kernels
 * ============================================================================ */
static inline void decode_q3f_64(const __global blk_q3f *blk, uint32_t gi, uint32_t q[16], float *d_out, float *m_out) {
    *d_out = f16_to_f32(blk->d[gi]);
    *m_out = f16_to_f32(blk->m[gi]);
    uint4_t lo = *((const __global uint4_t *)&blk->ql[gi * 4u]);
    uint2_t hi = *((const __global uint2_t *)&blk->qh[gi * 2u]);
    q[ 0] = (lo.x & 0x03030303u)        | spread4_to_b04(hi.x >>  0);
    q[ 1] = ((lo.x >> 2) & 0x03030303u) | spread4_to_b04(hi.x >>  4);
    q[ 2] = ((lo.x >> 4) & 0x03030303u) | spread4_to_b04(hi.x >>  8);
    q[ 3] = ((lo.x >> 6) & 0x03030303u) | spread4_to_b04(hi.x >> 12);
    q[ 4] = (lo.y & 0x03030303u)        | spread4_to_b04(hi.x >> 16);
    q[ 5] = ((lo.y >> 2) & 0x03030303u) | spread4_to_b04(hi.x >> 20);
    q[ 6] = ((lo.y >> 4) & 0x03030303u) | spread4_to_b04(hi.x >> 24);
    q[ 7] = ((lo.y >> 6) & 0x03030303u) | spread4_to_b04(hi.x >> 28);
    q[ 8] = (lo.z & 0x03030303u)        | spread4_to_b04(hi.y >>  0);
    q[ 9] = ((lo.z >> 2) & 0x03030303u) | spread4_to_b04(hi.y >>  4);
    q[10] = ((lo.z >> 4) & 0x03030303u) | spread4_to_b04(hi.y >>  8);
    q[11] = ((lo.z >> 6) & 0x03030303u) | spread4_to_b04(hi.y >> 12);
    q[12] = (lo.w & 0x03030303u)        | spread4_to_b04(hi.y >> 16);
    q[13] = ((lo.w >> 2) & 0x03030303u) | spread4_to_b04(hi.y >> 20);
    q[14] = ((lo.w >> 4) & 0x03030303u) | spread4_to_b04(hi.y >> 24);
    q[15] = ((lo.w >> 6) & 0x03030303u) | spread4_to_b04(hi.y >> 28);
}

static inline float dot_u8_16_dm_x(const uint32_t q[16], float dw, float mw,
                                   uint4_t x0, uint4_t x1, uint4_t x2, uint4_t x3,
                                   float xs, float sx) {
    int32_t acc = 0;
    acc = sdot4_us(q[ 0], x0.x, acc); acc = sdot4_us(q[ 1], x0.y, acc);
    acc = sdot4_us(q[ 2], x0.z, acc); acc = sdot4_us(q[ 3], x0.w, acc);
    acc = sdot4_us(q[ 4], x1.x, acc); acc = sdot4_us(q[ 5], x1.y, acc);
    acc = sdot4_us(q[ 6], x1.z, acc); acc = sdot4_us(q[ 7], x1.w, acc);
    acc = sdot4_us(q[ 8], x2.x, acc); acc = sdot4_us(q[ 9], x2.y, acc);
    acc = sdot4_us(q[10], x2.z, acc); acc = sdot4_us(q[11], x2.w, acc);
    acc = sdot4_us(q[12], x3.x, acc); acc = sdot4_us(q[13], x3.y, acc);
    acc = sdot4_us(q[14], x3.z, acc); acc = sdot4_us(q[15], x3.w, acc);
    return dw * xs * (float)acc + mw * sx;
}

/* Streaming-decode Q3F (only 8 VGPRs for weights instead of 18 -> <= 58 VGPRs, 24 waves/WGP) */
static inline float dot_q3f_stream_x(uint4_t lo, uint2_t hi, float dw, float mw,
                                     uint4_t x0, uint4_t x1, uint4_t x2, uint4_t x3,
                                     float xs, float sx)
{
    int32_t acc = 0;
    acc = sdot4_us((lo.x & 0x03030303u)        | spread4_to_b04(hi.x >>  0), x0.x, acc);
    acc = sdot4_us(((lo.x >> 2) & 0x03030303u) | spread4_to_b04(hi.x >>  4), x0.y, acc);
    acc = sdot4_us(((lo.x >> 4) & 0x03030303u) | spread4_to_b04(hi.x >>  8), x0.z, acc);
    acc = sdot4_us(((lo.x >> 6) & 0x03030303u) | spread4_to_b04(hi.x >> 12), x0.w, acc);
    acc = sdot4_us((lo.y & 0x03030303u)        | spread4_to_b04(hi.x >> 16), x1.x, acc);
    acc = sdot4_us(((lo.y >> 2) & 0x03030303u) | spread4_to_b04(hi.x >> 20), x1.y, acc);
    acc = sdot4_us(((lo.y >> 4) & 0x03030303u) | spread4_to_b04(hi.x >> 24), x1.z, acc);
    acc = sdot4_us(((lo.y >> 6) & 0x03030303u) | spread4_to_b04(hi.x >> 28), x1.w, acc);
    acc = sdot4_us((lo.z & 0x03030303u)        | spread4_to_b04(hi.y >>  0), x2.x, acc);
    acc = sdot4_us(((lo.z >> 2) & 0x03030303u) | spread4_to_b04(hi.y >>  4), x2.y, acc);
    acc = sdot4_us(((lo.z >> 4) & 0x03030303u) | spread4_to_b04(hi.y >>  8), x2.z, acc);
    acc = sdot4_us(((lo.z >> 6) & 0x03030303u) | spread4_to_b04(hi.y >> 12), x2.w, acc);
    acc = sdot4_us((lo.w & 0x03030303u)        | spread4_to_b04(hi.y >> 16), x3.x, acc);
    acc = sdot4_us(((lo.w >> 2) & 0x03030303u) | spread4_to_b04(hi.y >> 20), x3.y, acc);
    acc = sdot4_us(((lo.w >> 4) & 0x03030303u) | spread4_to_b04(hi.y >> 24), x3.z, acc);
    acc = sdot4_us(((lo.w >> 6) & 0x03030303u) | spread4_to_b04(hi.y >> 28), x3.w, acc);
    return dw * xs * (float)acc + mw * sx;
}

static inline float dot_u8_16_dm(const uint32_t q[16], float dw, float mw, const __global act_q8_64 *ag) {
    const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
    return dot_u8_16_dm_x(q, dw, mw, xp[0], xp[1], xp[2], xp[3], ag->scale, ag->sum_x);
}

/* 8-wave Streaming-Decode LDS-cached Q3F GEMM (<= 58 VGPRs, 24 waves/WGP, Grid: ceil(N/8)*256, WG=256) */
__kernel void gemm_q3f_k2048(
    __global const blk_q3f   *W,
    __global const act_q8_64 *X,
    __global float           *Y,
    __global float           *inject,
    uint32_t N,
    uint32_t K,
    uint32_t B,
    uint32_t mode,
    uint32_t y_stride)
{
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    uint32_t row  = wg_x() * 8u + wave;

    uint32_t nb = K >> 8;
    uint32_t ng = K >> 6;

    if (B == 1u) {
        if (row >= N) return;
        const __global blk_q3f *wrow = W + (uint64_t)row * nb;
        float sum = 0.0f;
        for (uint32_t g = lane; g < ng; g += 32u) {
            const __global blk_q3f *blk = wrow + (g >> 2);
            uint32_t gi = g & 3u;
            const __global act_q8_64 *ag = X + g;
            const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
            sum += dot_q3f_stream_x(
                *((const __global uint4_t *)&blk->ql[gi * 4u]),
                *((const __global uint2_t *)&blk->qh[gi * 2u]),
                f16_to_f32(blk->d[gi]), f16_to_f32(blk->m[gi]),
                xp[0], xp[1], xp[2], xp[3], ag->scale, ag->sum_x);
        }
        float v = wave32_sum(sum);
        if (lane == 0u) {
            if (mode == 0u) Y[row] = v;
            else if (mode == 1u) {
                v *= 0.25f;
                if (row < 256u) Y[row] = fast_silu(v);
                else if (inject != 0) ((__global float *)inject)[row - 256u] = v;
            } else if (mode == 2u) {
                Y[0u*N + row] += v * (2.0f * fast_sigmoid(inject[0]));
                Y[1u*N + row] += v * (2.0f * fast_sigmoid(inject[1]));
                Y[2u*N + row] += v * (2.0f * fast_sigmoid(inject[2]));
                Y[3u*N + row] += v * (2.0f * fast_sigmoid(inject[3]));
            }
        }
        return;
    }

    __local float   l_xs[8][32];
    __local float   l_sx[8][32];
    __local uint4_t l_xq[8][4][32];
    const __global blk_q3f *wrow = (row < N) ? (W + (uint64_t)row * nb) : W;

    for (uint32_t b0 = 0; b0 < B; b0 += 8u) {
        uint32_t bn = (B - b0 < 8u) ? (B - b0) : 8u;
        float sum[8];
        #pragma unroll
        for (int t = 0; t < 8; t++) sum[t] = 0.0f;

        for (uint32_t g0 = 0; g0 < ng; g0 += 32u) {
            if (wave < bn) {
                const __global act_q8_64 *ag = X + (uint64_t)(b0 + wave) * ng + (g0 + lane);
                l_xs[wave][lane]    = ag->scale;
                l_sx[wave][lane]    = ag->sum_x;
                l_xq[wave][0][lane] = *((const __global uint4_t *)&ag->qs[0]);
                l_xq[wave][1][lane] = *((const __global uint4_t *)&ag->qs[4]);
                l_xq[wave][2][lane] = *((const __global uint4_t *)&ag->qs[8]);
                l_xq[wave][3][lane] = *((const __global uint4_t *)&ag->qs[12]);
            }
            wg_barrier();
            if (row < N) {
                uint32_t g = g0 + lane;
                const __global blk_q3f *blk = wrow + (g >> 2);
                uint32_t gi = g & 3u;
                float dw = f16_to_f32(blk->d[gi]), mw = f16_to_f32(blk->m[gi]);
                uint4_t lo = *((const __global uint4_t *)&blk->ql[gi * 4u]);
                uint2_t hi = *((const __global uint2_t *)&blk->qh[gi * 2u]);
                for (uint32_t t = 0; t < bn; t++) {
                    sum[t] += dot_q3f_stream_x(lo, hi, dw, mw,
                        l_xq[t][0][lane], l_xq[t][1][lane], l_xq[t][2][lane], l_xq[t][3][lane],
                        l_xs[t][lane], l_sx[t][lane]);
                }
            }
            if (g0 + 32u < ng || b0 + 8u < B) wg_barrier();
        }
        if (row < N) {
            for (uint32_t t = 0; t < bn; t++) {
                float v = wave32_sum(sum[t]);
                if (lane == 0u) {
                    uint32_t b = b0 + t;
                    if (mode == 0u) {
                        Y[(uint64_t)b * y_stride + row] = v;
                    } else if (mode == 1u) {
                        v *= 0.25f;
                        if (row < 256u) Y[(uint64_t)b * 256u + row] = fast_silu(v);
                        else if (inject != 0) ((__global float *)inject)[(uint64_t)b * 4u + (row - 256u)] = v;
                    } else if (mode == 2u) {
                        const __global float *inj = inject + (uint64_t)b * 4u;
                        __global float *rh = Y + (uint64_t)b * 4u * N + row;
                        rh[0u * N] += v * (2.0f * fast_sigmoid(inj[0]));
                        rh[1u * N] += v * (2.0f * fast_sigmoid(inj[1]));
                        rh[2u * N] += v * (2.0f * fast_sigmoid(inj[2]));
                        rh[3u * N] += v * (2.0f * fast_sigmoid(inj[3]));
                    }
                }
            }
        }
    }
}

/* 8-wave LDS-cached Q3F Small-K GEMM (WG=256) */
__kernel void gemm_q3f_smallk(
    __global const blk_q3f   *W,
    __global const act_q8_64 *X,
    __global float           *Y,
    uint32_t N,
    uint32_t K,
    uint32_t B)
{
    uint32_t lid = lid_x();
    uint32_t ng  = K >> 6;
    uint32_t row_in_wg = lid / ng;
    uint32_t sub_lane  = lid % ng;
    uint32_t rows_per_wg = 256u / ng;
    uint32_t row = wg_x() * rows_per_wg + row_in_wg;
    uint32_t q[16]; float dw = 0.0f, mw = 0.0f;
    if (row < N) decode_q3f_64(W + (uint64_t)row * (K >> 8) + (sub_lane >> 2), sub_lane & 3u, q, &dw, &mw);

    if (B == 1u) {
        if (row >= N) return;
        float s = dot_u8_16_dm(q, dw, mw, X + sub_lane);
        s = wave_sub_sum(s, ng);
        if (sub_lane == 0u) Y[row] = s;
        return;
    }
    __local float   l_xs[8][8];
    __local float   l_sx[8][8];
    __local uint4_t l_xq[8][4][8];
    for (uint32_t b0 = 0; b0 < B; b0 += 8u) {
        uint32_t bn = (B - b0 < 8u) ? (B - b0) : 8u;
        if (lid < bn * ng) {
            uint32_t t = lid / ng;
            uint32_t g = lid % ng;
            const __global act_q8_64 *ag = X + (uint64_t)(b0 + t) * ng + g;
            l_xs[t][g]    = ag->scale;
            l_sx[t][g]    = ag->sum_x;
            l_xq[t][0][g] = *((const __global uint4_t *)&ag->qs[0]);
            l_xq[t][1][g] = *((const __global uint4_t *)&ag->qs[4]);
            l_xq[t][2][g] = *((const __global uint4_t *)&ag->qs[8]);
            l_xq[t][3][g] = *((const __global uint4_t *)&ag->qs[12]);
        }
        wg_barrier();
        if (row < N) {
            for (uint32_t t = 0; t < bn; t++) {
                float s = dot_u8_16_dm_x(q, dw, mw,
                    l_xq[t][0][sub_lane], l_xq[t][1][sub_lane], l_xq[t][2][sub_lane], l_xq[t][3][sub_lane],
                    l_xs[t][sub_lane], l_sx[t][sub_lane]);
                s = wave_sub_sum(s, ng);
                if (sub_lane == 0u) Y[(uint64_t)(b0 + t) * N + row] = s;
            }
        }
        if (b0 + 8u < B) wg_barrier();
    }
}

__kernel void hc_up_gate_mix_q3f(
    __global const blk_q3f   *W_up,
    __global const act_q8_64 *lo_q8,
    __global const float     *xn,
    __global float           *mixed,
    uint32_t B)
{
    uint32_t lid = lid_x();
    uint32_t ch_in_wg = lid >> 2;
    uint32_t sub_lane = lid & 3u;
    uint32_t ch = wg_x() * 32u + ch_in_wg;
    if (ch >= 2048u) return;

    float acc_b[16];
    for (uint32_t b = 0; b < B; b++) acc_b[b] = 0.0f;
    #pragma clang loop unroll(disable)
    for (int c = 0; c < 4; c++) {
        uint32_t q[16];
        float dw, mw;
        decode_q3f_64(W_up + (uint64_t)(c * 2048u + ch), sub_lane, q, &dw, &mw);
        for (uint32_t b = 0; b < B; b++) {
            float g = dot_u8_16_dm(q, dw, mw, lo_q8 + (uint64_t)b * 4u + sub_lane);
            g = wave_sub_sum(g, 4u);
            if (sub_lane == 0u) acc_b[b] += xn[((uint64_t)b * 4u + (uint32_t)c) * 2048u + ch] * fast_sigmoid(g);
        }
    }
    if (sub_lane == 0u) {
        for (uint32_t b = 0; b < B; b++) mixed[(uint64_t)b * 2048u + ch] = acc_b[b] * 0.25f;
    }
}

/* 8-wave Streaming-Decode LDS-cached Shared-Expert Gate+Up+SiLU Q3F (<= 58 VGPRs, WG=256) */
__kernel void shexp_gate_up_silu_q3f(
    __global const blk_q3f   *W_gate,
    __global const blk_q3f   *W_up,
    __global const act_q8_64 *X_q8,
    __global float           *out,
    uint32_t B)
{
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    uint32_t row  = wg_x() * 8u + wave;
    uint64_t off  = (uint64_t)row * 8u + (lane >> 2);
    uint32_t gi   = lane & 3u;
    const __global blk_q3f *bg = W_gate + off;
    const __global blk_q3f *bu = W_up   + off;

    if (B == 1u) {
        const __global act_q8_64 *ag = X_q8 + lane;
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
        uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float xs = ag->scale, sx = ag->sum_x;
        float sg = wave32_sum(dot_q3f_stream_x(
            *((const __global uint4_t *)&bg->ql[gi * 4u]), *((const __global uint2_t *)&bg->qh[gi * 2u]),
            f16_to_f32(bg->d[gi]), f16_to_f32(bg->m[gi]), x0, x1, x2, x3, xs, sx));
        float su = wave32_sum(dot_q3f_stream_x(
            *((const __global uint4_t *)&bu->ql[gi * 4u]), *((const __global uint2_t *)&bu->qh[gi * 2u]),
            f16_to_f32(bu->d[gi]), f16_to_f32(bu->m[gi]), x0, x1, x2, x3, xs, sx));
        if (lane == 0u) out[row] = fast_silu(sg) * su;
        return;
    }
    __local float   l_xs[8][32];
    __local float   l_sx[8][32];
    __local uint4_t l_xq[8][4][32];
    for (uint32_t b0 = 0; b0 < B; b0 += 8u) {
        uint32_t bn = (B - b0 < 8u) ? (B - b0) : 8u;
        if (wave < bn) {
            const __global act_q8_64 *ag = X_q8 + (uint64_t)(b0 + wave) * 32u + lane;
            l_xs[wave][lane]    = ag->scale;
            l_sx[wave][lane]    = ag->sum_x;
            l_xq[wave][0][lane] = *((const __global uint4_t *)&ag->qs[0]);
            l_xq[wave][1][lane] = *((const __global uint4_t *)&ag->qs[4]);
            l_xq[wave][2][lane] = *((const __global uint4_t *)&ag->qs[8]);
            l_xq[wave][3][lane] = *((const __global uint4_t *)&ag->qs[12]);
        }
        wg_barrier();
        float sg_arr[8];
        {
            float dw = f16_to_f32(bg->d[gi]), mw = f16_to_f32(bg->m[gi]);
            uint4_t lo = *((const __global uint4_t *)&bg->ql[gi * 4u]);
            uint2_t hi = *((const __global uint2_t *)&bg->qh[gi * 2u]);
            for (uint32_t t = 0; t < bn; t++) {
                sg_arr[t] = wave32_sum(dot_q3f_stream_x(lo, hi, dw, mw,
                    l_xq[t][0][lane], l_xq[t][1][lane], l_xq[t][2][lane], l_xq[t][3][lane], l_xs[t][lane], l_sx[t][lane]));
            }
        }
        {
            float dw = f16_to_f32(bu->d[gi]), mw = f16_to_f32(bu->m[gi]);
            uint4_t lo = *((const __global uint4_t *)&bu->ql[gi * 4u]);
            uint2_t hi = *((const __global uint2_t *)&bu->qh[gi * 2u]);
            for (uint32_t t = 0; t < bn; t++) {
                float su = wave32_sum(dot_q3f_stream_x(lo, hi, dw, mw,
                    l_xq[t][0][lane], l_xq[t][1][lane], l_xq[t][2][lane], l_xq[t][3][lane], l_xs[t][lane], l_sx[t][lane]));
                if (lane == 0u) out[(uint64_t)(b0 + t) * 512u + row] = fast_silu(sg_arr[t]) * su;
            }
        }
        if (b0 + 8u < B) wg_barrier();
    }
}

/* 64-row/WG Streaming-Decode FUSED Q3F MoE Gate+Up+SiLU -> DIRECT act_q8_64 (<= 60 VGPRs, blk.39 & blk.40) */
__kernel void moe_gu_q3f(
    __global const blk_q3f   *W_gate,
    __global const blk_q3f   *W_up,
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
    uint32_t gi     = lane & 3u;

    __local float   l_xs[8][32];
    __local float   l_sx[8][32];
    __local uint4_t l_xq[8][4][32];
    __local float   l_out[8][64];

    if (cnt == 1u) {
        uint32_t tok  = uniq_tok_idx[exp_off];
        uint32_t slot = uniq_tok_slot[exp_off];
        const __global act_q8_64 *ag = X_q8 + (uint64_t)tok * 32u + lane;
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
        uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float xs = ag->scale, sx = ag->sum_x;
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 8u; r++) {
            uint32_t row = grp * 64u + r * 8u + wave;
            uint64_t off = ((uint64_t)exp_id * 512u + row) * 8u + (lane >> 2);
            const __global blk_q3f *bg = W_gate + off;
            const __global blk_q3f *bu = W_up   + off;
            float sg = wave32_sum(dot_q3f_stream_x(
                *((const __global uint4_t *)&bg->ql[gi * 4u]), *((const __global uint2_t *)&bg->qh[gi * 2u]),
                f16_to_f32(bg->d[gi]), f16_to_f32(bg->m[gi]), x0, x1, x2, x3, xs, sx));
            float su = wave32_sum(dot_q3f_stream_x(
                *((const __global uint4_t *)&bu->ql[gi * 4u]), *((const __global uint2_t *)&bu->qh[gi * 2u]),
                f16_to_f32(bu->d[gi]), f16_to_f32(bu->m[gi]), x0, x1, x2, x3, xs, sx));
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
            l_xs[wave][lane]    = ag->scale;
            l_sx[wave][lane]    = ag->sum_x;
            l_xq[wave][0][lane] = *((const __global uint4_t *)&ag->qs[0]);
            l_xq[wave][1][lane] = *((const __global uint4_t *)&ag->qs[4]);
            l_xq[wave][2][lane] = *((const __global uint4_t *)&ag->qs[8]);
            l_xq[wave][3][lane] = *((const __global uint4_t *)&ag->qs[12]);
        }
        wg_barrier();
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 8u; r++) {
            uint32_t row = grp * 64u + r * 8u + wave;
            uint64_t off = ((uint64_t)exp_id * 512u + row) * 8u + (lane >> 2);
            const __global blk_q3f *bg = W_gate + off;
            const __global blk_q3f *bu = W_up   + off;
            float sg_arr[8];
            {
                float dw = f16_to_f32(bg->d[gi]), mw = f16_to_f32(bg->m[gi]);
                uint4_t lo = *((const __global uint4_t *)&bg->ql[gi * 4u]);
                uint2_t hi = *((const __global uint2_t *)&bg->qh[gi * 2u]);
                for (uint32_t ci = 0; ci < cn; ci++) {
                    sg_arr[ci] = wave32_sum(dot_q3f_stream_x(lo, hi, dw, mw,
                        l_xq[ci][0][lane], l_xq[ci][1][lane], l_xq[ci][2][lane], l_xq[ci][3][lane], l_xs[ci][lane], l_sx[ci][lane]));
                }
            }
            {
                float dw = f16_to_f32(bu->d[gi]), mw = f16_to_f32(bu->m[gi]);
                uint4_t lo = *((const __global uint4_t *)&bu->ql[gi * 4u]);
                uint2_t hi = *((const __global uint2_t *)&bu->qh[gi * 2u]);
                for (uint32_t ci = 0; ci < cn; ci++) {
                    float su = wave32_sum(dot_q3f_stream_x(lo, hi, dw, mw,
                        l_xq[ci][0][lane], l_xq[ci][1][lane], l_xq[ci][2][lane], l_xq[ci][3][lane], l_xs[ci][lane], l_sx[ci][lane]));
                    if (lane == 0u) l_out[ci][r * 8u + wave] = fast_silu(sg_arr[ci]) * su;
                }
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

/* 256-row/WG (8 rows/subgroup, grid_x=8) LDS-cached Q3F MoE Down */
__kernel void moe_dn_q3f(
    __global const blk_q3f   *W_down,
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
    uint32_t gi     = slane & 3u;

    if (cnt == 1u) {
        uint32_t slot = uniq_tok_slot[exp_off];
        float    rw   = uniq_tok_w[exp_off];
        const __global act_q8_64 *ag = moe_hid_q8 + (uint64_t)slot * 8u + slane;
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
        uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float xs = ag->scale, sx = ag->sum_x;
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 8u; r++) {
            uint32_t row = grp * 256u + r * 32u + row_in_w;
            const __global blk_q3f *bd = W_down + ((uint64_t)exp_id * 2048u + row) * 2u + (slane >> 2);
            float s = wave_sub_sum(dot_q3f_stream_x(
                *((const __global uint4_t *)&bd->ql[gi * 4u]), *((const __global uint2_t *)&bd->qh[gi * 2u]),
                f16_to_f32(bd->d[gi]), f16_to_f32(bd->m[gi]), x0, x1, x2, x3, xs, sx), 8u);
            if (slane == 0u) moe_part[(uint64_t)slot * 2048u + row] = s * rw;
        }
        return;
    }

    __local float    l_xs[8][8];
    __local float    l_sx[8][8];
    __local uint4_t  l_xq[8][4][8];
    __local uint32_t l_slot[8];
    __local float    l_rw[8];
    for (uint32_t c0 = 0; c0 < cnt; c0 += 8u) {
        uint32_t cn = (cnt - c0 < 8u) ? (cnt - c0) : 8u;
        if (lid < cn * 8u) {
            uint32_t ci = lid >> 3;
            uint32_t g  = lid & 7u;
            uint32_t slot = uniq_tok_slot[exp_off + c0 + ci];
            if (g == 0u) { l_slot[ci] = slot; l_rw[ci] = uniq_tok_w[exp_off + c0 + ci]; }
            const __global act_q8_64 *ag = moe_hid_q8 + (uint64_t)slot * 8u + g;
            l_xs[ci][g]    = ag->scale;
            l_sx[ci][g]    = ag->sum_x;
            l_xq[ci][0][g] = *((const __global uint4_t *)&ag->qs[0]);
            l_xq[ci][1][g] = *((const __global uint4_t *)&ag->qs[4]);
            l_xq[ci][2][g] = *((const __global uint4_t *)&ag->qs[8]);
            l_xq[ci][3][g] = *((const __global uint4_t *)&ag->qs[12]);
        }
        wg_barrier();
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 8u; r++) {
            uint32_t row = grp * 256u + r * 32u + row_in_w;
            const __global blk_q3f *bd = W_down + ((uint64_t)exp_id * 2048u + row) * 2u + (slane >> 2);
            uint32_t q[16]; float dw, mw;
            decode_q3f_64(bd, gi, q, &dw, &mw);
            for (uint32_t ci = 0; ci < cn; ci++) {
                float s = dot_u8_16_dm_x(q, dw, mw,
                    l_xq[ci][0][slane], l_xq[ci][1][slane], l_xq[ci][2][slane], l_xq[ci][3][slane],
                    l_xs[ci][slane], l_sx[ci][slane]);
                s = wave_sub_sum(s, 8u);
                if (slane == 0u) moe_part[(uint64_t)l_slot[ci] * 2048u + row] = s * l_rw[ci];
            }
        }
        if (c0 + 8u < cnt) wg_barrier();
    }
}

/* Streaming Q3F_v2 helper (only 6 VGPRs for weights instead of 16) */
static inline float dot_q3f2_stream_x(uint4_t lo, uint2_t hi, float dw, float mw,
                                      uint4_t x0, uint4_t x1, uint4_t x2, uint4_t x3,
                                      float xs, float sx)
{
    uint32_t h0 = hi.x, h1 = hi.y;
    int32_t acc = 0;
    acc = sdot4_us(( lo.x       & 0x03030303u) | ((h0 << 2) & 0x04040404u), x0.x, acc);
    acc = sdot4_us(((lo.x >> 2) & 0x03030303u) | ((h0 << 1) & 0x04040404u), x0.y, acc);
    acc = sdot4_us(((lo.x >> 4) & 0x03030303u) | ( h0       & 0x04040404u), x0.z, acc);
    acc = sdot4_us(((lo.x >> 6) & 0x03030303u) | ((h0 >> 1) & 0x04040404u), x0.w, acc);
    acc = sdot4_us(( lo.y       & 0x03030303u) | ((h0 >> 2) & 0x04040404u), x1.x, acc);
    acc = sdot4_us(((lo.y >> 2) & 0x03030303u) | ((h0 >> 3) & 0x04040404u), x1.y, acc);
    acc = sdot4_us(((lo.y >> 4) & 0x03030303u) | ((h0 >> 4) & 0x04040404u), x1.z, acc);
    acc = sdot4_us(((lo.y >> 6) & 0x03030303u) | ((h0 >> 5) & 0x04040404u), x1.w, acc);
    acc = sdot4_us(( lo.z       & 0x03030303u) | ((h1 << 2) & 0x04040404u), x2.x, acc);
    acc = sdot4_us(((lo.z >> 2) & 0x03030303u) | ((h1 << 1) & 0x04040404u), x2.y, acc);
    acc = sdot4_us(((lo.z >> 4) & 0x03030303u) | ( h1       & 0x04040404u), x2.z, acc);
    acc = sdot4_us(((lo.z >> 6) & 0x03030303u) | ((h1 >> 1) & 0x04040404u), x2.w, acc);
    acc = sdot4_us(( lo.w       & 0x03030303u) | ((h1 >> 2) & 0x04040404u), x3.x, acc);
    acc = sdot4_us(((lo.w >> 2) & 0x03030303u) | ((h1 >> 3) & 0x04040404u), x3.y, acc);
    acc = sdot4_us(((lo.w >> 4) & 0x03030303u) | ((h1 >> 4) & 0x04040404u), x3.z, acc);
    acc = sdot4_us(((lo.w >> 6) & 0x03030303u) | ((h1 >> 5) & 0x04040404u), x3.w, acc);
    return dw * xs * (float)acc + mw * sx;
}

/* BYTE-INTERLEAVED Q3F_v2 (no spread4_to_b04 112 B/256 weights, 15.0+ dB SNR) */
static inline void decode_q3f2_64(const __global blk_q3f *blk, uint32_t gi, uint32_t q[16], float *d_out, float *m_out) {
    *d_out = f16_to_f32(blk->d[gi]);
    *m_out = f16_to_f32(blk->m[gi]);
    uint4_t lo = *((const __global uint4_t *)&blk->ql[gi * 4u]);
    uint2_t hi = *((const __global uint2_t *)&blk->qh[gi * 2u]);
    uint32_t h0 = hi.x, h1 = hi.y;
    q[ 0] = ( lo.x       & 0x03030303u) | ((h0 << 2) & 0x04040404u);
    q[ 1] = ((lo.x >> 2) & 0x03030303u) | ((h0 << 1) & 0x04040404u);
    q[ 2] = ((lo.x >> 4) & 0x03030303u) | ( h0       & 0x04040404u);
    q[ 3] = ((lo.x >> 6) & 0x03030303u) | ((h0 >> 1) & 0x04040404u);
    q[ 4] = ( lo.y       & 0x03030303u) | ((h0 >> 2) & 0x04040404u);
    q[ 5] = ((lo.y >> 2) & 0x03030303u) | ((h0 >> 3) & 0x04040404u);
    q[ 6] = ((lo.y >> 4) & 0x03030303u) | ((h0 >> 4) & 0x04040404u);
    q[ 7] = ((lo.y >> 6) & 0x03030303u) | ((h0 >> 5) & 0x04040404u);
    q[ 8] = ( lo.z       & 0x03030303u) | ((h1 << 2) & 0x04040404u);
    q[ 9] = ((lo.z >> 2) & 0x03030303u) | ((h1 << 1) & 0x04040404u);
    q[10] = ((lo.z >> 4) & 0x03030303u) | ( h1       & 0x04040404u);
    q[11] = ((lo.z >> 6) & 0x03030303u) | ((h1 >> 1) & 0x04040404u);
    q[12] = ( lo.w       & 0x03030303u) | ((h1 >> 2) & 0x04040404u);
    q[13] = ((lo.w >> 2) & 0x03030303u) | ((h1 >> 3) & 0x04040404u);
    q[14] = ((lo.w >> 4) & 0x03030303u) | ((h1 >> 4) & 0x04040404u);
    q[15] = ((lo.w >> 6) & 0x03030303u) | ((h1 >> 5) & 0x04040404u);
}

__kernel void gemm_q3f2_k2048(
    __global const blk_q3f   *W,
    __global const act_q8_64 *X,
    __global float           *Y,
    __global float           *inject,
    uint32_t N, uint32_t K, uint32_t B, uint32_t mode, uint32_t y_stride)
{
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    uint32_t row  = wg_x() * 8u + wave;
    uint32_t nb   = K >> 8;
    uint32_t ng   = K >> 6;

    if (B == 1u) {
        if (row >= N) return;
        const __global blk_q3f *wrow = W + (uint64_t)row * nb;
        float sum = 0.0f;
        for (uint32_t g = lane; g < ng; g += 32u) {
            uint32_t q[16]; float dw, mw;
            decode_q3f2_64(wrow + (g >> 2), g & 3u, q, &dw, &mw);
            sum += dot_u8_16_dm(q, dw, mw, X + g);
        }
        float v = wave32_sum(sum);
        if (lane == 0u) {
            if (mode == 0u) Y[row] = v;
            else if (mode == 1u) {
                v *= 0.25f;
                if (row < 256u) Y[row] = fast_silu(v);
                else if (inject != 0) ((__global float *)inject)[row - 256u] = v;
            } else if (mode == 2u) {
                Y[0u*N + row] += v * (2.0f * fast_sigmoid(inject[0]));
                Y[1u*N + row] += v * (2.0f * fast_sigmoid(inject[1]));
                Y[2u*N + row] += v * (2.0f * fast_sigmoid(inject[2]));
                Y[3u*N + row] += v * (2.0f * fast_sigmoid(inject[3]));
            }
        }
        return;
    }

    __local float   l_xs[8][32];
    __local float   l_sx[8][32];
    __local uint4_t l_xq[8][4][32];
    const __global blk_q3f *wrow = (row < N) ? (W + (uint64_t)row * nb) : W;

    /* Fast K == 2048 path (ng == 32): ZERO sum[8] VGPRs -> <= 58 VGPRs, 24 waves/WGP */
    if (ng == 32u) {
        uint32_t q[16]; float dw = 0.0f, mw = 0.0f;
        if (row < N) decode_q3f2_64(wrow + (lane >> 2), lane & 3u, q, &dw, &mw);
        for (uint32_t b0 = 0; b0 < B; b0 += 8u) {
            uint32_t bn = (B - b0 < 8u) ? (B - b0) : 8u;
            if (wave < bn) {
                const __global act_q8_64 *ag = X + (uint64_t)(b0 + wave) * 32u + lane;
                l_xs[wave][lane]    = ag->scale;
                l_sx[wave][lane]    = ag->sum_x;
                l_xq[wave][0][lane] = *((const __global uint4_t *)&ag->qs[0]);
                l_xq[wave][1][lane] = *((const __global uint4_t *)&ag->qs[4]);
                l_xq[wave][2][lane] = *((const __global uint4_t *)&ag->qs[8]);
                l_xq[wave][3][lane] = *((const __global uint4_t *)&ag->qs[12]);
            }
            wg_barrier();
            if (row < N) {
                for (uint32_t t = 0; t < bn; t++) {
                    float v = wave32_sum(dot_u8_16_dm_x(q, dw, mw,
                        l_xq[t][0][lane], l_xq[t][1][lane], l_xq[t][2][lane], l_xq[t][3][lane],
                        l_xs[t][lane], l_sx[t][lane]));
                    if (lane == 0u) {
                        uint32_t b = b0 + t;
                        if (mode == 0u) Y[(uint64_t)b * y_stride + row] = v;
                        else if (mode == 2u) {
                            const __global float *inj = inject + (uint64_t)b * 4u;
                            __global float *rh = Y + (uint64_t)b * 4u * N + row;
                            rh[0u*N] += v * (2.0f * fast_sigmoid(inj[0]));
                            rh[1u*N] += v * (2.0f * fast_sigmoid(inj[1]));
                            rh[2u*N] += v * (2.0f * fast_sigmoid(inj[2]));
                            rh[3u*N] += v * (2.0f * fast_sigmoid(inj[3]));
                        }
                    }
                }
            }
            if (b0 + 8u < B) wg_barrier();
        }
        return;
    }

    for (uint32_t b0 = 0; b0 < B; b0 += 8u) {
        uint32_t bn = (B - b0 < 8u) ? (B - b0) : 8u;
        float sum[8];
        #pragma unroll
        for (int t = 0; t < 8; t++) sum[t] = 0.0f;
        for (uint32_t g0 = 0; g0 < ng; g0 += 32u) {
            if (wave < bn) {
                const __global act_q8_64 *ag = X + (uint64_t)(b0 + wave) * ng + (g0 + lane);
                l_xs[wave][lane]    = ag->scale;
                l_sx[wave][lane]    = ag->sum_x;
                l_xq[wave][0][lane] = *((const __global uint4_t *)&ag->qs[0]);
                l_xq[wave][1][lane] = *((const __global uint4_t *)&ag->qs[4]);
                l_xq[wave][2][lane] = *((const __global uint4_t *)&ag->qs[8]);
                l_xq[wave][3][lane] = *((const __global uint4_t *)&ag->qs[12]);
            }
            wg_barrier();
            if (row < N) {
                uint32_t g = g0 + lane;
                uint32_t q[16]; float dw, mw;
                decode_q3f2_64(wrow + (g >> 2), g & 3u, q, &dw, &mw);
                for (uint32_t t = 0; t < bn; t++) {
                    sum[t] += dot_u8_16_dm_x(q, dw, mw,
                        l_xq[t][0][lane], l_xq[t][1][lane], l_xq[t][2][lane], l_xq[t][3][lane],
                        l_xs[t][lane], l_sx[t][lane]);
                }
            }
            if (g0 + 32u < ng || b0 + 8u < B) wg_barrier();
        }
        if (row < N) {
            for (uint32_t t = 0; t < bn; t++) {
                float v = wave32_sum(sum[t]);
                if (lane == 0u) {
                    uint32_t b = b0 + t;
                    if (mode == 0u) Y[(uint64_t)b * y_stride + row] = v;
                    else if (mode == 1u) {
                        v *= 0.25f;
                        if (row < 256u) Y[(uint64_t)b * 256u + row] = fast_silu(v);
                        else if (inject != 0) ((__global float *)inject)[(uint64_t)b * 4u + (row - 256u)] = v;
                    } else if (mode == 2u) {
                        const __global float *inj = inject + (uint64_t)b * 4u;
                        __global float *rh = Y + (uint64_t)b * 4u * N + row;
                        rh[0u*N] += v * (2.0f * fast_sigmoid(inj[0]));
                        rh[1u*N] += v * (2.0f * fast_sigmoid(inj[1]));
                        rh[2u*N] += v * (2.0f * fast_sigmoid(inj[2]));
                        rh[3u*N] += v * (2.0f * fast_sigmoid(inj[3]));
                    }
                }
            }
        }
    }
}

/* Dedicated K == 2048 Q3F_v2 GEMM (ZERO sum[8] VGPRs -> <= 58 VGPRs, 24 waves/WGP) */
__kernel void gemm_q3f2_k2048_only(
    __global const blk_q3f   *W,
    __global const act_q8_64 *X,
    __global float           *Y,
    __global float           *inject,
    uint32_t N, uint32_t K, uint32_t B, uint32_t mode, uint32_t y_stride)
{
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    uint32_t row  = wg_x() * 8u + wave;
    (void)K;

    if (B == 1u) {
        if (row >= N) return;
        const __global blk_q3f *blk = W + (uint64_t)row * 8u + (lane >> 2);
        uint32_t q[16]; float dw, mw;
        decode_q3f2_64(blk, lane & 3u, q, &dw, &mw);
        float v = wave32_sum(dot_u8_16_dm(q, dw, mw, X + lane));
        if (lane == 0u) {
            if (mode == 0u) Y[row] = v;
            else if (mode == 2u) {
                Y[0u*N + row] += v * (2.0f * fast_sigmoid(inject[0]));
                Y[1u*N + row] += v * (2.0f * fast_sigmoid(inject[1]));
                Y[2u*N + row] += v * (2.0f * fast_sigmoid(inject[2]));
                Y[3u*N + row] += v * (2.0f * fast_sigmoid(inject[3]));
            }
        }
        return;
    }

    __local float   l_xs[8][32];
    __local float   l_sx[8][32];
    __local uint4_t l_xq[8][4][32];
    uint32_t q[16]; float dw = 0.0f, mw = 0.0f;
    if (row < N) decode_q3f2_64(W + (uint64_t)row * 8u + (lane >> 2), lane & 3u, q, &dw, &mw);

    for (uint32_t b0 = 0; b0 < B; b0 += 8u) {
        uint32_t bn = (B - b0 < 8u) ? (B - b0) : 8u;
        if (wave < bn) {
            const __global act_q8_64 *ag = X + (uint64_t)(b0 + wave) * 32u + lane;
            l_xs[wave][lane]    = ag->scale;
            l_sx[wave][lane]    = ag->sum_x;
            l_xq[wave][0][lane] = *((const __global uint4_t *)&ag->qs[0]);
            l_xq[wave][1][lane] = *((const __global uint4_t *)&ag->qs[4]);
            l_xq[wave][2][lane] = *((const __global uint4_t *)&ag->qs[8]);
            l_xq[wave][3][lane] = *((const __global uint4_t *)&ag->qs[12]);
        }
        wg_barrier();
        if (row < N) {
            for (uint32_t t = 0; t < bn; t++) {
                float v = wave32_sum(dot_u8_16_dm_x(q, dw, mw,
                    l_xq[t][0][lane], l_xq[t][1][lane], l_xq[t][2][lane], l_xq[t][3][lane],
                    l_xs[t][lane], l_sx[t][lane]));
                if (lane == 0u) {
                    uint32_t b = b0 + t;
                    if (mode == 0u) Y[(uint64_t)b * y_stride + row] = v;
                    else if (mode == 2u) {
                        const __global float *inj = inject + (uint64_t)b * 4u;
                        __global float *rh = Y + (uint64_t)b * 4u * N + row;
                        rh[0u*N] += v * (2.0f * fast_sigmoid(inj[0]));
                        rh[1u*N] += v * (2.0f * fast_sigmoid(inj[1]));
                        rh[2u*N] += v * (2.0f * fast_sigmoid(inj[2]));
                        rh[3u*N] += v * (2.0f * fast_sigmoid(inj[3]));
                    }
                }
            }
        }
        if (b0 + 8u < B) wg_barrier();
    }
}

__kernel void gemm_q3f2_smallk(
    __global const blk_q3f   *W,
    __global const act_q8_64 *X,
    __global float           *Y,
    uint32_t N, uint32_t K, uint32_t B)
{
    /* 2 rows per subgroup (K=512 -> 64 rows/WG, HALF ds_load_b128s, <= 52 VGPRs) */
    uint32_t lid = lid_x();
    uint32_t ng  = K >> 6;
    uint32_t row_in_wg = lid / ng;
    uint32_t sub_lane  = lid % ng;
    uint32_t gi = sub_lane & 3u, bi = sub_lane >> 2;
    uint32_t rows_per_wg = 256u / ng;
    uint32_t row0 = wg_x() * (rows_per_wg * 2u) + row_in_wg;
    uint32_t row1 = row0 + rows_per_wg;
    uint32_t nb = K >> 8;

    const __global blk_q3f *b0p = W + (uint64_t)(row0 < N ? row0 : 0u) * nb + bi;
    const __global blk_q3f *b1p = W + (uint64_t)(row1 < N ? row1 : 0u) * nb + bi;
    float d0 = f16_to_f32(b0p->d[gi]), m0 = f16_to_f32(b0p->m[gi]);
    uint4_t lo0 = *((const __global uint4_t *)&b0p->ql[gi * 4u]);
    uint2_t hi0 = *((const __global uint2_t *)&b0p->qh[gi * 2u]);
    float d1 = f16_to_f32(b1p->d[gi]), m1 = f16_to_f32(b1p->m[gi]);
    uint4_t lo1 = *((const __global uint4_t *)&b1p->ql[gi * 4u]);
    uint2_t hi1 = *((const __global uint2_t *)&b1p->qh[gi * 2u]);

    if (B == 1u) {
        const __global act_q8_64 *ag = X + sub_lane;
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
        uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float xs = ag->scale, sx = ag->sum_x;
        float s0 = wave_sub_sum(dot_q3f2_stream_x(lo0, hi0, d0, m0, x0, x1, x2, x3, xs, sx), ng);
        float s1 = wave_sub_sum(dot_q3f2_stream_x(lo1, hi1, d1, m1, x0, x1, x2, x3, xs, sx), ng);
        if (sub_lane == 0u) {
            if (row0 < N) Y[row0] = s0;
            if (row1 < N) Y[row1] = s1;
        }
        return;
    }
    __local float   l_xs[8][8];
    __local float   l_sx[8][8];
    __local uint4_t l_xq[8][4][8];
    for (uint32_t b0 = 0; b0 < B; b0 += 8u) {
        uint32_t bn = (B - b0 < 8u) ? (B - b0) : 8u;
        if (lid < bn * ng) {
            uint32_t t = lid / ng, g = lid % ng;
            const __global act_q8_64 *ag = X + (uint64_t)(b0 + t) * ng + g;
            l_xs[t][g]    = ag->scale;
            l_sx[t][g]    = ag->sum_x;
            l_xq[t][0][g] = *((const __global uint4_t *)&ag->qs[0]);
            l_xq[t][1][g] = *((const __global uint4_t *)&ag->qs[4]);
            l_xq[t][2][g] = *((const __global uint4_t *)&ag->qs[8]);
            l_xq[t][3][g] = *((const __global uint4_t *)&ag->qs[12]);
        }
        wg_barrier();
        for (uint32_t t = 0; t < bn; t++) {
            __asm__ __volatile__("" : "+v"(lo0), "+v"(hi0), "+v"(lo1), "+v"(hi1));
            uint4_t x0 = l_xq[t][0][sub_lane], x1 = l_xq[t][1][sub_lane];
            uint4_t x2 = l_xq[t][2][sub_lane], x3 = l_xq[t][3][sub_lane];
            float xs = l_xs[t][sub_lane], sx = l_sx[t][sub_lane];
            float s0 = wave_sub_sum(dot_q3f2_stream_x(lo0, hi0, d0, m0, x0, x1, x2, x3, xs, sx), ng);
            float s1 = wave_sub_sum(dot_q3f2_stream_x(lo1, hi1, d1, m1, x0, x1, x2, x3, xs, sx), ng);
            if (sub_lane == 0u) {
                if (row0 < N) Y[(uint64_t)(b0 + t) * N + row0] = s0;
                if (row1 < N) Y[(uint64_t)(b0 + t) * N + row1] = s1;
            }
        }
        if (b0 + 8u < B) wg_barrier();
    }
}

/* FUSED HC_UP + SIGMOID + STREAM MIX + DIRECT ACT_Q8_64 QUANT FOR Q3F_v2 */
__kernel void hc_up_gate_mix_quant_q3f2(
    __global const blk_q3f   *W_up,
    __global const act_q8_64 *lo_q8,
    __global const float     *xn,
    __global float           *mixed,
    __global act_q8_64       *mixed_q8,
    uint32_t B)
{
    uint32_t lid      = lid_x();
    uint32_t wave     = lid >> 5;
    uint32_t lane     = lid & 31u;
    uint32_t ch_in_wg = lid >> 2;
    uint32_t sub_lane = lid & 3u;
    uint32_t grp      = wg_x();
    uint32_t ch       = grp * 64u + ch_in_wg;

    __local float   l_xs[8][4];
    __local float   l_sx[8][4];
    __local uint4_t l_xq[8][4][4];
    __local float   l_val[8][64];

    for (uint32_t b0 = 0; b0 < B; b0 += 8u) {
        uint32_t bn = (B - b0 < 8u) ? (B - b0) : 8u;
        if (lid < bn * 4u) {
            uint32_t t = lid >> 2, g = lid & 3u;
            const __global act_q8_64 *ag = lo_q8 + (uint64_t)(b0 + t) * 4u + g;
            l_xs[t][g]    = ag->scale;
            l_sx[t][g]    = ag->sum_x;
            l_xq[t][0][g] = *((const __global uint4_t *)&ag->qs[0]);
            l_xq[t][1][g] = *((const __global uint4_t *)&ag->qs[4]);
            l_xq[t][2][g] = *((const __global uint4_t *)&ag->qs[8]);
            l_xq[t][3][g] = *((const __global uint4_t *)&ag->qs[12]);
        }
        wg_barrier();

        float acc[8];
        #pragma unroll
        for (int t = 0; t < 8; t++) acc[t] = 0.0f;

        #pragma clang loop unroll(disable)
        for (uint32_t c = 0; c < 4u; c++) {
            uint32_t q[16]; float dw, mw;
            decode_q3f2_64(W_up + (uint64_t)(c * 2048u + ch), sub_lane, q, &dw, &mw);
            for (uint32_t t = 0; t < bn; t++) {
                float g = wave_sub_sum(dot_u8_16_dm_x(q, dw, mw,
                    l_xq[t][0][sub_lane], l_xq[t][1][sub_lane], l_xq[t][2][sub_lane], l_xq[t][3][sub_lane],
                    l_xs[t][sub_lane], l_sx[t][sub_lane]), 4u);
                if (sub_lane == 0u) {
                    acc[t] += xn[((uint64_t)(b0 + t) * 4u + c) * 2048u + ch] * fast_sigmoid(g);
                }
            }
        }
        if (sub_lane == 0u) {
            for (uint32_t t = 0; t < bn; t++) {
                float mv = acc[t] * 0.25f;
                mixed[(uint64_t)(b0 + t) * 2048u + ch] = mv;
                l_val[t][ch_in_wg] = mv;
            }
        }
        wg_barrier();
        if (wave < bn) {
            quant_l64_to_act_q8(l_val[wave], mixed_q8 + (uint64_t)(b0 + wave) * 32u + grp, lane);
        }
        if (b0 + 8u < B) wg_barrier();
    }
}

__kernel void shexp_gate_up_silu_q3f2(
    __global const blk_q3f   *W_gate,
    __global const blk_q3f   *W_up,
    __global const act_q8_64 *X_q8,
    __global float           *out,
    uint32_t B)
{
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    uint32_t row  = wg_x() * 8u + wave;
    uint64_t off  = (uint64_t)row * 8u + (lane >> 2);
    uint32_t gi   = lane & 3u;
    const __global blk_q3f *bg = W_gate + off;
    const __global blk_q3f *bu = W_up   + off;

    if (B == 1u) {
        const __global act_q8_64 *ag = X_q8 + lane;
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
        uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float xs = ag->scale, sx = ag->sum_x;
        uint32_t q[16]; float dw, mw;
        decode_q3f2_64(bg, gi, q, &dw, &mw);
        float sg = wave32_sum(dot_u8_16_dm_x(q, dw, mw, x0, x1, x2, x3, xs, sx));
        decode_q3f2_64(bu, gi, q, &dw, &mw);
        float su = wave32_sum(dot_u8_16_dm_x(q, dw, mw, x0, x1, x2, x3, xs, sx));
        if (lane == 0u) out[row] = fast_silu(sg) * su;
        return;
    }
    __local float   l_xs[8][32];
    __local float   l_sx[8][32];
    __local uint4_t l_xq[8][4][32];
    for (uint32_t b0 = 0; b0 < B; b0 += 8u) {
        uint32_t bn = (B - b0 < 8u) ? (B - b0) : 8u;
        if (wave < bn) {
            const __global act_q8_64 *ag = X_q8 + (uint64_t)(b0 + wave) * 32u + lane;
            l_xs[wave][lane]    = ag->scale;
            l_sx[wave][lane]    = ag->sum_x;
            l_xq[wave][0][lane] = *((const __global uint4_t *)&ag->qs[0]);
            l_xq[wave][1][lane] = *((const __global uint4_t *)&ag->qs[4]);
            l_xq[wave][2][lane] = *((const __global uint4_t *)&ag->qs[8]);
            l_xq[wave][3][lane] = *((const __global uint4_t *)&ag->qs[12]);
        }
        wg_barrier();
        float sg_arr[8];
        uint32_t q[16]; float dw, mw;
        decode_q3f2_64(bg, gi, q, &dw, &mw);
        for (uint32_t t = 0; t < bn; t++) {
            sg_arr[t] = wave32_sum(dot_u8_16_dm_x(q, dw, mw,
                l_xq[t][0][lane], l_xq[t][1][lane], l_xq[t][2][lane], l_xq[t][3][lane], l_xs[t][lane], l_sx[t][lane]));
        }
        decode_q3f2_64(bu, gi, q, &dw, &mw);
        for (uint32_t t = 0; t < bn; t++) {
            float su = wave32_sum(dot_u8_16_dm_x(q, dw, mw,
                l_xq[t][0][lane], l_xq[t][1][lane], l_xq[t][2][lane], l_xq[t][3][lane], l_xs[t][lane], l_sx[t][lane]));
            if (lane == 0u) out[(uint64_t)(b0 + t) * 512u + row] = fast_silu(sg_arr[t]) * su;
        }
        if (b0 + 8u < B) wg_barrier();
    }
}

__kernel void moe_gu_q3f2(
    __global const blk_q3f   *W_gate,
    __global const blk_q3f   *W_up,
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
    uint32_t lid = lid_x(), wave = lid >> 5, lane = lid & 31u, grp = wg_x();
    uint32_t exp_id = uniq_exp_id[u], cnt = uniq_tok_cnt[u], exp_off = uniq_exp_off[u], gi = lane & 3u, bi = lane >> 2;

    __local float   l_xs[8][32];
    __local float   l_sx[8][32];
    __local uint4_t l_xq[8][4][32];
    __local float   l_out[8][64];

    if (cnt == 1u) {
        uint32_t tok = uniq_tok_idx[exp_off], slot = uniq_tok_slot[exp_off];
        const __global act_q8_64 *ag = X_q8 + (uint64_t)tok * 32u + lane;
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
        uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float xs = ag->scale, sx = ag->sum_x;
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 8u; r++) {
            uint32_t row = grp * 64u + r * 8u + wave;
            uint64_t off = ((uint64_t)exp_id * 512u + row) * 8u + bi;
            const __global blk_q3f *bg = W_gate + off, *bu = W_up + off;
            float sg = wave32_sum(dot_q3f2_stream_x(
                *((const __global uint4_t *)&bg->ql[gi * 4u]), *((const __global uint2_t *)&bg->qh[gi * 2u]),
                f16_to_f32(bg->d[gi]), f16_to_f32(bg->m[gi]), x0, x1, x2, x3, xs, sx));
            float su = wave32_sum(dot_q3f2_stream_x(
                *((const __global uint4_t *)&bu->ql[gi * 4u]), *((const __global uint2_t *)&bu->qh[gi * 2u]),
                f16_to_f32(bu->d[gi]), f16_to_f32(bu->m[gi]), x0, x1, x2, x3, xs, sx));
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
            l_xs[wave][lane]    = ag->scale;
            l_sx[wave][lane]    = ag->sum_x;
            l_xq[wave][0][lane] = *((const __global uint4_t *)&ag->qs[0]);
            l_xq[wave][1][lane] = *((const __global uint4_t *)&ag->qs[4]);
            l_xq[wave][2][lane] = *((const __global uint4_t *)&ag->qs[8]);
            l_xq[wave][3][lane] = *((const __global uint4_t *)&ag->qs[12]);
        }
        wg_barrier();
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 8u; r++) {
            uint32_t row = grp * 64u + r * 8u + wave;
            uint64_t off = ((uint64_t)exp_id * 512u + row) * 8u + bi;
            const __global blk_q3f *bg = W_gate + off, *bu = W_up + off;
            float dg = f16_to_f32(bg->d[gi]), mg = f16_to_f32(bg->m[gi]);
            uint4_t lg = *((const __global uint4_t *)&bg->ql[gi * 4u]);
            uint2_t hg = *((const __global uint2_t *)&bg->qh[gi * 2u]);
            float du = f16_to_f32(bu->d[gi]), mu = f16_to_f32(bu->m[gi]);
            uint4_t lu = *((const __global uint4_t *)&bu->ql[gi * 4u]);
            uint2_t hu = *((const __global uint2_t *)&bu->qh[gi * 2u]);
            for (uint32_t ci = 0; ci < cn; ci++) {
                __asm__ __volatile__("" : "+v"(lg), "+v"(hg), "+v"(lu), "+v"(hu));
                uint4_t x0 = l_xq[ci][0][lane], x1 = l_xq[ci][1][lane];
                uint4_t x2 = l_xq[ci][2][lane], x3 = l_xq[ci][3][lane];
                float xs = l_xs[ci][lane], sx = l_sx[ci][lane];
                float sg = wave32_sum(dot_q3f2_stream_x(lg, hg, dg, mg, x0, x1, x2, x3, xs, sx));
                float su = wave32_sum(dot_q3f2_stream_x(lu, hu, du, mu, x0, x1, x2, x3, xs, sx));
                if (lane == 0u) l_out[ci][r * 8u + wave] = fast_silu(sg) * su;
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

__kernel void moe_dn_q3f2(
    __global const blk_q3f   *W_down,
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
    uint32_t lid = lid_x(), row_in_w = lid >> 3, slane = lid & 7u, grp = wg_x();
    uint32_t exp_id = uniq_exp_id[u], cnt = uniq_tok_cnt[u], exp_off = uniq_exp_off[u], gi = slane & 3u, bi = slane >> 2;

    if (cnt == 1u) {
        uint32_t slot = uniq_tok_slot[exp_off];
        float    rw   = uniq_tok_w[exp_off];
        const __global act_q8_64 *ag = moe_hid_q8 + (uint64_t)slot * 8u + slane;
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
        uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float xs = ag->scale, sx = ag->sum_x;
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 8u; r++) {
            uint32_t row = grp * 256u + r * 32u + row_in_w;
            const __global blk_q3f *bd = W_down + ((uint64_t)exp_id * 2048u + row) * 2u + bi;
            float s = wave_sub_sum(dot_q3f2_stream_x(
                *((const __global uint4_t *)&bd->ql[gi * 4u]), *((const __global uint2_t *)&bd->qh[gi * 2u]),
                f16_to_f32(bd->d[gi]), f16_to_f32(bd->m[gi]), x0, x1, x2, x3, xs, sx), 8u);
            if (slane == 0u) moe_part[(uint64_t)slot * 2048u + row] = s * rw;
        }
        return;
    }

    __local float    l_xs[8][8];
    __local float    l_sx[8][8];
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
            l_sx[ci][g]    = ag->sum_x;
            l_xq[ci][0][g] = *((const __global uint4_t *)&ag->qs[0]);
            l_xq[ci][1][g] = *((const __global uint4_t *)&ag->qs[4]);
            l_xq[ci][2][g] = *((const __global uint4_t *)&ag->qs[8]);
            l_xq[ci][3][g] = *((const __global uint4_t *)&ag->qs[12]);
        }
        wg_barrier();
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 8u; r++) {
            uint32_t row = grp * 256u + r * 32u + row_in_w;
            const __global blk_q3f *bd = W_down + ((uint64_t)exp_id * 2048u + row) * 2u + bi;
            float dw = f16_to_f32(bd->d[gi]), mw = f16_to_f32(bd->m[gi]);
            uint4_t lo = *((const __global uint4_t *)&bd->ql[gi * 4u]);
            uint2_t hi = *((const __global uint2_t *)&bd->qh[gi * 2u]);
            for (uint32_t ci = 0; ci < cn; ci++) {
                float s = wave_sub_sum(dot_q3f2_stream_x(lo, hi, dw, mw,
                    l_xq[ci][0][slane], l_xq[ci][1][slane], l_xq[ci][2][slane], l_xq[ci][3][slane],
                    l_xs[ci][slane], l_sx[ci][slane]), 8u);
                if (slane == 0u) moe_part[(uint64_t)l_slot[ci] * 2048u + row] = s * l_rw[ci];
            }
        }
        if (c0 + 8u < cnt) wg_barrier();
    }
}

static inline int32_t dot_q3f2_half32_x(uint32_t la, uint32_t lb, uint32_t h, uint4_t xa, uint4_t xb) {
    int32_t acc = 0;
    acc = sdot4_us(( la       & 0x03030303u) | ((h << 2) & 0x04040404u), xa.x, acc);
    acc = sdot4_us(((la >> 2) & 0x03030303u) | ((h << 1) & 0x04040404u), xa.y, acc);
    acc = sdot4_us(((la >> 4) & 0x03030303u) | ( h       & 0x04040404u), xa.z, acc);
    acc = sdot4_us(((la >> 6) & 0x03030303u) | ((h >> 1) & 0x04040404u), xa.w, acc);
    acc = sdot4_us(( lb       & 0x03030303u) | ((h >> 2) & 0x04040404u), xb.x, acc);
    acc = sdot4_us(((lb >> 2) & 0x03030303u) | ((h >> 3) & 0x04040404u), xb.y, acc);
    acc = sdot4_us(((lb >> 4) & 0x03030303u) | ((h >> 4) & 0x04040404u), xb.z, acc);
    acc = sdot4_us(((lb >> 6) & 0x03030303u) | ((h >> 5) & 0x04040404u), xb.w, acc);
    return acc;
}

/* 2-ROW-PER-WAVE K==2048 Q3F_v2 GEMM (16 rows/WG, <= 64 VGPRs via 2-half X loads) */
__kernel void gemm_q3f2_k2048_2r(
    __global const blk_q3f   *W,
    __global const act_q8_64 *X,
    __global float           *Y,
    __global float           *inject,
    uint32_t N, uint32_t K, uint32_t B, uint32_t mode, uint32_t y_stride)
{
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    uint32_t gi   = lane & 3u;
    uint32_t bi   = lane >> 2;
    uint32_t row0 = wg_x() * 16u + wave;
    uint32_t row1 = row0 + 8u;
    (void)K;

    if (B == 1u) {
        const __global act_q8_64 *ag = X + lane;
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
        uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float xs = ag->scale, sx = ag->sum_x;
        if (row0 < N) {
            const __global blk_q3f *b0 = W + (uint64_t)row0 * 8u + bi;
            float v0 = wave32_sum(dot_q3f2_stream_x(
                *((const __global uint4_t *)&b0->ql[gi * 4u]), *((const __global uint2_t *)&b0->qh[gi * 2u]),
                f16_to_f32(b0->d[gi]), f16_to_f32(b0->m[gi]), x0, x1, x2, x3, xs, sx));
            if (lane == 0u) {
                if (mode == 0u) Y[row0] = v0;
                else if (mode == 2u) {
                    Y[0u*N+row0] += v0*(2.0f*fast_sigmoid(inject[0])); Y[1u*N+row0] += v0*(2.0f*fast_sigmoid(inject[1]));
                    Y[2u*N+row0] += v0*(2.0f*fast_sigmoid(inject[2])); Y[3u*N+row0] += v0*(2.0f*fast_sigmoid(inject[3]));
                }
            }
        }
        if (row1 < N) {
            const __global blk_q3f *b1 = W + (uint64_t)row1 * 8u + bi;
            float v1 = wave32_sum(dot_q3f2_stream_x(
                *((const __global uint4_t *)&b1->ql[gi * 4u]), *((const __global uint2_t *)&b1->qh[gi * 2u]),
                f16_to_f32(b1->d[gi]), f16_to_f32(b1->m[gi]), x0, x1, x2, x3, xs, sx));
            if (lane == 0u) {
                if (mode == 0u) Y[row1] = v1;
                else if (mode == 2u) {
                    Y[0u*N+row1] += v1*(2.0f*fast_sigmoid(inject[0])); Y[1u*N+row1] += v1*(2.0f*fast_sigmoid(inject[1]));
                    Y[2u*N+row1] += v1*(2.0f*fast_sigmoid(inject[2])); Y[3u*N+row1] += v1*(2.0f*fast_sigmoid(inject[3]));
                }
            }
        }
        return;
    }

    __local float   l_xs[8][32];
    __local float   l_sx[8][32];
    __local uint4_t l_xq[8][4][32];
    const __global blk_q3f *b0p = W + (uint64_t)(row0 < N ? row0 : 0u) * 8u + bi;
    const __global blk_q3f *b1p = W + (uint64_t)(row1 < N ? row1 : 0u) * 8u + bi;
    float d0 = f16_to_f32(b0p->d[gi]), m0 = f16_to_f32(b0p->m[gi]);
    uint4_t lo0 = *((const __global uint4_t *)&b0p->ql[gi * 4u]);
    uint2_t hi0 = *((const __global uint2_t *)&b0p->qh[gi * 2u]);
    float d1 = f16_to_f32(b1p->d[gi]), m1 = f16_to_f32(b1p->m[gi]);
    uint4_t lo1 = *((const __global uint4_t *)&b1p->ql[gi * 4u]);
    uint2_t hi1 = *((const __global uint2_t *)&b1p->qh[gi * 2u]);

    for (uint32_t b0 = 0; b0 < B; b0 += 8u) {
        uint32_t bn = (B - b0 < 8u) ? (B - b0) : 8u;
        if (wave < bn) {
            const __global act_q8_64 *ag = X + (uint64_t)(b0 + wave) * 32u + lane;
            l_xs[wave][lane]    = ag->scale;
            l_sx[wave][lane]    = ag->sum_x;
            l_xq[wave][0][lane] = *((const __global uint4_t *)&ag->qs[0]);
            l_xq[wave][1][lane] = *((const __global uint4_t *)&ag->qs[4]);
            l_xq[wave][2][lane] = *((const __global uint4_t *)&ag->qs[8]);
            l_xq[wave][3][lane] = *((const __global uint4_t *)&ag->qs[12]);
        }
        wg_barrier();
        for (uint32_t t = 0; t < bn; t++) {
            __asm__ __volatile__("" : "+v"(lo0), "+v"(hi0), "+v"(lo1), "+v"(hi1));
            uint4_t x0 = l_xq[t][0][lane], x1 = l_xq[t][1][lane];
            int32_t a0 = dot_q3f2_half32_x(lo0.x, lo0.y, hi0.x, x0, x1);
            int32_t a1 = dot_q3f2_half32_x(lo1.x, lo1.y, hi1.x, x0, x1);
            uint4_t x2 = l_xq[t][2][lane], x3 = l_xq[t][3][lane];
            a0 += dot_q3f2_half32_x(lo0.z, lo0.w, hi0.y, x2, x3);
            a1 += dot_q3f2_half32_x(lo1.z, lo1.w, hi1.y, x2, x3);
            float xs = l_xs[t][lane], sx = l_sx[t][lane];
            float v0 = wave32_sum(d0 * xs * (float)a0 + m0 * sx);
            float v1 = wave32_sum(d1 * xs * (float)a1 + m1 * sx);
            if (lane == 0u) {
                uint32_t b = b0 + t;
                if (mode == 0u) {
                    if (row0 < N) Y[(uint64_t)b * y_stride + row0] = v0;
                    if (row1 < N) Y[(uint64_t)b * y_stride + row1] = v1;
                } else if (mode == 2u) {
                    const __global float *inj = inject + (uint64_t)b * 4u;
                    float g0 = 2.0f*fast_sigmoid(inj[0]), g1 = 2.0f*fast_sigmoid(inj[1]);
                    float g2 = 2.0f*fast_sigmoid(inj[2]), g3 = 2.0f*fast_sigmoid(inj[3]);
                    if (row0 < N) {
                        __global float *rh = Y + (uint64_t)b * 4u * N + row0;
                        rh[0u*N] += v0*g0; rh[1u*N] += v0*g1; rh[2u*N] += v0*g2; rh[3u*N] += v0*g3;
                    }
                    if (row1 < N) {
                        __global float *rh = Y + (uint64_t)b * 4u * N + row1;
                        rh[0u*N] += v1*g0; rh[1u*N] += v1*g1; rh[2u*N] += v1*g2; rh[3u*N] += v1*g3;
                    }
                }
            }
        }
        if (b0 + 8u < B) wg_barrier();
    }
}

/* ============================================================================
 * Q3F_v2 K=4096 2-row/wave and 1-row/wave GEMM kernels
 * ============================================================================ */

__kernel void gemm_q3f2_k4096_2r(
    __global const blk_q3f   *W,
    __global const act_q8_64 *X,
    __global float           *Y,
    __global float           *inject,
    uint32_t N, uint32_t K, uint32_t B, uint32_t mode, uint32_t y_stride)
{
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    uint32_t gi   = lane & 3u;
    uint32_t bi   = lane >> 2;
    uint32_t row0 = wg_x() * 16u + wave;
    uint32_t row1 = row0 + 8u;
    uint32_t nb   = K >> 8;
    uint32_t ng   = K >> 6;

    if (B == 1u) {
        float v0 = 0.0f, v1 = 0.0f;
        const __global blk_q3f *w0 = W + (uint64_t)(row0 < N ? row0 : 0u) * nb;
        const __global blk_q3f *w1 = W + (uint64_t)(row1 < N ? row1 : 0u) * nb;
        for (uint32_t g0 = 0; g0 < ng; g0 += 32u) {
            uint32_t g = g0 + lane;
            const __global act_q8_64 *ag = X + g;
            const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
            uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            float xs = ag->scale, sx = ag->sum_x;
            uint32_t blk_i = g >> 2;
            if (row0 < N) {
                const __global blk_q3f *b0 = w0 + blk_i;
                v0 += wave32_sum(dot_q3f2_stream_x(*((const __global uint4_t *)&b0->ql[gi * 4u]),
                                                   *((const __global uint2_t *)&b0->qh[gi * 2u]),
                                                   f16_to_f32(b0->d[gi]), f16_to_f32(b0->m[gi]), x0, x1, x2, x3, xs, sx));
            }
            if (row1 < N) {
                const __global blk_q3f *b1 = w1 + blk_i;
                v1 += wave32_sum(dot_q3f2_stream_x(*((const __global uint4_t *)&b1->ql[gi * 4u]),
                                                   *((const __global uint2_t *)&b1->qh[gi * 2u]),
                                                   f16_to_f32(b1->d[gi]), f16_to_f32(b1->m[gi]), x0, x1, x2, x3, xs, sx));
            }
        }
        if (lane == 0u) {
            if (mode == 0u) {
                if (row0 < N) Y[row0] = v0;
                if (row1 < N) Y[row1] = v1;
            } else if (mode == 2u) {
                float g0 = 2.0f*fast_sigmoid(inject[0]), g1 = 2.0f*fast_sigmoid(inject[1]);
                float g2 = 2.0f*fast_sigmoid(inject[2]), g3 = 2.0f*fast_sigmoid(inject[3]);
                if (row0 < N) { Y[0u*N+row0] += v0*g0; Y[1u*N+row0] += v0*g1; Y[2u*N+row0] += v0*g2; Y[3u*N+row0] += v0*g3; }
                if (row1 < N) { Y[0u*N+row1] += v1*g0; Y[1u*N+row1] += v1*g1; Y[2u*N+row1] += v1*g2; Y[3u*N+row1] += v1*g3; }
            }
        }
        return;
    }

    __local float   l_xs[8][32];
    __local float   l_sx[8][32];
    __local uint4_t l_xq[8][4][32];
    __local float   l_acc0[8][8];
    __local float   l_acc1[8][8];
    const __global blk_q3f *w0 = W + (uint64_t)(row0 < N ? row0 : 0u) * nb;
    const __global blk_q3f *w1 = W + (uint64_t)(row1 < N ? row1 : 0u) * nb;

    for (uint32_t b0 = 0; b0 < B; b0 += 8u) {
        uint32_t bn = (B - b0 < 8u) ? (B - b0) : 8u;
        if (lane < bn) { l_acc0[wave][lane] = 0.0f; l_acc1[wave][lane] = 0.0f; }

        for (uint32_t g0 = 0; g0 < ng; g0 += 32u) {
            if (wave < bn) {
                const __global act_q8_64 *ag = X + (uint64_t)(b0 + wave) * ng + (g0 + lane);
                l_xs[wave][lane]    = ag->scale;
                l_sx[wave][lane]    = ag->sum_x;
                l_xq[wave][0][lane] = *((const __global uint4_t *)&ag->qs[0]);
                l_xq[wave][1][lane] = *((const __global uint4_t *)&ag->qs[4]);
                l_xq[wave][2][lane] = *((const __global uint4_t *)&ag->qs[8]);
                l_xq[wave][3][lane] = *((const __global uint4_t *)&ag->qs[12]);
            }
            wg_barrier();

            uint32_t blk_i = (g0 >> 2) + bi;
            const __global blk_q3f *b0p = w0 + blk_i;
            const __global blk_q3f *b1p = w1 + blk_i;
            float d0 = f16_to_f32(b0p->d[gi]), m0 = f16_to_f32(b0p->m[gi]);
            uint4_t lo0 = *((const __global uint4_t *)&b0p->ql[gi * 4u]);
            uint2_t hi0 = *((const __global uint2_t *)&b0p->qh[gi * 2u]);
            float d1 = f16_to_f32(b1p->d[gi]), m1 = f16_to_f32(b1p->m[gi]);
            uint4_t lo1 = *((const __global uint4_t *)&b1p->ql[gi * 4u]);
            uint2_t hi1 = *((const __global uint2_t *)&b1p->qh[gi * 2u]);

            for (uint32_t t = 0; t < bn; t++) {
                __asm__ __volatile__("" : "+v"(lo0), "+v"(hi0), "+v"(lo1), "+v"(hi1));
                uint4_t x0 = l_xq[t][0][lane], x1 = l_xq[t][1][lane];
                int32_t a0 = dot_q3f2_half32_x(lo0.x, lo0.y, hi0.x, x0, x1);
                int32_t a1 = dot_q3f2_half32_x(lo1.x, lo1.y, hi1.x, x0, x1);
                uint4_t x2 = l_xq[t][2][lane], x3 = l_xq[t][3][lane];
                a0 += dot_q3f2_half32_x(lo0.z, lo0.w, hi0.y, x2, x3);
                a1 += dot_q3f2_half32_x(lo1.z, lo1.w, hi1.y, x2, x3);
                float xs = l_xs[t][lane], sx = l_sx[t][lane];
                float p0 = wave32_sum(d0 * xs * (float)a0 + m0 * sx);
                float p1 = wave32_sum(d1 * xs * (float)a1 + m1 * sx);
                if (lane == 0u) { l_acc0[wave][t] += p0; l_acc1[wave][t] += p1; }
            }
            if (g0 + 32u < ng) wg_barrier();
        }
        __asm__ __volatile__("s_waitcnt lgkmcnt(0)" ::: "memory");
        if (lane < bn) {
            uint32_t b = b0 + lane;
            float v0 = l_acc0[wave][lane], v1 = l_acc1[wave][lane];
            if (mode == 0u) {
                if (row0 < N) Y[(uint64_t)b * y_stride + row0] = v0;
                if (row1 < N) Y[(uint64_t)b * y_stride + row1] = v1;
            } else if (mode == 2u) {
                const __global float *inj = inject + (uint64_t)b * 4u;
                float g0 = 2.0f*fast_sigmoid(inj[0]), g1 = 2.0f*fast_sigmoid(inj[1]);
                float g2 = 2.0f*fast_sigmoid(inj[2]), g3 = 2.0f*fast_sigmoid(inj[3]);
                if (row0 < N) {
                    __global float *rh = Y + (uint64_t)b * 4u * N + row0;
                    rh[0u*N] += v0*g0; rh[1u*N] += v0*g1; rh[2u*N] += v0*g2; rh[3u*N] += v0*g3;
                }
                if (row1 < N) {
                    __global float *rh = Y + (uint64_t)b * 4u * N + row1;
                    rh[0u*N] += v1*g0; rh[1u*N] += v1*g1; rh[2u*N] += v1*g2; rh[3u*N] += v1*g3;
                }
            }
        }
        if (b0 + 8u < B) wg_barrier();
    }
}

/* 1-ROW-PER-WAVE K==4096 PREFILL Q3F_v2 GEMM (8 rows/WG, holds BOTH K-halves in 16 VGPRs ONCE across all B=128) */
__kernel void gemm_q3f2_k4096_1r(
    __global const blk_q3f   *W,
    __global const act_q8_64 *X,
    __global float           *Y,
    __global float           *inject,
    uint32_t N, uint32_t K, uint32_t B, uint32_t mode, uint32_t y_stride)
{
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    uint32_t gi   = lane & 3u;
    uint32_t bi   = lane >> 2;
    uint32_t row  = wg_x() * 8u + wave;
    (void)K;

    __local float   l_xs[8][32];
    __local float   l_sx[8][32];
    __local uint4_t l_xq[8][4][32];

    const __global blk_q3f *wrow = W + (uint64_t)(row < N ? row : 0u) * 16u;
    const __global blk_q3f *ba = wrow + bi;
    const __global blk_q3f *bb = wrow + 8u + bi;
    float da = f16_to_f32(ba->d[gi]), ma = f16_to_f32(ba->m[gi]);
    uint4_t loa = *((const __global uint4_t *)&ba->ql[gi * 4u]);
    uint2_t hia = *((const __global uint2_t *)&ba->qh[gi * 2u]);
    float db = f16_to_f32(bb->d[gi]), mb = f16_to_f32(bb->m[gi]);
    uint4_t lob = *((const __global uint4_t *)&bb->ql[gi * 4u]);
    uint2_t hib = *((const __global uint2_t *)&bb->qh[gi * 2u]);

    for (uint32_t b0 = 0; b0 < B; b0 += 8u) {
        uint32_t bn = (B - b0 < 8u) ? (B - b0) : 8u;
        float acc[8];
        if (wave < bn) {
            const __global act_q8_64 *ag = X + (uint64_t)(b0 + wave) * 64u + lane;
            l_xs[wave][lane]    = ag->scale;
            l_sx[wave][lane]    = ag->sum_x;
            l_xq[wave][0][lane] = *((const __global uint4_t *)&ag->qs[0]);
            l_xq[wave][1][lane] = *((const __global uint4_t *)&ag->qs[4]);
            l_xq[wave][2][lane] = *((const __global uint4_t *)&ag->qs[8]);
            l_xq[wave][3][lane] = *((const __global uint4_t *)&ag->qs[12]);
        }
        wg_barrier();
        for (uint32_t t = 0; t < bn; t++) {
            __asm__ __volatile__("" : "+v"(loa), "+v"(hia));
            uint4_t x0 = l_xq[t][0][lane], x1 = l_xq[t][1][lane];
            int32_t a = dot_q3f2_half32_x(loa.x, loa.y, hia.x, x0, x1);
            uint4_t x2 = l_xq[t][2][lane], x3 = l_xq[t][3][lane];
            a += dot_q3f2_half32_x(loa.z, loa.w, hia.y, x2, x3);
            acc[t] = da * l_xs[t][lane] * (float)a + ma * l_sx[t][lane];
        }
        wg_barrier();
        if (wave < bn) {
            const __global act_q8_64 *ag = X + (uint64_t)(b0 + wave) * 64u + (32u + lane);
            l_xs[wave][lane]    = ag->scale;
            l_sx[wave][lane]    = ag->sum_x;
            l_xq[wave][0][lane] = *((const __global uint4_t *)&ag->qs[0]);
            l_xq[wave][1][lane] = *((const __global uint4_t *)&ag->qs[4]);
            l_xq[wave][2][lane] = *((const __global uint4_t *)&ag->qs[8]);
            l_xq[wave][3][lane] = *((const __global uint4_t *)&ag->qs[12]);
        }
        wg_barrier();
        for (uint32_t t = 0; t < bn; t++) {
            __asm__ __volatile__("" : "+v"(lob), "+v"(hib));
            uint4_t x0 = l_xq[t][0][lane], x1 = l_xq[t][1][lane];
            int32_t a = dot_q3f2_half32_x(lob.x, lob.y, hib.x, x0, x1);
            uint4_t x2 = l_xq[t][2][lane], x3 = l_xq[t][3][lane];
            a += dot_q3f2_half32_x(lob.z, lob.w, hib.y, x2, x3);
            float v = wave32_sum(acc[t] + db * l_xs[t][lane] * (float)a + mb * l_sx[t][lane]);
            if (lane == 0u && row < N) {
                uint32_t b = b0 + t;
                if (mode == 0u) Y[(uint64_t)b * y_stride + row] = v;
                else if (mode == 2u) {
                    const __global float *inj = inject + (uint64_t)b * 4u;
                    __global float *rh = Y + (uint64_t)b * 4u * N + row;
                    rh[0u*N] += v * (2.0f * fast_sigmoid(inj[0]));
                    rh[1u*N] += v * (2.0f * fast_sigmoid(inj[1]));
                    rh[2u*N] += v * (2.0f * fast_sigmoid(inj[2]));
                    rh[3u*N] += v * (2.0f * fast_sigmoid(inj[3]));
                }
            }
        }
        if (b0 + 8u < B) wg_barrier();
    }
}

/* FUSED 64-row/WG Shared Expert Gate+Up+SiLU -> DIRECT act_q8_64 (Q3F_v2)
 *   Grid: (512/64 = 8, 1, 1), WG: (256, 1, 1) -> avoids 40 quant_shexp launches & overlaps with moe_gu */
__kernel void shexp_gate_up_silu_q8_q3f2(
    __global const blk_q3f   *W_gate,
    __global const blk_q3f   *W_up,
    __global const act_q8_64 *X_q8,
    __global act_q8_64       *out_q8,
    uint32_t B)
{
    uint32_t lid  = lid_x(), wave = lid >> 5, lane = lid & 31u, grp = wg_x();
    uint32_t gi   = lane & 3u, bi = lane >> 2;

    __local float   l_xs[8][32];
    __local float   l_sx[8][32];
    __local uint4_t l_xq[8][4][32];
    __local float   l_out[8][64];

    if (B == 1u) {
        const __global act_q8_64 *ag = X_q8 + lane;
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
        uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float xs = ag->scale, sx = ag->sum_x;
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 8u; r++) {
            uint32_t row = grp * 64u + r * 8u + wave;
            const __global blk_q3f *bg = W_gate + (uint64_t)row * 8u + bi;
            const __global blk_q3f *bu = W_up   + (uint64_t)row * 8u + bi;
            float sg = wave32_sum(dot_q3f2_stream_x(*((const __global uint4_t *)&bg->ql[gi * 4u]),
                                                    *((const __global uint2_t *)&bg->qh[gi * 2u]),
                                                    f16_to_f32(bg->d[gi]), f16_to_f32(bg->m[gi]), x0, x1, x2, x3, xs, sx));
            float su = wave32_sum(dot_q3f2_stream_x(*((const __global uint4_t *)&bu->ql[gi * 4u]),
                                                    *((const __global uint2_t *)&bu->qh[gi * 2u]),
                                                    f16_to_f32(bu->d[gi]), f16_to_f32(bu->m[gi]), x0, x1, x2, x3, xs, sx));
            if (lane == 0u) l_out[0][r * 8u + wave] = fast_silu(sg) * su;
        }
        wg_barrier();
        if (wave == 0u) quant_l64_to_act_q8(l_out[0], out_q8 + grp, lane);
        return;
    }

    for (uint32_t b0 = 0; b0 < B; b0 += 8u) {
        uint32_t bn = (B - b0 < 8u) ? (B - b0) : 8u;
        if (wave < bn) {
            const __global act_q8_64 *ag = X_q8 + (uint64_t)(b0 + wave) * 32u + lane;
            l_xs[wave][lane]    = ag->scale;
            l_sx[wave][lane]    = ag->sum_x;
            l_xq[wave][0][lane] = *((const __global uint4_t *)&ag->qs[0]);
            l_xq[wave][1][lane] = *((const __global uint4_t *)&ag->qs[4]);
            l_xq[wave][2][lane] = *((const __global uint4_t *)&ag->qs[8]);
            l_xq[wave][3][lane] = *((const __global uint4_t *)&ag->qs[12]);
        }
        wg_barrier();
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 8u; r++) {
            uint32_t row = grp * 64u + r * 8u + wave;
            const __global blk_q3f *bg = W_gate + (uint64_t)row * 8u + bi;
            const __global blk_q3f *bu = W_up   + (uint64_t)row * 8u + bi;
            float dg = f16_to_f32(bg->d[gi]), mg = f16_to_f32(bg->m[gi]);
            uint4_t lg = *((const __global uint4_t *)&bg->ql[gi * 4u]);
            uint2_t hg = *((const __global uint2_t *)&bg->qh[gi * 2u]);
            float du = f16_to_f32(bu->d[gi]), mu = f16_to_f32(bu->m[gi]);
            uint4_t lu = *((const __global uint4_t *)&bu->ql[gi * 4u]);
            uint2_t hu = *((const __global uint2_t *)&bu->qh[gi * 2u]);
            for (uint32_t t = 0; t < bn; t++) {
                __asm__ __volatile__("" : "+v"(lg), "+v"(hg), "+v"(lu), "+v"(hu));
                uint4_t x0 = l_xq[t][0][lane], x1 = l_xq[t][1][lane];
                int32_t ag = dot_q3f2_half32_x(lg.x, lg.y, hg.x, x0, x1);
                int32_t au = dot_q3f2_half32_x(lu.x, lu.y, hu.x, x0, x1);
                uint4_t x2 = l_xq[t][2][lane], x3 = l_xq[t][3][lane];
                ag += dot_q3f2_half32_x(lg.z, lg.w, hg.y, x2, x3);
                au += dot_q3f2_half32_x(lu.z, lu.w, hu.y, x2, x3);
                float xs = l_xs[t][lane], sx = l_sx[t][lane];
                float sg = wave32_sum(dg * xs * (float)ag + mg * sx);
                float su = wave32_sum(du * xs * (float)au + mu * sx);
                if (lane == 0u) l_out[t][r * 8u + wave] = fast_silu(sg) * su;
            }
        }
        wg_barrier();
        if (wave < bn) quant_l64_to_act_q8(l_out[wave], out_q8 + (uint64_t)(b0 + wave) * 8u + grp, lane);
        if (b0 + 8u < B) wg_barrier();
    }
}

/* Same fused quant(lo_f32) + HC_UP + QUANT for Q3F_v2 (v4.q4f compatibility) */
__kernel void hc_up_gate_mix_f32_quant_q3f2(
    __global const blk_q3f *W_up,
    __global const float   *lo_f32,
    __global const float   *xn,
    __global float         *mixed,
    __global act_q8_64     *mixed_q8,
    uint32_t B)
{
    uint32_t lid      = lid_x();
    uint32_t wave     = lid >> 5;
    uint32_t lane     = lid & 31u;
    uint32_t ch_in_wg = lid >> 2;
    uint32_t sub_lane = lid & 3u;
    uint32_t grp      = wg_x();
    uint32_t ch       = grp * 64u + ch_in_wg;

    __local float   l_xs[8][4];
    __local float   l_sx[8][4];
    __local int8_t  l_qb[8][4][64];
    __local float   l_val[8][64];

    for (uint32_t b0 = 0; b0 < B; b0 += 8u) {
        uint32_t bn = (B - b0 < 8u) ? (B - b0) : 8u;
        if (wave < bn) {
            for (uint32_t g = 0; g < 4u; g++) {
                const __global float *src = lo_f32 + (uint64_t)(b0 + wave) * 256u + g * 64u;
                float v0 = src[lane], v1 = src[lane + 32u];
                float amax = fast_fabsf(v0), a1 = fast_fabsf(v1);
                if (a1 > amax) amax = a1;
                amax = wave32_max(amax);
                float sum = wave32_sum(v0 + v1);
                float scale = amax * (1.0f / 127.0f);
                float inv   = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
                int q0 = (int)(v0 * inv + (v0 >= 0.0f ? 0.5f : -0.5f));
                int q1 = (int)(v1 * inv + (v1 >= 0.0f ? 0.5f : -0.5f));
                if (q0 > 127) q0 = 127; else if (q0 < -127) q0 = -127;
                if (q1 > 127) q1 = 127; else if (q1 < -127) q1 = -127;
                if (lane == 0u) { l_xs[wave][g] = scale; l_sx[wave][g] = sum; }
                l_qb[wave][g][lane]       = (int8_t)q0;
                l_qb[wave][g][lane + 32u] = (int8_t)q1;
            }
        }
        wg_barrier();

        float acc[8];
        #pragma unroll
        for (int t = 0; t < 8; t++) acc[t] = 0.0f;

        #pragma clang loop unroll(disable)
        for (uint32_t c = 0; c < 4u; c++) {
            const __global blk_q3f *blk = W_up + (uint64_t)(c * 2048u + ch);
            float   dw = f16_to_f32(blk->d[sub_lane]);
            float   mw = f16_to_f32(blk->m[sub_lane]);
            uint4_t lo = *((const __global uint4_t *)&blk->ql[sub_lane * 4u]);
            uint2_t hi = *((const __global uint2_t *)&blk->qh[sub_lane * 2u]);
            for (uint32_t t = 0; t < bn; t++) {
                const __local uint4_t *qp = (const __local uint4_t *)l_qb[t][sub_lane];
                float g = dot_q3f2_stream_x(lo, hi, dw, mw, qp[0], qp[1], qp[2], qp[3],
                                            l_xs[t][sub_lane], l_sx[t][sub_lane]);
                g = wave_sub_sum(g, 4u);
                if (sub_lane == 0u) acc[t] += xn[((uint64_t)(b0 + t) * 4u + c) * 2048u + ch] * fast_sigmoid(g);
            }
        }
        if (sub_lane == 0u) {
            for (uint32_t t = 0; t < bn; t++) {
                float mv = acc[t] * 0.25f;
                mixed[(uint64_t)(b0 + t) * 2048u + ch] = mv;
                l_val[t][ch_in_wg] = mv;
            }
        }
        wg_barrier();
        if (wave < bn) quant_l64_to_act_q8(l_val[wave], mixed_q8 + (uint64_t)(b0 + wave) * 32u + grp, lane);
        if (b0 + 8u < B) wg_barrier();
    }
}
