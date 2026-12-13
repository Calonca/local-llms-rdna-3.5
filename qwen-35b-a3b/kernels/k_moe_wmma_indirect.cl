/* Indirect-pointer LRU-cached MoE (IQ4_XS, Q4_K, IQ3_S) and WMMA 16x16x16 IQ2/IQ3/IQ4 prefill MoE kernels. */

/* ---------------- Indirect IQ4_XS + Q4_K MoE helpers ---------------- */

#define Q4F_SLAB_GATE_OFF_CL  0u
#define Q4F_SLAB_UP_OFF_CL    557056u
#define Q4F_SLAB_DOWN_OFF_CL  1114112u

/* Branchless 6-cycle register-LUT decoder for 4 IQ4_NL nibbles packed in nib4 (0..15 per byte) -> 4 int8_t
 * kvalues_iq4nl[16] = {-127,-104,-83,-65, -49,-35,-22,-10, 1,13,25,38, 53,69,89,113} */
static inline uint32_t decode_iq4nl_u32(uint32_t nib4) {
    uint32_t sel  = nib4 & 0x07070707u;
    uint32_t lo   = __builtin_amdgcn_perm(0xF6EADDCFu, 0xBFAD9881u, sel);
    uint32_t hi   = __builtin_amdgcn_perm(0x71594535u, 0x26190D01u, sel);
    uint32_t mask = ((nib4 >> 3) & 0x01010101u) * 255u;
    return (hi & mask) | (lo & ~mask);
}

static inline void decode_iq4xs_sub32(const __global uint32_t *blk, uint32_t ib,
                                      uint32_t w[8], float *dl_out)
{
    uint32_t hdr0 = blk[0], hdr1 = blk[1];
    float d = f16_to_f32((uint16_t)(hdr0 & 0xFFFFu));
    uint32_t ls = ((hdr1 >> (4u * ib)) & 0xFu) | (((hdr0 >> (16u + 2u * ib)) & 3u) << 4);
    *dl_out = d * (float)((int32_t)ls - 32);
    const __global uint32_t *qp = blk + 2u + ib * 4u;
    uint32_t q0 = qp[0], q1 = qp[1], q2 = qp[2], q3 = qp[3];
    const uint32_t M4 = 0x0F0F0F0Fu;
    w[0] = decode_iq4nl_u32(q0 & M4);         w[1] = decode_iq4nl_u32(q1 & M4);
    w[2] = decode_iq4nl_u32(q2 & M4);         w[3] = decode_iq4nl_u32(q3 & M4);
    w[4] = decode_iq4nl_u32((q0 >> 4) & M4);  w[5] = decode_iq4nl_u32((q1 >> 4) & M4);
    w[6] = decode_iq4nl_u32((q2 >> 4) & M4);  w[7] = decode_iq4nl_u32((q3 >> 4) & M4);
}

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

/* Indirect-Pointer Scalar IQ4_XS MoE Gate+Up+SiLU -> DIRECT act_q8_64 (Decode & cnt <= max_cnt)
 *   Grid: (8 * 256, max_u, 1), WG: (256, 1, 1) -> 64 rows/WG */
__kernel void moe_gu_iq4xs_indirect(
    __global const uint64_t  *exp_ptrs,
    __global const act_q8_64 *X_q8,
    __global const uint32_t  *n_uniq_ptr,
    __global const uint32_t  *uniq_tok_cnt,
    __global const uint32_t  *uniq_exp_off,
    __global const uint32_t  *uniq_tok_idx,
    __global const uint32_t  *uniq_tok_slot,
    __global act_q8_64       *moe_hid_q8,
    uint32_t min_cnt,
    uint32_t max_cnt)
{
    uint32_t u = wg_y();
    if (u >= n_uniq_ptr[0]) return;
    uint32_t cnt = uniq_tok_cnt[u];
    if (cnt < min_cnt || cnt > max_cnt) return;

    uint32_t lid = lid_x(), wave = lid >> 5, lane = lid & 31u, grp = wg_x();
    uint32_t exp_off = uniq_exp_off[u];
    uint32_t gi = lane & 3u, bi = lane >> 2;
    const __global uint8_t *slab   = (const __global uint8_t *)(exp_ptrs[u]);
    const __global uint8_t *w_gate = slab + Q4F_SLAB_GATE_OFF_CL;
    const __global uint8_t *w_up   = slab + Q4F_SLAB_UP_OFF_CL;

    __local float   l_xs[8][32];
    __local uint4_t l_xq[8][4][32];
    __local float   l_out[8][64];

    if (cnt == 1u) {
        uint32_t tok = uniq_tok_idx[exp_off], slot = uniq_tok_slot[exp_off];
        const __global act_q8_64 *ag = X_q8 + (uint64_t)tok * 32u + lane;
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
        uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float xs = ag->scale;
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 8u; r++) {
            uint32_t row = grp * 64u + r * 8u + wave;
            uint64_t boff = ((uint64_t)row * 8u + bi) * 136u;
            uint32_t w[8];
            float dl0, dl1;
            decode_iq4xs_sub32((const __global uint32_t *)(w_gate + boff), gi * 2u + 0u, w, &dl0);
            int32_t a0 = dot_s8_8(w, x0, x1);
            decode_iq4xs_sub32((const __global uint32_t *)(w_gate + boff), gi * 2u + 1u, w, &dl1);
            int32_t a1 = dot_s8_8(w, x2, x3);
            float sg = wave32_sum((dl0 * (float)a0 + dl1 * (float)a1) * xs);

            decode_iq4xs_sub32((const __global uint32_t *)(w_up + boff), gi * 2u + 0u, w, &dl0);
            a0 = dot_s8_8(w, x0, x1);
            decode_iq4xs_sub32((const __global uint32_t *)(w_up + boff), gi * 2u + 1u, w, &dl1);
            a1 = dot_s8_8(w, x2, x3);
            float su = wave32_sum((dl0 * (float)a0 + dl1 * (float)a1) * xs);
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
            l_xq[wave][0][lane] = *((const __global uint4_t *)&ag->qs[0]);
            l_xq[wave][1][lane] = *((const __global uint4_t *)&ag->qs[4]);
            l_xq[wave][2][lane] = *((const __global uint4_t *)&ag->qs[8]);
            l_xq[wave][3][lane] = *((const __global uint4_t *)&ag->qs[12]);
        }
        wg_barrier();
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 8u; r++) {
            uint32_t row = grp * 64u + r * 8u + wave;
            uint64_t boff = ((uint64_t)row * 8u + bi) * 136u;
            float sg[8], su[8];
            uint32_t w[8];
            float dl;
            /* Gate sub0 + sub1 */
            decode_iq4xs_sub32((const __global uint32_t *)(w_gate + boff), gi * 2u + 0u, w, &dl);
            for (uint32_t ci = 0; ci < cn; ci++) {
                sg[ci] = dl * (float)dot_s8_8(w, l_xq[ci][0][lane], l_xq[ci][1][lane]);
            }
            decode_iq4xs_sub32((const __global uint32_t *)(w_gate + boff), gi * 2u + 1u, w, &dl);
            for (uint32_t ci = 0; ci < cn; ci++) {
                sg[ci] = wave32_sum((sg[ci] + dl * (float)dot_s8_8(w, l_xq[ci][2][lane], l_xq[ci][3][lane])) * l_xs[ci][lane]);
            }
            /* Up sub0 + sub1 */
            decode_iq4xs_sub32((const __global uint32_t *)(w_up + boff), gi * 2u + 0u, w, &dl);
            for (uint32_t ci = 0; ci < cn; ci++) {
                su[ci] = dl * (float)dot_s8_8(w, l_xq[ci][0][lane], l_xq[ci][1][lane]);
            }
            decode_iq4xs_sub32((const __global uint32_t *)(w_up + boff), gi * 2u + 1u, w, &dl);
            for (uint32_t ci = 0; ci < cn; ci++) {
                float uval = wave32_sum((su[ci] + dl * (float)dot_s8_8(w, l_xq[ci][2][lane], l_xq[ci][3][lane])) * l_xs[ci][lane]);
                if (lane == 0u) l_out[ci][r * 8u + wave] = fast_silu(sg[ci]) * uval;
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

/* Indirect-Pointer Scalar Q4_K MoE Down (Decode & cnt <= max_cnt)
 *   Grid: (8 * 256, max_u, 1), WG: (256, 1, 1) -> 256 rows/WG */
__kernel void moe_dn_q4k_indirect(
    __global const uint64_t  *exp_ptrs,
    __global const act_q8_64 *moe_hid_q8,
    __global const uint32_t  *n_uniq_ptr,
    __global const uint32_t  *uniq_tok_cnt,
    __global const uint32_t  *uniq_exp_off,
    __global const uint32_t  *uniq_tok_slot,
    __global const float     *uniq_tok_w,
    __global float           *moe_part,
    uint32_t min_cnt,
    uint32_t max_cnt)
{
    uint32_t u = wg_y();
    if (u >= n_uniq_ptr[0]) return;
    uint32_t cnt = uniq_tok_cnt[u];
    if (cnt < min_cnt || cnt > max_cnt) return;

    uint32_t lid = lid_x(), row_in_w = lid >> 3, slane = lid & 7u, grp = wg_x();
    uint32_t exp_off = uniq_exp_off[u];
    uint32_t gi = slane & 3u, bi = slane >> 2;
    const __global uint8_t *w_down = (const __global uint8_t *)(exp_ptrs[u]) + Q4F_SLAB_DOWN_OFF_CL;
    const uint32_t M4 = 0x0F0F0F0Fu;

    if (cnt == 1u) {
        uint32_t slot = uniq_tok_slot[exp_off];
        float rw = uniq_tok_w[exp_off];
        const __global act_q8_64 *ag = moe_hid_q8 + (uint64_t)slot * 8u + slane;
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
        uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float xs  = ag->scale;
        float sq0 = (float)sum_q8_32(x0, x1);
        float sq1 = (float)sum_q8_32(x2, x3);
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 8u; r++) {
            uint32_t row = grp * 256u + r * 32u + row_in_w;
            const __global uint32_t *blk = (const __global uint32_t *)(w_down + ((uint64_t)row * 2u + bi) * 144u);
            float d1, m1, d2, m2;
            decode_q4k_dm(blk[0], blk[1], blk[2], blk[3], gi, &d1, &m1, &d2, &m2);
            uint4_t q0 = *((const __global uint4_t *)(blk + 4u + gi * 8u));
            uint4_t q1 = *((const __global uint4_t *)(blk + 8u + gi * 8u));
            int32_t a0 = 0, a1 = 0;
            a0 = sdot4_us(q0.x & M4, x0.x, a0); a0 = sdot4_us(q0.y & M4, x0.y, a0);
            a0 = sdot4_us(q0.z & M4, x0.z, a0); a0 = sdot4_us(q0.w & M4, x0.w, a0);
            a0 = sdot4_us(q1.x & M4, x1.x, a0); a0 = sdot4_us(q1.y & M4, x1.y, a0);
            a0 = sdot4_us(q1.z & M4, x1.z, a0); a0 = sdot4_us(q1.w & M4, x1.w, a0);
            a1 = sdot4_us((q0.x >> 4) & M4, x2.x, a1); a1 = sdot4_us((q0.y >> 4) & M4, x2.y, a1);
            a1 = sdot4_us((q0.z >> 4) & M4, x2.z, a1); a1 = sdot4_us((q0.w >> 4) & M4, x2.w, a1);
            a1 = sdot4_us((q1.x >> 4) & M4, x3.x, a1); a1 = sdot4_us((q1.y >> 4) & M4, x3.y, a1);
            a1 = sdot4_us((q1.z >> 4) & M4, x3.z, a1); a1 = sdot4_us((q1.w >> 4) & M4, x3.w, a1);
            float val = ((d1 * (float)a0 + d2 * (float)a1) - (m1 * sq0 + m2 * sq1)) * xs;
            float s = wave_sub_sum(val, 8u);
            if (slane == 0u) moe_part[(uint64_t)slot * 2048u + row] = s * rw;
        }
        return;
    }

    __local float    l_xs[8][8];
    __local float    l_sq0[8][8];
    __local float    l_sq1[8][8];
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
            l_xs[ci][g]    = ag->scale;
            l_sq0[ci][g]   = (float)sum_q8_32(x0, x1);
            l_sq1[ci][g]   = (float)sum_q8_32(x2, x3);
            l_xq[ci][0][g] = x0; l_xq[ci][1][g] = x1;
            l_xq[ci][2][g] = x2; l_xq[ci][3][g] = x3;
        }
        wg_barrier();
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 8u; r++) {
            uint32_t row = grp * 256u + r * 32u + row_in_w;
            const __global uint32_t *blk = (const __global uint32_t *)(w_down + ((uint64_t)row * 2u + bi) * 144u);
            float d1, m1, d2, m2;
            decode_q4k_dm(blk[0], blk[1], blk[2], blk[3], gi, &d1, &m1, &d2, &m2);
            uint4_t q0 = *((const __global uint4_t *)(blk + 4u + gi * 8u));
            uint4_t q1 = *((const __global uint4_t *)(blk + 8u + gi * 8u));
            for (uint32_t ci = 0; ci < cn; ci++) {
                uint4_t x0 = l_xq[ci][0][slane], x1 = l_xq[ci][1][slane];
                uint4_t x2 = l_xq[ci][2][slane], x3 = l_xq[ci][3][slane];
                int32_t a0 = 0, a1 = 0;
                a0 = sdot4_us(q0.x & M4, x0.x, a0); a0 = sdot4_us(q0.y & M4, x0.y, a0);
                a0 = sdot4_us(q0.z & M4, x0.z, a0); a0 = sdot4_us(q0.w & M4, x0.w, a0);
                a0 = sdot4_us(q1.x & M4, x1.x, a0); a0 = sdot4_us(q1.y & M4, x1.y, a0);
                a0 = sdot4_us(q1.z & M4, x1.z, a0); a0 = sdot4_us(q1.w & M4, x1.w, a0);
                a1 = sdot4_us((q0.x >> 4) & M4, x2.x, a1); a1 = sdot4_us((q0.y >> 4) & M4, x2.y, a1);
                a1 = sdot4_us((q0.z >> 4) & M4, x2.z, a1); a1 = sdot4_us((q0.w >> 4) & M4, x2.w, a1);
                a1 = sdot4_us((q1.x >> 4) & M4, x3.x, a1); a1 = sdot4_us((q1.y >> 4) & M4, x3.y, a1);
                a1 = sdot4_us((q1.z >> 4) & M4, x3.z, a1); a1 = sdot4_us((q1.w >> 4) & M4, x3.w, a1);
                float val = ((d1 * (float)a0 + d2 * (float)a1) - (m1 * l_sq0[ci][slane] + m2 * l_sq1[ci][slane])) * l_xs[ci][slane];
                float s = wave_sub_sum(val, 8u);
                if (slane == 0u) moe_part[(uint64_t)l_slot[ci] * 2048u + row] = s * l_rw[ci];
            }
        }
        if (c0 + 8u < cnt) wg_barrier();
    }
}

/* Native RDNA 3.5 WMMA Indirect IQ4_XS MoE Gate+Up+SiLU -> DIRECT act_q8_64 (Prefill cnt >= min_cnt)
 *   Tile: 64 rows x 32 tokens per WG (WG = 128 = 4 waves -> 16 rows x 32 tokens/wave, 19.7 KB LDS)
 *   Grid: (8 * 128, max_u, 1), WG: (128, 1, 1) -> decodes each IQ4_XS block ONCE per 32 tokens */
__kernel void moe_gu_iq4xs_wmma_indirect(
    __global const uint64_t  *exp_ptrs,
    __global const act_q8_64 *X_q8,
    __global const uint32_t  *n_uniq_ptr,
    __global const uint32_t  *uniq_tok_cnt,
    __global const uint32_t  *uniq_exp_off,
    __global const uint32_t  *uniq_tok_idx,
    __global const uint32_t  *uniq_tok_slot,
    __global act_q8_64       *moe_hid_q8,
    uint32_t min_cnt)
{
    uint32_t u = wg_y();
    if (u >= n_uniq_ptr[0]) return;
    uint32_t cnt = uniq_tok_cnt[u];
    if (cnt < min_cnt) return;

    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    uint32_t id16 = lane & 15u;
    uint32_t hi16 = lane >> 4;
    uint32_t grp  = wg_x();
    uint32_t exp_off = uniq_exp_off[u];

    const __global uint8_t *slab   = (const __global uint8_t *)(exp_ptrs[u]);
    const __global uint8_t *w_gate = slab + Q4F_SLAB_GATE_OFF_CL;
    const __global uint8_t *w_up   = slab + Q4F_SLAB_UP_OFF_CL;

    __local union {
        uint32_t w[64][35];           /*  8,960 B */
        float    out[32][65];         /*  8,320 B */
    } l_u;
    __local uint4_t  l_xq[4][32][5];  /* 10,240 B */
    __local float    l_xs[4][32];     /*    512 B -> TOTAL 19.7 KB LDS */
    __local uint32_t l_tok[32];

    uint32_t w_r  = lid >> 1, w_h = lid & 1u; /* 64 rows x 2 halves of 17 u32 */
    uint32_t x_t  = lid >> 2, x_g = lid & 3u; /* 32 tokens x 4 groups */
    uint32_t my_r = wave * 16u + id16;
    const uint32_t M4 = 0x0F0F0F0Fu;

    for (uint32_t c0 = 0; c0 < cnt; c0 += 32u) {
        uint32_t cn = (cnt - c0 < 32u) ? (cnt - c0) : 32u;
        if (lid < cn) l_tok[lid] = uniq_tok_idx[exp_off + c0 + lid];
        wg_barrier();

        float ag0[8] = {0,0,0,0,0,0,0,0}, ag1[8] = {0,0,0,0,0,0,0,0};
        float au0[8] = {0,0,0,0,0,0,0,0}, au1[8] = {0,0,0,0,0,0,0,0};

        #pragma clang loop unroll(disable)
        for (uint32_t bi = 0; bi < 8u; bi++) {
            /* 1. Cooperatively load 32 tokens x 4 groups of X_q8 */
            if (x_t < cn) {
                const __global act_q8_64 *ag = X_q8 + (uint64_t)l_tok[x_t] * 32u + (bi * 4u + x_g);
                const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
                l_xq[x_g][x_t][0] = xp[0]; l_xq[x_g][x_t][1] = xp[1];
                l_xq[x_g][x_t][2] = xp[2]; l_xq[x_g][x_t][3] = xp[3];
                l_xs[x_g][x_t]    = ag->scale;
            } else {
                l_xq[x_g][x_t][0] = (uint4_t)(0u,0u,0u,0u); l_xq[x_g][x_t][1] = (uint4_t)(0u,0u,0u,0u);
                l_xq[x_g][x_t][2] = (uint4_t)(0u,0u,0u,0u); l_xq[x_g][x_t][3] = (uint4_t)(0u,0u,0u,0u);
                l_xs[x_g][x_t]    = 0.0f;
            }
            /* 2. Cooperatively load 64 rows of W_gate block bi (34 u32/row) */
            const __global uint32_t *wgp = (const __global uint32_t *)(w_gate + ((uint64_t)(grp * 64u + w_r) * 8u + bi) * 136u) + w_h * 17u;
            uint32_t dst_off = w_h * 17u;
            #pragma unroll
            for (uint32_t j = 0; j < 17u; j++) l_u.w[w_r][dst_off + j] = wgp[j];
            wg_barrier();

            /* 3. Gate WMMA over 8 sub-blocks of 32 weights */
            uint32_t hdr0 = l_u.w[my_r][0], hdr1 = l_u.w[my_r][1];
            float d_sup = f16_to_f32((uint16_t)(hdr0 & 0xFFFFu));
            #pragma clang loop unroll(disable)
            for (uint32_t ib = 0; ib < 8u; ib++) {
                uint32_t gi = ib >> 1, kc = (ib & 1u) * 2u;
                uint32_t ls = ((hdr1 >> (4u * ib)) & 0xFu) | (((hdr0 >> (16u + 2u * ib)) & 3u) << 4);
                float dl = d_sup * (float)((int32_t)ls - 32);
                uint32_t qo = 2u + ib * 4u;
                uint32_t q0 = l_u.w[my_r][qo+0u], q1 = l_u.w[my_r][qo+1u];
                uint32_t q2 = l_u.w[my_r][qo+2u], q3 = l_u.w[my_r][qo+3u];
                int4_v bw0 = (int4_v)((int32_t)decode_iq4nl_u32(q0 & M4), (int32_t)decode_iq4nl_u32(q1 & M4),
                                      (int32_t)decode_iq4nl_u32(q2 & M4), (int32_t)decode_iq4nl_u32(q3 & M4));
                int4_v bw1 = (int4_v)((int32_t)decode_iq4nl_u32((q0>>4)&M4), (int32_t)decode_iq4nl_u32((q1>>4)&M4),
                                      (int32_t)decode_iq4nl_u32((q2>>4)&M4), (int32_t)decode_iq4nl_u32((q3>>4)&M4));
                int8_v c0 = {0,0,0,0,0,0,0,0}, c1 = {0,0,0,0,0,0,0,0};
                c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][id16][kc+0u]), 1, bw0, c0, 0);
                c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][16u+id16][kc+0u]), 1, bw0, c1, 0);
                c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][id16][kc+1u]), 1, bw1, c0, 0);
                c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][16u+id16][kc+1u]), 1, bw1, c1, 0);
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    uint32_t t0 = hi16 + (uint32_t)(i * 2);
                    ag0[i] += dl * l_xs[gi][t0] * (float)c0[i];
                    ag1[i] += dl * l_xs[gi][16u + t0] * (float)c1[i];
                }
            }
            wg_barrier();

            /* 4. Cooperatively load 64 rows of W_up block bi */
            const __global uint32_t *wup = (const __global uint32_t *)(w_up + ((uint64_t)(grp * 64u + w_r) * 8u + bi) * 136u) + w_h * 17u;
            #pragma unroll
            for (uint32_t j = 0; j < 17u; j++) l_u.w[w_r][dst_off + j] = wup[j];
            wg_barrier();

            /* 5. Up WMMA over 8 sub-blocks of 32 weights */
            hdr0 = l_u.w[my_r][0]; hdr1 = l_u.w[my_r][1];
            d_sup = f16_to_f32((uint16_t)(hdr0 & 0xFFFFu));
            #pragma clang loop unroll(disable)
            for (uint32_t ib = 0; ib < 8u; ib++) {
                uint32_t gi = ib >> 1, kc = (ib & 1u) * 2u;
                uint32_t ls = ((hdr1 >> (4u * ib)) & 0xFu) | (((hdr0 >> (16u + 2u * ib)) & 3u) << 4);
                float dl = d_sup * (float)((int32_t)ls - 32);
                uint32_t qo = 2u + ib * 4u;
                uint32_t q0 = l_u.w[my_r][qo+0u], q1 = l_u.w[my_r][qo+1u];
                uint32_t q2 = l_u.w[my_r][qo+2u], q3 = l_u.w[my_r][qo+3u];
                int4_v bw0 = (int4_v)((int32_t)decode_iq4nl_u32(q0 & M4), (int32_t)decode_iq4nl_u32(q1 & M4),
                                      (int32_t)decode_iq4nl_u32(q2 & M4), (int32_t)decode_iq4nl_u32(q3 & M4));
                int4_v bw1 = (int4_v)((int32_t)decode_iq4nl_u32((q0>>4)&M4), (int32_t)decode_iq4nl_u32((q1>>4)&M4),
                                      (int32_t)decode_iq4nl_u32((q2>>4)&M4), (int32_t)decode_iq4nl_u32((q3>>4)&M4));
                int8_v c0 = {0,0,0,0,0,0,0,0}, c1 = {0,0,0,0,0,0,0,0};
                c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][id16][kc+0u]), 1, bw0, c0, 0);
                c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][16u+id16][kc+0u]), 1, bw0, c1, 0);
                c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][id16][kc+1u]), 1, bw1, c0, 0);
                c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][16u+id16][kc+1u]), 1, bw1, c1, 0);
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    uint32_t t0 = hi16 + (uint32_t)(i * 2);
                    au0[i] += dl * l_xs[gi][t0] * (float)c0[i];
                    au1[i] += dl * l_xs[gi][16u + t0] * (float)c1[i];
                }
            }
            wg_barrier();
        }

        /* 6. SiLU(gate) * up -> l_u.out -> quant_l64_to_act_q8 */
        for (int i = 0; i < 8; i++) {
            uint32_t t0 = hi16 + (uint32_t)(i * 2);
            if (t0 < cn) l_u.out[t0][my_r] = fast_silu(ag0[i]) * au0[i];
            uint32_t t1 = 16u + t0;
            if (t1 < cn) l_u.out[t1][my_r] = fast_silu(ag1[i]) * au1[i];
        }
        wg_barrier();
        for (uint32_t ti = wave; ti < cn; ti += 4u) {
            uint32_t slot = uniq_tok_slot[exp_off + c0 + ti];
            quant_l64_to_act_q8(l_u.out[ti], moe_hid_q8 + (uint64_t)slot * 8u + grp, lane);
        }
        if (c0 + 32u < cnt) wg_barrier();
    }
}

/* Native RDNA 3.5 WMMA Indirect Q4_K MoE Down (Prefill cnt >= min_cnt)
 *   Tile: 64 rows x 32 tokens per WG (WG = 128 = 4 waves -> 16 rows x 32 tokens/wave, 21.0 KB LDS)
 *   Grid: (32 * 128, max_u, 1), WG: (128, 1, 1) */
__kernel void moe_dn_q4k_wmma_indirect(
    __global const uint64_t  *exp_ptrs,
    __global const act_q8_64 *moe_hid_q8,
    __global const uint32_t  *n_uniq_ptr,
    __global const uint32_t  *uniq_tok_cnt,
    __global const uint32_t  *uniq_exp_off,
    __global const uint32_t  *uniq_tok_slot,
    __global const float     *uniq_tok_w,
    __global float           *moe_part,
    uint32_t min_cnt)
{
    uint32_t u = wg_y();
    if (u >= n_uniq_ptr[0]) return;
    uint32_t cnt = uniq_tok_cnt[u];
    if (cnt < min_cnt) return;

    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    uint32_t id16 = lane & 15u;
    uint32_t hi16 = lane >> 4;
    uint32_t grp  = wg_x();
    uint32_t exp_off = uniq_exp_off[u];
    const __global uint8_t *w_down = (const __global uint8_t *)(exp_ptrs[u]) + Q4F_SLAB_DOWN_OFF_CL;

    __local uint32_t l_w[64][37];     /*  9,472 B */
    __local uint4_t  l_xq[4][32][5];  /* 10,240 B */
    __local float    l_xs[4][32];     /*    512 B */
    __local float    l_sq0[4][32];    /*    512 B */
    __local float    l_sq1[4][32];    /*    512 B */
    __local uint32_t l_slot[32];      /*    128 B */
    __local float    l_rw[32];        /*    128 B -> TOTAL 21.0 KB LDS */

    uint32_t w_r  = lid >> 1, w_h = lid & 1u; /* 64 rows x 2 halves of 18 u32 */
    uint32_t x_t  = lid >> 2, x_g = lid & 3u; /* 32 tokens x 4 groups */
    uint32_t my_r = wave * 16u + id16;
    uint32_t row  = grp * 64u + my_r;
    const uint32_t M4 = 0x0F0F0F0Fu;

    for (uint32_t c0 = 0; c0 < cnt; c0 += 32u) {
        uint32_t cn = (cnt - c0 < 32u) ? (cnt - c0) : 32u;
        if (lid < cn) {
            l_slot[lid] = uniq_tok_slot[exp_off + c0 + lid];
            l_rw[lid]   = uniq_tok_w[exp_off + c0 + lid];
        }
        wg_barrier();

        float acc0[8] = {0,0,0,0,0,0,0,0};
        float acc1[8] = {0,0,0,0,0,0,0,0};

        #pragma clang loop unroll(disable)
        for (uint32_t bi = 0; bi < 2u; bi++) {
            if (x_t < cn) {
                const __global act_q8_64 *ag = moe_hid_q8 + (uint64_t)l_slot[x_t] * 8u + (bi * 4u + x_g);
                const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
                uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                l_xq[x_g][x_t][0] = x0; l_xq[x_g][x_t][1] = x1;
                l_xq[x_g][x_t][2] = x2; l_xq[x_g][x_t][3] = x3;
                l_xs[x_g][x_t]    = ag->scale;
                l_sq0[x_g][x_t]   = (float)sum_q8_32(x0, x1);
                l_sq1[x_g][x_t]   = (float)sum_q8_32(x2, x3);
            } else {
                l_xq[x_g][x_t][0] = (uint4_t)(0u,0u,0u,0u); l_xq[x_g][x_t][1] = (uint4_t)(0u,0u,0u,0u);
                l_xq[x_g][x_t][2] = (uint4_t)(0u,0u,0u,0u); l_xq[x_g][x_t][3] = (uint4_t)(0u,0u,0u,0u);
                l_xs[x_g][x_t] = 0.0f; l_sq0[x_g][x_t] = 0.0f; l_sq1[x_g][x_t] = 0.0f;
            }
            const __global uint32_t *wdp = (const __global uint32_t *)(w_down + ((uint64_t)(grp * 64u + w_r) * 2u + bi) * 144u) + w_h * 18u;
            uint32_t dst_off = w_h * 18u;
            #pragma unroll
            for (uint32_t j = 0; j < 18u; j += 2u) {
                l_w[w_r][dst_off + j + 0u] = wdp[j + 0u];
                l_w[w_r][dst_off + j + 1u] = wdp[j + 1u];
            }
            wg_barrier();

            uint32_t hdr0 = l_w[my_r][0], s0 = l_w[my_r][1], s1 = l_w[my_r][2], s2 = l_w[my_r][3];
            #pragma clang loop unroll(disable)
            for (uint32_t gi = 0; gi < 4u; gi++) {
                float d1, m1, d2, m2;
                decode_q4k_dm(hdr0, s0, s1, s2, gi, &d1, &m1, &d2, &m2);
                uint32_t qo = 4u + gi * 8u;
                uint32_t q0 = l_w[my_r][qo+0u], q1 = l_w[my_r][qo+1u], q2 = l_w[my_r][qo+2u], q3 = l_w[my_r][qo+3u];
                uint32_t q4 = l_w[my_r][qo+4u], q5 = l_w[my_r][qo+5u], q6 = l_w[my_r][qo+6u], q7 = l_w[my_r][qo+7u];

                /* Sub-half 0: elems 0..31 (low nibbles, unsigned 0..15) */
                int4_v bw0 = (int4_v)((int32_t)(q0 & M4), (int32_t)(q1 & M4), (int32_t)(q2 & M4), (int32_t)(q3 & M4));
                int4_v bw1 = (int4_v)((int32_t)(q4 & M4), (int32_t)(q5 & M4), (int32_t)(q6 & M4), (int32_t)(q7 & M4));
                int8_v c0 = {0,0,0,0,0,0,0,0}, c1 = {0,0,0,0,0,0,0,0};
                c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][id16][0]), 0, bw0, c0, 0);
                c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][16u+id16][0]), 0, bw0, c1, 0);
                c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][id16][1]), 0, bw1, c0, 0);
                c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][16u+id16][1]), 0, bw1, c1, 0);
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    uint32_t t0 = hi16 + (uint32_t)(i * 2);
                    acc0[i] += (d1 * (float)c0[i] - m1 * l_sq0[gi][t0]) * l_xs[gi][t0];
                    uint32_t t1 = 16u + t0;
                    acc1[i] += (d1 * (float)c1[i] - m1 * l_sq0[gi][t1]) * l_xs[gi][t1];
                }

                /* Sub-half 1: elems 32..63 (high nibbles, unsigned 0..15) */
                bw0 = (int4_v)((int32_t)((q0>>4) & M4), (int32_t)((q1>>4) & M4), (int32_t)((q2>>4) & M4), (int32_t)((q3>>4) & M4));
                bw1 = (int4_v)((int32_t)((q4>>4) & M4), (int32_t)((q5>>4) & M4), (int32_t)((q6>>4) & M4), (int32_t)((q7>>4) & M4));
                c0 = (int8_v){0,0,0,0,0,0,0,0}; c1 = (int8_v){0,0,0,0,0,0,0,0};
                c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][id16][2]), 0, bw0, c0, 0);
                c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][16u+id16][2]), 0, bw0, c1, 0);
                c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][id16][3]), 0, bw1, c0, 0);
                c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][16u+id16][3]), 0, bw1, c1, 0);
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    uint32_t t0 = hi16 + (uint32_t)(i * 2);
                    acc0[i] += (d2 * (float)c0[i] - m2 * l_sq1[gi][t0]) * l_xs[gi][t0];
                    uint32_t t1 = 16u + t0;
                    acc1[i] += (d2 * (float)c1[i] - m2 * l_sq1[gi][t1]) * l_xs[gi][t1];
                }
            }
            if (bi == 0u) wg_barrier();
        }

        for (int i = 0; i < 8; i++) {
            uint32_t t0 = hi16 + (uint32_t)(i * 2);
            if (t0 < cn) moe_part[(uint64_t)l_slot[t0] * 2048u + row] = acc0[i] * l_rw[t0];
            uint32_t t1 = 16u + t0;
            if (t1 < cn) moe_part[(uint64_t)l_slot[t1] * 2048u + row] = acc1[i] * l_rw[t1];
        }
        if (c0 + 32u < cnt) wg_barrier();
    }
}

/* ============================================================================
 * 18. NATIVE RDNA 3.5 WMMA 16x16x16 IQ3/IQ2 MoE KERNELS (B >= 64 PREFILL)
 *     Decodes each IQ grid block ONCE per 32 tokens + 4x WMMA matrix cores
 *     Instantiated for IQ3_S, IQ3_XXS, IQ2_XXS (1-scale) and IQ2_S, IQ2_XS (2-scale).
 *     ALL prv=0B
 * ============================================================================ */

#define DEFINE_MOE_IQ_WMMA_1SC(SUFFIX, BLK_BYTES, DECODE_FN) \
__kernel void moe_gu_##SUFFIX##_wmma( \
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
    uint32_t lid  = lid_x(), wave = lid >> 5, lane = lid & 31u; \
    uint32_t id16 = lane & 15u, hi16 = lane >> 4, grp = wg_x(); \
    uint32_t exp_id = uniq_exp_id[u], cnt = uniq_tok_cnt[u], exp_off = uniq_exp_off[u]; \
    uint32_t my_r = wave * 16u + id16; \
    uint32_t row  = grp * 64u + my_r; \
    uint32_t x_t  = lid >> 2, x_g = lid & 3u; \
    __local uint4_t  l_xq[4][32][5]; \
    __local float    l_xs[4][32]; \
    __local float    l_out[32][65]; \
    __local uint32_t l_tok[32]; \
    uint64_t row_base = ((uint64_t)exp_id * 512u + row) * (8u * (uint64_t)(BLK_BYTES)); \
    for (uint32_t c0 = 0; c0 < cnt; c0 += 32u) { \
        uint32_t cn = (cnt - c0 < 32u) ? (cnt - c0) : 32u; \
        if (lid < cn) l_tok[lid] = uniq_tok_idx[exp_off + c0 + lid]; \
        wg_barrier(); \
        _Pragma("clang loop unroll(disable)") \
        for (uint32_t pass = 0; pass < 2u; pass++) { \
            const __global uint8_t *W_cur = (pass == 0u) ? W_gate : W_up; \
            float acc0[8] = {0,0,0,0,0,0,0,0}, acc1[8] = {0,0,0,0,0,0,0,0}; \
            _Pragma("clang loop unroll(disable)") \
            for (uint32_t bi = 0; bi < 8u; bi++) { \
                if (x_t < cn) { \
                    const __global act_q8_64 *ag = X_q8 + (uint64_t)l_tok[x_t] * 32u + (bi * 4u + x_g); \
                    const __global uint4_t *xp = (const __global uint4_t *)ag->qs; \
                    l_xq[x_g][x_t][0] = xp[0]; l_xq[x_g][x_t][1] = xp[1]; \
                    l_xq[x_g][x_t][2] = xp[2]; l_xq[x_g][x_t][3] = xp[3]; \
                    l_xs[x_g][x_t]    = ag->scale; \
                } else { \
                    l_xq[x_g][x_t][0] = (uint4_t)(0u,0u,0u,0u); l_xq[x_g][x_t][1] = (uint4_t)(0u,0u,0u,0u); \
                    l_xq[x_g][x_t][2] = (uint4_t)(0u,0u,0u,0u); l_xq[x_g][x_t][3] = (uint4_t)(0u,0u,0u,0u); \
                    l_xs[x_g][x_t]    = 0.0f; \
                } \
                wg_barrier(); \
                const __global uint8_t *blk = W_cur + row_base + (uint64_t)bi * (BLK_BYTES); \
                float ds = iq_block_d_std(blk); \
                _Pragma("clang loop unroll(disable)") \
                for (uint32_t ib = 0; ib < 8u; ib++) { \
                    uint32_t gi = ib >> 1, kc = (ib & 1u) * 2u; \
                    uint32_t w8[8]; float db; \
                    DECODE_FN(blk, ib, ds, w8, &db); \
                    int4_v bw0 = (int4_v)((int32_t)w8[0], (int32_t)w8[1], (int32_t)w8[2], (int32_t)w8[3]); \
                    int4_v bw1 = (int4_v)((int32_t)w8[4], (int32_t)w8[5], (int32_t)w8[6], (int32_t)w8[7]); \
                    int8_v c0 = {0,0,0,0,0,0,0,0}, c1 = {0,0,0,0,0,0,0,0}; \
                    c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][id16][kc+0u]), 1, bw0, c0, 0); \
                    c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][16u+id16][kc+0u]), 1, bw0, c1, 0); \
                    c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][id16][kc+1u]), 1, bw1, c0, 0); \
                    c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][16u+id16][kc+1u]), 1, bw1, c1, 0); \
                    for (int i = 0; i < 8; i++) { \
                        uint32_t t0 = hi16 + (uint32_t)(i * 2); \
                        acc0[i] += db * l_xs[gi][t0] * (float)c0[i]; \
                        acc1[i] += db * l_xs[gi][16u + t0] * (float)c1[i]; \
                    } \
                } \
                wg_barrier(); \
            } \
            if (pass == 0u) { \
                for (int i = 0; i < 8; i++) { \
                    uint32_t t0 = hi16 + (uint32_t)(i * 2); \
                    if (t0 < cn) l_out[t0][my_r] = fast_silu(acc0[i]); \
                    uint32_t t1 = 16u + t0; \
                    if (t1 < cn) l_out[t1][my_r] = fast_silu(acc1[i]); \
                } \
            } else { \
                for (int i = 0; i < 8; i++) { \
                    uint32_t t0 = hi16 + (uint32_t)(i * 2); \
                    if (t0 < cn) l_out[t0][my_r] *= acc0[i]; \
                    uint32_t t1 = 16u + t0; \
                    if (t1 < cn) l_out[t1][my_r] *= acc1[i]; \
                } \
            } \
        } \
        wg_barrier(); \
        for (uint32_t ti = wave; ti < cn; ti += 4u) { \
            uint32_t slot = uniq_tok_slot[exp_off + c0 + ti]; \
            quant_l64_to_act_q8(l_out[ti], moe_hid_q8 + (uint64_t)slot * 8u + grp, lane); \
        } \
        if (c0 + 32u < cnt) wg_barrier(); \
    } \
} \
__kernel void moe_dn_##SUFFIX##_wmma( \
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
    uint32_t lid  = lid_x(), wave = lid >> 5, lane = lid & 31u; \
    uint32_t id16 = lane & 15u, hi16 = lane >> 4, grp = wg_x(); \
    uint32_t exp_id = uniq_exp_id[u], cnt = uniq_tok_cnt[u], exp_off = uniq_exp_off[u]; \
    uint32_t my_r = wave * 16u + id16; \
    uint32_t row  = grp * 64u + my_r; \
    uint32_t x_t  = lid >> 2, x_g = lid & 3u; \
    __local uint4_t  l_xq[4][32][5]; \
    __local float    l_xs[4][32]; \
    __local uint32_t l_slot[32]; \
    __local float    l_rw[32]; \
    uint64_t row_base = ((uint64_t)exp_id * 2048u + row) * (2u * (uint64_t)(BLK_BYTES)); \
    for (uint32_t c0 = 0; c0 < cnt; c0 += 32u) { \
        uint32_t cn = (cnt - c0 < 32u) ? (cnt - c0) : 32u; \
        if (lid < cn) { \
            l_slot[lid] = uniq_tok_slot[exp_off + c0 + lid]; \
            l_rw[lid]   = uniq_tok_w[exp_off + c0 + lid]; \
        } \
        wg_barrier(); \
        float acc0[8] = {0,0,0,0,0,0,0,0}, acc1[8] = {0,0,0,0,0,0,0,0}; \
        _Pragma("clang loop unroll(disable)") \
        for (uint32_t bi = 0; bi < 2u; bi++) { \
            if (x_t < cn) { \
                const __global act_q8_64 *ag = moe_hid_q8 + (uint64_t)l_slot[x_t] * 8u + (bi * 4u + x_g); \
                const __global uint4_t *xp = (const __global uint4_t *)ag->qs; \
                l_xq[x_g][x_t][0] = xp[0]; l_xq[x_g][x_t][1] = xp[1]; \
                l_xq[x_g][x_t][2] = xp[2]; l_xq[x_g][x_t][3] = xp[3]; \
                l_xs[x_g][x_t]    = ag->scale; \
            } else { \
                l_xq[x_g][x_t][0] = (uint4_t)(0u,0u,0u,0u); l_xq[x_g][x_t][1] = (uint4_t)(0u,0u,0u,0u); \
                l_xq[x_g][x_t][2] = (uint4_t)(0u,0u,0u,0u); l_xq[x_g][x_t][3] = (uint4_t)(0u,0u,0u,0u); \
                l_xs[x_g][x_t]    = 0.0f; \
            } \
            wg_barrier(); \
            const __global uint8_t *bd = W_down + row_base + (uint64_t)bi * (BLK_BYTES); \
            float dd = iq_block_d_std(bd); \
            _Pragma("clang loop unroll(disable)") \
            for (uint32_t ib = 0; ib < 8u; ib++) { \
                uint32_t gi = ib >> 1, kc = (ib & 1u) * 2u; \
                uint32_t w8[8]; float db; \
                DECODE_FN(bd, ib, dd, w8, &db); \
                int4_v bw0 = (int4_v)((int32_t)w8[0], (int32_t)w8[1], (int32_t)w8[2], (int32_t)w8[3]); \
                int4_v bw1 = (int4_v)((int32_t)w8[4], (int32_t)w8[5], (int32_t)w8[6], (int32_t)w8[7]); \
                int8_v c0 = {0,0,0,0,0,0,0,0}, c1 = {0,0,0,0,0,0,0,0}; \
                c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][id16][kc+0u]), 1, bw0, c0, 0); \
                c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][16u+id16][kc+0u]), 1, bw0, c1, 0); \
                c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][id16][kc+1u]), 1, bw1, c0, 0); \
                c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][16u+id16][kc+1u]), 1, bw1, c1, 0); \
                for (int i = 0; i < 8; i++) { \
                    uint32_t t0 = hi16 + (uint32_t)(i * 2); \
                    acc0[i] += db * l_xs[gi][t0] * (float)c0[i]; \
                    acc1[i] += db * l_xs[gi][16u + t0] * (float)c1[i]; \
                } \
            } \
            if (bi == 0u) wg_barrier(); \
        } \
        for (int i = 0; i < 8; i++) { \
            uint32_t t0 = hi16 + (uint32_t)(i * 2); \
            if (t0 < cn) moe_part[(uint64_t)l_slot[t0] * 2048u + row] = acc0[i] * l_rw[t0]; \
            uint32_t t1 = 16u + t0; \
            if (t1 < cn) moe_part[(uint64_t)l_slot[t1] * 2048u + row] = acc1[i] * l_rw[t1]; \
        } \
        if (c0 + 32u < cnt) wg_barrier(); \
    } \
}

#define DEFINE_MOE_IQ_WMMA_2SC(SUFFIX, BLK_BYTES, DECODE_FN) \
__kernel void moe_gu_##SUFFIX##_wmma( \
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
    uint32_t lid  = lid_x(), wave = lid >> 5, lane = lid & 31u; \
    uint32_t id16 = lane & 15u, hi16 = lane >> 4, grp = wg_x(); \
    uint32_t exp_id = uniq_exp_id[u], cnt = uniq_tok_cnt[u], exp_off = uniq_exp_off[u]; \
    uint32_t my_r = wave * 16u + id16; \
    uint32_t row  = grp * 64u + my_r; \
    uint32_t x_t  = lid >> 2, x_g = lid & 3u; \
    __local uint4_t  l_xq[4][32][5]; \
    __local float    l_xs[4][32]; \
    __local float    l_out[32][65]; \
    __local uint32_t l_tok[32]; \
    uint64_t row_base = ((uint64_t)exp_id * 512u + row) * (8u * (uint64_t)(BLK_BYTES)); \
    for (uint32_t c0 = 0; c0 < cnt; c0 += 32u) { \
        uint32_t cn = (cnt - c0 < 32u) ? (cnt - c0) : 32u; \
        if (lid < cn) l_tok[lid] = uniq_tok_idx[exp_off + c0 + lid]; \
        wg_barrier(); \
        _Pragma("clang loop unroll(disable)") \
        for (uint32_t pass = 0; pass < 2u; pass++) { \
            const __global uint8_t *W_cur = (pass == 0u) ? W_gate : W_up; \
            float acc0[8] = {0,0,0,0,0,0,0,0}, acc1[8] = {0,0,0,0,0,0,0,0}; \
            _Pragma("clang loop unroll(disable)") \
            for (uint32_t bi = 0; bi < 8u; bi++) { \
                if (x_t < cn) { \
                    const __global act_q8_64 *ag = X_q8 + (uint64_t)l_tok[x_t] * 32u + (bi * 4u + x_g); \
                    const __global uint4_t *xp = (const __global uint4_t *)ag->qs; \
                    l_xq[x_g][x_t][0] = xp[0]; l_xq[x_g][x_t][1] = xp[1]; \
                    l_xq[x_g][x_t][2] = xp[2]; l_xq[x_g][x_t][3] = xp[3]; \
                    l_xs[x_g][x_t]    = ag->scale; \
                } else { \
                    l_xq[x_g][x_t][0] = (uint4_t)(0u,0u,0u,0u); l_xq[x_g][x_t][1] = (uint4_t)(0u,0u,0u,0u); \
                    l_xq[x_g][x_t][2] = (uint4_t)(0u,0u,0u,0u); l_xq[x_g][x_t][3] = (uint4_t)(0u,0u,0u,0u); \
                    l_xs[x_g][x_t]    = 0.0f; \
                } \
                wg_barrier(); \
                const __global uint8_t *blk = W_cur + row_base + (uint64_t)bi * (BLK_BYTES); \
                float ds = iq_block_d_std(blk); \
                _Pragma("clang loop unroll(disable)") \
                for (uint32_t ib = 0; ib < 8u; ib++) { \
                    uint32_t gi = ib >> 1, kc = (ib & 1u) * 2u; \
                    uint32_t w8[8]; float db0, db1; \
                    DECODE_FN(blk, ib, ds, w8, &db0, &db1); \
                    int4_v bw0 = (int4_v)((int32_t)w8[0], (int32_t)w8[1], (int32_t)w8[2], (int32_t)w8[3]); \
                    int4_v bw1 = (int4_v)((int32_t)w8[4], (int32_t)w8[5], (int32_t)w8[6], (int32_t)w8[7]); \
                    int8_v c0 = {0,0,0,0,0,0,0,0}, c1 = {0,0,0,0,0,0,0,0}; \
                    c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][id16][kc+0u]), 1, bw0, c0, 0); \
                    c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][16u+id16][kc+0u]), 1, bw0, c1, 0); \
                    for (int i = 0; i < 8; i++) { \
                        uint32_t t0 = hi16 + (uint32_t)(i * 2); \
                        acc0[i] += db0 * l_xs[gi][t0] * (float)c0[i]; \
                        acc1[i] += db0 * l_xs[gi][16u + t0] * (float)c1[i]; \
                    } \
                    c0 = (int8_v){0,0,0,0,0,0,0,0}; c1 = (int8_v){0,0,0,0,0,0,0,0}; \
                    c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][id16][kc+1u]), 1, bw1, c0, 0); \
                    c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][16u+id16][kc+1u]), 1, bw1, c1, 0); \
                    for (int i = 0; i < 8; i++) { \
                        uint32_t t0 = hi16 + (uint32_t)(i * 2); \
                        acc0[i] += db1 * l_xs[gi][t0] * (float)c0[i]; \
                        acc1[i] += db1 * l_xs[gi][16u + t0] * (float)c1[i]; \
                    } \
                } \
                wg_barrier(); \
            } \
            if (pass == 0u) { \
                for (int i = 0; i < 8; i++) { \
                    uint32_t t0 = hi16 + (uint32_t)(i * 2); \
                    if (t0 < cn) l_out[t0][my_r] = fast_silu(acc0[i]); \
                    uint32_t t1 = 16u + t0; \
                    if (t1 < cn) l_out[t1][my_r] = fast_silu(acc1[i]); \
                } \
            } else { \
                for (int i = 0; i < 8; i++) { \
                    uint32_t t0 = hi16 + (uint32_t)(i * 2); \
                    if (t0 < cn) l_out[t0][my_r] *= acc0[i]; \
                    uint32_t t1 = 16u + t0; \
                    if (t1 < cn) l_out[t1][my_r] *= acc1[i]; \
                } \
            } \
        } \
        wg_barrier(); \
        for (uint32_t ti = wave; ti < cn; ti += 4u) { \
            uint32_t slot = uniq_tok_slot[exp_off + c0 + ti]; \
            quant_l64_to_act_q8(l_out[ti], moe_hid_q8 + (uint64_t)slot * 8u + grp, lane); \
        } \
        if (c0 + 32u < cnt) wg_barrier(); \
    } \
} \
__kernel void moe_dn_##SUFFIX##_wmma( \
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
    uint32_t lid  = lid_x(), wave = lid >> 5, lane = lid & 31u; \
    uint32_t id16 = lane & 15u, hi16 = lane >> 4, grp = wg_x(); \
    uint32_t exp_id = uniq_exp_id[u], cnt = uniq_tok_cnt[u], exp_off = uniq_exp_off[u]; \
    uint32_t my_r = wave * 16u + id16; \
    uint32_t row  = grp * 64u + my_r; \
    uint32_t x_t  = lid >> 2, x_g = lid & 3u; \
    __local uint4_t  l_xq[4][32][5]; \
    __local float    l_xs[4][32]; \
    __local uint32_t l_slot[32]; \
    __local float    l_rw[32]; \
    uint64_t row_base = ((uint64_t)exp_id * 2048u + row) * (2u * (uint64_t)(BLK_BYTES)); \
    for (uint32_t c0 = 0; c0 < cnt; c0 += 32u) { \
        uint32_t cn = (cnt - c0 < 32u) ? (cnt - c0) : 32u; \
        if (lid < cn) { \
            l_slot[lid] = uniq_tok_slot[exp_off + c0 + lid]; \
            l_rw[lid]   = uniq_tok_w[exp_off + c0 + lid]; \
        } \
        wg_barrier(); \
        float acc0[8] = {0,0,0,0,0,0,0,0}, acc1[8] = {0,0,0,0,0,0,0,0}; \
        _Pragma("clang loop unroll(disable)") \
        for (uint32_t bi = 0; bi < 2u; bi++) { \
            if (x_t < cn) { \
                const __global act_q8_64 *ag = moe_hid_q8 + (uint64_t)l_slot[x_t] * 8u + (bi * 4u + x_g); \
                const __global uint4_t *xp = (const __global uint4_t *)ag->qs; \
                l_xq[x_g][x_t][0] = xp[0]; l_xq[x_g][x_t][1] = xp[1]; \
                l_xq[x_g][x_t][2] = xp[2]; l_xq[x_g][x_t][3] = xp[3]; \
                l_xs[x_g][x_t]    = ag->scale; \
            } else { \
                l_xq[x_g][x_t][0] = (uint4_t)(0u,0u,0u,0u); l_xq[x_g][x_t][1] = (uint4_t)(0u,0u,0u,0u); \
                l_xq[x_g][x_t][2] = (uint4_t)(0u,0u,0u,0u); l_xq[x_g][x_t][3] = (uint4_t)(0u,0u,0u,0u); \
                l_xs[x_g][x_t]    = 0.0f; \
            } \
            wg_barrier(); \
            const __global uint8_t *bd = W_down + row_base + (uint64_t)bi * (BLK_BYTES); \
            float dd = iq_block_d_std(bd); \
            _Pragma("clang loop unroll(disable)") \
            for (uint32_t ib = 0; ib < 8u; ib++) { \
                uint32_t gi = ib >> 1, kc = (ib & 1u) * 2u; \
                uint32_t w8[8]; float db0, db1; \
                DECODE_FN(bd, ib, dd, w8, &db0, &db1); \
                int4_v bw0 = (int4_v)((int32_t)w8[0], (int32_t)w8[1], (int32_t)w8[2], (int32_t)w8[3]); \
                int4_v bw1 = (int4_v)((int32_t)w8[4], (int32_t)w8[5], (int32_t)w8[6], (int32_t)w8[7]); \
                int8_v c0 = {0,0,0,0,0,0,0,0}, c1 = {0,0,0,0,0,0,0,0}; \
                c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][id16][kc+0u]), 1, bw0, c0, 0); \
                c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][16u+id16][kc+0u]), 1, bw0, c1, 0); \
                for (int i = 0; i < 8; i++) { \
                    uint32_t t0 = hi16 + (uint32_t)(i * 2); \
                    acc0[i] += db0 * l_xs[gi][t0] * (float)c0[i]; \
                    acc1[i] += db0 * l_xs[gi][16u + t0] * (float)c1[i]; \
                } \
                c0 = (int8_v){0,0,0,0,0,0,0,0}; c1 = (int8_v){0,0,0,0,0,0,0,0}; \
                c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][id16][kc+1u]), 1, bw1, c0, 0); \
                c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][16u+id16][kc+1u]), 1, bw1, c1, 0); \
                for (int i = 0; i < 8; i++) { \
                    uint32_t t0 = hi16 + (uint32_t)(i * 2); \
                    acc0[i] += db1 * l_xs[gi][t0] * (float)c0[i]; \
                    acc1[i] += db1 * l_xs[gi][16u + t0] * (float)c1[i]; \
                } \
            } \
            if (bi == 0u) wg_barrier(); \
        } \
        for (int i = 0; i < 8; i++) { \
            uint32_t t0 = hi16 + (uint32_t)(i * 2); \
            if (t0 < cn) moe_part[(uint64_t)l_slot[t0] * 2048u + row] = acc0[i] * l_rw[t0]; \
            uint32_t t1 = 16u + t0; \
            if (t1 < cn) moe_part[(uint64_t)l_slot[t1] * 2048u + row] = acc1[i] * l_rw[t1]; \
        } \
        if (c0 + 32u < cnt) wg_barrier(); \
    } \
}

DEFINE_MOE_IQ_WMMA_1SC(iq3s,   110, decode_iq3s_32)
DEFINE_MOE_IQ_WMMA_1SC(iq3xxs,  98, decode_iq3xxs_32)
DEFINE_MOE_IQ_WMMA_1SC(iq2xxs,  66, decode_iq2xxs_32)
DEFINE_MOE_IQ_WMMA_2SC(iq2s,    82, decode_iq2s_32)
DEFINE_MOE_IQ_WMMA_2SC(iq2xs,   74, decode_iq2xs_32)

/* ---------------- Indirect-Pointer IQ3_S MoE Kernels (Scalar Decode + WMMA Prefill, prv=0B) ---------------- */

#define Q4F_IQ3S_GATE_OFF_CL  0u
#define Q4F_IQ3S_UP_OFF_CL    450560u
#define Q4F_IQ3S_DOWN_OFF_CL  901120u

__kernel void moe_gu_iq3s_indirect(
    __global const uint64_t  *exp_ptrs,
    __global const act_q8_64 *X_q8,
    __global const uint32_t  *n_uniq_ptr,
    __global const uint32_t  *uniq_tok_cnt,
    __global const uint32_t  *uniq_exp_off,
    __global const uint32_t  *uniq_tok_idx,
    __global const uint32_t  *uniq_tok_slot,
    __global act_q8_64       *moe_hid_q8)
{
    uint32_t u = wg_y();
    if (u >= n_uniq_ptr[0]) return;
    uint32_t lid = lid_x(), wave = lid >> 5, lane = lid & 31u, grp = wg_x();
    uint32_t cnt = uniq_tok_cnt[u], exp_off = uniq_exp_off[u];
    uint32_t ib0 = (lane & 3u) * 2u, bi = lane >> 2;
    const __global uint8_t *slab   = (const __global uint8_t *)(exp_ptrs[u]);
    const __global uint8_t *w_gate = slab + Q4F_IQ3S_GATE_OFF_CL;
    const __global uint8_t *w_up   = slab + Q4F_IQ3S_UP_OFF_CL;

    __local float   l_xs[8][32];
    __local uint4_t l_xq[8][4][32];
    __local float   l_out[8][64];

    if (cnt == 1u) {
        uint32_t tok = uniq_tok_idx[exp_off], slot = uniq_tok_slot[exp_off];
        const __global act_q8_64 *ag = X_q8 + (uint64_t)tok * 32u + lane;
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
        uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float xs = ag->scale;
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 8u; r++) {
            uint32_t row = grp * 64u + r * 8u + wave;
            uint64_t boff = ((uint64_t)row * 8u + bi) * 110u;
            const __global uint8_t *bg = w_gate + boff, *bu = w_up + boff;
            uint32_t w8[8]; float db0, db1;
            float dg = iq_block_d_std(bg);
            decode_iq3s_32(bg, ib0, dg, w8, &db0);
            int32_t a0 = dot_s8_8(w8, x0, x1);
            decode_iq3s_32(bg, ib0 + 1u, dg, w8, &db1);
            int32_t a1 = dot_s8_8(w8, x2, x3);
            float sg = wave32_sum((db0 * (float)a0 + db1 * (float)a1) * xs);

            float du = iq_block_d_std(bu);
            decode_iq3s_32(bu, ib0, du, w8, &db0);
            a0 = dot_s8_8(w8, x0, x1);
            decode_iq3s_32(bu, ib0 + 1u, du, w8, &db1);
            a1 = dot_s8_8(w8, x2, x3);
            float su = wave32_sum((db0 * (float)a0 + db1 * (float)a1) * xs);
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
            l_xq[wave][0][lane] = *((const __global uint4_t *)&ag->qs[0]);
            l_xq[wave][1][lane] = *((const __global uint4_t *)&ag->qs[4]);
            l_xq[wave][2][lane] = *((const __global uint4_t *)&ag->qs[8]);
            l_xq[wave][3][lane] = *((const __global uint4_t *)&ag->qs[12]);
        }
        wg_barrier();
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 8u; r++) {
            uint32_t row = grp * 64u + r * 8u + wave;
            uint64_t boff = ((uint64_t)row * 8u + bi) * 110u;
            const __global uint8_t *bg = w_gate + boff, *bu = w_up + boff;
            uint32_t w8[8]; float db;
            float sg[8], su[8];
            float dg = iq_block_d_std(bg);
            decode_iq3s_32(bg, ib0, dg, w8, &db);
            for (uint32_t ci = 0; ci < cn; ci++) sg[ci] = db * (float)dot_s8_8(w8, l_xq[ci][0][lane], l_xq[ci][1][lane]);
            decode_iq3s_32(bg, ib0 + 1u, dg, w8, &db);
            for (uint32_t ci = 0; ci < cn; ci++) sg[ci] = wave32_sum((sg[ci] + db * (float)dot_s8_8(w8, l_xq[ci][2][lane], l_xq[ci][3][lane])) * l_xs[ci][lane]);
            float du = iq_block_d_std(bu);
            decode_iq3s_32(bu, ib0, du, w8, &db);
            for (uint32_t ci = 0; ci < cn; ci++) su[ci] = db * (float)dot_s8_8(w8, l_xq[ci][0][lane], l_xq[ci][1][lane]);
            decode_iq3s_32(bu, ib0 + 1u, du, w8, &db);
            for (uint32_t ci = 0; ci < cn; ci++) {
                float uval = wave32_sum((su[ci] + db * (float)dot_s8_8(w8, l_xq[ci][2][lane], l_xq[ci][3][lane])) * l_xs[ci][lane]);
                if (lane == 0u) l_out[ci][r * 8u + wave] = fast_silu(sg[ci]) * uval;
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

__kernel void moe_dn_iq3s_indirect(
    __global const uint64_t  *exp_ptrs,
    __global const act_q8_64 *moe_hid_q8,
    __global const uint32_t  *n_uniq_ptr,
    __global const uint32_t  *uniq_tok_cnt,
    __global const uint32_t  *uniq_exp_off,
    __global const uint32_t  *uniq_tok_slot,
    __global const float     *uniq_tok_w,
    __global float           *moe_part)
{
    uint32_t u = wg_y();
    if (u >= n_uniq_ptr[0]) return;
    uint32_t lid = lid_x(), row_in_w = lid >> 3, slane = lid & 7u, grp = wg_x();
    uint32_t cnt = uniq_tok_cnt[u], exp_off = uniq_exp_off[u];
    uint32_t ib0 = (slane & 3u) * 2u, bi = slane >> 2;
    const __global uint8_t *w_down = (const __global uint8_t *)(exp_ptrs[u]) + Q4F_IQ3S_DOWN_OFF_CL;

    if (cnt == 1u) {
        uint32_t slot = uniq_tok_slot[exp_off]; float rw = uniq_tok_w[exp_off];
        const __global act_q8_64 *ag = moe_hid_q8 + (uint64_t)slot * 8u + slane;
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
        uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float xs = ag->scale;
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 8u; r++) {
            uint32_t row = grp * 256u + r * 32u + row_in_w;
            const __global uint8_t *bd = w_down + ((uint64_t)row * 2u + bi) * 110u;
            uint32_t w8[8]; float db0, db1;
            float dd = iq_block_d_std(bd);
            decode_iq3s_32(bd, ib0, dd, w8, &db0);
            int32_t a0 = dot_s8_8(w8, x0, x1);
            decode_iq3s_32(bd, ib0 + 1u, dd, w8, &db1);
            int32_t a1 = dot_s8_8(w8, x2, x3);
            float s = wave_sub_sum((db0 * (float)a0 + db1 * (float)a1) * xs, 8u);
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
            const __global uint8_t *bd = w_down + ((uint64_t)row * 2u + bi) * 110u;
            uint32_t w8[8]; float db; float p_arr[8];
            float dd = iq_block_d_std(bd);
            decode_iq3s_32(bd, ib0, dd, w8, &db);
            for (uint32_t ci = 0; ci < cn; ci++) p_arr[ci] = db * (float)dot_s8_8(w8, l_xq[ci][0][slane], l_xq[ci][1][slane]);
            decode_iq3s_32(bd, ib0 + 1u, dd, w8, &db);
            for (uint32_t ci = 0; ci < cn; ci++) {
                float s = wave_sub_sum((p_arr[ci] + db * (float)dot_s8_8(w8, l_xq[ci][2][slane], l_xq[ci][3][slane])) * l_xs[ci][slane], 8u);
                if (slane == 0u) moe_part[(uint64_t)l_slot[ci] * 2048u + row] = s * l_rw[ci];
            }
        }
        if (c0 + 8u < cnt) wg_barrier();
    }
}

__kernel void moe_gu_iq3s_wmma_indirect(
    __global const uint64_t  *exp_ptrs,
    __global const act_q8_64 *X_q8,
    __global const uint32_t  *n_uniq_ptr,
    __global const uint32_t  *uniq_tok_cnt,
    __global const uint32_t  *uniq_exp_off,
    __global const uint32_t  *uniq_tok_idx,
    __global const uint32_t  *uniq_tok_slot,
    __global act_q8_64       *moe_hid_q8)
{
    uint32_t u = wg_y();
    if (u >= n_uniq_ptr[0]) return;
    uint32_t lid  = lid_x(), wave = lid >> 5, lane = lid & 31u;
    uint32_t id16 = lane & 15u, hi16 = lane >> 4, grp = wg_x();
    uint32_t cnt = uniq_tok_cnt[u], exp_off = uniq_exp_off[u];
    uint32_t my_r = wave * 16u + id16;
    uint32_t row  = grp * 64u + my_r;
    uint32_t x_t  = lid >> 2, x_g = lid & 3u;
    const __global uint8_t *slab   = (const __global uint8_t *)(exp_ptrs[u]);
    const __global uint8_t *W_gate = slab + Q4F_IQ3S_GATE_OFF_CL;
    const __global uint8_t *W_up   = slab + Q4F_IQ3S_UP_OFF_CL;

    __local uint4_t  l_xq[4][32][5];
    __local float    l_xs[4][32];
    __local float    l_out[32][65];
    __local uint32_t l_tok[32];
    uint64_t row_base = (uint64_t)row * (8u * 110u);

    for (uint32_t c0 = 0; c0 < cnt; c0 += 32u) {
        uint32_t cn = (cnt - c0 < 32u) ? (cnt - c0) : 32u;
        if (lid < cn) l_tok[lid] = uniq_tok_idx[exp_off + c0 + lid];
        wg_barrier();
        #pragma clang loop unroll(disable)
        for (uint32_t pass = 0; pass < 2u; pass++) {
            const __global uint8_t *W_cur = (pass == 0u) ? W_gate : W_up;
            float acc0[8] = {0,0,0,0,0,0,0,0}, acc1[8] = {0,0,0,0,0,0,0,0};
            #pragma clang loop unroll(disable)
            for (uint32_t bi = 0; bi < 8u; bi++) {
                if (x_t < cn) {
                    const __global act_q8_64 *ag = X_q8 + (uint64_t)l_tok[x_t] * 32u + (bi * 4u + x_g);
                    const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
                    l_xq[x_g][x_t][0] = xp[0]; l_xq[x_g][x_t][1] = xp[1];
                    l_xq[x_g][x_t][2] = xp[2]; l_xq[x_g][x_t][3] = xp[3];
                    l_xs[x_g][x_t]    = ag->scale;
                } else {
                    l_xq[x_g][x_t][0] = (uint4_t)(0u,0u,0u,0u); l_xq[x_g][x_t][1] = (uint4_t)(0u,0u,0u,0u);
                    l_xq[x_g][x_t][2] = (uint4_t)(0u,0u,0u,0u); l_xq[x_g][x_t][3] = (uint4_t)(0u,0u,0u,0u);
                    l_xs[x_g][x_t]    = 0.0f;
                }
                wg_barrier();
                const __global uint8_t *blk = W_cur + row_base + (uint64_t)bi * 110u;
                float ds = iq_block_d_std(blk);
                #pragma clang loop unroll(disable)
                for (uint32_t ib = 0; ib < 8u; ib++) {
                    uint32_t gi = ib >> 1, kc = (ib & 1u) * 2u;
                    uint32_t w8[8]; float db;
                    decode_iq3s_32(blk, ib, ds, w8, &db);
                    int4_v bw0 = (int4_v)((int32_t)w8[0], (int32_t)w8[1], (int32_t)w8[2], (int32_t)w8[3]);
                    int4_v bw1 = (int4_v)((int32_t)w8[4], (int32_t)w8[5], (int32_t)w8[6], (int32_t)w8[7]);
                    int8_v c0v = {0,0,0,0,0,0,0,0}, c1v = {0,0,0,0,0,0,0,0};
                    c0v = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][id16][kc+0u]), 1, bw0, c0v, 0);
                    c1v = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][16u+id16][kc+0u]), 1, bw0, c1v, 0);
                    c0v = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][id16][kc+1u]), 1, bw1, c0v, 0);
                    c1v = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][16u+id16][kc+1u]), 1, bw1, c1v, 0);
                    for (int i = 0; i < 8; i++) {
                        uint32_t t0 = hi16 + (uint32_t)(i * 2);
                        acc0[i] += db * l_xs[gi][t0] * (float)c0v[i];
                        acc1[i] += db * l_xs[gi][16u + t0] * (float)c1v[i];
                    }
                }
                wg_barrier();
            }
            if (pass == 0u) {
                for (int i = 0; i < 8; i++) {
                    uint32_t t0 = hi16 + (uint32_t)(i * 2);
                    if (t0 < cn) l_out[t0][my_r] = fast_silu(acc0[i]);
                    uint32_t t1 = 16u + t0;
                    if (t1 < cn) l_out[t1][my_r] = fast_silu(acc1[i]);
                }
            } else {
                for (int i = 0; i < 8; i++) {
                    uint32_t t0 = hi16 + (uint32_t)(i * 2);
                    if (t0 < cn) l_out[t0][my_r] *= acc0[i];
                    uint32_t t1 = 16u + t0;
                    if (t1 < cn) l_out[t1][my_r] *= acc1[i];
                }
            }
        }
        wg_barrier();
        for (uint32_t ti = wave; ti < cn; ti += 4u) {
            uint32_t slot = uniq_tok_slot[exp_off + c0 + ti];
            quant_l64_to_act_q8(l_out[ti], moe_hid_q8 + (uint64_t)slot * 8u + grp, lane);
        }
        if (c0 + 32u < cnt) wg_barrier();
    }
}

__kernel void moe_dn_iq3s_wmma_indirect(
    __global const uint64_t  *exp_ptrs,
    __global const act_q8_64 *moe_hid_q8,
    __global const uint32_t  *n_uniq_ptr,
    __global const uint32_t  *uniq_tok_cnt,
    __global const uint32_t  *uniq_exp_off,
    __global const uint32_t  *uniq_tok_slot,
    __global const float     *uniq_tok_w,
    __global float           *moe_part)
{
    uint32_t u = wg_y();
    if (u >= n_uniq_ptr[0]) return;
    uint32_t lid  = lid_x(), wave = lid >> 5, lane = lid & 31u;
    uint32_t id16 = lane & 15u, hi16 = lane >> 4, grp = wg_x();
    uint32_t cnt = uniq_tok_cnt[u], exp_off = uniq_exp_off[u];
    uint32_t my_r = wave * 16u + id16;
    uint32_t row  = grp * 64u + my_r;
    uint32_t x_t  = lid >> 2, x_g = lid & 3u;
    const __global uint8_t *W_down = (const __global uint8_t *)(exp_ptrs[u]) + Q4F_IQ3S_DOWN_OFF_CL;

    __local uint4_t  l_xq[4][32][5];
    __local float    l_xs[4][32];
    __local uint32_t l_slot[32];
    __local float    l_rw[32];
    uint64_t row_base = (uint64_t)row * (2u * 110u);

    for (uint32_t c0 = 0; c0 < cnt; c0 += 32u) {
        uint32_t cn = (cnt - c0 < 32u) ? (cnt - c0) : 32u;
        if (lid < cn) {
            l_slot[lid] = uniq_tok_slot[exp_off + c0 + lid];
            l_rw[lid]   = uniq_tok_w[exp_off + c0 + lid];
        }
        wg_barrier();
        float acc0[8] = {0,0,0,0,0,0,0,0}, acc1[8] = {0,0,0,0,0,0,0,0};
        #pragma clang loop unroll(disable)
        for (uint32_t bi = 0; bi < 2u; bi++) {
            if (x_t < cn) {
                const __global act_q8_64 *ag = moe_hid_q8 + (uint64_t)l_slot[x_t] * 8u + (bi * 4u + x_g);
                const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
                l_xq[x_g][x_t][0] = xp[0]; l_xq[x_g][x_t][1] = xp[1];
                l_xq[x_g][x_t][2] = xp[2]; l_xq[x_g][x_t][3] = xp[3];
                l_xs[x_g][x_t]    = ag->scale;
            } else {
                l_xq[x_g][x_t][0] = (uint4_t)(0u,0u,0u,0u); l_xq[x_g][x_t][1] = (uint4_t)(0u,0u,0u,0u);
                l_xq[x_g][x_t][2] = (uint4_t)(0u,0u,0u,0u); l_xq[x_g][x_t][3] = (uint4_t)(0u,0u,0u,0u);
                l_xs[x_g][x_t]    = 0.0f;
            }
            wg_barrier();
            const __global uint8_t *bd = W_down + row_base + (uint64_t)bi * 110u;
            float dd = iq_block_d_std(bd);
            #pragma clang loop unroll(disable)
            for (uint32_t ib = 0; ib < 8u; ib++) {
                uint32_t gi = ib >> 1, kc = (ib & 1u) * 2u;
                uint32_t w8[8]; float db;
                decode_iq3s_32(bd, ib, dd, w8, &db);
                int4_v bw0 = (int4_v)((int32_t)w8[0], (int32_t)w8[1], (int32_t)w8[2], (int32_t)w8[3]);
                int4_v bw1 = (int4_v)((int32_t)w8[4], (int32_t)w8[5], (int32_t)w8[6], (int32_t)w8[7]);
                int8_v c0v = {0,0,0,0,0,0,0,0}, c1v = {0,0,0,0,0,0,0,0};
                c0v = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][id16][kc+0u]), 1, bw0, c0v, 0);
                c1v = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][16u+id16][kc+0u]), 1, bw0, c1v, 0);
                c0v = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][id16][kc+1u]), 1, bw1, c0v, 0);
                c1v = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_xq[gi][16u+id16][kc+1u]), 1, bw1, c1v, 0);
                for (int i = 0; i < 8; i++) {
                    uint32_t t0 = hi16 + (uint32_t)(i * 2);
                    acc0[i] += db * l_xs[gi][t0] * (float)c0v[i];
                    acc1[i] += db * l_xs[gi][16u + t0] * (float)c1v[i];
                }
            }
            if (bi == 0u) wg_barrier();
        }
        for (int i = 0; i < 8; i++) {
            uint32_t t0 = hi16 + (uint32_t)(i * 2);
            if (t0 < cn) moe_part[(uint64_t)l_slot[t0] * 2048u + row] = acc0[i] * l_rw[t0];
            uint32_t t1 = 16u + t0;
            if (t1 < cn) moe_part[(uint64_t)l_slot[t1] * 2048u + row] = acc1[i] * l_rw[t1];
        }
        if (c0 + 32u < cnt) wg_barrier();
    }
}
