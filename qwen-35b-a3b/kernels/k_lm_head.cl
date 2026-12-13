/* Two-stage LM head screening (Q1F, Q2F, Q2LM), exact Q5_K scoring, and global top-K selection kernels. */

/* Q2SYM (LUT-free) LM head screener and draft LM head
 *   Grid: (ceil(N / 8), 1, 1), WG: (256, 1, 1) = 8 waves/WG (8 rows/WG)
 *   B == 1: zero-barrier direct path (~108 GB/s -> 0.18 ms for 32K, 0.55 ms for 98K, 1.33 ms for 248K)
 *   B >= 2: 18 KB zero-bank-conflict SoA LDS X_q8 cache + hoisted 16 2-bit masks (~100 GB/s -> 1.45 ms for 248K B=5)
 */
__kernel void lm_head_q2lm_screen(
    __global const blk_q2lm  *W,
    __global const act_q8_64 *X,
    __global float           *Y,
    uint32_t N,
    uint32_t B)
{
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    uint32_t row  = wg_x() * 8u + wave;

    if (B == 1u) {
        if (row >= N) return;
        const __global blk_q2lm *blk = W + (uint64_t)row * 8u + (lane >> 2);
        uint32_t gi = lane & 3u;
        float   dw  = f16_to_f32(blk->d[gi]);
        uint2_t qlo = *((const __global uint2_t *)&blk->qs[gi * 4u + 0u]);
        uint2_t qhi = *((const __global uint2_t *)&blk->qs[gi * 4u + 2u]);
        const __global act_q8_64 *ag = X + lane;
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
        float v = wave32_sum(dot_q2sym_64_x(qlo, qhi, dw, xp[0], xp[1], xp[2], xp[3], ag->scale, ag->sum_x));
        if (lane == 0u) Y[row] = v;
        return;
    }

    __local float   l_xs[8][32];
    __local float   l_sx[8][32];
    __local uint4_t l_xq[8][4][32];

    float dw = 0.0f;
    uint4_t qw = (uint4_t)(0u, 0u, 0u, 0u);
    if (row < N) {
        const __global blk_q2lm *blk = W + (uint64_t)row * 8u + (lane >> 2);
        uint32_t gi = lane & 3u;
        dw = f16_to_f32(blk->d[gi]);
        qw = *((const __global uint4_t *)&blk->qs[gi * 4u]);
    }
    uint32_t q00 =  qw.x       & 0x03030303u, q01 = (qw.x >> 2) & 0x03030303u;
    uint32_t q02 = (qw.x >> 4) & 0x03030303u, q03 = (qw.x >> 6) & 0x03030303u;
    uint32_t q04 =  qw.y       & 0x03030303u, q05 = (qw.y >> 2) & 0x03030303u;
    uint32_t q06 = (qw.y >> 4) & 0x03030303u, q07 = (qw.y >> 6) & 0x03030303u;
    uint32_t q08 =  qw.z       & 0x03030303u, q09 = (qw.z >> 2) & 0x03030303u;
    uint32_t q10 = (qw.z >> 4) & 0x03030303u, q11 = (qw.z >> 6) & 0x03030303u;
    uint32_t q12 =  qw.w       & 0x03030303u, q13 = (qw.w >> 2) & 0x03030303u;
    uint32_t q14 = (qw.w >> 4) & 0x03030303u, q15 = (qw.w >> 6) & 0x03030303u;

    for (uint32_t t0 = 0; t0 < B; t0 += 8u) {
        uint32_t tn = (B - t0 < 8u) ? (B - t0) : 8u;
        if (wave < tn) {
            const __global act_q8_64 *ag = X + (uint64_t)(t0 + wave) * 32u + lane;
            l_xs[wave][lane] = ag->scale;
            l_sx[wave][lane] = ag->sum_x;
            l_xq[wave][0][lane] = *((const __global uint4_t *)&ag->qs[0]);
            l_xq[wave][1][lane] = *((const __global uint4_t *)&ag->qs[4]);
            l_xq[wave][2][lane] = *((const __global uint4_t *)&ag->qs[8]);
            l_xq[wave][3][lane] = *((const __global uint4_t *)&ag->qs[12]);
        }
        wg_barrier();

        if (row < N) {
            for (uint32_t t = 0; t < tn; t++) {
                uint4_t x0 = l_xq[t][0][lane], x1 = l_xq[t][1][lane];
                uint4_t x2 = l_xq[t][2][lane], x3 = l_xq[t][3][lane];
                int32_t acc = 0;
                acc = sdot4_us(q00, x0.x, acc); acc = sdot4_us(q01, x0.y, acc);
                acc = sdot4_us(q02, x0.z, acc); acc = sdot4_us(q03, x0.w, acc);
                acc = sdot4_us(q04, x1.x, acc); acc = sdot4_us(q05, x1.y, acc);
                acc = sdot4_us(q06, x1.z, acc); acc = sdot4_us(q07, x1.w, acc);
                acc = sdot4_us(q08, x2.x, acc); acc = sdot4_us(q09, x2.y, acc);
                acc = sdot4_us(q10, x2.z, acc); acc = sdot4_us(q11, x2.w, acc);
                acc = sdot4_us(q12, x3.x, acc); acc = sdot4_us(q13, x3.y, acc);
                acc = sdot4_us(q14, x3.z, acc); acc = sdot4_us(q15, x3.w, acc);
                float v = wave32_sum(dw * (2.0f * l_xs[t][lane] * (float)acc - 3.0f * l_sx[t][lane]));
                if (lane == 0u) Y[(uint64_t)(t0 + t) * N + row] = v;
            }
        }
        if (t0 + 8u < B) wg_barrier();
    }
}

/* ============================================================================
 * 11. 2-STAGE EXACT COARSE-TO-FINE LM HEAD
 *     Stage 1A (Q1F, 79.5 MB for all 248,320 rows -> 0.76 ms):
 *       Each wave32 computes 1 row of output.q1f (8 blocks = 32 groups of 64 = 1 group/lane).
 *       Pure v_dot4_i32_i8 with Q1_SIGN_LUT
 *       Each WG (4 rows? No, 8 waves = 8 rows, or keep per-WG top-1 in LDS to reduce 248320 -> ~970 candidates)
 *       Actually: write full logits_approx[B, 248320] OR block-top-K directly
 *       Let's write block-top-2 per 256-row chunk (970 chunks x 2 = 1940 candidates -> 1940*4B = 7.7 KB),
 *       OR even simpler: write top-1 of each 512-row block (485 candidates) + top-2 of each 512-row block (970)
 *       WAIT: writing 248,320 floats = 1 MB (only 0.01 ms), OR keeping per-WG top-4 in a 256-row WG ->
 *       only 970 WGs * 4 = 3880 -> CPU/GPU selects top-512 in 10 us
 *       Even better: let's write full logits_approx[B, N_vocab] ONLY when needed, OR write top-4 per 512 rows
 * ============================================================================ */
/* LUT-free interleaved Q1F Stage-1 Screener + 18 KB SoA LDS X_q8 Cache
 * Grid: (ceil(N_vocab / 8), 1, 1), WG: (256, 1, 1) = 8 rows/WG
 * Each bit (8*j + c) of w0/w1 is sign bit for (chunk c, lane j) -> ((w >> c) & 0x01010101u)
 * w_i = dw * (2*b_i - 1) -> dot = dw * (2 * xs * acc - sum_x) no LUT, ~95+ GB/s (~0.85 ms for B=6) */
__kernel void lm_head_q1f_screen(
    __global const blk_q1f   *W_q1,     /* [N_vocab, 8] (320 B/row) */
    __global const act_q8_64 *X_q8,     /* [B, 32] */
    __global float           *out_score,/* [B, N_vocab] */
    uint32_t N_vocab,
    uint32_t B)
{
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;   /* 0..7 */
    uint32_t lane = lid & 31u;  /* group 0..31 of K=2048 */
    uint32_t row  = wg_x() * 8u + wave;

    if (B == 1u) {
        if (row >= N_vocab) return;
        const __global blk_q1f *blk = W_q1 + (uint64_t)row * 8u + (lane >> 2);
        uint32_t gi = lane & 3u;
        float    dw = f16_to_f32(blk->d[gi]);
        uint2_t  bs = *((const __global uint2_t *)&blk->bits[gi * 2u]);
        uint32_t b0 = bs.x, b1 = bs.y;

        const __global act_q8_64 *ag = X_q8 + lane;
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
        uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        int32_t acc = 0;
        acc = sdot4_us( b0       & 0x01010101u, x0.x, acc);
        acc = sdot4_us((b0 >> 1) & 0x01010101u, x0.y, acc);
        acc = sdot4_us((b0 >> 2) & 0x01010101u, x0.z, acc);
        acc = sdot4_us((b0 >> 3) & 0x01010101u, x0.w, acc);
        acc = sdot4_us((b0 >> 4) & 0x01010101u, x1.x, acc);
        acc = sdot4_us((b0 >> 5) & 0x01010101u, x1.y, acc);
        acc = sdot4_us((b0 >> 6) & 0x01010101u, x1.z, acc);
        acc = sdot4_us((b0 >> 7) & 0x01010101u, x1.w, acc);
        acc = sdot4_us( b1       & 0x01010101u, x2.x, acc);
        acc = sdot4_us((b1 >> 1) & 0x01010101u, x2.y, acc);
        acc = sdot4_us((b1 >> 2) & 0x01010101u, x2.z, acc);
        acc = sdot4_us((b1 >> 3) & 0x01010101u, x2.w, acc);
        acc = sdot4_us((b1 >> 4) & 0x01010101u, x3.x, acc);
        acc = sdot4_us((b1 >> 5) & 0x01010101u, x3.y, acc);
        acc = sdot4_us((b1 >> 6) & 0x01010101u, x3.z, acc);
        acc = sdot4_us((b1 >> 7) & 0x01010101u, x3.w, acc);
        float val = wave32_sum(dw * (2.0f * ag->scale * (float)acc - ag->sum_x));
        if (lane == 0u) out_score[row] = val;
        return;
    }

    __local float   l_xs[8][32];
    __local float   l_sx[8][32];
    __local uint4_t l_xq[8][4][32];

    float dw = 0.0f;
    uint32_t b0 = 0u, b1 = 0u;
    if (row < N_vocab) {
        const __global blk_q1f *blk = W_q1 + (uint64_t)row * 8u + (lane >> 2);
        uint32_t gi = lane & 3u;
        dw = f16_to_f32(blk->d[gi]);
        uint2_t bs = *((const __global uint2_t *)&blk->bits[gi * 2u]);
        b0 = bs.x; b1 = bs.y;
    }
    /* Hoist 16 1-bit masks ONCE across all B tokens */
    uint32_t m00 =  b0       & 0x01010101u, m01 = (b0 >> 1) & 0x01010101u;
    uint32_t m02 = (b0 >> 2) & 0x01010101u, m03 = (b0 >> 3) & 0x01010101u;
    uint32_t m04 = (b0 >> 4) & 0x01010101u, m05 = (b0 >> 5) & 0x01010101u;
    uint32_t m06 = (b0 >> 6) & 0x01010101u, m07 = (b0 >> 7) & 0x01010101u;
    uint32_t m08 =  b1       & 0x01010101u, m09 = (b1 >> 1) & 0x01010101u;
    uint32_t m10 = (b1 >> 2) & 0x01010101u, m11 = (b1 >> 3) & 0x01010101u;
    uint32_t m12 = (b1 >> 4) & 0x01010101u, m13 = (b1 >> 5) & 0x01010101u;
    uint32_t m14 = (b1 >> 6) & 0x01010101u, m15 = (b1 >> 7) & 0x01010101u;

    for (uint32_t t0 = 0; t0 < B; t0 += 8u) {
        uint32_t tn = (B - t0 < 8u) ? (B - t0) : 8u;
        if (wave < tn) {
            const __global act_q8_64 *ag = X_q8 + (uint64_t)(t0 + wave) * 32u + lane;
            l_xs[wave][lane] = ag->scale;
            l_sx[wave][lane] = ag->sum_x;
            l_xq[wave][0][lane] = *((const __global uint4_t *)&ag->qs[0]);
            l_xq[wave][1][lane] = *((const __global uint4_t *)&ag->qs[4]);
            l_xq[wave][2][lane] = *((const __global uint4_t *)&ag->qs[8]);
            l_xq[wave][3][lane] = *((const __global uint4_t *)&ag->qs[12]);
        }
        wg_barrier();

        if (row < N_vocab) {
            for (uint32_t t = 0; t < tn; t++) {
                uint4_t x0 = l_xq[t][0][lane];
                uint4_t x1 = l_xq[t][1][lane];
                uint4_t x2 = l_xq[t][2][lane];
                uint4_t x3 = l_xq[t][3][lane];
                int32_t acc = 0;
                acc = sdot4_us(m00, x0.x, acc); acc = sdot4_us(m01, x0.y, acc);
                acc = sdot4_us(m02, x0.z, acc); acc = sdot4_us(m03, x0.w, acc);
                acc = sdot4_us(m04, x1.x, acc); acc = sdot4_us(m05, x1.y, acc);
                acc = sdot4_us(m06, x1.z, acc); acc = sdot4_us(m07, x1.w, acc);
                acc = sdot4_us(m08, x2.x, acc); acc = sdot4_us(m09, x2.y, acc);
                acc = sdot4_us(m10, x2.z, acc); acc = sdot4_us(m11, x2.w, acc);
                acc = sdot4_us(m12, x3.x, acc); acc = sdot4_us(m13, x3.y, acc);
                acc = sdot4_us(m14, x3.z, acc); acc = sdot4_us(m15, x3.w, acc);
                float val = wave32_sum(dw * (2.0f * l_xs[t][lane] * (float)acc - l_sx[t][lane]));
                if (lane == 0u) out_score[(uint64_t)(t0 + t) * N_vocab + row] = val;
            }
        }
        if (t0 + 8u < B) wg_barrier();
    }
}

/* Stage 1B (Q2F screener, 159 MB -> 1.5 ms, higher recall if Q1F ever misses) */
__kernel void lm_head_q2f_screen(
    __global const blk_q2f   *W_q2,
    __global const act_q8_64 *X_q8,
    __global float           *out_score,
    uint32_t N_vocab,
    uint32_t B)
{
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    uint32_t row  = wg_x() * 4u + wave;
    if (row >= N_vocab) return;

    const __global blk_q2f *blk = W_q2 + (uint64_t)row * 8u + (lane >> 2);
    uint32_t gi = lane & 3u;
    float dw = f16_to_f32(blk->d[gi]);
    float mw = f16_to_f32(blk->m[gi]);
    uint4_t qw = *((const __global uint4_t *)&blk->qs[gi * 4u]);

    uint32_t q00 = qw.x & 0x03030303u, q01 = (qw.x >> 2) & 0x03030303u;
    uint32_t q02 = (qw.x >> 4) & 0x03030303u, q03 = (qw.x >> 6) & 0x03030303u;
    uint32_t q04 = qw.y & 0x03030303u, q05 = (qw.y >> 2) & 0x03030303u;
    uint32_t q06 = (qw.y >> 4) & 0x03030303u, q07 = (qw.y >> 6) & 0x03030303u;
    uint32_t q08 = qw.z & 0x03030303u, q09 = (qw.z >> 2) & 0x03030303u;
    uint32_t q10 = (qw.z >> 4) & 0x03030303u, q11 = (qw.z >> 6) & 0x03030303u;
    uint32_t q12 = qw.w & 0x03030303u, q13 = (qw.w >> 2) & 0x03030303u;
    uint32_t q14 = (qw.w >> 4) & 0x03030303u, q15 = (qw.w >> 6) & 0x03030303u;

    for (uint32_t t = 0; t < B; t++) {
        const __global act_q8_64 *ag = X_q8 + (uint64_t)t * 32u + lane;
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
        uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        int32_t acc = 0;
        acc = sdot4_us(q00, x0.x, acc); acc = sdot4_us(q01, x0.y, acc);
        acc = sdot4_us(q02, x0.z, acc); acc = sdot4_us(q03, x0.w, acc);
        acc = sdot4_us(q04, x1.x, acc); acc = sdot4_us(q05, x1.y, acc);
        acc = sdot4_us(q06, x1.z, acc); acc = sdot4_us(q07, x1.w, acc);
        acc = sdot4_us(q08, x2.x, acc); acc = sdot4_us(q09, x2.y, acc);
        acc = sdot4_us(q10, x2.z, acc); acc = sdot4_us(q11, x2.w, acc);
        acc = sdot4_us(q12, x3.x, acc); acc = sdot4_us(q13, x3.y, acc);
        acc = sdot4_us(q14, x3.z, acc); acc = sdot4_us(q15, x3.w, acc);

        float val = wave32_sum(dw * ag->scale * (float)acc + mw * ag->sum_x);
        if (lane == 0u) out_score[(uint64_t)t * N_vocab + row] = val;
    }
}

/* Stage 2 EXACT Q5_K evaluation of either ALL 248,320 rows (cand_ids == NULL)
 * OR ONLY top-M candidate rows cand_ids[B, M] (e.g. M = 512 -> 0.72 MB -> 0.01 ms)
 * Exact GGML block_q5_K: d(2) + dmin(2) + scales[12] + qh[32] + qs[128] = 176 bytes/256
 * Grid: (ceil(M / 4), B), WG: (128, 1) -> 1 wave32 per candidate row (each lane = 64 floats = 2 sub-blocks of 32)
 */
static inline void get_sc_min_k4(uint32_t j, __global const uint8_t *q, uint32_t *d, uint32_t *m) {
    if (j < 4u) {
        *d = q[j] & 63u; *m = q[j + 4u] & 63u;
    } else {
        *d = (q[j + 4u] & 0xFu) | ((q[j - 4u] >> 6) << 4);
        *m = (q[j + 4u] >> 4)   | ((q[j - 0u] >> 6) << 4);
    }
}

__kernel void lm_head_q5k_exact(
    __global const uint8_t  *W_q5k,    /* [N_vocab, 8 * 176] */
    __global const float    *X,        /* [B, 2048] */
    __global const uint32_t *cand_ids, /* NULL -> full vocab, else [B, M] */
    __global float          *logits,   /* [B, M] (or [B, N_vocab]) */
    uint32_t M,
    uint32_t B)
{
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u; /* 0..31: bi = lane>>2 (0..7), pair = lane&3 (0..3 -> 64 elems) */
    uint32_t idx  = wg_x() * 4u + wave;
    uint32_t t    = wg_y();
    if (idx >= M || t >= B) return;

    uint32_t row = (cand_ids != 0) ? cand_ids[(uint64_t)t * M + idx] : idx;
    uint32_t bi  = lane >> 2;
    uint32_t p   = lane & 3u;  /* 0..3 (each p covers 64 elems = 2 groups of 32) */

    __global const uint8_t *blk = W_q5k + ((uint64_t)row * 8u + bi) * 176u;
    float d   = f16_to_f32(rd_u16(blk + 0u));
    float min = f16_to_f32(rd_u16(blk + 2u));
    __global const uint8_t *scales = blk + 4u;
    __global const uint8_t *qh     = blk + 16u;
    __global const uint8_t *ql     = blk + 48u + p * 32u;

    uint32_t sc1, m1, sc2, m2;
    get_sc_min_k4(p * 2u + 0u, scales, &sc1, &m1);
    get_sc_min_k4(p * 2u + 1u, scales, &sc2, &m2);
    float d1 = d * (float)sc1, b1 = min * (float)m1;
    float d2 = d * (float)sc2, b2 = min * (float)m2;
    uint8_t u1 = (uint8_t)(1u << (p * 2u));
    uint8_t u2 = (uint8_t)(2u << (p * 2u));

    const __global float *xp = X + (uint64_t)t * 2048u + bi * 256u + p * 64u;
    float s = 0.0f;
    #pragma unroll 4
    for (int l = 0; l < 32; l++) {
        uint8_t qv = ql[l];
        uint8_t hv = qh[l];
        float w1 = d1 * (float)((qv & 0xFu) + ((hv & u1) ? 16u : 0u)) - b1;
        float w2 = d2 * (float)((qv >> 4)   + ((hv & u2) ? 16u : 0u)) - b2;
        s += w1 * xp[l] + w2 * xp[l + 32];
    }

    s = wave32_sum(s);
    if (lane == 0u) logits[(uint64_t)t * M + idx] = s;
}

/* Fast GPU top-1 / block-top-K reduction over logits[B, N] (e.g. N=248320 or N=32768)
 * Each WG (256 threads) finds the top-2 indices in a 1024-row chunk -> 243 WGs -> 486 candidates
 * Grid: (ceil(N / 1024), B), WG: (256, 1)
 */
__kernel void top2_per_chunk1024(
    __global const float *scores,   /* [B, N] */
    __global uint32_t    *out_ids,  /* [B, n_chunks * 2] */
    __global float       *out_vals, /* [B, n_chunks * 2] */
    uint32_t N,
    uint32_t B)
{
    uint32_t chunk = wg_x();
    uint32_t t     = wg_y();
    uint32_t lid   = lid_x();
    if (t >= B) return;

    uint32_t base = chunk * 1024u;
    const __global float *sp = scores + (uint64_t)t * N;

    float v1 = -1e30f, v2 = -1e30f;
    uint32_t i1 = 0u, i2 = 0u;
    for (uint32_t k = 0; k < 4u; k++) {
        uint32_t idx = base + k * 256u + lid;
        if (idx < N) {
            float v = sp[idx];
            if (v > v1) { v2 = v1; i2 = i1; v1 = v; i1 = idx; }
            else if (v > v2) { v2 = v; i2 = idx; }
        }
    }

    __local float    lv1[256], lv2[256];
    __local uint32_t li1[256], li2[256];
    lv1[lid] = v1; li1[lid] = i1;
    lv2[lid] = v2; li2[lid] = i2;
    wg_barrier();

    for (uint32_t s = 128u; s > 0u; s >>= 1) {
        if (lid < s) {
            float a1 = lv1[lid], a2 = lv2[lid];
            uint32_t ia1 = li1[lid], ia2 = li2[lid];
            float b1 = lv1[lid + s], b2 = lv2[lid + s];
            uint32_t ib1 = li1[lid + s], ib2 = li2[lid + s];
            if (b1 > a1) {
                float na2 = (a1 > b2) ? a1 : b2;
                uint32_t nia2 = (a1 > b2) ? ia1 : ib2;
                lv1[lid] = b1; li1[lid] = ib1;
                lv2[lid] = na2; li2[lid] = nia2;
            } else if (b1 > a2) {
                lv2[lid] = b1; li2[lid] = ib1;
            }
        }
        wg_barrier();
    }

    if (lid == 0u) {
        uint32_t n_chunks = (N + 1023u) >> 10;
        uint64_t o = ((uint64_t)t * n_chunks + chunk) * 2u;
        out_ids[o + 0u]  = li1[0];
        out_vals[o + 0u] = lv1[0];
        out_ids[o + 1u]  = li2[0];
        out_vals[o + 1u] = lv2[0];
    }
}

/* ============================================================================
 * 12. Global top-512 candidate selection via 64-bin histogram (~0.03 ms)
 *     Fixes chunk-0 crowding where 0..1023 holds most ASCII/common BPE tokens
 *     Pass 1 (Grid: (243, B), WG: 256): chunk_max[t, chunk] + zero hist[t, 0..64]
 *     Pass 2 (Grid: (243, B), WG: 256): compute gmax from chunk_max, 64-bin histogram
 *     Pass 3 (Grid: (243, B), WG: 256): find cut bin (~256..512 tokens), collect into cand_ids
 * ============================================================================ */
__kernel void lm_hist_max(
    __global const float *scores,    /* [B, N] */
    __global float       *chunk_max, /* [B, 256] */
    __global uint32_t    *hist_cnt,  /* [B, 66] (0..63 = hist bins, 64 = out_cnt, 65 = pad) */
    uint32_t N,
    uint32_t B)
{
    uint32_t chunk = wg_x();
    uint32_t t     = wg_y();
    uint32_t lid   = lid_x();
    if (t >= B) return;

    if (chunk == 0u && lid < 66u) hist_cnt[(uint64_t)t * 66u + lid] = 0u;

    uint32_t base = chunk * 1024u;
    const __global float *sp = scores + (uint64_t)t * N;
    float mx = -1e30f;
    for (uint32_t k = 0; k < 4u; k++) {
        uint32_t idx = base + k * 256u + lid;
        if (idx < N) { float v = sp[idx]; if (v > mx) mx = v; }
    }
    mx = wave32_max(mx);
    __local float lr[8];
    if ((lid & 31u) == 0u) lr[lid >> 5] = mx;
    wg_barrier();
    if (lid == 0u) {
        float gm = lr[0];
        for (int w = 1; w < 8; w++) if (lr[w] > gm) gm = lr[w];
        chunk_max[(uint64_t)t * 256u + chunk] = gm;
    }
}

__kernel void lm_hist_build(
    __global const float *scores,
    __global const float *chunk_max,
    __global uint32_t    *hist_cnt,
    uint32_t N,
    uint32_t n_chunks,
    uint32_t B)
{
    uint32_t chunk = wg_x();
    uint32_t t     = wg_y();
    uint32_t lid   = lid_x();
    if (t >= B) return;

    /* Find global max across n_chunks (<= 243) in 1 barrier */
    float cm = (lid < n_chunks) ? chunk_max[(uint64_t)t * 256u + lid] : -1e30f;
    cm = wave32_max(cm);
    __local float lr[8];
    __local uint32_t lhist[64];
    if ((lid & 31u) == 0u) lr[lid >> 5] = cm;
    if (lid < 64u) lhist[lid] = 0u;
    wg_barrier();
    float gmax = lr[0];
    for (int w = 1; w < 8; w++) if (lr[w] > gmax) gmax = lr[w];

    /* 64 bins covering [gmax - 12.8, gmax] with step 0.20 (bin 0 = highest) */
    uint32_t base = chunk * 1024u;
    const __global float *sp = scores + (uint64_t)t * N;
    for (uint32_t k = 0; k < 4u; k++) {
        uint32_t idx = base + k * 256u + lid;
        if (idx < N) {
            float d = gmax - sp[idx];
            if (d < 12.8f) {
                int bin = (int)(d * 5.0f);
                if (bin < 0) bin = 0; else if (bin > 63) bin = 63;
                __atomic_fetch_add(&lhist[bin], 1u, __ATOMIC_RELAXED);
            }
        }
    }
    wg_barrier();
    if (lid < 64u && lhist[lid] > 0u) {
        __atomic_fetch_add(&hist_cnt[(uint64_t)t * 66u + lid], lhist[lid], __ATOMIC_RELAXED);
    }
}

__kernel void lm_hist_collect(
    __global const float    *scores,
    __global const float    *chunk_max,
    __global uint32_t       *hist_cnt,
    __global uint32_t       *cand_ids,  /* [B, 512] */
    uint32_t N,
    uint32_t n_chunks,
    uint32_t B,
    uint32_t target_cands)              /* e.g. 24 for Q2LM (10.15 dB), 96 for Q1F (4 dB) */
{
    uint32_t chunk = wg_x();
    uint32_t t     = wg_y();
    uint32_t lid   = lid_x();
    if (t >= B) return;

    float cm = (lid < n_chunks) ? chunk_max[(uint64_t)t * 256u + lid] : -1e30f;
    cm = wave32_max(cm);
    __local float lr[8];
    __local float l_thresh;
    if ((lid & 31u) == 0u) lr[lid >> 5] = cm;
    wg_barrier();
    if (lid == 0u) {
        float gmax = lr[0];
        for (int w = 1; w < 8; w++) if (lr[w] > gmax) gmax = lr[w];
        uint32_t min_c = (target_cands > 16u) ? (target_cands >> 1) : 8u;
        uint32_t max_c = target_cands + (target_cands >> 1);
        if (max_c < 24u) max_c = 24u;
        if (max_c > 256u) max_c = 256u;
        uint32_t cum = 0u;
        int cut_bin = 63;
        for (int b = 0; b < 64; b++) {
            uint32_t c = hist_cnt[(uint64_t)t * 66u + (uint32_t)b];
            if (cum + c > max_c && cum >= min_c) { cut_bin = b - 1; break; }
            cum += c;
            if (cum >= target_cands) { cut_bin = b; break; }
        }
        if (cut_bin < 0) cut_bin = 0;
        l_thresh = gmax - 0.20f * (float)(cut_bin + 1);
    }
    wg_barrier();
    float thresh = l_thresh;

    /* Fast skip entire chunk if its max < thresh */
    if (chunk_max[(uint64_t)t * 256u + chunk] < thresh) return;

    uint32_t base = chunk * 1024u;
    const __global float *sp = scores + (uint64_t)t * N;
    __global uint32_t *out_ptr = cand_ids + (uint64_t)t * 512u;
    __global uint32_t *cnt_ptr = &hist_cnt[(uint64_t)t * 66u + 64u];

    for (uint32_t k = 0; k < 4u; k++) {
        uint32_t idx = base + k * 256u + lid;
        if (idx < N && sp[idx] >= thresh) {
            uint32_t pos = __atomic_fetch_add(cnt_ptr, 1u, __ATOMIC_RELAXED);
            if (pos < 512u) out_ptr[pos] = idx;
        }
    }
}

/* ============================================================================
 * Fused 256-row/WG Q2SYM LM head screener and 1-WG top-K selector
 *   - Processes 256 rows/WG (32 rows/wave) -> 32x LESS L2 X_q8 traffic & 32x fewer barriers
 *   - WG 0 (rows 0..255 = all single-byte ASCII/punct) emits ALL 256 scores;
 *     WGs 1..n_wg-1 emit each wave's best (8 pairs/WG -> 8,008 pairs for 248K = 64 KB in L2)
 *   - Eliminates 6 MB FP32 buf_logits writes + ALL 3 lm_hist_* passes (-2.5 ms/step)
 * ============================================================================ */
__kernel void lm_head_q2lm_top(
    __global const blk_q2lm  *W,
    __global const act_q8_64 *X,
    __global float           *out_v,   /* [B, M] where M = 256 + (ceil(N/256)-1)*8 */
    __global uint32_t        *out_id,  /* [B, M] */
    uint32_t N,
    uint32_t B)
{
    uint32_t g    = wg_x();
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    uint32_t gi   = lane & 3u;
    uint32_t bi   = lane >> 2;
    uint32_t n_wg = (N + 255u) >> 8;
    uint32_t M    = 4096u + (n_wg - 16u) * 8u;

    if (B == 1u) {
        const __global act_q8_64 *ag = X + lane;
        float2_t sc = (float2_t)(2.0f * ag->scale, -3.0f * ag->sum_x);
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
        uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float best_v = -1e30f;
        uint32_t best_id = 0u;
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 32u; r++) {
            uint32_t row = g * 256u + r * 8u + wave;
            if (row < N) {
                const __global blk_q2lm *blk = W + (uint64_t)row * 8u + bi;
                float dw = f16_to_f32(blk->d[gi]);
                uint4_t qw = *((const __global uint4_t *)&blk->qs[gi * 4u]);
                float v = wave32_sum(dot_q2sym_64_sc(qw, dw, x0, x1, x2, x3, sc));
                if (g < 16u) {
                    if (lane == 0u) { out_v[row] = v; out_id[row] = row; }
                } else if (v > best_v) {
                    best_v = v; best_id = row;
                }
            }
        }
        if (g >= 16u && lane == 0u) {
            uint32_t oi = 4096u + (g - 16u) * 8u + wave;
            out_v[oi] = best_v; out_id[oi] = best_id;
        }
        return;
    }

    __local float2_t l_sc[8][32];
    __local uint4_t  l_xq[8][4][32];
    __local float    l_bv[8][8];
    __local uint32_t l_bi[8][8];

    for (uint32_t t0 = 0; t0 < B; t0 += 8u) {
        uint32_t tn = (B - t0 < 8u) ? (B - t0) : 8u;
        if (wave < tn) {
            const __global act_q8_64 *ag = X + (uint64_t)(t0 + wave) * 32u + lane;
            l_sc[wave][lane] = (float2_t)(2.0f * ag->scale, -3.0f * ag->sum_x);
            l_xq[wave][0][lane] = *((const __global uint4_t *)&ag->qs[0]);
            l_xq[wave][1][lane] = *((const __global uint4_t *)&ag->qs[4]);
            l_xq[wave][2][lane] = *((const __global uint4_t *)&ag->qs[8]);
            l_xq[wave][3][lane] = *((const __global uint4_t *)&ag->qs[12]);
        }
        if (lane < 8u) { l_bv[wave][lane] = -1e30f; l_bi[wave][lane] = 0u; }
        wg_barrier();

        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 32u; r++) {
            uint32_t row = g * 256u + r * 8u + wave;
            if (row < N) {
                const __global blk_q2lm *blk = W + (uint64_t)row * 8u + bi;
                float dw = f16_to_f32(blk->d[gi]);
                uint4_t qw = *((const __global uint4_t *)&blk->qs[gi * 4u]);
                uint32_t q00 =  qw.x       & 0x03030303u, q01 = (qw.x >> 2) & 0x03030303u;
                uint32_t q02 = (qw.x >> 4) & 0x03030303u, q03 = (qw.x >> 6) & 0x03030303u;
                uint32_t q04 =  qw.y       & 0x03030303u, q05 = (qw.y >> 2) & 0x03030303u;
                uint32_t q06 = (qw.y >> 4) & 0x03030303u, q07 = (qw.y >> 6) & 0x03030303u;
                uint32_t q08 =  qw.z       & 0x03030303u, q09 = (qw.z >> 2) & 0x03030303u;
                uint32_t q10 = (qw.z >> 4) & 0x03030303u, q11 = (qw.z >> 6) & 0x03030303u;
                uint32_t q12 =  qw.w       & 0x03030303u, q13 = (qw.w >> 2) & 0x03030303u;
                uint32_t q14 = (qw.w >> 4) & 0x03030303u, q15 = (qw.w >> 6) & 0x03030303u;
                for (uint32_t t = 0; t < tn; t++) {
                    uint4_t x0 = l_xq[t][0][lane], x1 = l_xq[t][1][lane];
                    uint4_t x2 = l_xq[t][2][lane], x3 = l_xq[t][3][lane];
                    int32_t acc = 0;
                    acc = sdot4_us(q00, x0.x, acc); acc = sdot4_us(q01, x0.y, acc);
                    acc = sdot4_us(q02, x0.z, acc); acc = sdot4_us(q03, x0.w, acc);
                    acc = sdot4_us(q04, x1.x, acc); acc = sdot4_us(q05, x1.y, acc);
                    acc = sdot4_us(q06, x1.z, acc); acc = sdot4_us(q07, x1.w, acc);
                    acc = sdot4_us(q08, x2.x, acc); acc = sdot4_us(q09, x2.y, acc);
                    acc = sdot4_us(q10, x2.z, acc); acc = sdot4_us(q11, x2.w, acc);
                    acc = sdot4_us(q12, x3.x, acc); acc = sdot4_us(q13, x3.y, acc);
                    acc = sdot4_us(q14, x3.z, acc); acc = sdot4_us(q15, x3.w, acc);
                    float2_t sc = l_sc[t][lane];
                    float v = wave32_sum(dw * (sc.x * (float)acc + sc.y));
                    if (lane == 0u) {
                        if (g < 16u) {
                            uint64_t oi = (uint64_t)(t0 + t) * M + row;
                            out_v[oi] = v; out_id[oi] = row;
                        } else if (v > l_bv[wave][t]) {
                            l_bv[wave][t] = v; l_bi[wave][t] = row;
                        }
                    }
                }
            }
        }
        if (g >= 16u) {
            __asm__ __volatile__("s_waitcnt lgkmcnt(0)" ::: "memory");
            if (lane < tn) {
                uint64_t oi = (uint64_t)(t0 + lane) * M + 4096u + (g - 16u) * 8u + wave;
                out_v[oi] = l_bv[wave][lane]; out_id[oi] = l_bi[wave][lane];
            }
        }
        if (t0 + 8u < B) wg_barrier();
    }
}

/* 1-WG-per-token L2 Top-K Pair Selector (~15 us total, ZERO global atomics)
 *   Grid: (1, B), WG: (256, 1) */
__kernel void lm_select_top_pairs(
    __global const float    *in_v,     /* [B, M] */
    __global const uint32_t *in_id,    /* [B, M] */
    __global uint32_t       *cand_ids, /* [B, 512] */
    __global uint32_t       *hist_cnt, /* [B, 66] (writes [t*66 + 64] = n_cands) */
    uint32_t M,
    uint32_t B,
    uint32_t target_cands)
{
    uint32_t t   = wg_y();
    uint32_t lid = lid_x();
    if (t >= B) return;

    const __global float    *vp = in_v  + (uint64_t)t * M;
    const __global uint32_t *ip = in_id + (uint64_t)t * M;

    __local float    lr[8];
    __local uint32_t lhist[64];
    __local float    l_thresh;
    __local uint32_t l_cnt;

    float mx = -1e30f;
    for (uint32_t i = lid; i < M; i += 256u) {
        float v = vp[i];
        if (v > mx) mx = v;
    }
    mx = wave32_max(mx);
    if ((lid & 31u) == 0u) lr[lid >> 5] = mx;
    if (lid < 64u) lhist[lid] = 0u;
    wg_barrier();

    float gmax = lr[0];
    for (int w = 1; w < 8; w++) if (lr[w] > gmax) gmax = lr[w];

    for (uint32_t i = lid; i < M; i += 256u) {
        float d = gmax - vp[i];
        if (d < 12.8f) {
            int bin = (int)(d * 5.0f);
            if (bin < 0) bin = 0; else if (bin > 63) bin = 63;
            __atomic_fetch_add(&lhist[bin], 1u, __ATOMIC_RELAXED);
        }
    }
    wg_barrier();

    if (lid == 0u) {
        uint32_t min_c = (target_cands > 16u) ? (target_cands >> 1) : 8u;
        uint32_t max_c = target_cands + (target_cands >> 1);
        if (max_c < 24u) max_c = 24u;
        if (max_c > 256u) max_c = 256u;
        uint32_t cum = 0u;
        int cut_bin = 63;
        for (int b = 0; b < 64; b++) {
            uint32_t c = lhist[b];
            if (cum + c > max_c && cum >= min_c) { cut_bin = b - 1; break; }
            cum += c;
            if (cum >= target_cands) { cut_bin = b; break; }
        }
        if (cut_bin < 0) cut_bin = 0;
        l_thresh = gmax - 0.20f * (float)(cut_bin + 1);
        l_cnt = 0u;
    }
    wg_barrier();

    float thresh = l_thresh;
    __global uint32_t *out_ptr = cand_ids + (uint64_t)t * 512u;
    for (uint32_t i = lid; i < M; i += 256u) {
        if (vp[i] >= thresh) {
            uint32_t pos = __atomic_fetch_add(&l_cnt, 1u, __ATOMIC_RELAXED);
            if (pos < 512u) out_ptr[pos] = ip[i];
        }
    }
    wg_barrier();
    if (lid == 0u) {
        uint32_t c = l_cnt;
        if (c > 512u) c = 512u;
        hist_cnt[(uint64_t)t * 66u + 64u] = c;
    }
}

static inline int32_t dot_q1f_32_raw(uint32_t w, uint4_t xa, uint4_t xb) {
    int32_t acc = 0;
    acc = sdot4_us( w       & 0x01010101u, xa.x, acc); acc = sdot4_us((w >> 1) & 0x01010101u, xa.y, acc);
    acc = sdot4_us((w >> 2) & 0x01010101u, xa.z, acc); acc = sdot4_us((w >> 3) & 0x01010101u, xa.w, acc);
    acc = sdot4_us((w >> 4) & 0x01010101u, xb.x, acc); acc = sdot4_us((w >> 5) & 0x01010101u, xb.y, acc);
    acc = sdot4_us((w >> 6) & 0x01010101u, xb.z, acc); acc = sdot4_us((w >> 7) & 0x01010101u, xb.w, acc);
    return acc;
}

static inline int32_t dot_q1f_64_raw(uint32_t w0, uint32_t w1, uint4_t x0, uint4_t x1, uint4_t x2, uint4_t x3) {
    return dot_q1f_32_raw(w0, x0, x1) + dot_q1f_32_raw(w1, x2, x3);
}

/* 256-row/WG 4-ROW-REGISTER-BLOCKED FUSED 1-BIT Q1F LM HEAD SCREENER (optional split-vocab draft slicing)
 *   If spec_row0 == 0: scans full [0..N-1] with grid_x = ceil(N/256)*256.
 *   If spec_row0 >  0: scans [0..(n_wg-2)*256-1] PLUS [spec_row0..spec_row0+511] (all specials) */
__kernel void lm_head_q1f_top(
    __global const blk_q1f   *W,
    __global const act_q8_64 *X,
    __global float           *out_v,
    __global uint32_t        *out_id,
    uint32_t N,
    uint32_t B,
    uint32_t n_wg,
    uint32_t spec_row0)
{
    uint32_t g    = wg_x();
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    uint32_t gi   = lane & 3u;
    uint32_t bi   = lane >> 2;
    uint32_t M    = 4096u + (n_wg - 16u) * 8u;
    uint32_t g_row_base = (spec_row0 != 0u && g >= n_wg - 2u)
                        ? (spec_row0 + (g - (n_wg - 2u)) * 256u)
                        : (g * 256u);

    /* LDS-cached X_q8 + 2-row register block -> ~76 VGPRs (3 WGs/WGP) + separate LDS/VMEM pipes */
    __local float2_t l_sc[8][32];
    __local uint4_t  l_xq[8][4][32];
    __local float    l_bv[8][8];
    __local uint32_t l_bi[8][8];

    for (uint32_t t0 = 0; t0 < B; t0 += 8u) {
        uint32_t tn = (B - t0 < 8u) ? (B - t0) : 8u;
        if (wave < tn) {
            const __global act_q8_64 *ag = X + (uint64_t)(t0 + wave) * 32u + lane;
            l_sc[wave][lane] = (float2_t)(2.0f * ag->scale, -ag->sum_x);
            l_xq[wave][0][lane] = *((const __global uint4_t *)&ag->qs[0]);
            l_xq[wave][1][lane] = *((const __global uint4_t *)&ag->qs[4]);
            l_xq[wave][2][lane] = *((const __global uint4_t *)&ag->qs[8]);
            l_xq[wave][3][lane] = *((const __global uint4_t *)&ag->qs[12]);
        }
        if (lane < 8u) { l_bv[wave][lane] = -1e30f; l_bi[wave][lane] = 0u; }
        wg_barrier();

        /* 4-row register blocking with 64-bit uint2_t bit loads + single row base pointer (38% faster than 2-row) */
        #pragma clang loop unroll(disable)
        for (uint32_t r4 = 0; r4 < 8u; r4++) {
            uint32_t row0 = g_row_base + (r4 * 4u + 0u) * 8u + wave;
            uint32_t row1 = row0 + 8u, row2 = row0 + 16u, row3 = row0 + 24u;
            const __global blk_q1f *b0 = W + (uint64_t)(row0 < N ? row0 : 0u) * 8u + bi;
            const __global blk_q1f *b1 = (row1 < N) ? (b0 + 64u)  : (W + bi);
            const __global blk_q1f *b2 = (row2 < N) ? (b0 + 128u) : (W + bi);
            const __global blk_q1f *b3 = (row3 < N) ? (b0 + 192u) : (W + bi);
            float d0 = f16_to_f32(b0->d[gi]), d1 = f16_to_f32(b1->d[gi]);
            float d2 = f16_to_f32(b2->d[gi]), d3 = f16_to_f32(b3->d[gi]);
            uint2_t aw = *((const __global uint2_t *)&b0->bits[gi * 2u]);
            uint2_t cw = *((const __global uint2_t *)&b1->bits[gi * 2u]);
            uint2_t ew = *((const __global uint2_t *)&b2->bits[gi * 2u]);
            uint2_t fw = *((const __global uint2_t *)&b3->bits[gi * 2u]);

            for (uint32_t t = 0; t < tn; t++) {
                uint4_t x0 = l_xq[t][0][lane], x1 = l_xq[t][1][lane];
                uint4_t x2 = l_xq[t][2][lane], x3 = l_xq[t][3][lane];
                float2_t sc = l_sc[t][lane];
                float v0 = wave32_sum(d0 * (sc.x * (float)dot_q1f_64_raw(aw.x, aw.y, x0, x1, x2, x3) + sc.y));
                float v1 = wave32_sum(d1 * (sc.x * (float)dot_q1f_64_raw(cw.x, cw.y, x0, x1, x2, x3) + sc.y));
                float v2 = wave32_sum(d2 * (sc.x * (float)dot_q1f_64_raw(ew.x, ew.y, x0, x1, x2, x3) + sc.y));
                float v3 = wave32_sum(d3 * (sc.x * (float)dot_q1f_64_raw(fw.x, fw.y, x0, x1, x2, x3) + sc.y));
                if (lane == 0u) {
                    if (g < 16u) {
                        uint64_t base = (uint64_t)(t0 + t) * M;
                        if (row0 < N) { out_v[base + row0] = v0; out_id[base + row0] = row0; }
                        if (row1 < N) { out_v[base + row1] = v1; out_id[base + row1] = row1; }
                        if (row2 < N) { out_v[base + row2] = v2; out_id[base + row2] = row2; }
                        if (row3 < N) { out_v[base + row3] = v3; out_id[base + row3] = row3; }
                    } else {
                        float bv = l_bv[wave][t]; uint32_t bi_id = l_bi[wave][t];
                        if (row0 < N && v0 > bv) { bv = v0; bi_id = row0; }
                        if (row1 < N && v1 > bv) { bv = v1; bi_id = row1; }
                        if (row2 < N && v2 > bv) { bv = v2; bi_id = row2; }
                        if (row3 < N && v3 > bv) { bv = v3; bi_id = row3; }
                        l_bv[wave][t] = bv; l_bi[wave][t] = bi_id;
                    }
                }
            }
        }
        if (g >= 16u) {
            __asm__ __volatile__("s_waitcnt lgkmcnt(0)" ::: "memory");
            if (lane < tn) {
                uint64_t oi = (uint64_t)(t0 + lane) * M + 4096u + (g - 16u) * 8u + wave;
                out_v[oi] = l_bv[wave][lane]; out_id[oi] = l_bi[wave][lane];
            }
        }
        if (t0 + 8u < B) wg_barrier();
    }
}

/* Low-VGPR B==1 Q1F LM head screener (0.78ms for 248K, 0.31ms for 98K draft) */
__kernel void lm_head_q1f_top_b1(
    __global const blk_q1f   *W,
    __global const act_q8_64 *X,
    __global float           *out_v,
    __global uint32_t        *out_id,
    uint32_t N)
{
    uint32_t g    = wg_x();
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    uint32_t gi   = lane & 3u;
    uint32_t bi   = lane >> 2;
    const __global act_q8_64 *ag = X + lane;
    float2_t sc = (float2_t)(2.0f * ag->scale, -ag->sum_x);
    const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
    uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    float best_v = -1e30f;
    uint32_t best_id = 0u;
    #pragma clang loop unroll(disable)
    for (uint32_t r = 0; r < 32u; r++) {
        uint32_t row = g * 256u + r * 8u + wave;
        if (row < N) {
            const __global blk_q1f *blk = W + (uint64_t)row * 8u + bi;
            float dw = f16_to_f32(blk->d[gi]);
            int32_t acc = dot_q1f_64_raw(blk->bits[gi * 2u], blk->bits[gi * 2u + 1u], x0, x1, x2, x3);
            float v = wave32_sum(dw * (sc.x * (float)acc + sc.y));
            if (g < 16u) {
                if (lane == 0u) { out_v[row] = v; out_id[row] = row; }
            } else if (v > best_v) {
                best_v = v; best_id = row;
            }
        }
    }
    if (g >= 16u && lane == 0u) {
        uint32_t oi = 4096u + (g - 16u) * 8u + wave;
        out_v[oi] = best_v; out_id[oi] = best_id;
    }
}
