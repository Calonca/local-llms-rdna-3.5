/* Q4F (4.5 bpw) dense GEMM, Hyper-Connection mixers, shared expert, MoE, and WMMA prefill kernels. */

/* ============================================================================
 * 2. Q4F GEMM: Y[B, N] = W_q4f[N, K] @ X_q8[B, K]
 *    - K must be multiple of 256 (256, 512, 2048, 4096, 8192)
 *    - Supports op_mode:
 *        0: Y[b, row] = val
 *        1: Y[b, row] = val * alpha  (e.g., HC down * 0.25, + silu if row < silu_limit)
 *        2: HC post combine fused res_hc[(b*4+c)*N + row] += val * (2*sigmoid(inject[b*4+c]))
 *    Grid: (ceil(N / rows_per_wg), 1, 1), WG: (128, 1, 1) = 4 wave32s
 *    For K >= 2048: 1 wave32 per row (4 rows/wg), each lane handles K/2048 groups of 64
 *    For K == 512:  8 lanes per row (16 rows/wg), each lane handles 1 group of 64
 *    For K == 256:  4 lanes per row (32 rows/wg), each lane handles 1 group of 64
 * ============================================================================ */
static inline float dot_q4f_group64(
    uint4_t qw0, uint4_t qw1, float dw, float mw,
    const __global act_q8_64 *ag)
{
    uint4_t x0 = *((const __global uint4_t *)&ag->qs[0]);
    uint4_t x1 = *((const __global uint4_t *)&ag->qs[4]);
    uint4_t x2 = *((const __global uint4_t *)&ag->qs[8]);
    uint4_t x3 = *((const __global uint4_t *)&ag->qs[12]);

    int32_t acc = 0;
    acc = sdot4_us(qw0.x & 0x0F0F0F0Fu,        x0.x, acc);
    acc = sdot4_us((qw0.x >> 4) & 0x0F0F0F0Fu, x0.y, acc);
    acc = sdot4_us(qw0.y & 0x0F0F0F0Fu,        x0.z, acc);
    acc = sdot4_us((qw0.y >> 4) & 0x0F0F0F0Fu, x0.w, acc);

    acc = sdot4_us(qw0.z & 0x0F0F0F0Fu,        x1.x, acc);
    acc = sdot4_us((qw0.z >> 4) & 0x0F0F0F0Fu, x1.y, acc);
    acc = sdot4_us(qw0.w & 0x0F0F0F0Fu,        x1.z, acc);
    acc = sdot4_us((qw0.w >> 4) & 0x0F0F0F0Fu, x1.w, acc);

    acc = sdot4_us(qw1.x & 0x0F0F0F0Fu,        x2.x, acc);
    acc = sdot4_us((qw1.x >> 4) & 0x0F0F0F0Fu, x2.y, acc);
    acc = sdot4_us(qw1.y & 0x0F0F0F0Fu,        x2.z, acc);
    acc = sdot4_us((qw1.y >> 4) & 0x0F0F0F0Fu, x2.w, acc);

    acc = sdot4_us(qw1.z & 0x0F0F0F0Fu,        x3.x, acc);
    acc = sdot4_us((qw1.z >> 4) & 0x0F0F0F0Fu, x3.y, acc);
    acc = sdot4_us(qw1.w & 0x0F0F0F0Fu,        x3.z, acc);
    acc = sdot4_us((qw1.w >> 4) & 0x0F0F0F0Fu, x3.w, acc);

    return dw * ag->scale * (float)acc + mw * ag->sum_x;
}

static inline float dot_q4f_group64_x(
    uint4_t qw0, uint4_t qw1, float dw, float mw,
    uint4_t x0, uint4_t x1, uint4_t x2, uint4_t x3,
    float xs, float sx)
{
    int32_t acc = 0;
    acc = sdot4_us(qw0.x & 0x0F0F0F0Fu,        x0.x, acc);
    acc = sdot4_us((qw0.x >> 4) & 0x0F0F0F0Fu, x0.y, acc);
    acc = sdot4_us(qw0.y & 0x0F0F0F0Fu,        x0.z, acc);
    acc = sdot4_us((qw0.y >> 4) & 0x0F0F0F0Fu, x0.w, acc);
    acc = sdot4_us(qw0.z & 0x0F0F0F0Fu,        x1.x, acc);
    acc = sdot4_us((qw0.z >> 4) & 0x0F0F0F0Fu, x1.y, acc);
    acc = sdot4_us(qw0.w & 0x0F0F0F0Fu,        x1.z, acc);
    acc = sdot4_us((qw0.w >> 4) & 0x0F0F0F0Fu, x1.w, acc);
    acc = sdot4_us(qw1.x & 0x0F0F0F0Fu,        x2.x, acc);
    acc = sdot4_us((qw1.x >> 4) & 0x0F0F0F0Fu, x2.y, acc);
    acc = sdot4_us(qw1.y & 0x0F0F0F0Fu,        x2.z, acc);
    acc = sdot4_us((qw1.y >> 4) & 0x0F0F0F0Fu, x2.w, acc);
    acc = sdot4_us(qw1.z & 0x0F0F0F0Fu,        x3.x, acc);
    acc = sdot4_us((qw1.z >> 4) & 0x0F0F0F0Fu, x3.y, acc);
    acc = sdot4_us(qw1.w & 0x0F0F0F0Fu,        x3.z, acc);
    acc = sdot4_us((qw1.w >> 4) & 0x0F0F0F0Fu, x3.w, acc);
    return dw * xs * (float)acc + mw * sx;
}

/* Fast Q4F GEMM for B in [1..128], K >= 2048
 * Grid: (ceil(N / 8), 1, 1), WG: (256, 1, 1) = 8 wave32s (8 rows/WG)
 * For B >= 2: cooperatively stages X_q8[bn <= 8, 32] in 18 KB zero-bank-conflict SoA LDS -> 8x fewer X global reads */
__kernel void gemm_q4f_k2048(
    __global const blk_q4f   *W,
    __global const act_q8_64 *X,
    __global float           *Y,
    __global float           *inject, /* optional: output for mode 1, input for mode 2 */
    uint32_t N,
    uint32_t K,
    uint32_t B,
    uint32_t mode,        /* 0=store, 1=hc_down(scale 0.25 + silu<256), 2=hc_combine_add */
    uint32_t y_stride)    /* usually N */
{
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;   /* 0..7 */
    uint32_t lane = lid & 31u;  /* 0..31 */
    uint32_t row  = wg_x() * 8u + wave;

    uint32_t nb = K >> 8;        /* blocks of 256 per row */
    uint32_t ng = K >> 6;        /* groups of 64 per row (32, 64, 128) */

    /* B == 1 path (no LDS or barriers) */
    if (B == 1u) {
        if (row >= N) return;
        const __global blk_q4f *wrow = W + (uint64_t)row * nb;
        float sum = 0.0f;
        for (uint32_t g = lane; g < ng; g += 32u) {
            const __global blk_q4f *blk = wrow + (g >> 2);
            uint32_t gi = g & 3u;
            float dw = f16_to_f32(blk->d[gi]);
            float mw = f16_to_f32(blk->m[gi]);
            uint4_t qw0 = *((const __global uint4_t *)&blk->qs[gi * 8u + 0u]);
            uint4_t qw1 = *((const __global uint4_t *)&blk->qs[gi * 8u + 4u]);
            sum += dot_q4f_group64(qw0, qw1, dw, mw, X + g);
        }
        float v = wave32_sum(sum);
        if (lane == 0u) {
            if (mode == 0u) Y[row] = v;
            else if (mode == 1u) {
                v *= 0.25f;
                if (row < 256u) Y[row] = fast_silu(v);
                else if (inject != 0) ((__global float *)inject)[row - 256u] = v;
            }
            else if (mode == 2u) {
                Y[0u*N + row] += v * (2.0f * fast_sigmoid(inject[0]));
                Y[1u*N + row] += v * (2.0f * fast_sigmoid(inject[1]));
                Y[2u*N + row] += v * (2.0f * fast_sigmoid(inject[2]));
                Y[3u*N + row] += v * (2.0f * fast_sigmoid(inject[3]));
            }
        }
        return;
    }

    /* Multi-token B >= 2 path: 18 KB zero-bank-conflict uint4_t LDS cache of X_q8 shared across 8 waves/WG */
    __local float   l_xs[8][32];
    __local float   l_sx[8][32];
    __local uint4_t l_xq[8][4][32];

    const __global blk_q4f *wrow = (row < N) ? (W + (uint64_t)row * nb) : W;

    if (ng == 32u) {
        /* Hoist K=2048 weights ONCE outside b0 loop -> reads W 1x across all B tokens (16x less DRAM at B=128) */
        const __global blk_q4f *blk = wrow + (lane >> 2);
        uint32_t gi = lane & 3u;
        float dw = (row < N) ? f16_to_f32(blk->d[gi]) : 0.0f;
        float mw = (row < N) ? f16_to_f32(blk->m[gi]) : 0.0f;
        uint4_t qw0 = (row < N) ? *((const __global uint4_t *)&blk->qs[gi * 8u + 0u]) : (uint4_t)(0u, 0u, 0u, 0u);
        uint4_t qw1 = (row < N) ? *((const __global uint4_t *)&blk->qs[gi * 8u + 4u]) : (uint4_t)(0u, 0u, 0u, 0u);
        for (uint32_t b0 = 0; b0 < B; b0 += 8u) {
            uint32_t bn = (B - b0 < 8u) ? (B - b0) : 8u;
            if (wave < bn) {
                const __global act_q8_64 *ag = X + (uint64_t)(b0 + wave) * 32u + lane;
                l_xs[wave][lane] = ag->scale;
                l_sx[wave][lane] = ag->sum_x;
                l_xq[wave][0][lane] = *((const __global uint4_t *)&ag->qs[0]);
                l_xq[wave][1][lane] = *((const __global uint4_t *)&ag->qs[4]);
                l_xq[wave][2][lane] = *((const __global uint4_t *)&ag->qs[8]);
                l_xq[wave][3][lane] = *((const __global uint4_t *)&ag->qs[12]);
            }
            wg_barrier();
            if (row < N) {
                for (uint32_t t = 0; t < bn; t++) {
                    __asm__ __volatile__("" : "+v"(qw0), "+v"(qw1));
                    float v = wave32_sum(dot_q4f_group64_x(qw0, qw1, dw, mw,
                        l_xq[t][0][lane], l_xq[t][1][lane], l_xq[t][2][lane], l_xq[t][3][lane],
                        l_xs[t][lane], l_sx[t][lane]));
                    if (lane == 0u) {
                        uint32_t b = b0 + t;
                        if (mode == 0u) Y[(uint64_t)b * y_stride + row] = v;
                        else if (mode == 1u) {
                            v *= 0.25f;
                            if (row < 256u) Y[(uint64_t)b * 256u + row] = fast_silu(v);
                            else if (inject != 0) inject[(uint64_t)b * 4u + (row - 256u)] = v;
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
            if (b0 + 8u < B) wg_barrier();
        }
        return;
    }

    if (ng == 64u) {
        /* Hoist BOTH halves of K=4096 weights ONCE outside b0 loop (only 20 VGPRs, no weight reload across B) */
        uint32_t gi = lane & 3u, bi = lane >> 2;
        const __global blk_q4f *ba = wrow + bi;
        const __global blk_q4f *bb = wrow + 8u + bi;
        float da = (row < N) ? f16_to_f32(ba->d[gi]) : 0.0f;
        float ma = (row < N) ? f16_to_f32(ba->m[gi]) : 0.0f;
        uint4_t q0a = (row < N) ? *((const __global uint4_t *)&ba->qs[gi * 8u + 0u]) : (uint4_t)(0u, 0u, 0u, 0u);
        uint4_t q1a = (row < N) ? *((const __global uint4_t *)&ba->qs[gi * 8u + 4u]) : (uint4_t)(0u, 0u, 0u, 0u);
        float db = (row < N) ? f16_to_f32(bb->d[gi]) : 0.0f;
        float mb = (row < N) ? f16_to_f32(bb->m[gi]) : 0.0f;
        uint4_t q0b = (row < N) ? *((const __global uint4_t *)&bb->qs[gi * 8u + 0u]) : (uint4_t)(0u, 0u, 0u, 0u);
        uint4_t q1b = (row < N) ? *((const __global uint4_t *)&bb->qs[gi * 8u + 4u]) : (uint4_t)(0u, 0u, 0u, 0u);
        for (uint32_t b0 = 0; b0 < B; b0 += 8u) {
            uint32_t bn = (B - b0 < 8u) ? (B - b0) : 8u;
            float sum[8];
            if (wave < bn) {
                const __global act_q8_64 *ag = X + (uint64_t)(b0 + wave) * 64u + lane;
                l_xs[wave][lane] = ag->scale;
                l_sx[wave][lane] = ag->sum_x;
                l_xq[wave][0][lane] = *((const __global uint4_t *)&ag->qs[0]);
                l_xq[wave][1][lane] = *((const __global uint4_t *)&ag->qs[4]);
                l_xq[wave][2][lane] = *((const __global uint4_t *)&ag->qs[8]);
                l_xq[wave][3][lane] = *((const __global uint4_t *)&ag->qs[12]);
            }
            wg_barrier();
            if (row < N) {
                for (uint32_t t = 0; t < bn; t++) {
                    __asm__ __volatile__("" : "+v"(q0a), "+v"(q1a));
                    sum[t] = dot_q4f_group64_x(q0a, q1a, da, ma,
                        l_xq[t][0][lane], l_xq[t][1][lane], l_xq[t][2][lane], l_xq[t][3][lane],
                        l_xs[t][lane], l_sx[t][lane]);
                }
            }
            wg_barrier();
            if (wave < bn) {
                const __global act_q8_64 *ag = X + (uint64_t)(b0 + wave) * 64u + (32u + lane);
                l_xs[wave][lane] = ag->scale;
                l_sx[wave][lane] = ag->sum_x;
                l_xq[wave][0][lane] = *((const __global uint4_t *)&ag->qs[0]);
                l_xq[wave][1][lane] = *((const __global uint4_t *)&ag->qs[4]);
                l_xq[wave][2][lane] = *((const __global uint4_t *)&ag->qs[8]);
                l_xq[wave][3][lane] = *((const __global uint4_t *)&ag->qs[12]);
            }
            wg_barrier();
            if (row < N) {
                for (uint32_t t = 0; t < bn; t++) {
                    __asm__ __volatile__("" : "+v"(q0b), "+v"(q1b));
                    float v = wave32_sum(sum[t] + dot_q4f_group64_x(q0b, q1b, db, mb,
                        l_xq[t][0][lane], l_xq[t][1][lane], l_xq[t][2][lane], l_xq[t][3][lane],
                        l_xs[t][lane], l_sx[t][lane]));
                    if (lane == 0u) {
                        uint32_t b = b0 + t;
                        if (mode == 0u) Y[(uint64_t)b * y_stride + row] = v;
                        else if (mode == 1u) {
                            v *= 0.25f;
                            if (row < 256u) Y[(uint64_t)b * 256u + row] = fast_silu(v);
                            else if (inject != 0) inject[(uint64_t)b * 4u + (row - 256u)] = v;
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
            /* Cooperatively load bn tokens (1 wave per token, 32 lanes = 32 groups) via 4 ds_store_b128 */
            if (wave < bn) {
                const __global act_q8_64 *ag = X + (uint64_t)(b0 + wave) * ng + (g0 + lane);
                l_xs[wave][lane] = ag->scale;
                l_sx[wave][lane] = ag->sum_x;
                l_xq[wave][0][lane] = *((const __global uint4_t *)&ag->qs[0]);
                l_xq[wave][1][lane] = *((const __global uint4_t *)&ag->qs[4]);
                l_xq[wave][2][lane] = *((const __global uint4_t *)&ag->qs[8]);
                l_xq[wave][3][lane] = *((const __global uint4_t *)&ag->qs[12]);
            }
            wg_barrier();

            if (row < N) {
                uint32_t g = g0 + lane;
                const __global blk_q4f *blk = wrow + (g >> 2);
                uint32_t gi = g & 3u;
                float dw = f16_to_f32(blk->d[gi]);
                float mw = f16_to_f32(blk->m[gi]);
                uint4_t qw0 = *((const __global uint4_t *)&blk->qs[gi * 8u + 0u]);
                uint4_t qw1 = *((const __global uint4_t *)&blk->qs[gi * 8u + 4u]);
                uint32_t q00 = qw0.x & 0x0F0F0F0Fu, q01 = (qw0.x >> 4) & 0x0F0F0F0Fu;
                uint32_t q02 = qw0.y & 0x0F0F0F0Fu, q03 = (qw0.y >> 4) & 0x0F0F0F0Fu;
                uint32_t q04 = qw0.z & 0x0F0F0F0Fu, q05 = (qw0.z >> 4) & 0x0F0F0F0Fu;
                uint32_t q06 = qw0.w & 0x0F0F0F0Fu, q07 = (qw0.w >> 4) & 0x0F0F0F0Fu;
                uint32_t q08 = qw1.x & 0x0F0F0F0Fu, q09 = (qw1.x >> 4) & 0x0F0F0F0Fu;
                uint32_t q10 = qw1.y & 0x0F0F0F0Fu, q11 = (qw1.y >> 4) & 0x0F0F0F0Fu;
                uint32_t q12 = qw1.z & 0x0F0F0F0Fu, q13 = (qw1.z >> 4) & 0x0F0F0F0Fu;
                uint32_t q14 = qw1.w & 0x0F0F0F0Fu, q15 = (qw1.w >> 4) & 0x0F0F0F0Fu;

                for (uint32_t t = 0; t < bn; t++) {
                    uint4_t x0 = l_xq[t][0][lane];
                    uint4_t x1 = l_xq[t][1][lane];
                    uint4_t x2 = l_xq[t][2][lane];
                    uint4_t x3 = l_xq[t][3][lane];
                    int32_t acc = 0;
                    acc = sdot4_us(q00, x0.x, acc); acc = sdot4_us(q01, x0.y, acc);
                    acc = sdot4_us(q02, x0.z, acc); acc = sdot4_us(q03, x0.w, acc);
                    acc = sdot4_us(q04, x1.x, acc); acc = sdot4_us(q05, x1.y, acc);
                    acc = sdot4_us(q06, x1.z, acc); acc = sdot4_us(q07, x1.w, acc);
                    acc = sdot4_us(q08, x2.x, acc); acc = sdot4_us(q09, x2.y, acc);
                    acc = sdot4_us(q10, x2.z, acc); acc = sdot4_us(q11, x2.w, acc);
                    acc = sdot4_us(q12, x3.x, acc); acc = sdot4_us(q13, x3.y, acc);
                    acc = sdot4_us(q14, x3.z, acc); acc = sdot4_us(q15, x3.w, acc);
                    sum[t] += dw * l_xs[t][lane] * (float)acc + mw * l_sx[t][lane];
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
                        if (row < 256u) {
                            Y[(uint64_t)b * 256u + row] = fast_silu(v);
                        } else if (inject != 0) {
                            ((__global float *)inject)[(uint64_t)b * 4u + (row - 256u)] = v;
                        }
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

/* 8-wave LDS-cached Q4F GEMM for small K (K = 256 or K = 512):
 *   K=256 -> 4 lanes/row (64 rows per 256-thread WG)
 *   K=512 -> 8 lanes/row (32 rows per 256-thread WG)
 */
__kernel void gemm_q4f_smallk(
    __global const blk_q4f   *W,
    __global const act_q8_64 *X,
    __global float           *Y,
    uint32_t N,
    uint32_t K,
    uint32_t B)
{
    uint32_t lid = lid_x();
    uint32_t ng  = K >> 6;           /* 4 (K=256) or 8 (K=512) */
    uint32_t row_in_wg = lid / ng;
    uint32_t sub_lane  = lid % ng;
    uint32_t rows_per_wg = 256u / ng;
    uint32_t row = wg_x() * rows_per_wg + row_in_wg;

    uint32_t nb = K >> 8;
    float dw = 0.0f, mw = 0.0f;
    uint4_t qw0 = (uint4_t)(0u, 0u, 0u, 0u), qw1 = (uint4_t)(0u, 0u, 0u, 0u);
    if (row < N) {
        const __global blk_q4f *blk = W + (uint64_t)row * nb + (sub_lane >> 2);
        uint32_t gi = sub_lane & 3u;
        dw = f16_to_f32(blk->d[gi]);
        mw = f16_to_f32(blk->m[gi]);
        qw0 = *((const __global uint4_t *)&blk->qs[gi * 8u + 0u]);
        qw1 = *((const __global uint4_t *)&blk->qs[gi * 8u + 4u]);
    }

    if (B == 1u) {
        if (row >= N) return;
        float s = dot_q4f_group64(qw0, qw1, dw, mw, X + sub_lane);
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
                float s = dot_q4f_group64_x(qw0, qw1, dw, mw,
                    l_xq[t][0][sub_lane], l_xq[t][1][sub_lane], l_xq[t][2][sub_lane], l_xq[t][3][sub_lane],
                    l_xs[t][sub_lane], l_sx[t][sub_lane]);
                s = wave_sub_sum(s, ng);
                if (sub_lane == 0u) Y[(uint64_t)(b0 + t) * N + row] = s;
            }
        }
        if (b0 + 8u < B) wg_barrier();
    }
}

/* FUSED HC_UP + SIGMOID + STREAM MEAN MIX
 *   W_up is Q4F [8192, 256] (4 streams x 2048 rows, K=256)
 *   lo_q8 is act_q8_64 [B, 4] (from silu(lo))
 *   xn is float [B, 4, 2048] (normed HC streams)
 *   Output: mixed[B, 2048] = 0.25 * sum_{c=0..3} xn[b, c, i] * sigmoid(W_up[c*2048+i] @ lo[b])
 *   Grid: (2048 / 32 = 64, 1, 1), WG: (128, 1, 1) -> 4 lanes/channel, 32 channels/WG
 *   does not write the 8192-float gate tensor to memory
 */
__kernel void hc_up_gate_mix_q4f(
    __global const blk_q4f   *W_up,
    __global const act_q8_64 *lo_q8,
    __global const float     *xn,
    __global float           *mixed,
    uint32_t B)
{
    uint32_t lid = lid_x();
    uint32_t ch_in_wg = lid >> 2;      /* 0..31 */
    uint32_t sub_lane = lid & 3u;      /* 0..3 -> group 0..3 of K=256 */
    uint32_t ch = wg_x() * 32u + ch_in_wg;
    if (ch >= 2048u) return;

    /* Load all 4 streams' W_up weights for channel `ch` once across all B tokens */
    float dw[4], mw[4];
    uint4_t qw0[4], qw1[4];
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        const __global blk_q4f *blk = W_up + (uint64_t)(c * 2048u + ch);
        dw[c]  = f16_to_f32(blk->d[sub_lane]);
        mw[c]  = f16_to_f32(blk->m[sub_lane]);
        qw0[c] = *((const __global uint4_t *)&blk->qs[sub_lane * 8u + 0u]);
        qw1[c] = *((const __global uint4_t *)&blk->qs[sub_lane * 8u + 4u]);
    }

    for (uint32_t b = 0; b < B; b++) {
        const __global act_q8_64 *ag = lo_q8 + (uint64_t)b * 4u + sub_lane;
        float acc = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            float g = dot_q4f_group64(qw0[c], qw1[c], dw[c], mw[c], ag);
            g = wave_sub_sum(g, 4u);
            if (sub_lane == 0u) {
                acc += xn[((uint64_t)b * 4u + (uint32_t)c) * 2048u + ch] * fast_sigmoid(g);
            }
        }
        if (sub_lane == 0u) {
            mixed[(uint64_t)b * 2048u + ch] = acc * 0.25f;
        }
    }
}

/* FUSED HC_UP + SIGMOID + STREAM MEAN MIX + ACT_Q8_64 QUANT
 *   Grid: (2048 / 64 = 32, 1, 1), WG: (256, 1, 1) -> 64 channels/WG = 1 act_q8_64 group/WG
 *   Stages pre-quantized lo_q8[bn <= 8, 4] in 2.3 KB LDS (~56 VGPRs, 24 waves/WGP),
 *   writes BOTH FP32 mixed[B, 2048] AND act_q8_64 mixed_q8[B, 32]
 */
__kernel void hc_up_gate_mix_quant_q4f(
    __global const blk_q4f   *W_up,
    __global const act_q8_64 *lo_q8,
    __global const float     *xn,
    __global float           *mixed,
    __global act_q8_64       *mixed_q8,
    uint32_t B)
{
    uint32_t lid      = lid_x();       /* 0..255 */
    uint32_t wave     = lid >> 5;      /* 0..7 */
    uint32_t lane     = lid & 31u;     /* 0..31 */
    uint32_t ch_in_wg = lid >> 2;      /* 0..63 */
    uint32_t sub_lane = lid & 3u;      /* 0..3 -> group 0..3 of K=256 */
    uint32_t grp      = wg_x();        /* 0..31 */
    uint32_t ch       = grp * 64u + ch_in_wg;

    __local float   l_xs[8][4];
    __local float   l_sx[8][4];
    __local uint4_t l_xq[8][4][4];
    __local float   l_val[8][64];

    for (uint32_t b0 = 0; b0 < B; b0 += 8u) {
        uint32_t bn = (B - b0 < 8u) ? (B - b0) : 8u;
        if (lid < bn * 4u) {
            uint32_t t = lid >> 2;
            uint32_t g = lid & 3u;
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
            const __global blk_q4f *blk = W_up + (uint64_t)(c * 2048u + ch);
            float   dw  = f16_to_f32(blk->d[sub_lane]);
            float   mw  = f16_to_f32(blk->m[sub_lane]);
            uint4_t qw0 = *((const __global uint4_t *)&blk->qs[sub_lane * 8u + 0u]);
            uint4_t qw1 = *((const __global uint4_t *)&blk->qs[sub_lane * 8u + 4u]);

            for (uint32_t t = 0; t < bn; t++) {
                float g = dot_q4f_group64_x(qw0, qw1, dw, mw,
                    l_xq[t][0][sub_lane], l_xq[t][1][sub_lane], l_xq[t][2][sub_lane], l_xq[t][3][sub_lane],
                    l_xs[t][sub_lane], l_sx[t][sub_lane]);
                g = wave_sub_sum(g, 4u);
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

/* 64-row/WG FUSED Q4F MoE Gate+Up+SiLU -> DIRECT act_q8_64 + 256-row/WG LDS-cached Q4F MoE Down (blk.40 MTP) */
__kernel void moe_gu_q4f(
    __global const blk_q4f   *W_gate,
    __global const blk_q4f   *W_up,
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
    uint32_t lid  = lid_x(), wave = lid >> 5, lane = lid & 31u, grp = wg_x();
    uint32_t exp_id = uniq_exp_id[u], cnt = uniq_tok_cnt[u], exp_off = uniq_exp_off[u];
    uint32_t gi = lane & 3u, bi = lane >> 2;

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
            const __global blk_q4f *bg = W_gate + off, *bu = W_up + off;
            float sg = wave32_sum(dot_q4f_group64_x(
                *((const __global uint4_t *)&bg->qs[gi * 8u + 0u]), *((const __global uint4_t *)&bg->qs[gi * 8u + 4u]),
                f16_to_f32(bg->d[gi]), f16_to_f32(bg->m[gi]), x0, x1, x2, x3, xs, sx));
            float su = wave32_sum(dot_q4f_group64_x(
                *((const __global uint4_t *)&bu->qs[gi * 8u + 0u]), *((const __global uint4_t *)&bu->qs[gi * 8u + 4u]),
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
            const __global blk_q4f *bg = W_gate + off, *bu = W_up + off;
            float dg = f16_to_f32(bg->d[gi]), mg = f16_to_f32(bg->m[gi]);
            uint4_t g0 = *((const __global uint4_t *)&bg->qs[gi * 8u + 0u]);
            uint4_t g1 = *((const __global uint4_t *)&bg->qs[gi * 8u + 4u]);
            float du = f16_to_f32(bu->d[gi]), mu = f16_to_f32(bu->m[gi]);
            uint4_t u0 = *((const __global uint4_t *)&bu->qs[gi * 8u + 0u]);
            uint4_t u1 = *((const __global uint4_t *)&bu->qs[gi * 8u + 4u]);
            for (uint32_t ci = 0; ci < cn; ci++) {
                __asm__ __volatile__("" : "+v"(g0), "+v"(g1), "+v"(u0), "+v"(u1));
                uint4_t x0 = l_xq[ci][0][lane], x1 = l_xq[ci][1][lane];
                uint4_t x2 = l_xq[ci][2][lane], x3 = l_xq[ci][3][lane];
                float xs = l_xs[ci][lane], sx = l_sx[ci][lane];
                float sg = wave32_sum(dot_q4f_group64_x(g0, g1, dg, mg, x0, x1, x2, x3, xs, sx));
                float su = wave32_sum(dot_q4f_group64_x(u0, u1, du, mu, x0, x1, x2, x3, xs, sx));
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

__kernel void moe_dn_q4f(
    __global const blk_q4f   *W_down,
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
    uint32_t exp_id = uniq_exp_id[u], cnt = uniq_tok_cnt[u], exp_off = uniq_exp_off[u];
    uint32_t gi = slane & 3u, bi = slane >> 2;

    if (cnt == 1u) {
        uint32_t slot = uniq_tok_slot[exp_off]; float rw = uniq_tok_w[exp_off];
        const __global act_q8_64 *ag = moe_hid_q8 + (uint64_t)slot * 8u + slane;
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
        uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float xs = ag->scale, sx = ag->sum_x;
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 8u; r++) {
            uint32_t row = grp * 256u + r * 32u + row_in_w;
            const __global blk_q4f *bd = W_down + ((uint64_t)exp_id * 2048u + row) * 2u + bi;
            float s = wave_sub_sum(dot_q4f_group64_x(
                *((const __global uint4_t *)&bd->qs[gi * 8u + 0u]), *((const __global uint4_t *)&bd->qs[gi * 8u + 4u]),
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
            const __global blk_q4f *bd = W_down + ((uint64_t)exp_id * 2048u + row) * 2u + bi;
            float dd = f16_to_f32(bd->d[gi]), md = f16_to_f32(bd->m[gi]);
            uint4_t d0 = *((const __global uint4_t *)&bd->qs[gi * 8u + 0u]);
            uint4_t d1 = *((const __global uint4_t *)&bd->qs[gi * 8u + 4u]);
            for (uint32_t ci = 0; ci < cn; ci++) {
                float s = wave_sub_sum(dot_q4f_group64_x(d0, d1, dd, md,
                    l_xq[ci][0][slane], l_xq[ci][1][slane], l_xq[ci][2][slane], l_xq[ci][3][slane],
                    l_xs[ci][slane], l_sx[ci][slane]), 8u);
                if (slane == 0u) moe_part[(uint64_t)l_slot[ci] * 2048u + row] = s * l_rw[ci];
            }
        }
        if (c0 + 8u < cnt) wg_barrier();
    }
}

/* 8-wave LDS-cached FUSED SHARED-EXPERT GATE+UP+SiLU (Q4F [512, 2048], WG=256) */
__kernel void shexp_gate_up_silu_q4f(
    __global const blk_q4f   *W_gate,
    __global const blk_q4f   *W_up,
    __global const act_q8_64 *X_q8, /* [B, 32] */
    __global float           *out,  /* [B, 512] */
    uint32_t B)
{
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    uint32_t row  = wg_x() * 8u + wave;

    const __global blk_q4f *bg = W_gate + (uint64_t)row * 8u + (lane >> 2);
    const __global blk_q4f *bu = W_up   + (uint64_t)row * 8u + (lane >> 2);
    uint32_t gi = lane & 3u;

    if (B == 1u) {
        const __global act_q8_64 *ag = X_q8 + lane;
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
        uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float xs = ag->scale, sx = ag->sum_x;
        float dg = f16_to_f32(bg->d[gi]), mg = f16_to_f32(bg->m[gi]);
        uint4_t g0 = *((const __global uint4_t *)&bg->qs[gi*8u + 0u]);
        uint4_t g1 = *((const __global uint4_t *)&bg->qs[gi*8u + 4u]);
        float sg = wave32_sum(dot_q4f_group64_x(g0, g1, dg, mg, x0, x1, x2, x3, xs, sx));
        float du = f16_to_f32(bu->d[gi]), mu = f16_to_f32(bu->m[gi]);
        uint4_t u0 = *((const __global uint4_t *)&bu->qs[gi*8u + 0u]);
        uint4_t u1 = *((const __global uint4_t *)&bu->qs[gi*8u + 4u]);
        float su = wave32_sum(dot_q4f_group64_x(u0, u1, du, mu, x0, x1, x2, x3, xs, sx));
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
            float dg = f16_to_f32(bg->d[gi]), mg = f16_to_f32(bg->m[gi]);
            uint4_t g0 = *((const __global uint4_t *)&bg->qs[gi*8u + 0u]);
            uint4_t g1 = *((const __global uint4_t *)&bg->qs[gi*8u + 4u]);
            for (uint32_t t = 0; t < bn; t++) {
                sg_arr[t] = wave32_sum(dot_q4f_group64_x(g0, g1, dg, mg,
                    l_xq[t][0][lane], l_xq[t][1][lane], l_xq[t][2][lane], l_xq[t][3][lane],
                    l_xs[t][lane], l_sx[t][lane]));
            }
        }
        {
            float du = f16_to_f32(bu->d[gi]), mu = f16_to_f32(bu->m[gi]);
            uint4_t u0 = *((const __global uint4_t *)&bu->qs[gi*8u + 0u]);
            uint4_t u1 = *((const __global uint4_t *)&bu->qs[gi*8u + 4u]);
            for (uint32_t t = 0; t < bn; t++) {
                float su = wave32_sum(dot_q4f_group64_x(u0, u1, du, mu,
                    l_xq[t][0][lane], l_xq[t][1][lane], l_xq[t][2][lane], l_xq[t][3][lane],
                    l_xs[t][lane], l_sx[t][lane]));
                if (lane == 0u) out[(uint64_t)(b0 + t) * 512u + row] = fast_silu(sg_arr[t]) * su;
            }
        }
        if (b0 + 8u < B) wg_barrier();
    }
}

/* 2-ROW-PER-WAVE Q4F GEMM (for K=2048, 4096 -> blk.0,1,38,39,40, eh_proj, ssm_out, attn_output) */
__kernel void gemm_q4f_k2048_2r(
    __global const blk_q4f   *W,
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
        float s0 = 0.0f, s1 = 0.0f;
        const __global blk_q4f *w0 = W + (uint64_t)(row0 < N ? row0 : 0u) * nb;
        const __global blk_q4f *w1 = W + (uint64_t)(row1 < N ? row1 : 0u) * nb;
        for (uint32_t g0 = 0; g0 < ng; g0 += 32u) {
            uint32_t g = g0 + lane;
            const __global act_q8_64 *ag = X + g;
            const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
            uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            float xs = ag->scale, sx = ag->sum_x;
            uint32_t blk_i = g >> 2;
            if (row0 < N) {
                const __global blk_q4f *b0 = w0 + blk_i;
                s0 += dot_q4f_group64_x(*((const __global uint4_t *)&b0->qs[gi * 8u + 0u]),
                                        *((const __global uint4_t *)&b0->qs[gi * 8u + 4u]),
                                        f16_to_f32(b0->d[gi]), f16_to_f32(b0->m[gi]), x0, x1, x2, x3, xs, sx);
            }
            if (row1 < N) {
                const __global blk_q4f *b1 = w1 + blk_i;
                s1 += dot_q4f_group64_x(*((const __global uint4_t *)&b1->qs[gi * 8u + 0u]),
                                        *((const __global uint4_t *)&b1->qs[gi * 8u + 4u]),
                                        f16_to_f32(b1->d[gi]), f16_to_f32(b1->m[gi]), x0, x1, x2, x3, xs, sx);
            }
        }
        float v0 = wave32_sum(s0), v1 = wave32_sum(s1);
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
    const __global blk_q4f *w0 = W + (uint64_t)(row0 < N ? row0 : 0u) * nb;
    const __global blk_q4f *w1 = W + (uint64_t)(row1 < N ? row1 : 0u) * nb;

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
            const __global blk_q4f *b0p = w0 + blk_i;
            const __global blk_q4f *b1p = w1 + blk_i;
            float d0 = f16_to_f32(b0p->d[gi]), m0 = f16_to_f32(b0p->m[gi]);
            uint4_t q0a = *((const __global uint4_t *)&b0p->qs[gi * 8u + 0u]);
            uint4_t q0b = *((const __global uint4_t *)&b0p->qs[gi * 8u + 4u]);
            float d1 = f16_to_f32(b1p->d[gi]), m1 = f16_to_f32(b1p->m[gi]);
            uint4_t q1a = *((const __global uint4_t *)&b1p->qs[gi * 8u + 0u]);
            uint4_t q1b = *((const __global uint4_t *)&b1p->qs[gi * 8u + 4u]);

            for (uint32_t t = 0; t < bn; t++) {
                __asm__ __volatile__("" : "+v"(q0a), "+v"(q0b), "+v"(q1a), "+v"(q1b));
                uint4_t x0 = l_xq[t][0][lane], x1 = l_xq[t][1][lane];
                uint4_t x2 = l_xq[t][2][lane], x3 = l_xq[t][3][lane];
                float xs = l_xs[t][lane], sx = l_sx[t][lane];
                float p0 = wave32_sum(dot_q4f_group64_x(q0a, q0b, d0, m0, x0, x1, x2, x3, xs, sx));
                float p1 = wave32_sum(dot_q4f_group64_x(q1a, q1b, d1, m1, x0, x1, x2, x3, xs, sx));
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

/* FUSED 64-row/WG Shared Expert Gate+Up+SiLU -> DIRECT act_q8_64 (Q4F) */
__kernel void shexp_gate_up_silu_q8_q4f(
    __global const blk_q4f   *W_gate,
    __global const blk_q4f   *W_up,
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
            const __global blk_q4f *bg = W_gate + (uint64_t)row * 8u + bi;
            const __global blk_q4f *bu = W_up   + (uint64_t)row * 8u + bi;
            float sg = wave32_sum(dot_q4f_group64_x(*((const __global uint4_t *)&bg->qs[gi * 8u + 0u]),
                                                    *((const __global uint4_t *)&bg->qs[gi * 8u + 4u]),
                                                    f16_to_f32(bg->d[gi]), f16_to_f32(bg->m[gi]), x0, x1, x2, x3, xs, sx));
            float su = wave32_sum(dot_q4f_group64_x(*((const __global uint4_t *)&bu->qs[gi * 8u + 0u]),
                                                    *((const __global uint4_t *)&bu->qs[gi * 8u + 4u]),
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
            const __global blk_q4f *bg = W_gate + (uint64_t)row * 8u + bi;
            const __global blk_q4f *bu = W_up   + (uint64_t)row * 8u + bi;
            float dg = f16_to_f32(bg->d[gi]), mg = f16_to_f32(bg->m[gi]);
            uint4_t ga = *((const __global uint4_t *)&bg->qs[gi * 8u + 0u]);
            uint4_t gb = *((const __global uint4_t *)&bg->qs[gi * 8u + 4u]);
            float du = f16_to_f32(bu->d[gi]), mu = f16_to_f32(bu->m[gi]);
            uint4_t ua = *((const __global uint4_t *)&bu->qs[gi * 8u + 0u]);
            uint4_t ub = *((const __global uint4_t *)&bu->qs[gi * 8u + 4u]);
            for (uint32_t t = 0; t < bn; t++) {
                __asm__ __volatile__("" : "+v"(ga), "+v"(gb), "+v"(ua), "+v"(ub));
                uint4_t x0 = l_xq[t][0][lane], x1 = l_xq[t][1][lane];
                uint4_t x2 = l_xq[t][2][lane], x3 = l_xq[t][3][lane];
                float xs = l_xs[t][lane], sx = l_sx[t][lane];
                float sg = wave32_sum(dot_q4f_group64_x(ga, gb, dg, mg, x0, x1, x2, x3, xs, sx));
                float su = wave32_sum(dot_q4f_group64_x(ua, ub, du, mu, x0, x1, x2, x3, xs, sx));
                if (lane == 0u) l_out[t][r * 8u + wave] = fast_silu(sg) * su;
            }
        }
        wg_barrier();
        if (wave < bn) quant_l64_to_act_q8(l_out[wave], out_q8 + (uint64_t)(b0 + wave) * 8u + grp, lane);
        if (b0 + 8u < B) wg_barrier();
    }
}

/* Even-grid 64-WG K=8192 HC-DOWN (+ optional 4 inject rows folded into WGs 0..3)
 *   Grid: (64, 1, 1), WG: (256, 1, 1) -> 4 WGs/CU, ZERO 33rd-WG tail stall */
__kernel void hc_down_k8192_q4f(
    __global const blk_q4f   *W,      /* [256 or 260, 32] */
    __global const act_q8_64 *X,      /* [B, 128] */
    __global float           *Y,      /* [B, 256] */
    __global float           *inject, /* [B, 4] or NULL */
    uint32_t B)
{
    uint32_t g       = wg_x();              /* 0..63 */
    uint32_t lid     = lid_x();             /* 0..255 */
    uint32_t wave    = lid >> 5;            /* 0..7 */
    uint32_t lane    = lid & 31u;           /* 0..31 */
    uint32_t r_in_wg = wave >> 1;           /* 0..3 -> 4 rows/WG */
    uint32_t sub     = ((wave & 1u) << 5) | lane; /* 0..63 -> 64 groups = K=4096 per half */
    uint32_t gi      = sub & 3u;
    uint32_t bi      = sub >> 2;            /* 0..15 */
    uint32_t row     = g * 4u + r_in_wg;
    bool do_inj      = (inject != 0) && (g < 4u) && (r_in_wg == 0u);

    /* Zero-l_xq L1-cached X + hoisted 2-half W -> 320 B LDS, ~42 VGPRs, reads W ONCE for ANY B <= 15 */
    __local float l_red[8][8];
    __local float l_rinj[2][8];

    const __global blk_q4f *wr = W + (uint64_t)row * 32u + bi;
    const __global blk_q4f *wi = W + (uint64_t)(256u + (g & 3u)) * 32u + bi;

    if (B == 1u) {
        float acc = 0.0f, acc_inj = 0.0f;
        #pragma unroll
        for (uint32_t hf = 0; hf < 2u; hf++) {
            const __global act_q8_64 *ag = X + hf * 64u + sub;
            const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
            uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            float xs = ag->scale, sx = ag->sum_x;
            const __global blk_q4f *b = wr + hf * 16u;
            acc += dot_q4f_group64_x(*((const __global uint4_t *)&b->qs[gi * 8u + 0u]),
                                     *((const __global uint4_t *)&b->qs[gi * 8u + 4u]),
                                     f16_to_f32(b->d[gi]), f16_to_f32(b->m[gi]), x0, x1, x2, x3, xs, sx);
            if (do_inj) {
                const __global blk_q4f *bj = wi + hf * 16u;
                acc_inj += dot_q4f_group64_x(*((const __global uint4_t *)&bj->qs[gi * 8u + 0u]),
                                             *((const __global uint4_t *)&bj->qs[gi * 8u + 4u]),
                                             f16_to_f32(bj->d[gi]), f16_to_f32(bj->m[gi]), x0, x1, x2, x3, xs, sx);
            }
        }
        float s = wave32_sum(acc);
        if (lane == 0u) l_red[wave][0] = s;
        if (do_inj) {
            float si = wave32_sum(acc_inj);
            if (lane == 0u) l_rinj[wave][0] = si;
        }
        wg_barrier();
        if (lane == 0u && (wave & 1u) == 0u) Y[row] = fast_silu((l_red[wave][0] + l_red[wave + 1u][0]) * 0.25f);
        if (do_inj && wave == 0u && lane == 0u) inject[g] = (l_rinj[0][0] + l_rinj[1][0]) * 0.25f;
        return;
    }

    /* Hoist BOTH halves of K=8192 row weights ONCE outside B loop (20 VGPRs, reads W 1x for all B) */
    const __global blk_q4f *ba = wr;
    const __global blk_q4f *bb = wr + 16u;
    float da = f16_to_f32(ba->d[gi]), ma = f16_to_f32(ba->m[gi]);
    uint4_t q0a = *((const __global uint4_t *)&ba->qs[gi * 8u + 0u]);
    uint4_t q1a = *((const __global uint4_t *)&ba->qs[gi * 8u + 4u]);
    float db = f16_to_f32(bb->d[gi]), mb = f16_to_f32(bb->m[gi]);
    uint4_t q0b = *((const __global uint4_t *)&bb->qs[gi * 8u + 0u]);
    uint4_t q1b = *((const __global uint4_t *)&bb->qs[gi * 8u + 4u]);

    for (uint32_t b0 = 0; b0 < B; b0 += 8u) {
        uint32_t bn = (B - b0 < 8u) ? (B - b0) : 8u;
        for (uint32_t t = 0; t < bn; t++) {
            const __global act_q8_64 *aga = X + (uint64_t)(b0 + t) * 128u + sub;
            const __global act_q8_64 *agb = aga + 64u;
            __asm__ __volatile__("" : "+v"(q0a), "+v"(q1a), "+v"(q0b), "+v"(q1b));
            float a = dot_q4f_group64(q0a, q1a, da, ma, aga) + dot_q4f_group64(q0b, q1b, db, mb, agb);
            float s = wave32_sum(a);
            if (lane == 0u) l_red[wave][t] = s;
            if (do_inj) {
                const __global blk_q4f *ja = wi, *jb = wi + 16u;
                float ai = dot_q4f_group64(*((const __global uint4_t *)&ja->qs[gi * 8u + 0u]),
                                           *((const __global uint4_t *)&ja->qs[gi * 8u + 4u]),
                                           f16_to_f32(ja->d[gi]), f16_to_f32(ja->m[gi]), aga)
                         + dot_q4f_group64(*((const __global uint4_t *)&jb->qs[gi * 8u + 0u]),
                                           *((const __global uint4_t *)&jb->qs[gi * 8u + 4u]),
                                           f16_to_f32(jb->d[gi]), f16_to_f32(jb->m[gi]), agb);
                float si = wave32_sum(ai);
                if (lane == 0u) l_rinj[wave][t] = si;
            }
        }
        wg_barrier();
        if (lane < bn && (wave & 1u) == 0u) {
            Y[(uint64_t)(b0 + lane) * 256u + row] = fast_silu((l_red[wave][lane] + l_red[wave + 1u][lane]) * 0.25f);
        }
        if (do_inj && wave == 0u && lane < bn) {
            inject[(uint64_t)(b0 + lane) * 4u + g] = (l_rinj[0][lane] + l_rinj[1][lane]) * 0.25f;
        }
        if (b0 + 8u < B) wg_barrier();
    }
}

/* 512-THREAD 4-STREAM PARALLEL FUSED quant(lo_f32) + HC_UP + SIGMOID + STREAM MIX + DIRECT ACT_Q8_64 (Q4F)
 *   - Runs ALL 4 streams c=0..3 concurrently in 16 waves/WG -> 512 waves across 16 CUs (full CU occupancy)
 *   - Hoists W_up ONCE outside B loop -> reads W_up 1x for ANY B <= 15, no acc[8] waterfall, 2 barriers */
__kernel __attribute__((reqd_work_group_size(512, 1, 1)))
void hc_up_gate_mix_f32_quant_q4f(
    __global const blk_q4f *W_up,
    __global const float   *lo_f32,   /* [B, 256] */
    __global const float   *xn,
    __global float         *mixed,
    __global act_q8_64     *mixed_q8,
    uint32_t B)
{
    uint32_t lid      = lid_x();            /* 0..511 */
    uint32_t wave     = lid >> 5;           /* 0..15 */
    uint32_t lane     = lid & 31u;          /* 0..31 */
    uint32_t c        = lid >> 7;           /* 0..3 -> stream index */
    uint32_t ch_in_wg = (lid >> 1) & 63u;   /* 0..63 -> channel in 64-ch group */
    uint32_t hf       = lid & 1u;           /* 0 -> groups 0,1; 1 -> groups 2,3 */
    uint32_t grp      = wg_x();
    uint32_t ch       = grp * 64u + ch_in_wg;
    uint32_t g0       = hf * 2u;
    uint32_t g1       = g0 + 1u;

    __local float   l_xs[8][4];
    __local float   l_sx[8][4];
    __local int8_t  l_qb[8][4][64];
    __local float   l_cmix[8][4][64];

    /* Hoist 2 Q4F groups (128 weights) per thread ONCE outside B loop (20 VGPRs, reads W_up 1x) */
    const __global blk_q4f *blk = W_up + (uint64_t)(c * 2048u + ch);
    float   d0  = f16_to_f32(blk->d[g0]), m0 = f16_to_f32(blk->m[g0]);
    uint4_t q0a = *((const __global uint4_t *)&blk->qs[g0 * 8u + 0u]);
    uint4_t q0b = *((const __global uint4_t *)&blk->qs[g0 * 8u + 4u]);
    float   d1  = f16_to_f32(blk->d[g1]), m1 = f16_to_f32(blk->m[g1]);
    uint4_t q1a = *((const __global uint4_t *)&blk->qs[g1 * 8u + 0u]);
    uint4_t q1b = *((const __global uint4_t *)&blk->qs[g1 * 8u + 4u]);

    for (uint32_t b0 = 0; b0 < B; b0 += 8u) {
        uint32_t bn = (B - b0 < 8u) ? (B - b0) : 8u;
        /* Parallel 16-wave quantization of lo_f32: 4 tokens x 4 groups simultaneously */
        for (uint32_t t0 = 0; t0 < bn; t0 += 4u) {
            uint32_t wt = t0 + (wave >> 2);
            uint32_t wg = wave & 3u;
            if (wt < bn) {
                const __global float *src = lo_f32 + (uint64_t)(b0 + wt) * 256u + wg * 64u;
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
                if (lane == 0u) { l_xs[wt][wg] = scale; l_sx[wt][wg] = sum; }
                l_qb[wt][wg][lane]       = (int8_t)q0;
                l_qb[wt][wg][lane + 32u] = (int8_t)q1;
            }
        }
        wg_barrier();

        for (uint32_t t = 0; t < bn; t++) {
            __asm__ __volatile__("" : "+v"(q0a), "+v"(q0b), "+v"(q1a), "+v"(q1b));
            const __local uint4_t *qp0 = (const __local uint4_t *)l_qb[t][g0];
            const __local uint4_t *qp1 = (const __local uint4_t *)l_qb[t][g1];
            float g = dot_q4f_group64_x(q0a, q0b, d0, m0, qp0[0], qp0[1], qp0[2], qp0[3], l_xs[t][g0], l_sx[t][g0])
                    + dot_q4f_group64_x(q1a, q1b, d1, m1, qp1[0], qp1[1], qp1[2], qp1[3], l_xs[t][g1], l_sx[t][g1]);
            g = wave_sub_sum(g, 2u);
            if (hf == 0u) {
                l_cmix[t][c][ch_in_wg] = xn[((uint64_t)(b0 + t) * 4u + c) * 2048u + ch] * fast_sigmoid(g);
            }
        }
        wg_barrier();

        if (wave < bn) {
            uint32_t i0 = lane, i1 = lane + 32u;
            float v0 = (l_cmix[wave][0][i0] + l_cmix[wave][1][i0] + l_cmix[wave][2][i0] + l_cmix[wave][3][i0]) * 0.25f;
            float v1 = (l_cmix[wave][0][i1] + l_cmix[wave][1][i1] + l_cmix[wave][2][i1] + l_cmix[wave][3][i1]) * 0.25f;
            uint64_t dst_off = (uint64_t)(b0 + wave) * 2048u + grp * 64u;
            mixed[dst_off + i0] = v0;
            mixed[dst_off + i1] = v1;
            quant_r2_to_act_q8(v0, v1, mixed_q8 + (uint64_t)(b0 + wave) * 32u + grp, lane);
        }
        if (b0 + 8u < B) wg_barrier();
    }
}

/* ============================================================================
 * RDNA 3.5 (gfx1150) v_wmma_i32_16x16x16_iu8 prefill kernels
 *   1. gemm_q4f_wmma                    : 64x64 2x2 WMMA Q4F GEMM
 *   2. gemm_q8f_wmma                    : 64x64 2x2 WMMA Q8F GEMM
 *   3. hc_up_gate_mix_f32_quant_q4f_wmma: 64x32 fused HC-Up WMMA
 * ============================================================================ */

__kernel void gemm_q4f_wmma(
    __global const blk_q4f   *W,
    __global const act_q8_64 *X,
    __global float           *Y,
    __global float           *inject,
    uint32_t N, uint32_t K, uint32_t B, uint32_t mode, uint32_t y_stride)
{
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    uint32_t w_r  = wave & 1u;     /* 0..1 -> 2 x 32 = 64 rows */
    uint32_t w_t  = wave >> 1;     /* 0..1 -> 2 x 32 = 64 tokens */
    uint32_t id16 = lane & 15u;
    uint32_t hi16 = lane >> 4;
    uint32_t r_wg = wg_x() * 64u;
    uint32_t b0   = wg_y() * 64u;
    uint32_t bn   = (B > b0) ? ((B - b0 < 64u) ? (B - b0) : 64u) : 0u;
    if (bn == 0u) return;

    uint32_t nb = K >> 8;
    uint32_t ng = K >> 6;

    __local uint32_t l_w[64][37];     /* 9,472 B (100% coalesced 144B blk_q4f load) */
    __local uint4_t  l_xq[64][5];     /* 5,120 B (ds_read_b128 + ZERO bank conflicts) */
    __local float    l_xs[64];
    __local float    l_sx[64];

    float acc00[8] = {0,0,0,0,0,0,0,0};
    float acc01[8] = {0,0,0,0,0,0,0,0};
    float acc10[8] = {0,0,0,0,0,0,0,0};
    float acc11[8] = {0,0,0,0,0,0,0,0};

    uint32_t w_load_r = lid >> 1;     /* 0..63 */
    uint32_t w_load_h = lid & 1u;
    uint32_t wr_global = r_wg + w_load_r;
    if (wr_global >= N) wr_global = 0u;
    const __global uint32_t *w_src_base = (const __global uint32_t *)(W + (uint64_t)wr_global * nb);

    uint32_t x_load_t = lid >> 1;     /* 0..63 */
    uint32_t x_load_h = lid & 1u;
    uint32_t rw0 = w_r * 32u + id16;
    uint32_t rw1 = rw0 + 16u;
    uint32_t tx0 = w_t * 32u + id16;
    uint32_t tx1 = tx0 + 16u;
    const uint32_t M4 = 0x0F0F0F0Fu;

    for (uint32_t bi = 0; bi < nb; bi++) {
        const __global uint32_t *wp = w_src_base + (uint64_t)bi * 36u + w_load_h * 18u;
        uint32_t dst_off = w_load_h * 18u;
        #pragma unroll
        for (uint32_t j = 0; j < 18u; j += 2u) {
            l_w[w_load_r][dst_off + j + 0u] = wp[j + 0u];
            l_w[w_load_r][dst_off + j + 1u] = wp[j + 1u];
        }

        #pragma clang loop unroll(disable)
        for (uint32_t gi = 0; gi < 4u; gi++) {
            uint32_t g = bi * 4u + gi;
            if (x_load_t < bn) {
                const __global act_q8_64 *ag = X + (uint64_t)(b0 + x_load_t) * ng + g;
                const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
                l_xq[x_load_t][x_load_h * 2u + 0u] = xp[x_load_h * 2u + 0u];
                l_xq[x_load_t][x_load_h * 2u + 1u] = xp[x_load_h * 2u + 1u];
                if (x_load_h == 0u) { l_xs[x_load_t] = ag->scale; l_sx[x_load_t] = ag->sum_x; }
            } else {
                l_xq[x_load_t][x_load_h * 2u + 0u] = (uint4_t)(0u,0u,0u,0u);
                l_xq[x_load_t][x_load_h * 2u + 1u] = (uint4_t)(0u,0u,0u,0u);
                if (x_load_h == 0u) { l_xs[x_load_t] = 0.0f; l_sx[x_load_t] = 0.0f; }
            }
            wg_barrier();

            uint32_t d0p = l_w[rw0][gi >> 1], m0p = l_w[rw0][2u + (gi >> 1)];
            uint32_t d1p = l_w[rw1][gi >> 1], m1p = l_w[rw1][2u + (gi >> 1)];
            uint32_t sh  = (gi & 1u) * 16u;
            float dw0 = f16_to_f32((uint16_t)(d0p >> sh)), mw0 = f16_to_f32((uint16_t)(m0p >> sh));
            float dw1 = f16_to_f32((uint16_t)(d1p >> sh)), mw1 = f16_to_f32((uint16_t)(m1p >> sh));

            uint32_t qbase = 4u + gi * 8u;
            int8_v c00 = {0,0,0,0,0,0,0,0}, c01 = {0,0,0,0,0,0,0,0};
            int8_v c10 = {0,0,0,0,0,0,0,0}, c11 = {0,0,0,0,0,0,0,0};

            #pragma clang loop unroll(disable)
            for (uint32_t kc = 0; kc < 4u; kc++) {
                uint32_t qa0 = l_w[rw0][qbase + kc * 2u + 0u], qb0 = l_w[rw0][qbase + kc * 2u + 1u];
                uint32_t qa1 = l_w[rw1][qbase + kc * 2u + 0u], qb1 = l_w[rw1][qbase + kc * 2u + 1u];
                int4_v bw0 = (int4_v)((int32_t)(qa0 & M4), (int32_t)((qa0 >> 4) & M4), (int32_t)(qb0 & M4), (int32_t)((qb0 >> 4) & M4));
                int4_v bw1 = (int4_v)((int32_t)(qa1 & M4), (int32_t)((qa1 >> 4) & M4), (int32_t)(qb1 & M4), (int32_t)((qb1 >> 4) & M4));
                int4_v ax0 = __builtin_bit_cast(int4_v, l_xq[tx0][kc]);
                int4_v ax1 = __builtin_bit_cast(int4_v, l_xq[tx1][kc]);
                c00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, ax0, 0, bw0, c00, 0);
                c01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, ax0, 0, bw1, c01, 0);
                c10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, ax1, 0, bw0, c10, 0);
                c11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, ax1, 0, bw1, c11, 0);
            }

            #pragma unroll
            for (int i = 0; i < 8; i++) {
                uint32_t t0 = w_t * 32u + hi16 + (uint32_t)(i * 2);
                float xs0 = l_xs[t0], sx0 = l_sx[t0];
                acc00[i] += dw0 * xs0 * (float)c00[i] + mw0 * sx0;
                acc01[i] += dw1 * xs0 * (float)c01[i] + mw1 * sx0;
                uint32_t t1 = t0 + 16u;
                float xs1 = l_xs[t1], sx1 = l_sx[t1];
                acc10[i] += dw0 * xs1 * (float)c10[i] + mw0 * sx1;
                acc11[i] += dw1 * xs1 * (float)c11[i] + mw1 * sx1;
            }
            wg_barrier();
        }
    }

    uint32_t row0 = r_wg + rw0;
    uint32_t row1 = r_wg + rw1;
    #define Q4W_EMIT(ROW, TBASE, ACC) do { \
        if ((ROW) < N) { \
            for (int i = 0; i < 8; i++) { \
                uint32_t tb = (TBASE) + hi16 + (uint32_t)(i * 2); \
                if (tb >= bn) break; \
                uint32_t b = b0 + tb; \
                float v = (ACC)[i]; \
                if (mode == 0u) { \
                    Y[(uint64_t)b * y_stride + (ROW)] = v; \
                } else if (mode == 1u) { \
                    v *= 0.25f; \
                    if ((ROW) < 256u) Y[(uint64_t)b * 256u + (ROW)] = fast_silu(v); \
                    else if (inject != 0) inject[(uint64_t)b * 4u + ((ROW) - 256u)] = v; \
                } else if (mode == 2u) { \
                    const __global float *inj = inject + (uint64_t)b * 4u; \
                    __global float *rh = Y + (uint64_t)b * 4u * N + (ROW); \
                    rh[0u*N] += v * (2.0f * fast_sigmoid(inj[0])); \
                    rh[1u*N] += v * (2.0f * fast_sigmoid(inj[1])); \
                    rh[2u*N] += v * (2.0f * fast_sigmoid(inj[2])); \
                    rh[3u*N] += v * (2.0f * fast_sigmoid(inj[3])); \
                } \
            } \
        } \
    } while (0)
    Q4W_EMIT(row0, w_t * 32u,       acc00);
    Q4W_EMIT(row1, w_t * 32u,       acc01);
    if (w_t * 32u + 16u < bn) {
        Q4W_EMIT(row0, w_t * 32u + 16u, acc10);
        Q4W_EMIT(row1, w_t * 32u + 16u, acc11);
    }
    #undef Q4W_EMIT
}

/* Native RDNA 3.5 WMMA Fused HC-Up + Sigmoid + Stream Mix + Quant(mixed_q8) (Q4F)
 *   Tile: 64 channels x 32 tokens per WG (WG = 128 = 4 waves -> 16 ch x 32 tok per wave)
 *   Grid: (32 * 128, ceil(B / 32), 1), WG: (128, 1, 1) */
__kernel void hc_up_gate_mix_f32_quant_q4f_wmma(
    __global const blk_q4f *W_up,     /* [4, 2048] blk_q4f (K=256 = 1 blk/row) */
    __global const float   *lo_f32,   /* [B, 256] */
    __global const float   *xn,       /* [B, 4, 2048] */
    __global float         *mixed,    /* [B, 2048] */
    __global act_q8_64     *mixed_q8, /* [B, 32] */
    uint32_t B)
{
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    uint32_t id16 = lane & 15u;
    uint32_t hi16 = lane >> 4;
    uint32_t grp  = wg_x();
    uint32_t b0   = wg_y() * 32u;
    uint32_t bn   = (B > b0) ? ((B - b0 < 32u) ? (B - b0) : 32u) : 0u;
    if (bn == 0u) return;

    __local uint32_t l_w[64][37];     /*  9,472 B */
    __local int8_t   l_qb[4][32][64]; /*  8,192 B (4 groups x 32 tok x 64 int8) */
    __local float    l_xs[4][32];     /*    512 B */
    __local float    l_sx[4][32];     /*    512 B */
    __local float    l_val[32][65];   /*  8,320 B -> TOTAL 27.0 KB LDS */

    /* 1. All 4 waves cooperatively quantize bn <= 32 tokens of lo_f32[b, 256] into l_qb/l_xs/l_sx */
    for (uint32_t ti = wave; ti < 32u; ti += 4u) {
        if (ti < bn) {
            for (uint32_t g = 0; g < 4u; g++) {
                const __global float *src = lo_f32 + (uint64_t)(b0 + ti) * 256u + g * 64u;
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
                if (lane == 0u) { l_xs[g][ti] = scale; l_sx[g][ti] = sum; }
                l_qb[g][ti][lane]       = (int8_t)q0;
                l_qb[g][ti][lane + 32u] = (int8_t)q1;
            }
        } else {
            for (uint32_t g = 0; g < 4u; g++) {
                if (lane == 0u) { l_xs[g][ti] = 0.0f; l_sx[g][ti] = 0.0f; }
                l_qb[g][ti][lane]       = 0;
                l_qb[g][ti][lane + 32u] = 0;
            }
        }
    }

    float acc0[8] = {0,0,0,0,0,0,0,0};
    float acc1[8] = {0,0,0,0,0,0,0,0};
    uint32_t w_r = lid >> 1, w_h = lid & 1u;
    uint32_t my_r = wave * 16u + id16;
    uint32_t ch   = grp * 64u + my_r;
    const uint32_t M4 = 0x0F0F0F0Fu;

    /* 2. Loop over 4 HC streams c=0..3: coalesced W_up load -> WMMA across 32 tokens -> sigmoid * xn */
    #pragma clang loop unroll(disable)
    for (uint32_t c = 0; c < 4u; c++) {
        const __global uint32_t *wp = (const __global uint32_t *)(W_up + (uint64_t)(c * 2048u + grp * 64u + w_r)) + w_h * 18u;
        uint32_t dst_off = w_h * 18u;
        #pragma unroll
        for (uint32_t j = 0; j < 18u; j += 2u) {
            l_w[w_r][dst_off + j + 0u] = wp[j + 0u];
            l_w[w_r][dst_off + j + 1u] = wp[j + 1u];
        }
        wg_barrier();

        float g0[8] = {0,0,0,0,0,0,0,0};
        float g1[8] = {0,0,0,0,0,0,0,0};
        #pragma clang loop unroll(disable)
        for (uint32_t gi = 0; gi < 4u; gi++) {
            uint32_t dp = l_w[my_r][gi >> 1], mp = l_w[my_r][2u + (gi >> 1)];
            uint32_t sh = (gi & 1u) * 16u;
            float dw = f16_to_f32((uint16_t)(dp >> sh)), mw = f16_to_f32((uint16_t)(mp >> sh));
            uint32_t qbase = 4u + gi * 8u;
            int8_v c0 = {0,0,0,0,0,0,0,0}, c1 = {0,0,0,0,0,0,0,0};
            const __local uint4_t *xq0 = (const __local uint4_t *)l_qb[gi][id16];
            const __local uint4_t *xq1 = (const __local uint4_t *)l_qb[gi][16u + id16];
            #pragma clang loop unroll(disable)
            for (uint32_t kc = 0; kc < 4u; kc++) {
                uint32_t qa = l_w[my_r][qbase + kc * 2u + 0u], qb = l_w[my_r][qbase + kc * 2u + 1u];
                int4_v bw = (int4_v)((int32_t)(qa & M4), (int32_t)((qa >> 4) & M4), (int32_t)(qb & M4), (int32_t)((qb >> 4) & M4));
                c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, xq0[kc]), 0, bw, c0, 0);
                c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, xq1[kc]), 0, bw, c1, 0);
            }
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                uint32_t t0 = hi16 + (uint32_t)(i * 2);
                g0[i] += dw * l_xs[gi][t0] * (float)c0[i] + mw * l_sx[gi][t0];
                uint32_t t1 = 16u + t0;
                g1[i] += dw * l_xs[gi][t1] * (float)c1[i] + mw * l_sx[gi][t1];
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            uint32_t t0 = hi16 + (uint32_t)(i * 2);
            if (t0 < bn) acc0[i] += xn[((uint64_t)(b0 + t0) * 4u + c) * 2048u + ch] * fast_sigmoid(g0[i]);
            uint32_t t1 = 16u + t0;
            if (t1 < bn) acc1[i] += xn[((uint64_t)(b0 + t1) * 4u + c) * 2048u + ch] * fast_sigmoid(g1[i]);
        }
        if (c < 3u) wg_barrier();
    }

    /* 3. Write mixed[b, ch] + stage in l_val[tb][my_r] -> quantize all bn tokens to mixed_q8 */
    for (int i = 0; i < 8; i++) {
        uint32_t t0 = hi16 + (uint32_t)(i * 2);
        if (t0 < bn) {
            float mv = acc0[i] * 0.25f;
            mixed[(uint64_t)(b0 + t0) * 2048u + ch] = mv;
            l_val[t0][my_r] = mv;
        }
        uint32_t t1 = 16u + t0;
        if (t1 < bn) {
            float mv = acc1[i] * 0.25f;
            mixed[(uint64_t)(b0 + t1) * 2048u + ch] = mv;
            l_val[t1][my_r] = mv;
        }
    }
    wg_barrier();
    for (uint32_t ti = wave; ti < bn; ti += 4u) {
        quant_l64_to_act_q8(l_val[ti], mixed_q8 + (uint64_t)(b0 + ti) * 32u + grp, lane);
    }
}
