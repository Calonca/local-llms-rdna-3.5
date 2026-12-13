/* Q8F (8.5 bpw) dense GEMM, Hyper-Connection mixers, shared expert, and WMMA prefill kernels. */

/* Same for output_hc_up which is Q8F [8192, 256] */
static inline float dot_q8f_group64(
    const __global blk_q8f *blk, uint32_t gi,
    const __global act_q8_64 *ag)
{
    float d0 = f16_to_f32(blk->d[gi * 2u + 0u]);
    float d1 = f16_to_f32(blk->d[gi * 2u + 1u]);
    const __global uint4_t *wp = (const __global uint4_t *)&blk->qs[gi * 16u];
    const __global uint4_t *xp = (const __global uint4_t *)ag->qs;

    uint4_t w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3];
    uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];

    int32_t a0 = 0, a1 = 0;
    a0 = sdot4_ss(w0.x, x0.x, a0); a0 = sdot4_ss(w0.y, x0.y, a0);
    a0 = sdot4_ss(w0.z, x0.z, a0); a0 = sdot4_ss(w0.w, x0.w, a0);
    a0 = sdot4_ss(w1.x, x1.x, a0); a0 = sdot4_ss(w1.y, x1.y, a0);
    a0 = sdot4_ss(w1.z, x1.z, a0); a0 = sdot4_ss(w1.w, x1.w, a0);

    a1 = sdot4_ss(w2.x, x2.x, a1); a1 = sdot4_ss(w2.y, x2.y, a1);
    a1 = sdot4_ss(w2.z, x2.z, a1); a1 = sdot4_ss(w2.w, x2.w, a1);
    a1 = sdot4_ss(w3.x, x3.x, a1); a1 = sdot4_ss(w3.y, x3.y, a1);
    a1 = sdot4_ss(w3.z, x3.z, a1); a1 = sdot4_ss(w3.w, x3.w, a1);

    return (d0 * (float)a0 + d1 * (float)a1) * ag->scale;
}

__kernel void hc_up_gate_mix_q8f(
    __global const blk_q8f   *W_up,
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

    for (uint32_t b = 0; b < B; b++) {
        const __global act_q8_64 *ag = lo_q8 + (uint64_t)b * 4u + sub_lane;
        float acc = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            float g = dot_q8f_group64(W_up + (uint64_t)(c * 2048u + ch), sub_lane, ag);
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

static inline float dot_q8f_group64_x(
    uint4_t w0, uint4_t w1, uint4_t w2, uint4_t w3,
    float d0, float d1,
    uint4_t x0, uint4_t x1, uint4_t x2, uint4_t x3,
    float xs)
{
    int32_t a0 = 0, a1 = 0;
    a0 = sdot4_ss(w0.x, x0.x, a0); a0 = sdot4_ss(w0.y, x0.y, a0);
    a0 = sdot4_ss(w0.z, x0.z, a0); a0 = sdot4_ss(w0.w, x0.w, a0);
    a0 = sdot4_ss(w1.x, x1.x, a0); a0 = sdot4_ss(w1.y, x1.y, a0);
    a0 = sdot4_ss(w1.z, x1.z, a0); a0 = sdot4_ss(w1.w, x1.w, a0);

    a1 = sdot4_ss(w2.x, x2.x, a1); a1 = sdot4_ss(w2.y, x2.y, a1);
    a1 = sdot4_ss(w2.z, x2.z, a1); a1 = sdot4_ss(w2.w, x2.w, a1);
    a1 = sdot4_ss(w3.x, x3.x, a1); a1 = sdot4_ss(w3.y, x3.y, a1);
    a1 = sdot4_ss(w3.z, x3.z, a1); a1 = sdot4_ss(w3.w, x3.w, a1);

    return (d0 * (float)a0 + d1 * (float)a1) * xs;
}

/* ============================================================================
 * 3. 8-WAVE LDS-CACHED Q8F GEMM: Y[B, N] = W_q8f[N, K] @ X_q8[B, K], K >= 2048
 *    Grid: (ceil(N / 8), 1, 1), WG: (256, 1, 1) = 8 waves/WG (8 rows/WG)
 *    mode: 0=store (y_stride), 1=HC down (scale 0.25 + silu / inject), 2=HC post-combine
 * ============================================================================ */
__kernel void gemm_q8f_k2048(
    __global const blk_q8f   *W,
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

    #define Q8K_EMIT(B_IDX, VAL) do { \
        float _v = (VAL); \
        if (mode == 0u) { \
            Y[(uint64_t)(B_IDX) * y_stride + row] = _v; \
        } else if (mode == 1u) { \
            _v *= 0.25f; \
            if (row < 256u) Y[(uint64_t)(B_IDX) * 256u + row] = fast_silu(_v); \
            else if (inject != 0) inject[(uint64_t)(B_IDX) * 4u + (row - 256u)] = _v; \
        } else if (mode == 2u) { \
            const __global float *_inj = inject + (uint64_t)(B_IDX) * 4u; \
            __global float *_rh = Y + (uint64_t)(B_IDX) * 4u * N + row; \
            _rh[0u * N] += _v * (2.0f * fast_sigmoid(_inj[0])); \
            _rh[1u * N] += _v * (2.0f * fast_sigmoid(_inj[1])); \
            _rh[2u * N] += _v * (2.0f * fast_sigmoid(_inj[2])); \
            _rh[3u * N] += _v * (2.0f * fast_sigmoid(_inj[3])); \
        } \
    } while (0)

    if (B == 1u) {
        if (row >= N) return;
        const __global blk_q8f *wrow = W + (uint64_t)row * nb;
        float sum = 0.0f;
        for (uint32_t g = lane; g < ng; g += 32u) {
            sum += dot_q8f_group64(wrow + (g >> 2), g & 3u, X + g);
        }
        float v = wave32_sum(sum);
        if (lane == 0u) { Q8K_EMIT(0u, v); }
        return;
    }

    __local float   l_xs[8][32];
    __local uint4_t l_xq[8][4][32];
    const __global blk_q8f *wrow = (row < N) ? (W + (uint64_t)row * nb) : W;

    if (ng == 32u) {
        const __global blk_q8f *blk = wrow + (lane >> 2);
        uint32_t gi = lane & 3u;
        float d0 = (row < N) ? f16_to_f32(blk->d[gi * 2u + 0u]) : 0.0f;
        float d1 = (row < N) ? f16_to_f32(blk->d[gi * 2u + 1u]) : 0.0f;
        const __global uint4_t *wp = (const __global uint4_t *)&blk->qs[gi * 16u];
        uint4_t w0 = (row < N) ? wp[0] : (uint4_t)(0u, 0u, 0u, 0u);
        uint4_t w1 = (row < N) ? wp[1] : (uint4_t)(0u, 0u, 0u, 0u);
        uint4_t w2 = (row < N) ? wp[2] : (uint4_t)(0u, 0u, 0u, 0u);
        uint4_t w3 = (row < N) ? wp[3] : (uint4_t)(0u, 0u, 0u, 0u);
        for (uint32_t b0 = 0; b0 < B; b0 += 8u) {
            uint32_t bn = (B - b0 < 8u) ? (B - b0) : 8u;
            if (wave < bn) {
                const __global act_q8_64 *ag = X + (uint64_t)(b0 + wave) * 32u + lane;
                l_xs[wave][lane]    = ag->scale;
                l_xq[wave][0][lane] = *((const __global uint4_t *)&ag->qs[0]);
                l_xq[wave][1][lane] = *((const __global uint4_t *)&ag->qs[4]);
                l_xq[wave][2][lane] = *((const __global uint4_t *)&ag->qs[8]);
                l_xq[wave][3][lane] = *((const __global uint4_t *)&ag->qs[12]);
            }
            wg_barrier();
            if (row < N) {
                for (uint32_t t = 0; t < bn; t++) {
                    float v = wave32_sum(dot_q8f_group64_x(w0, w1, w2, w3, d0, d1,
                        l_xq[t][0][lane], l_xq[t][1][lane], l_xq[t][2][lane], l_xq[t][3][lane], l_xs[t][lane]));
                    if (lane == 0u) { Q8K_EMIT(b0 + t, v); }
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
                l_xq[wave][0][lane] = *((const __global uint4_t *)&ag->qs[0]);
                l_xq[wave][1][lane] = *((const __global uint4_t *)&ag->qs[4]);
                l_xq[wave][2][lane] = *((const __global uint4_t *)&ag->qs[8]);
                l_xq[wave][3][lane] = *((const __global uint4_t *)&ag->qs[12]);
            }
            wg_barrier();

            if (row < N) {
                uint32_t g = g0 + lane;
                const __global blk_q8f *blk = wrow + (g >> 2);
                uint32_t gi = g & 3u;
                float d0 = f16_to_f32(blk->d[gi * 2u + 0u]);
                float d1 = f16_to_f32(blk->d[gi * 2u + 1u]);
                const __global uint4_t *wp = (const __global uint4_t *)&blk->qs[gi * 16u];
                uint4_t w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3];
                for (uint32_t t = 0; t < bn; t++) {
                    sum[t] += dot_q8f_group64_x(w0, w1, w2, w3, d0, d1,
                        l_xq[t][0][lane], l_xq[t][1][lane], l_xq[t][2][lane], l_xq[t][3][lane], l_xs[t][lane]);
                }
            }
            if (g0 + 32u < ng || b0 + 8u < B) wg_barrier();
        }
        if (row < N) {
            for (uint32_t t = 0; t < bn; t++) {
                float v = wave32_sum(sum[t]);
                if (lane == 0u) { Q8K_EMIT(b0 + t, v); }
            }
        }
    }
    #undef Q8K_EMIT
}

/* Same fused quant(lo_f32) + HC_UP + QUANT for Q8F (output_hc_up -> avoids BOTH quant launches at output) */
__kernel void hc_up_gate_mix_f32_quant_q8f(
    __global const blk_q8f *W_up,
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
                float scale = amax * (1.0f / 127.0f);
                float inv   = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
                int q0 = (int)(v0 * inv + (v0 >= 0.0f ? 0.5f : -0.5f));
                int q1 = (int)(v1 * inv + (v1 >= 0.0f ? 0.5f : -0.5f));
                if (q0 > 127) q0 = 127; else if (q0 < -127) q0 = -127;
                if (q1 > 127) q1 = 127; else if (q1 < -127) q1 = -127;
                if (lane == 0u) l_xs[wave][g] = scale;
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
            const __global blk_q8f *blk = W_up + (uint64_t)(c * 2048u + ch);
            float d0 = f16_to_f32(blk->d[sub_lane * 2u + 0u]);
            float d1 = f16_to_f32(blk->d[sub_lane * 2u + 1u]);
            const __global uint4_t *wp = (const __global uint4_t *)&blk->qs[sub_lane * 16u];
            uint4_t w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3];
            for (uint32_t t = 0; t < bn; t++) {
                const __local uint4_t *qp = (const __local uint4_t *)l_qb[t][sub_lane];
                uint4_t x0 = qp[0], x1 = qp[1], x2 = qp[2], x3 = qp[3];
                int32_t a0 = 0, a1 = 0;
                a0 = sdot4_ss(w0.x, x0.x, a0); a0 = sdot4_ss(w0.y, x0.y, a0);
                a0 = sdot4_ss(w0.z, x0.z, a0); a0 = sdot4_ss(w0.w, x0.w, a0);
                a0 = sdot4_ss(w1.x, x1.x, a0); a0 = sdot4_ss(w1.y, x1.y, a0);
                a0 = sdot4_ss(w1.z, x1.z, a0); a0 = sdot4_ss(w1.w, x1.w, a0);
                a1 = sdot4_ss(w2.x, x2.x, a1); a1 = sdot4_ss(w2.y, x2.y, a1);
                a1 = sdot4_ss(w2.z, x2.z, a1); a1 = sdot4_ss(w2.w, x2.w, a1);
                a1 = sdot4_ss(w3.x, x3.x, a1); a1 = sdot4_ss(w3.y, x3.y, a1);
                a1 = sdot4_ss(w3.z, x3.z, a1); a1 = sdot4_ss(w3.w, x3.w, a1);
                float g = wave_sub_sum((d0 * (float)a0 + d1 * (float)a1) * l_xs[t][sub_lane], 4u);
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

/* Native RDNA 3.5 WMMA Q8F Prefill GEMM (64x64 2x2 WMMA s8xs8, WG=128, modes 0/1/2) */
__kernel void gemm_q8f_wmma(
    __global const blk_q8f   *W,
    __global const act_q8_64 *X,
    __global float           *Y,
    __global float           *inject,
    uint32_t N, uint32_t K, uint32_t B, uint32_t mode, uint32_t y_stride)
{
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    uint32_t w_r  = wave & 1u;
    uint32_t w_t  = wave >> 1;
    uint32_t id16 = lane & 15u;
    uint32_t hi16 = lane >> 4;
    uint32_t r_wg = wg_x() * 64u;
    uint32_t b0   = wg_y() * 64u;
    uint32_t bn   = (B > b0) ? ((B - b0 < 64u) ? (B - b0) : 64u) : 0u;
    if (bn == 0u) return;

    uint32_t nb = K >> 8;
    uint32_t ng = K >> 6;

    /* 64 rows x 68 u32 (272B blk_q8f + 1 pad = 69 u32) = 17,664 B + 5,120 B l_xq = 23.0 KB LDS */
    __local uint32_t l_w[64][69];
    __local uint4_t  l_xq[64][5];
    __local float    l_xs[64];

    float acc00[8] = {0,0,0,0,0,0,0,0};
    float acc01[8] = {0,0,0,0,0,0,0,0};
    float acc10[8] = {0,0,0,0,0,0,0,0};
    float acc11[8] = {0,0,0,0,0,0,0,0};

    uint32_t w_load_r = lid >> 1;     /* 0..63 */
    uint32_t w_load_h = lid & 1u;
    uint32_t wr_global = r_wg + w_load_r;
    if (wr_global >= N) wr_global = 0u;
    const __global uint32_t *w_src_base = (const __global uint32_t *)(W + (uint64_t)wr_global * nb);

    uint32_t x_load_t = lid >> 1;
    uint32_t x_load_h = lid & 1u;
    uint32_t rw0 = w_r * 32u + id16;
    uint32_t rw1 = rw0 + 16u;
    uint32_t tx0 = w_t * 32u + id16;
    uint32_t tx1 = tx0 + 16u;

    for (uint32_t bi = 0; bi < nb; bi++) {
        const __global uint32_t *wp = w_src_base + (uint64_t)bi * 68u + w_load_h * 34u;
        uint32_t dst_off = w_load_h * 34u;
        #pragma unroll
        for (uint32_t j = 0; j < 34u; j += 2u) {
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
                if (x_load_h == 0u) l_xs[x_load_t] = ag->scale;
            } else {
                l_xq[x_load_t][x_load_h * 2u + 0u] = (uint4_t)(0u,0u,0u,0u);
                l_xq[x_load_t][x_load_h * 2u + 1u] = (uint4_t)(0u,0u,0u,0u);
                if (x_load_h == 0u) l_xs[x_load_t] = 0.0f;
            }
            wg_barrier();

            /* Each 64-weight group has TWO 32-weight scales: d[gi*2 + 0] (K=0..31) and d[gi*2 + 1] (K=32..63) */
            uint32_t d0_pair = l_w[rw0][gi], d1_pair = l_w[rw1][gi];
            float d0a = f16_to_f32((uint16_t)(d0_pair & 0xFFFFu)), d0b = f16_to_f32((uint16_t)(d0_pair >> 16));
            float d1a = f16_to_f32((uint16_t)(d1_pair & 0xFFFFu)), d1b = f16_to_f32((uint16_t)(d1_pair >> 16));

            #pragma clang loop unroll(disable)
            for (uint32_t sub = 0; sub < 2u; sub++) {
                float dw0 = (sub == 0u) ? d0a : d0b;
                float dw1 = (sub == 0u) ? d1a : d1b;
                uint32_t qbase = 4u + gi * 16u + sub * 8u;
                int8_v c00 = {0,0,0,0,0,0,0,0}, c01 = {0,0,0,0,0,0,0,0};
                int8_v c10 = {0,0,0,0,0,0,0,0}, c11 = {0,0,0,0,0,0,0,0};
                #pragma clang loop unroll(disable)
                for (uint32_t k2 = 0; k2 < 2u; k2++) {
                    uint32_t kc = sub * 2u + k2;
                    uint32_t qo = qbase + k2 * 4u;
                    int4_v bw0 = (int4_v)((int32_t)l_w[rw0][qo+0u], (int32_t)l_w[rw0][qo+1u], (int32_t)l_w[rw0][qo+2u], (int32_t)l_w[rw0][qo+3u]);
                    int4_v bw1 = (int4_v)((int32_t)l_w[rw1][qo+0u], (int32_t)l_w[rw1][qo+1u], (int32_t)l_w[rw1][qo+2u], (int32_t)l_w[rw1][qo+3u]);
                    int4_v ax0 = __builtin_bit_cast(int4_v, l_xq[tx0][kc]);
                    int4_v ax1 = __builtin_bit_cast(int4_v, l_xq[tx1][kc]);
                    c00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, ax0, 1, bw0, c00, 0);
                    c01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, ax0, 1, bw1, c01, 0);
                    c10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, ax1, 1, bw0, c10, 0);
                    c11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, ax1, 1, bw1, c11, 0);
                }
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    uint32_t t0 = w_t * 32u + hi16 + (uint32_t)(i * 2);
                    float xs0 = l_xs[t0];
                    acc00[i] += dw0 * xs0 * (float)c00[i];
                    acc01[i] += dw1 * xs0 * (float)c01[i];
                    uint32_t t1 = t0 + 16u;
                    float xs1 = l_xs[t1];
                    acc10[i] += dw0 * xs1 * (float)c10[i];
                    acc11[i] += dw1 * xs1 * (float)c11[i];
                }
            }
            wg_barrier();
        }
    }

    uint32_t row0 = r_wg + rw0;
    uint32_t row1 = r_wg + rw1;
    #define Q8W_EMIT(ROW, TBASE, ACC) do { \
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
    Q8W_EMIT(row0, w_t * 32u,       acc00);
    Q8W_EMIT(row1, w_t * 32u,       acc01);
    if (w_t * 32u + 16u < bn) {
        Q8W_EMIT(row0, w_t * 32u + 16u, acc10);
        Q8W_EMIT(row1, w_t * 32u + 16u, acc11);
    }
    #undef Q8W_EMIT
}

/* ============================================================================
 * 17. Q8F dense kernels (HC-Down, small-K, shared expert, WMMA HC-Up)
 *     All kernels verified prv=0B
 * ============================================================================ */

/* Even-grid 64-WG Q8F HC-Down K=8192 (4 rows/WG, 2 waves/row, handles inject rows 256..259)
 *   Grid: (64 * 256, 1, 1), WG: (256, 1, 1) */
__kernel void hc_down_k8192_q8f(
    __global const blk_q8f   *W,      /* [256 or 260, 32] */
    __global const act_q8_64 *X,      /* [B, 128] */
    __global float           *Y,      /* [B, 256] */
    __global float           *inject, /* [B, 4] or NULL */
    uint32_t B)
{
    uint32_t g       = wg_x();
    uint32_t lid     = lid_x();
    uint32_t wave    = lid >> 5;
    uint32_t lane    = lid & 31u;
    uint32_t r_in_wg = wave >> 1;
    uint32_t sub     = ((wave & 1u) << 5) | lane; /* 0..63 */
    uint32_t gi      = sub & 3u;
    uint32_t bi      = sub >> 2;
    uint32_t row     = g * 4u + r_in_wg;
    bool do_inj      = (inject != 0) && (g < 4u) && (r_in_wg == 0u);

    __local float   l_xs[4][64];
    __local uint4_t l_xq[4][4][64];
    __local float   l_red[8][4];
    __local float   l_rinj[2][4];

    const __global blk_q8f *wr = W + (uint64_t)row * 32u + bi;
    const __global blk_q8f *wi = W + (uint64_t)(256u + (g & 3u)) * 32u + bi;

    if (B == 1u) {
        float acc = 0.0f, acc_inj = 0.0f;
        #pragma unroll
        for (uint32_t hf = 0; hf < 2u; hf++) {
            const __global act_q8_64 *ag = X + hf * 64u + sub;
            const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
            uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            float xs = ag->scale;
            const __global blk_q8f *b = wr + hf * 16u;
            const __global uint4_t *wp = (const __global uint4_t *)&b->qs[gi * 16u];
            acc += dot_q8f_group64_x(wp[0], wp[1], wp[2], wp[3],
                f16_to_f32(b->d[gi * 2u + 0u]), f16_to_f32(b->d[gi * 2u + 1u]),
                x0, x1, x2, x3, xs);
            if (do_inj) {
                const __global blk_q8f *bj = wi + hf * 16u;
                const __global uint4_t *jp = (const __global uint4_t *)&bj->qs[gi * 16u];
                acc_inj += dot_q8f_group64_x(jp[0], jp[1], jp[2], jp[3],
                    f16_to_f32(bj->d[gi * 2u + 0u]), f16_to_f32(bj->d[gi * 2u + 1u]),
                    x0, x1, x2, x3, xs);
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

    for (uint32_t b0 = 0; b0 < B; b0 += 4u) {
        uint32_t bn = (B - b0 < 4u) ? (B - b0) : 4u;
        float acc[4]     = { 0.0f, 0.0f, 0.0f, 0.0f };
        float acc_inj[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        for (uint32_t hf = 0; hf < 2u; hf++) {
            if (r_in_wg < bn) {
                const __global act_q8_64 *ag = X + (uint64_t)(b0 + r_in_wg) * 128u + hf * 64u + sub;
                l_xs[r_in_wg][sub]    = ag->scale;
                l_xq[r_in_wg][0][sub] = *((const __global uint4_t *)&ag->qs[0]);
                l_xq[r_in_wg][1][sub] = *((const __global uint4_t *)&ag->qs[4]);
                l_xq[r_in_wg][2][sub] = *((const __global uint4_t *)&ag->qs[8]);
                l_xq[r_in_wg][3][sub] = *((const __global uint4_t *)&ag->qs[12]);
            }
            wg_barrier();

            const __global blk_q8f *b = wr + hf * 16u;
            float d0 = f16_to_f32(b->d[gi * 2u + 0u]), d1 = f16_to_f32(b->d[gi * 2u + 1u]);
            const __global uint4_t *wp = (const __global uint4_t *)&b->qs[gi * 16u];
            uint4_t w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3];
            for (uint32_t t = 0; t < bn; t++) {
                acc[t] += dot_q8f_group64_x(w0, w1, w2, w3, d0, d1,
                    l_xq[t][0][sub], l_xq[t][1][sub], l_xq[t][2][sub], l_xq[t][3][sub], l_xs[t][sub]);
            }
            if (do_inj) {
                const __global blk_q8f *bj = wi + hf * 16u;
                float jd0 = f16_to_f32(bj->d[gi * 2u + 0u]), jd1 = f16_to_f32(bj->d[gi * 2u + 1u]);
                const __global uint4_t *jp = (const __global uint4_t *)&bj->qs[gi * 16u];
                uint4_t j0 = jp[0], j1 = jp[1], j2 = jp[2], j3 = jp[3];
                for (uint32_t t = 0; t < bn; t++) {
                    acc_inj[t] += dot_q8f_group64_x(j0, j1, j2, j3, jd0, jd1,
                        l_xq[t][0][sub], l_xq[t][1][sub], l_xq[t][2][sub], l_xq[t][3][sub], l_xs[t][sub]);
                }
            }
            if (hf == 0u) wg_barrier();
        }
        for (uint32_t t = 0; t < bn; t++) {
            float s = wave32_sum(acc[t]);
            if (lane == 0u) l_red[wave][t] = s;
            if (do_inj) {
                float si = wave32_sum(acc_inj[t]);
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
        if (b0 + 4u < B) wg_barrier();
    }
}

/* Small-K Q8F GEMM (K = 512 for ffn_down_shexp when B < 32; 32 rows/WG, 8 lanes/row)
 *   Grid: (ceil(N / 32) * 256, 1, 1), WG: (256, 1, 1) */
__kernel void gemm_q8f_smallk(
    __global const blk_q8f   *W,
    __global const act_q8_64 *X,
    __global float           *Y,
    uint32_t N, uint32_t K, uint32_t B)
{
    uint32_t lid    = lid_x();
    uint32_t ng     = K >> 6;           /* 8 for K=512 */
    uint32_t nb     = K >> 8;           /* 2 for K=512 */
    uint32_t r_wg   = lid >> 3;         /* 0..31 */
    uint32_t slane  = lid & 7u;         /* 0..7 */
    uint32_t row    = wg_x() * 32u + r_wg;
    uint32_t gi     = slane & 3u;
    uint32_t bi     = slane >> 2;

    if (B == 1u) {
        if (row >= N) return;
        const __global blk_q8f *blk = W + (uint64_t)row * nb + bi;
        float v = wave_sub_sum(dot_q8f_group64(blk, gi, X + slane), 8u);
        if (slane == 0u) Y[row] = v;
        return;
    }

    __local float   l_xs[8][8];
    __local uint4_t l_xq[8][4][8];
    const __global blk_q8f *blk = (row < N) ? (W + (uint64_t)row * nb + bi) : W;
    float d0 = (row < N) ? f16_to_f32(blk->d[gi * 2u + 0u]) : 0.0f;
    float d1 = (row < N) ? f16_to_f32(blk->d[gi * 2u + 1u]) : 0.0f;
    const __global uint4_t *wp = (const __global uint4_t *)&blk->qs[gi * 16u];
    uint4_t w0 = (row < N) ? wp[0] : (uint4_t)(0u,0u,0u,0u);
    uint4_t w1 = (row < N) ? wp[1] : (uint4_t)(0u,0u,0u,0u);
    uint4_t w2 = (row < N) ? wp[2] : (uint4_t)(0u,0u,0u,0u);
    uint4_t w3 = (row < N) ? wp[3] : (uint4_t)(0u,0u,0u,0u);

    for (uint32_t b0 = 0; b0 < B; b0 += 8u) {
        uint32_t bn = (B - b0 < 8u) ? (B - b0) : 8u;
        if (lid < bn * 8u) {
            uint32_t t = lid >> 3, g = lid & 7u;
            const __global act_q8_64 *ag = X + (uint64_t)(b0 + t) * ng + g;
            l_xs[t][g]    = ag->scale;
            l_xq[t][0][g] = *((const __global uint4_t *)&ag->qs[0]);
            l_xq[t][1][g] = *((const __global uint4_t *)&ag->qs[4]);
            l_xq[t][2][g] = *((const __global uint4_t *)&ag->qs[8]);
            l_xq[t][3][g] = *((const __global uint4_t *)&ag->qs[12]);
        }
        wg_barrier();
        if (row < N) {
            for (uint32_t t = 0; t < bn; t++) {
                float v = wave_sub_sum(dot_q8f_group64_x(w0, w1, w2, w3, d0, d1,
                    l_xq[t][0][slane], l_xq[t][1][slane], l_xq[t][2][slane], l_xq[t][3][slane],
                    l_xs[t][slane]), 8u);
                if (slane == 0u) Y[(uint64_t)(b0 + t) * N + row] = v;
            }
        }
        if (b0 + 8u < B) wg_barrier();
    }
}

/* FUSED 64-row/WG Shared Expert Gate+Up+SiLU -> DIRECT act_q8_64 (Q8F, 2D-gridded over B)
 *   Grid: (8 * 256, ceil(B / 8), 1), WG: (256, 1, 1) -> saturates all CUs at B=1024 */
__kernel void shexp_gate_up_silu_q8_q8f(
    __global const blk_q8f   *W_gate,
    __global const blk_q8f   *W_up,
    __global const act_q8_64 *X_q8,
    __global act_q8_64       *out_q8,
    uint32_t B)
{
    uint32_t lid  = lid_x(), wave = lid >> 5, lane = lid & 31u, grp = wg_x();
    uint32_t b0   = wg_y() * 8u;
    if (b0 >= B) return;
    uint32_t bn   = (B - b0 < 8u) ? (B - b0) : 8u;
    uint32_t gi   = lane & 3u, bi = lane >> 2;

    __local float   l_xs[8][32];
    __local uint4_t l_xq[8][4][32];
    __local float   l_out[8][64];

    if (bn == 1u) {
        const __global act_q8_64 *ag = X_q8 + (uint64_t)b0 * 32u + lane;
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
        uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float xs = ag->scale;
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 8u; r++) {
            uint32_t row = grp * 64u + r * 8u + wave;
            const __global blk_q8f *bg = W_gate + (uint64_t)row * 8u + bi;
            const __global uint4_t *gp = (const __global uint4_t *)&bg->qs[gi * 16u];
            float sg = wave32_sum(dot_q8f_group64_x(gp[0], gp[1], gp[2], gp[3],
                f16_to_f32(bg->d[gi * 2u + 0u]), f16_to_f32(bg->d[gi * 2u + 1u]), x0, x1, x2, x3, xs));
            const __global blk_q8f *bu = W_up + (uint64_t)row * 8u + bi;
            const __global uint4_t *up = (const __global uint4_t *)&bu->qs[gi * 16u];
            float su = wave32_sum(dot_q8f_group64_x(up[0], up[1], up[2], up[3],
                f16_to_f32(bu->d[gi * 2u + 0u]), f16_to_f32(bu->d[gi * 2u + 1u]), x0, x1, x2, x3, xs));
            if (lane == 0u) l_out[0][r * 8u + wave] = fast_silu(sg) * su;
        }
        wg_barrier();
        if (wave == 0u) quant_l64_to_act_q8(l_out[0], out_q8 + (uint64_t)b0 * 8u + grp, lane);
        return;
    }

    if (wave < bn) {
        const __global act_q8_64 *ag = X_q8 + (uint64_t)(b0 + wave) * 32u + lane;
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
        float sg[8];
        {
            const __global blk_q8f *bg = W_gate + (uint64_t)row * 8u + bi;
            float dg0 = f16_to_f32(bg->d[gi * 2u + 0u]), dg1 = f16_to_f32(bg->d[gi * 2u + 1u]);
            const __global uint4_t *gp = (const __global uint4_t *)&bg->qs[gi * 16u];
            uint4_t w0 = gp[0], w1 = gp[1], w2 = gp[2], w3 = gp[3];
            for (uint32_t t = 0; t < bn; t++) {
                sg[t] = wave32_sum(dot_q8f_group64_x(w0, w1, w2, w3, dg0, dg1,
                    l_xq[t][0][lane], l_xq[t][1][lane], l_xq[t][2][lane], l_xq[t][3][lane], l_xs[t][lane]));
            }
        }
        {
            const __global blk_q8f *bu = W_up + (uint64_t)row * 8u + bi;
            float du0 = f16_to_f32(bu->d[gi * 2u + 0u]), du1 = f16_to_f32(bu->d[gi * 2u + 1u]);
            const __global uint4_t *up = (const __global uint4_t *)&bu->qs[gi * 16u];
            uint4_t w0 = up[0], w1 = up[1], w2 = up[2], w3 = up[3];
            for (uint32_t t = 0; t < bn; t++) {
                float su = wave32_sum(dot_q8f_group64_x(w0, w1, w2, w3, du0, du1,
                    l_xq[t][0][lane], l_xq[t][1][lane], l_xq[t][2][lane], l_xq[t][3][lane], l_xs[t][lane]));
                if (lane == 0u) l_out[t][r * 8u + wave] = fast_silu(sg[t]) * su;
            }
        }
    }
    wg_barrier();
    if (wave < bn) quant_l64_to_act_q8(l_out[wave], out_q8 + (uint64_t)(b0 + wave) * 8u + grp, lane);
}

/* Native RDNA 3.5 WMMA Fused HC-Up + Sigmoid + Stream Mix + Quant(mixed_q8) (Q8F)
 *   Tile: 64 channels x 32 tokens per WG (WG = 128 = 4 waves -> 16 ch x 32 tok per wave)
 *   Grid: (32 * 128, ceil(B / 32), 1), WG: (128, 1, 1) -> 26.4 KB LDS (unioned w/val) */
__kernel void hc_up_gate_mix_f32_quant_q8f_wmma(
    __global const blk_q8f *W_up,     /* [4, 2048] blk_q8f (K=256 = 1 blk/row) */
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

    __local union {
        uint32_t w[64][69];           /* 17,664 B */
        float    val[32][65];         /*  8,320 B */
    } l_u;
    __local int8_t l_qb[4][32][64];   /*  8,192 B */
    __local float  l_xs[4][32];       /*    512 B -> TOTAL 26.4 KB LDS */

    for (uint32_t ti = wave; ti < 32u; ti += 4u) {
        if (ti < bn) {
            for (uint32_t g = 0; g < 4u; g++) {
                const __global float *src = lo_f32 + (uint64_t)(b0 + ti) * 256u + g * 64u;
                float v0 = src[lane], v1 = src[lane + 32u];
                float amax = fast_fabsf(v0), a1 = fast_fabsf(v1);
                if (a1 > amax) amax = a1;
                amax = wave32_max(amax);
                float scale = amax * (1.0f / 127.0f);
                float inv   = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
                int q0 = (int)(v0 * inv + (v0 >= 0.0f ? 0.5f : -0.5f));
                int q1 = (int)(v1 * inv + (v1 >= 0.0f ? 0.5f : -0.5f));
                if (q0 > 127) q0 = 127; else if (q0 < -127) q0 = -127;
                if (q1 > 127) q1 = 127; else if (q1 < -127) q1 = -127;
                if (lane == 0u) l_xs[g][ti] = scale;
                l_qb[g][ti][lane]       = (int8_t)q0;
                l_qb[g][ti][lane + 32u] = (int8_t)q1;
            }
        } else {
            for (uint32_t g = 0; g < 4u; g++) {
                if (lane == 0u) l_xs[g][ti] = 0.0f;
                l_qb[g][ti][lane]       = 0;
                l_qb[g][ti][lane + 32u] = 0;
            }
        }
    }

    float acc0[8] = {0,0,0,0,0,0,0,0};
    float acc1[8] = {0,0,0,0,0,0,0,0};
    uint32_t w_r  = lid >> 1, w_h = lid & 1u;
    uint32_t my_r = wave * 16u + id16;
    uint32_t ch   = grp * 64u + my_r;

    #pragma clang loop unroll(disable)
    for (uint32_t c = 0; c < 4u; c++) {
        const __global uint32_t *wp = (const __global uint32_t *)(W_up + (uint64_t)(c * 2048u + grp * 64u + w_r)) + w_h * 34u;
        uint32_t dst_off = w_h * 34u;
        #pragma unroll
        for (uint32_t j = 0; j < 34u; j += 2u) {
            l_u.w[w_r][dst_off + j + 0u] = wp[j + 0u];
            l_u.w[w_r][dst_off + j + 1u] = wp[j + 1u];
        }
        wg_barrier();

        float g0[8] = {0,0,0,0,0,0,0,0};
        float g1[8] = {0,0,0,0,0,0,0,0};
        #pragma clang loop unroll(disable)
        for (uint32_t gi = 0; gi < 4u; gi++) {
            uint32_t d_pair = l_u.w[my_r][gi];
            float da = f16_to_f32((uint16_t)(d_pair & 0xFFFFu));
            float db = f16_to_f32((uint16_t)(d_pair >> 16));
            const __local uint4_t *xq0 = (const __local uint4_t *)l_qb[gi][id16];
            const __local uint4_t *xq1 = (const __local uint4_t *)l_qb[gi][16u + id16];
            #pragma clang loop unroll(disable)
            for (uint32_t sub = 0; sub < 2u; sub++) {
                float dw = (sub == 0u) ? da : db;
                uint32_t qbase = 4u + gi * 16u + sub * 8u;
                int8_v c0 = {0,0,0,0,0,0,0,0}, c1 = {0,0,0,0,0,0,0,0};
                #pragma clang loop unroll(disable)
                for (uint32_t k2 = 0; k2 < 2u; k2++) {
                    uint32_t kc = sub * 2u + k2;
                    uint32_t qo = qbase + k2 * 4u;
                    int4_v bw = (int4_v)((int32_t)l_u.w[my_r][qo+0u], (int32_t)l_u.w[my_r][qo+1u],
                                         (int32_t)l_u.w[my_r][qo+2u], (int32_t)l_u.w[my_r][qo+3u]);
                    c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, xq0[kc]), 1, bw, c0, 0);
                    c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, xq1[kc]), 1, bw, c1, 0);
                }
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    uint32_t t0 = hi16 + (uint32_t)(i * 2);
                    g0[i] += dw * l_xs[gi][t0] * (float)c0[i];
                    uint32_t t1 = 16u + t0;
                    g1[i] += dw * l_xs[gi][t1] * (float)c1[i];
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            uint32_t t0 = hi16 + (uint32_t)(i * 2);
            if (t0 < bn) acc0[i] += xn[((uint64_t)(b0 + t0) * 4u + c) * 2048u + ch] * fast_sigmoid(g0[i]);
            uint32_t t1 = 16u + t0;
            if (t1 < bn) acc1[i] += xn[((uint64_t)(b0 + t1) * 4u + c) * 2048u + ch] * fast_sigmoid(g1[i]);
        }
        wg_barrier();
    }

    for (int i = 0; i < 8; i++) {
        uint32_t t0 = hi16 + (uint32_t)(i * 2);
        if (t0 < bn) {
            float mv = acc0[i] * 0.25f;
            mixed[(uint64_t)(b0 + t0) * 2048u + ch] = mv;
            l_u.val[t0][my_r] = mv;
        }
        uint32_t t1 = 16u + t0;
        if (t1 < bn) {
            float mv = acc1[i] * 0.25f;
            mixed[(uint64_t)(b0 + t1) * 2048u + ch] = mv;
            l_u.val[t1][my_r] = mv;
        }
    }
    wg_barrier();
    for (uint32_t ti = wave; ti < bn; ti += 4u) {
        quant_l64_to_act_q8(l_u.val[ti], mixed_q8 + (uint64_t)(b0 + ti) * 32u + grp, lane);
    }
}
