/* The dense product for prompts, for one weight format. k_gemm_prompt.cl includes this once per format, with
 *   GEMM_NAME   name of the kernel
 *   GEMM_BLK    type of a block of 256 weights
 *   IS_Q4       1: 4 bits, unsigned, a scale and an offset per 64 weights. 0: 8 bits, a scale per 32 weights.
 *   IS_MIX      0: Y[B, N] = X[B, K] W[N, K]^T
 *               1: the up mixing of the 4 streams, 4 products with K = 256 and N = 2,048 one after the other:
 *                  mixed = 1/4 sum_c sigmoid(lo W_c^T) * xn_c, also as 8-bit values */
__kernel __attribute__((reqd_work_group_size(512, 1, 1), amdgpu_waves_per_eu(8, 16)))
void GEMM_NAME(
#if IS_MIX
    __global const GEMM_BLK  *W,        /* [4, 2048] rows of 256 */
    __global const act_q8_64 *X,        /* lo: [B, 4] */
    __global const float     *xn,       /* [B, 4, 2048] */
    __global float           *mixed,    /* [B, 2048] */
    __global act_q8_64       *mixed_q8, /* [B, 32] */
    uint32_t B)
{
    const uint32_t N = 2048u, x_groups = 4u, steps = 16u; /* 4 streams of 4 steps */
#else
    __global const GEMM_BLK  *W,
    __global const act_q8_64 *X,
    __global float           *Y,
    __global float           *inject,
    uint32_t N, uint32_t K, uint32_t B, uint32_t mode, uint32_t y_stride)
{
    uint32_t x_groups = K >> 6, steps = x_groups;
#endif
    uint32_t b0 = wg_y() * 128u, r0 = wg_x() * 128u;
    if (b0 >= B || r0 >= N) return;
    uint32_t bn = (B - b0 < 128u) ? (B - b0) : 128u;
    uint32_t rn = (N - r0 < 128u) ? (N - r0) : 128u;
    uint32_t lid = lid_x(), lid0 = lid, wave = __builtin_amdgcn_readfirstlane(lid >> 5);
    uint32_t id16 = lid & 15u, hi16 = (lid >> 4) & 1u;
    uint32_t wr = (wave & 3u) * 32u, wt = (wave >> 2) * 32u; /* this wave's 32 rows and 32 tokens */
    bool     busy = wr < rn && wt < bn;

    /* Half b belongs to this step of 64 columns, the other half to the next one */
    __local uint4_t  l_x[2][4][128];
    __local float    l_xs[2][128];                    /* scales of the inputs, see XS_AT128 */
    __local uint32_t l_d[2][128];
#if IS_Q4
    __local uint4_t  l_w[2][2][128];
    __local float    l_sx[2][128];
#else
    __local uint4_t  l_w[2][4][128];
#endif

    float a00[8], a01[8], a10[8], a11[8]; /* a<tokens><rows>, sums for tokens 2i + hi16 */
    #pragma unroll
    for (uint32_t i = 0; i < 8u; i++) { a00[i] = 0.0f; a01[i] = 0.0f; a10[i] = 0.0f; a11[i] = 0.0f; }

#if IS_MIX
    __local float l_red[128][4][2];
    float m0[16], m1[16]; /* the mix of the first and of the second 16 channels */
    #pragma unroll
    for (uint32_t i = 0; i < 16u; i++) { m0[i] = 0.0f; m1[i] = 0.0f; }
#endif

    #pragma clang loop unroll(disable)
    for (uint32_t s = 0; s <= steps; s++) {
        /* Round s loads step s and calculates step s - 1 */
        lid = lid0;
        OPAQUE(lid); /* new for the compiler in each round, so that it does not keep addresses in registers */
        id16 = lid & 15u; hi16 = (lid >> 4) & 1u;
        uint32_t p = lid & 3u, q = lid >> 2, b = s & 1u;
        uint4_t  nx = (uint4_t)(0u), nw = (uint4_t)(0u);
        float    ns = 0.0f, nsum = 0.0f;
        uint32_t nd = 0u;
        if (s < steps) {
            if (q < bn) {
                const __global act_q8_64 *xp = X + (uint64_t)(b0 + q) * x_groups + s % x_groups;
                nx = ((const __global uint4_t *)xp->qs)[p];
                if (p == 0u) { ns = xp->scale; nsum = xp->sum_x; }
            }
            if (q < rn) {
                const __global GEMM_BLK *wp = W + (IS_MIX ? (uint64_t)(s >> 2) * N + r0 + q : (uint64_t)(r0 + q) * (steps >> 2) + (s >> 2));
#if IS_Q4
                if (p < 2u)  nw = *(const __global uint4_t *)(wp->qs + (s & 3u) * 8u + p * 4u);
                if (p == 0u) nd = (uint32_t)wp->d[s & 3u] | ((uint32_t)wp->m[s & 3u] << 16);
#else
                nw = *(const __global uint4_t *)(wp->qs + (s & 3u) * 16u + p * 4u);
                if (p == 0u) nd = ((const __global uint32_t *)wp->d)[s & 3u];
#endif
            }
        }
        if (s > 0u) wg_barrier(); /* step s - 1 is there, and nobody uses the half of step s - 2 any more */
        if (s < steps) {
            l_x[b][p][q] = nx;
            if (p == 0u) { l_xs[b][XS_AT128(q)] = ns; l_d[b][q] = nd; }
#if IS_Q4
            if (p == 0u) l_sx[b][XS_AT128(q)] = nsum;
            if (p < 2u) l_w[b][p][q] = nw;
#else
            l_w[b][p][q] = nw;
#endif
        }
        if (s == 0u || !busy) continue;
        b ^= 1u;
        #pragma unroll
        for (uint32_t ri = 0; ri < 2u; ri++) {
            uint32_t row = wr + ri * 16u + id16;
            uint32_t dm = l_d[b][row];
            float    e0 = f16_to_f32((uint16_t)(dm & 0xffffu)), e1 = f16_to_f32((uint16_t)(dm >> 16));
            #pragma unroll
            for (uint32_t ti = 0; ti < 2u; ti++) {
                uint32_t tok = wt + ti * 16u;
                IN_ORDER();
                int8_v c0 = {0,0,0,0,0,0,0,0}, c1 = {0,0,0,0,0,0,0,0};
#if IS_Q4
                #pragma unroll
                for (uint32_t kc = 0; kc < 4u; kc++) {
                    uint4_t w = l_w[b][kc >> 1][row];
                    uint2_t v = (kc & 1u) ? w.zw : w.xy;
                    int4_v  bw = (int4_v)((int32_t)(v.x & 0x0f0f0f0fu), (int32_t)((v.x >> 4) & 0x0f0f0f0fu),
                                          (int32_t)(v.y & 0x0f0f0f0fu), (int32_t)((v.y >> 4) & 0x0f0f0f0fu));
                    c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_x[b][kc][tok + id16]), 0, bw, c0, 0);
                }
#else
                #pragma unroll
                for (uint32_t kc = 0; kc < 2u; kc++) {
                    c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_x[b][kc][tok + id16]), 1,
                                                                       __builtin_bit_cast(int4_v, l_w[b][kc][row]), c0, 0);
                    c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, l_x[b][2u + kc][tok + id16]), 1,
                                                                       __builtin_bit_cast(int4_v, l_w[b][2u + kc][row]), c1, 0);
                }
#endif
                /* The 8 scales are neighbours */
                const __local float4_t *sp = (const __local float4_t *)&l_xs[b][tok + hi16 * 8u];
                float4_t s0 = sp[0], s1 = sp[1];
                float xs[8] = { s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w };
#if IS_Q4
                const __local float4_t *up = (const __local float4_t *)&l_sx[b][tok + hi16 * 8u];
                float4_t u0 = up[0], u1 = up[1];
                float sx[8] = { u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w };
#endif
                float *acc = (ti == 0u) ? (ri == 0u ? a00 : a01) : (ri == 0u ? a10 : a11);
                #pragma unroll
                for (uint32_t i = 0; i < 8u; i++) {
#if IS_Q4
                    acc[i] += e0 * xs[i] * (float)c0[i] + e1 * sx[i];
#else
                    acc[i] += xs[i] * (e0 * (float)c0[i] + e1 * (float)c1[i]);
#endif
                }
                /* The sums are done here. Otherwise the compiler keeps the products of many rounds. */
                __asm__ __volatile__("" : "+v"(acc[0]), "+v"(acc[1]), "+v"(acc[2]), "+v"(acc[3]),
                                          "+v"(acc[4]), "+v"(acc[5]), "+v"(acc[6]), "+v"(acc[7]));
            }
        }
#if IS_MIX
        if ((s & 3u) == 0u) { /* stream c is complete */
            const __global float *xc = xn + ((uint64_t)(b0 + wt + hi16) * 4u + ((s >> 2) - 1u)) * 2048u + r0 + wr + id16;
            #pragma unroll
            for (uint32_t i = 0; i < 16u; i++) {
                if (wt + i * 2u + hi16 < bn) {
                    float g0 = (i >= 8u) ? a10[i - 8u] : a00[i], g1 = (i >= 8u) ? a11[i - 8u] : a01[i];
                    m0[i] += xc[(uint64_t)i * 16384u] * fast_sigmoid(g0);
                    m1[i] += xc[(uint64_t)i * 16384u + 16u] * fast_sigmoid(g1);
                }
            }
            #pragma unroll
            for (uint32_t i = 0; i < 8u; i++) { a00[i] = 0.0f; a01[i] = 0.0f; a10[i] = 0.0f; a11[i] = 0.0f; }
        }
#endif
    }
#if IS_MIX
    /* The largest value and the sum of 64 channels, which are 2 waves */
    if (busy) {
        #pragma unroll
        for (uint32_t i = 0; i < 16u; i++) {
            uint32_t t = wt + i * 2u + hi16;
            m0[i] *= 0.25f; m1[i] *= 0.25f;
            float m = half_wave_max(__builtin_elementwise_max(fast_fabsf(m0[i]), fast_fabsf(m1[i]))), sum = half_wave_sum(m0[i] + m1[i]);
            if (id16 == 0u) { l_red[t][wave & 3u][0] = m; l_red[t][wave & 3u][1] = sum; }
        }
    }
    wg_barrier();
    if (!busy) return;
    #pragma unroll
    for (uint32_t i = 0; i < 16u; i++) {
        uint32_t t = wt + i * 2u + hi16;
        if (t >= bn) continue;
        __local float *rp = &l_red[t][wave & 2u][0];
        float m = __builtin_elementwise_max(rp[0], rp[2]), inv = (m > 1e-12f) ? (127.0f / m) : 0.0f;
        uint32_t ch = r0 + wr + id16;
        __global float     *mp = mixed + (uint64_t)(b0 + t) * 2048u + ch;
        __global act_q8_64 *qp = mixed_q8 + (uint64_t)(b0 + t) * 32u + (ch >> 6);
        if (id16 == 0u && (wave & 1u) == 0u) { qp->scale = m * (1.0f / 127.0f); qp->sum_x = rp[1] + rp[3]; }
        #pragma unroll
        for (uint32_t h = 0; h < 2u; h++) {
            float v = h ? m1[i] : m0[i];
            int   q = (int)(v * inv + (v >= 0.0f ? 0.5f : -0.5f));
            if (q > 127) q = 127; else if (q < -127) q = -127;
            mp[h * 16u] = v;
            ((__global int8_t *)qp->qs)[(ch & 63u) + h * 16u] = (int8_t)q;
        }
    }
#else
    if (!busy) return;

    #pragma unroll
    for (uint32_t ri = 0; ri < 2u; ri++) {
        uint32_t row = r0 + wr + ri * 16u + id16;
        if (row >= N) continue;
        #pragma unroll
        for (uint32_t i = 0; i < 16u; i++) {
            uint32_t t = wt + i * 2u + hi16;
            if (t >= bn) continue;
            uint64_t tk = b0 + t;
            float v = (i >= 8u) ? (ri ? a11[i - 8u] : a10[i - 8u]) : (ri ? a01[i] : a00[i]);
            if (mode == 0u) {
                Y[tk * y_stride + row] = v;
            } else if (mode == 1u) { /* down mixing: 256 values and the 4 weights of the streams */
                v *= 0.25f;
                if (row < 256u) Y[tk * 256u + row] = fast_silu(v);
                else if (inject != 0) inject[tk * 4u + (row - 256u)] = v;
            } else { /* added to the 4 streams */
                const __global float *inj = inject + tk * 4u;
                __global float *rh = Y + tk * 4u * N + row;
                #pragma unroll
                for (uint32_t c = 0; c < 4u; c++) rh[c * N] += v * (2.0f * fast_sigmoid(inj[c]));
            }
        }
    }
#endif
}
#undef GEMM_NAME
#undef GEMM_BLK
#undef IS_Q4
#undef IS_MIX
