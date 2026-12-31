/* The kernels that read prompts, against the kernels for few tokens and an exact calculation on the CPU.
 * Random inputs, no model file. It needs the graphics card, about 300 MB and a few seconds. */
#include "hsa_rt.h"
#include "q4f_format.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PAGE_TOKENS 2048u
#define PAGE_LAYER  2359296u
#define OFF_K_SCALE 1048576u
#define OFF_V       1114112u
#define OFF_V_SCALE 2162688u
#define LIST        8208u

typedef struct { float scale, sum; int8_t q[64]; } act64;

static hsa_ctx C;
static int bad = 0;
static uint64_t rng = 88172645463325252ULL;
static double u01(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (double)(rng >> 11) * 0x1p-53; }
static float gauss(void) { return (float)(sqrt(-2.0 * log(u01() + 1e-300)) * cos(6.283185307179586 * u01())); }
static uint16_t f2h(float f) { _Float16 h = (_Float16)f; uint16_t u; memcpy(&u, &h, 2); return u; }
static float h2f(uint16_t u) { _Float16 h; memcpy(&h, &u, 2); return (float)h; }

static int kernel(const char *n) {
    int k = hsa_rt_find_kernel(&C, n);
    if (k < 0) { printf("no kernel %s\n", n); exit(1); }
    return k;
}
#define RUN(K, GX, GY, WG, A, BAR) hsa_rt_dispatch(&C, K, (GX), (GY), 1, (WG), 1, 1, 0, &(A), sizeof(A), (BAR))

static void result(const char *what, double e_old, double e_new, double limit) {
    bool ok = e_new <= limit && e_new == e_new;
    if (!ok) bad++;
    printf("%-52s error of the old kernel %.2e, of the new one %.2e  %s\n", what, e_old, e_new, ok ? "ok" : "WRONG");
}

/* ---- Attention: 4-token pools selected per token, or all tokens so far ---- */
static void test_attention(uint64_t *pages, uint32_t pos0, uint32_t B, bool sparse) {
    const uint32_t ai = 3;
    uint32_t total = pos0 + B, n_pool = total >> 2;
    float   *Q = hsa_rt_alloc_fine(&C, 256u * 4096u * 4u), *G = hsa_rt_alloc_fine(&C, 256u * 4096u * 4u);
    void    *q16 = hsa_rt_alloc_fine(&C, 256u * 4096u * 2u);
    float   *sc = hsa_rt_alloc_fine(&C, (size_t)B * (n_pool + 1u) * 4u);
    int32_t *sel = hsa_rt_alloc_fine(&C, 256u * 2064u * 4u);
    void    *list = hsa_rt_alloc_fine(&C, 16u * LIST * 16u);
    uint32_t *cnt = hsa_rt_alloc_fine(&C, 64);
    act64   *o1 = hsa_rt_alloc_fine(&C, 256u * 64u * 72u), *o2 = hsa_rt_alloc_fine(&C, 256u * 64u * 72u);
    for (size_t i = 0; i < 256u * 4096u; i++) { Q[i] = gauss(); G[i] = (float)u01(); }
    for (uint32_t t = 0; t < B; t++)
        for (uint32_t p = 0; p < n_pool; p++) /* neighbouring tokens select mostly the same pools */
            sc[(size_t)t * n_pool + p] = (p * 4u + 3u > pos0 + t) ? -1e30f : (float)(sin(p * 12.9898) + 0.3 * u01());
    memset(o1, 0, 256u * 64u * 72u); memset(o2, 0, 256u * 64u * 72u);
    C.need_sys_acq = true;
    if (sparse) {
        struct __attribute__((packed)) { void *sc, *sel; uint32_t p0, np, B; } a = { sc, sel, pos0, n_pool, B };
        RUN(kernel("qsa_select_top_cells"), 256u, B, 256, a, true);
    }
    struct __attribute__((packed)) { void *Q, *g, *pg, *sel, *o; uint32_t ai, p0, ns, B, ks, bs; } ao =
        { Q, G, pages, sparse ? sel : NULL, o1, ai, pos0, sparse ? 2064u : 0u, B, 0, 0 };
    RUN(kernel("flash_attn_gqa_gated_q8_paged"), 512u, B, 128, ao, true);
    uint32_t tiles = (B + 15u) / 16u;
    struct __attribute__((packed)) { void *Q, *q; uint32_t B; } aq = { Q, q16, B };
    RUN(kernel("attn_prompt_q16"), 1024u, B, 256, aq, true);
    if (sparse) {
        struct __attribute__((packed)) { void *sel, *pg, *l, *c; uint32_t ai, p0, B, mu; } au = { sel, pages, list, cnt, ai, pos0, B, LIST };
        RUN(kernel("attn_prompt_union"), tiles * 256u, 1, 256, au, true);
    }
    struct __attribute__((packed)) { void *q, *g, *pg, *l, *c, *o; uint32_t ai, p0, B, mu; } an =
        { q16, G, pages, sparse ? list : NULL, cnt, o2, ai, pos0, B, LIST };
    RUN(kernel("flash_attn_prompt_wmma_q8"), tiles * 256u, 2, 256, an, true);
    hsa_rt_sync(&C);

    /* exact, for some of the tokens */
    double num1 = 0, num2 = 0, den = 0, worst = 0;
    for (uint32_t t = 0; t < B; t += (t + 1u < B && t + 29u >= B) ? B - 1u - t : 29u) {
        for (uint32_t h = 0; h < 16u; h++) {
            static double s[PAGE_TOKENS * 8];
            static uint32_t cell[PAGE_TOKENS * 8];
            uint32_t n = 0;
            double m = -1e300, l = 0, out[256] = {0};
            for (uint32_t i = 0; i < (sparse ? 2064u : pos0 + t + 1u); i++) {
                int32_t c = sparse ? sel[(size_t)t * 2064u + i] : (int32_t)i;
                if (c >= 0) cell[n++] = (uint32_t)c;
            }
            for (uint32_t i = 0; i < n; i++) {
                const uint8_t *b = (const uint8_t *)pages[cell[i] / PAGE_TOKENS] + (size_t)ai * PAGE_LAYER;
                size_t r = (size_t)(cell[i] % PAGE_TOKENS) * 2u + h / 8u;
                double d = 0;
                for (uint32_t k = 0; k < 256u; k++)
                    d += (double)Q[((size_t)t * 16u + h) * 256u + k] * ((const int8_t *)b)[r * 256u + k] * h2f(((const uint16_t *)(b + OFF_K_SCALE))[r * 8u + k / 32u]);
                s[i] = d / 16.0;
                if (s[i] > m) m = s[i];
            }
            for (uint32_t i = 0; i < n; i++) {
                const uint8_t *b = (const uint8_t *)pages[cell[i] / PAGE_TOKENS] + (size_t)ai * PAGE_LAYER;
                size_t r = (size_t)(cell[i] % PAGE_TOKENS) * 2u + h / 8u;
                double p = exp(s[i] - m);
                l += p;
                for (uint32_t k = 0; k < 256u; k++)
                    out[k] += p * ((const int8_t *)(b + OFF_V))[r * 256u + k] * h2f(((const uint16_t *)(b + OFF_V_SCALE))[r * 8u + k / 32u]);
            }
            double n1 = 0, n2 = 0, dd = 0;
            for (uint32_t k = 0; k < 256u; k++) {
                double e = out[k] / l * G[(size_t)t * 4096u + h * 256u + k];
                const act64 *a1 = o1 + (size_t)t * 64u + h * 4u + k / 64u, *a2 = o2 + (size_t)t * 64u + h * 4u + k / 64u;
                double v1 = a1->q[k % 64u] * (double)a1->scale - e, v2 = a2->q[k % 64u] * (double)a2->scale - e;
                n1 += v1 * v1; n2 += v2 * v2; dd += e * e;
            }
            num1 += n1; num2 += n2; den += dd;
            if (sqrt(n2 / dd) > worst) worst = sqrt(n2 / dd);
        }
    }
    char what[100];
    snprintf(what, sizeof(what), "attention, %s, %u tokens from %u", sparse ? "selected" : "all", B, pos0);
    double e1 = sqrt(num1 / den), e2 = sqrt(num2 / den);
    result(what, e1, e2, e1 * 1.05 + 1e-4);
    if (worst > 0.05) { bad++; printf("  one head is wrong by %.2e\n", worst); }
    hsa_rt_free(&C, Q); hsa_rt_free(&C, G); hsa_rt_free(&C, q16); hsa_rt_free(&C, sc); hsa_rt_free(&C, sel);
    hsa_rt_free(&C, list); hsa_rt_free(&C, cnt); hsa_rt_free(&C, o1); hsa_rt_free(&C, o2);
}

/* ---- Gated DeltaNet: 32 heads, each with a state of 128 x 128 ---- */
static double rel(const double *e, const float *x, size_t n) {
    double a = 0, b = 0;
    for (size_t i = 0; i < n; i++) { a += (x[i] - e[i]) * (x[i] - e[i]); b += e[i] * e[i]; }
    return sqrt(a / b);
}
static void test_gdn(uint32_t B) {
    enum { H = 32, D = 128 };
    const float eps = 1e-6f;
    float *qkv = hsa_rt_alloc_fine(&C, B * 8192u * 4u), *qz = hsa_rt_alloc_fine(&C, B * 12288u * 4u), *ba = hsa_rt_alloc_fine(&C, B * 64u * 4u);
    float *w = hsa_rt_alloc_fine(&C, 4096), *s1 = hsa_rt_alloc_fine(&C, H * D * D * 4u), *s2 = hsa_rt_alloc_fine(&C, H * D * D * 4u);
    void  *pend = hsa_rt_alloc_fine(&C, 1u << 20);
    act64 *o1 = hsa_rt_alloc_fine(&C, B * 64u * 72u), *o2 = hsa_rt_alloc_fine(&C, B * 64u * 72u);
    float *dt = w, *al = w + 32, *nw = w + 64;
    for (int h = 0; h < H; h++) { dt[h] = (float)(-4.0 + 3.0 * u01()); al[h] = (float)-exp(3.0 * u01() - 1.0); }
    for (int d = 0; d < D; d++) nw[d] = (float)(0.5 + u01());
    /* neighbouring tokens have similar keys, so the triangle of a chunk matters */
    for (uint32_t t = 0; t < B; t++)
        for (uint32_t i = 0; i < 8192u; i++) qkv[t * 8192u + i] = gauss() + (t ? 0.8f * qkv[(t - 1u) * 8192u + i] : 0.0f);
    for (size_t i = 0; i < B * 12288u; i++) qz[i] = gauss();
    for (size_t i = 0; i < B * 64u; i++) ba[i] = gauss();
    for (size_t i = 0; i < H * D * D; i++) s1[i] = s2[i] = 0.3f * gauss();
    double *S = malloc(H * D * D * sizeof(double)), *out = malloc(B * 4096u * sizeof(double));
    for (size_t i = 0; i < H * D * D; i++) S[i] = s1[i];
    C.need_sys_acq = true;
    struct __attribute__((packed)) { void *c, *z, *ba, *dt, *al, *nw, *s, *f, *pk, *pv, *pg, *o; uint32_t B, nr, ca, ri, ks, bs; float eps; } a =
        { qkv, qz, ba, dt, al, nw, s1, pend, pend, pend, pend, o1, B, 0, 1, 0, 0, 0, eps };
    RUN(kernel("gdn_recurrent_fused"), H * 512u, 1, 512, a, true);
    struct __attribute__((packed)) { void *c, *z, *ba, *dt, *al, *nw, *s, *o; uint32_t B; float eps; } b =
        { qkv, qz, ba, dt, al, nw, s2, o2, B, eps };
    RUN(kernel("gdn_prompt_wmma"), H * 512u, 1, 512, b, true);
    hsa_rt_sync(&C);
    #pragma omp parallel for
    for (int h = 0; h < H; h++) {
        double *s = S + (size_t)h * D * D, k[D], q[D], sk[D], y[D];
        for (uint32_t t = 0; t < B; t++) {
            const float *x = qkv + (size_t)t * 8192u;
            double kn = eps, qn = eps, yn = 0;
            for (int i = 0; i < D; i++) { q[i] = x[(h & 15) * D + i]; k[i] = x[2048 + (h & 15) * D + i]; qn += q[i] * q[i]; kn += k[i] * k[i]; }
            for (int i = 0; i < D; i++) { q[i] /= sqrt(qn); k[i] /= sqrt(kn); }
            double beta = 1 / (1 + exp(-(double)ba[t * 64u + h])), g = log1p(exp((double)ba[t * 64u + 32 + h] + dt[h])) * al[h];
            memset(sk, 0, sizeof(sk)); memset(y, 0, sizeof(y));
            for (int i = 0; i < D; i++) for (int j = 0; j < D; j++) { s[i * D + j] *= exp(g); sk[j] += s[i * D + j] * k[i]; }
            for (int j = 0; j < D; j++) sk[j] = (x[4096 + h * D + j] - sk[j]) * beta;
            for (int i = 0; i < D; i++) for (int j = 0; j < D; j++) { s[i * D + j] += k[i] * sk[j]; y[j] += s[i * D + j] * q[i]; }
            for (int j = 0; j < D; j++) { y[j] /= sqrt(128.0); yn += y[j] * y[j]; }
            for (int j = 0; j < D; j++)
                out[(size_t)t * 4096u + h * D + j] = y[j] / sqrt(yn / D + eps) * nw[j] / (1 + exp(-(double)qz[(size_t)t * 12288u + 8192u + h * D + j]));
        }
    }
    float *f = malloc(B * 4096u * 4u);
    double e[2];
    for (int k = 0; k < 2; k++) {
        const act64 *o = k ? o2 : o1;
        for (size_t i = 0; i < B * 4096u; i++) f[i] = o[i / 64].q[i % 64] * o[i / 64].scale;
        e[k] = rel(out, f, B * 4096u);
    }
    char what[100];
    snprintf(what, sizeof(what), "DeltaNet output, %u tokens", B);
    result(what, e[0], e[1], e[0] * 1.1 + 2e-4);
    snprintf(what, sizeof(what), "DeltaNet state after %u tokens", B);
    result(what, rel(S, s1, H * D * D), rel(S, s2, H * D * D), 1e-3);
    free(S); free(out); free(f);
    hsa_rt_free(&C, qkv); hsa_rt_free(&C, qz); hsa_rt_free(&C, ba); hsa_rt_free(&C, w); hsa_rt_free(&C, s1);
    hsa_rt_free(&C, s2); hsa_rt_free(&C, pend); hsa_rt_free(&C, o1); hsa_rt_free(&C, o2);
}

/* ---- Dense products ---- */
static void test_dense(int q4, uint32_t N, uint32_t K, uint32_t B, uint32_t mode) {
    uint32_t blk = q4 ? 144u : 272u, nb = K / 256u;
    size_t   nw = (size_t)N * nb * blk, ny = (size_t)B * (mode == 2u ? 4u * N : mode == 1u ? 256u : N);
    uint8_t *W = hsa_rt_alloc_fine(&C, nw);
    act64   *x = hsa_rt_alloc_fine(&C, (size_t)B * (K / 64u) * 72u);
    float   *y[2] = { hsa_rt_alloc_fine(&C, ny * 4u), hsa_rt_alloc_fine(&C, ny * 4u) }, *inj[2] = { hsa_rt_alloc_fine(&C, B * 16u), hsa_rt_alloc_fine(&C, B * 16u) };
    for (size_t i = 0; i < nw; i++) W[i] = (uint8_t)(u01() * 256.0);
    for (size_t i = 0; i < (size_t)N * nb; i++)
        for (int j = 0; j < 8; j++) { uint16_t h = f2h((float)(1e-3 * (0.2 + u01()) * (q4 && j >= 4 ? -8.0 : 1.0))); memcpy(W + i * blk + j * 2, &h, 2); }
    for (size_t i = 0; i < (size_t)B * (K / 64u); i++) {
        int s = 0;
        x[i].scale = (float)(0.001 + 0.02 * u01());
        for (int j = 0; j < 64; j++) { x[i].q[j] = (int8_t)((int)(u01() * 255.0) - 127); s += x[i].q[j]; }
        x[i].sum = s * x[i].scale;
    }
    for (size_t i = 0; i < ny; i++) y[0][i] = y[1][i] = 0.1f * gauss();
    for (size_t i = 0; i < B * 4u; i++) inj[0][i] = inj[1][i] = gauss();
    C.need_sys_acq = true;
    for (int k = 0; k < 2; k++) {
        struct __attribute__((packed)) { void *W, *X, *Y, *inj; uint32_t N, K, B, mode, ys; } a = { W, x, y[k], inj[k], N, K, B, mode, N };
        if (k) RUN(kernel(q4 ? "gemm_prompt_q4f" : "gemm_prompt_q8f"), ((N + 127u) >> 7) * 512u, (B + 127u) >> 7, 512, a, true);
        else   RUN(kernel(q4 ? "gemm_q4f_wmma" : "gemm_q8f_wmma"), ((N + 63u) >> 6) * 128u, (B + 63u) >> 6, 128, a, true);
    }
    hsa_rt_sync(&C);
    double a = 0, b = 0;
    for (size_t i = 0; i < ny; i++) { double d = y[1][i] - (double)y[0][i]; a += d * d; b += y[0][i] * (double)y[0][i]; }
    for (size_t i = 0; mode == 1u && i < B * 4u; i++) { double d = inj[1][i] - (double)inj[0][i]; a += d * d; b += inj[0][i] * (double)inj[0][i]; }
    char what[100];
    snprintf(what, sizeof(what), "dense %s, %u x %u, %u tokens, mode %u", q4 ? "q4f" : "q8f", N, K, B, mode);
    result(what, 0.0, sqrt(a / b), 1e-5);
    hsa_rt_free(&C, W); hsa_rt_free(&C, x);
    for (int k = 0; k < 2; k++) { hsa_rt_free(&C, y[k]); hsa_rt_free(&C, inj[k]); }
}

/* ---- The mixing of the 4 streams before and after a layer ---- */
static double diff(const float *a, const float *b, size_t n) {
    double d = 0, s = 0;
    for (size_t i = 0; i < n; i++) { d += (a[i] - (double)b[i]) * (a[i] - (double)b[i]); s += a[i] * (double)a[i]; }
    return sqrt(d / s);
}
static double diff_q8(const act64 *a, const act64 *b, size_t n) {
    double d = 0, s = 0, e = 0, t = 0;
    for (size_t i = 0; i < n; i++) {
        for (int j = 0; j < 64; j++) { double x = a[i].q[j] * (double)a[i].scale, y = b[i].q[j] * (double)b[i].scale; d += (x - y) * (x - y); s += x * x; }
        e += (a[i].sum - (double)b[i].sum) * (a[i].sum - (double)b[i].sum); t += a[i].sum * (double)a[i].sum;
    }
    return sqrt(d / s) + sqrt(e / t);
}
static void test_mixing(uint32_t B, int q4) {
    uint32_t blk = q4 ? 144u : 272u;
    uint8_t *W = hsa_rt_alloc_fine(&C, 8192u * blk);
    float *lo = hsa_rt_alloc_fine(&C, B * 1024u), *xn = hsa_rt_alloc_fine(&C, B * 32768u), *m[2];
    act64 *loq = hsa_rt_alloc_fine(&C, B * 4u * 72u), *mq[2];
    for (size_t i = 0; i < 8192u * blk; i++) W[i] = (uint8_t)(u01() * 256.0);
    for (size_t i = 0; i < 8192u; i++)
        for (int j = 0; j < 8; j++) { uint16_t h = f2h((float)(1e-3 * (0.2 + u01()) * (q4 && j >= 4 ? -8.0 : 1.0))); memcpy(W + i * blk + j * 2, &h, 2); }
    for (size_t i = 0; i < B * 256u; i++) lo[i] = gauss();
    for (size_t i = 0; i < B * 8192u; i++) xn[i] = gauss();
    C.need_sys_acq = true;
    struct __attribute__((packed)) { void *x, *o; uint32_t K, B; } aq = { lo, loq, 256, B };
    RUN(kernel("quant_x_q8"), 4u * 32u, B, 32, aq, true);
    for (int k = 0; k < 2; k++) {
        m[k] = hsa_rt_alloc_fine(&C, B * 8192u); mq[k] = hsa_rt_alloc_fine(&C, B * 32u * 72u);
        struct __attribute__((packed)) { void *W, *lo, *xn, *m, *mq; uint32_t B; } a = { W, k ? (void *)loq : lo, xn, m[k], mq[k], B };
        if (k) RUN(kernel(q4 ? "hc_up_prompt_q4f" : "hc_up_prompt_q8f"), 16u * 512u, (B + 127u) >> 7, 512, a, true);
        else   RUN(kernel(q4 ? "hc_up_gate_mix_f32_quant_q4f_wmma" : "hc_up_gate_mix_f32_quant_q8f_wmma"), 32u * 128u, (B + 31u) >> 5, 128, a, true);
    }
    hsa_rt_sync(&C);
    char what[100];
    snprintf(what, sizeof(what), "up mixing %s, %u tokens", q4 ? "q4f" : "q8f", B);
    result(what, 0.0, diff(m[0], m[1], B * 2048u) + diff_q8(mq[0], mq[1], B * 32u), 5e-4);
    void *all[] = { W, lo, xn, loq, m[0], m[1], mq[0], mq[1] };
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) hsa_rt_free(&C, all[i]);
}
static void test_expert_sum(uint32_t B, bool norm) {
    size_t np = (size_t)B * 16384u, n4 = (size_t)B * 8192u;
    float *mp = hsa_rt_alloc_fine(&C, np * 4u), *so = hsa_rt_alloc_fine(&C, B * 8192u), *sg = hsa_rt_alloc_fine(&C, B * 4u), *inj = hsa_rt_alloc_fine(&C, B * 16u), *nw = hsa_rt_alloc_fine(&C, 32768u);
    uint16_t *mh = hsa_rt_alloc_fine(&C, np * 2u);
    float *rh[2], *xn[2]; act64 *xq[2];
    for (size_t i = 0; i < np; i++) { mh[i] = f2h(0.1f * gauss()); mp[i] = h2f(mh[i]); }
    for (size_t i = 0; i < B * 2048u; i++) so[i] = gauss();
    for (size_t i = 0; i < B; i++) sg[i] = (float)u01();
    for (size_t i = 0; i < B * 4u; i++) inj[i] = gauss();
    for (size_t i = 0; i < 8192u; i++) nw[i] = (float)(0.5 + u01());
    for (int k = 0; k < 2; k++) { rh[k] = hsa_rt_alloc_fine(&C, n4 * 4u); xn[k] = hsa_rt_alloc_fine(&C, n4 * 4u); xq[k] = hsa_rt_alloc_fine(&C, B * 128u * 72u); }
    for (size_t i = 0; i < n4; i++) rh[0][i] = rh[1][i] = gauss();
    C.need_sys_acq = true;
    struct __attribute__((packed)) { void *mp, *so, *sg, *inj, *rh, *nw, *xn, *xq; uint32_t B; float eps; } a = { mp, so, sg, inj, rh[0], nw, xn[0], xq[0], B, 1e-6f };
    struct __attribute__((packed)) { void *mp, *so, *sg, *inj, *rh; uint32_t B; } a0 = { mp, so, sg, inj, rh[0], B };
    if (norm) RUN(kernel("moe_shexp_hc_combine_rms_q8"), B * 1024u, 1, 256, a, true);
    else      RUN(kernel("moe_shexp_hc_combine"), 2048u, B, 256, a0, true);
    a.mp = mh; a.rh = rh[1]; a.xn = xn[1]; a.xq = xq[1]; a.nw = norm ? nw : NULL;
    RUN(kernel("moe_sum_prompt"), B * 256u, 1, 256, a, true);
    hsa_rt_sync(&C);
    char what[100];
    snprintf(what, sizeof(what), "sum of experts%s, %u tokens", norm ? " and norm" : "", B);
    result(what, 0.0, diff(rh[0], rh[1], n4) + (norm ? diff(xn[0], xn[1], n4) + diff_q8(xq[0], xq[1], B * 128u) : 0.0), 5e-4);
    void *all[] = { mp, so, sg, inj, nw, mh, rh[0], rh[1], xn[0], xn[1], xq[0], xq[1] };
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) hsa_rt_free(&C, all[i]);
}

/* ---- Experts: any bytes are valid weights, so the blocks are random ---- */
static void test_experts(const char *fmt, uint32_t blk) {
    static const uint32_t cnt[] = { 1, 16, 17, 32, 75, 40, 64, 5 };
    enum { E = 8 };
    uint32_t pairs = 0;
    uint32_t *nu = hsa_rt_alloc_fine(&C, 64), *eid = hsa_rt_alloc_fine(&C, 256), *uc = hsa_rt_alloc_fine(&C, 256), *uo = hsa_rt_alloc_fine(&C, 256);
    for (uint32_t i = 0; i < E; i++) { eid[i] = (i * 5u + 3u) % E; uc[i] = cnt[i]; uo[i] = pairs; pairs += cnt[i]; }
    nu[0] = E;
    size_t w_gu = (size_t)E * 512u * 8u * blk, w_dn = (size_t)E * 2048u * 2u * blk;
    uint8_t *wg = hsa_rt_alloc_fine(&C, w_gu), *wu = hsa_rt_alloc_fine(&C, w_gu), *wd = hsa_rt_alloc_fine(&C, w_dn);
    uint8_t *w[3] = { wg, wu, wd };
    for (int k = 0; k < 3; k++) {
        size_t n = k < 2 ? w_gu : w_dn;
        for (size_t i = 0; i < n; i++) w[k][i] = (uint8_t)(u01() * 256.0);
        for (size_t i = 0; i < n; i += blk) { uint16_t h = f2h((float)(1e-3 * (0.2 + u01()))); memcpy(w[k] + i, &h, 2); }
    }
    uint32_t *ut = hsa_rt_alloc_fine(&C, pairs * 4u), *us = hsa_rt_alloc_fine(&C, pairs * 4u);
    float    *uw = hsa_rt_alloc_fine(&C, pairs * 4u);
    act64    *x = hsa_rt_alloc_fine(&C, 100u * 32u * 72u);
    for (uint32_t i = 0; i < 100u * 32u; i++) { x[i].scale = (float)(0.001 + 0.02 * u01()); for (int j = 0; j < 64; j++) x[i].q[j] = (int8_t)((int)(u01() * 255.0) - 127); }
    for (uint32_t i = 0; i < pairs; i++) { ut[i] = (i * 37u) % 100u; us[i] = (i * 7u) % pairs; uw[i] = (float)u01(); } /* 7 does not divide the 250 pairs */
    act64 *h1 = hsa_rt_alloc_fine(&C, pairs * 8u * 72u), *h2 = hsa_rt_alloc_fine(&C, pairs * 8u * 72u);
    float *p1 = hsa_rt_alloc_fine(&C, pairs * 8192u);
    uint16_t *p2 = hsa_rt_alloc_fine(&C, pairs * 4096u);
    memset(h2, 0, pairs * 8u * 72u); memset(p2, 0, pairs * 4096u);
    char name[4][40];
    snprintf(name[0], 40, "moe_gu_%s_wmma", fmt); snprintf(name[1], 40, "moe_gu_prompt_%s", fmt);
    snprintf(name[2], 40, "moe_dn_%s_wmma", fmt); snprintf(name[3], 40, "moe_dn_prompt_%s", fmt);
    C.need_sys_acq = true;
    for (int k = 0; k < 2; k++) {
        struct __attribute__((packed)) { void *g, *u, *x, *nu, *e, *c, *o, *t, *s, *h; } a = { wg, wu, x, nu, eid, uc, uo, ut, us, k ? h2 : h1 };
        RUN(kernel(name[k]), k ? 4u * 256u : 8u * 128u, E, k ? 256 : 128, a, true);
        struct __attribute__((packed)) { void *d, *h, *nu, *e, *c, *o, *s, *w, *p; } b = { wd, h1, nu, eid, uc, uo, us, uw, k ? (void *)p2 : p1 };
        RUN(kernel(name[2 + k]), k ? 16u * 256u : 32u * 128u, E, k ? 256 : 128, b, true);
    }
    hsa_rt_sync(&C);
    double a = 0, b = 0, c = 0, d = 0;
    uint32_t off = 0;
    for (uint32_t i = 0; i < pairs * 8u; i++) {
        for (int j = 0; j < 64; j++) { double r = h1[i].q[j] * (double)h1[i].scale, n = h2[i].q[j] * (double)h2[i].scale; a += (r - n) * (r - n); b += r * r; off += abs(h1[i].q[j] - h2[i].q[j]) > 1; }
        if (fabsf(h1[i].sum - h2[i].sum) > 1e-3f * 64.0f * 127.0f * h1[i].scale) off++;
    }
    for (size_t i = 0; i < pairs * 2048u; i++) { double x2 = p1[i] - (double)h2f(p2[i]); c += x2 * x2; d += p1[i] * (double)p1[i]; }
    char what[100];
    snprintf(what, sizeof(what), "experts, gate and up, %s, against the old kernel", fmt);
    result(what, 0.0, off ? 1.0 : sqrt(a / b), 2e-4);
    snprintf(what, sizeof(what), "experts, down, %s, against the old kernel", fmt);
    result(what, 0.0, sqrt(c / d), 4e-4); /* 16-bit floats */
    void *all[] = { nu, eid, uc, uo, wg, wu, wd, ut, us, uw, x, h1, h2, p1, p2 };
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) hsa_rt_free(&C, all[i]);
}

int main(int argc, char **argv) {
    if (hsa_rt_init(&C) < 0 || hsa_rt_load_hsaco(&C, argc > 1 ? argv[1] : "build/qwen4_kernels.hsaco") <= 0) return 1;
    /* 4 pages of keys and values */
    uint64_t *pages = hsa_rt_alloc_fine(&C, 64);
    for (int p = 0; p < 4; p++) {
        uint8_t *b = hsa_rt_alloc_fine(&C, 4u * PAGE_LAYER);
        pages[p] = (uint64_t)(uintptr_t)b;
        uint8_t *l = b + 3u * PAGE_LAYER;
        for (size_t i = 0; i < 1048576u; i++) { l[i] = (uint8_t)(int8_t)((int)(u01() * 255.0) - 127); l[OFF_V + i] = (uint8_t)(int8_t)((int)(u01() * 255.0) - 127); }
        for (size_t i = 0; i < 32768u; i++) {
            ((uint16_t *)(l + OFF_K_SCALE))[i] = f2h((float)(0.005 + 0.03 * u01()));
            ((uint16_t *)(l + OFF_V_SCALE))[i] = f2h((float)(0.005 + 0.03 * u01()));
        }
    }
    static const uint32_t dense[][2] = { {0, 16}, {0, 37}, {0, 256}, {512, 255}, {1789, 259 - 3}, {1003, 17}, {1000, 30} };
    static const uint32_t sparse[][2] = { {2048, 256}, {1900, 256}, {4093, 37}, {7001, 129}, {2047, 16}, {7936, 256}, {6146, 99} };
    for (size_t i = 0; i < sizeof(dense) / sizeof(dense[0]); i++) test_attention(pages, dense[i][0], dense[i][1], false);
    for (size_t i = 0; i < sizeof(sparse) / sizeof(sparse[0]); i++) test_attention(pages, sparse[i][0], sparse[i][1], true);
    static const uint32_t gdn[] = { 256, 1, 16, 31, 32, 33, 100, 255 };
    for (size_t i = 0; i < sizeof(gdn) / sizeof(gdn[0]); i++) test_gdn(gdn[i]);
    for (int q4 = 0; q4 < 2; q4++) {
        test_dense(q4, 2048, 512, 256, 0); test_dense(q4, 260, 8192, 131, 1); test_dense(q4, 2048, 4096, 100, 2); test_dense(q4, 640, 2048, 65, 0); test_dense(q4, 12288, 2048, 256, 0);
    }
    test_mixing(300, 0); test_mixing(65, 1); test_expert_sum(70, true); test_expert_sum(70, false);
    test_experts("iq2xxs", 66); test_experts("iq2xs", 74); test_experts("iq2s", 82); test_experts("iq3xxs", 98); test_experts("iq3s", 110);
    printf(bad ? "%d WRONG\n" : "all correct\n", bad);
    hsa_rt_shutdown(&C);
    return bad ? 1 : 0;
}
