/* Runs the kernels on the graphics card and compares the results with the same calculation on the
 * CPU. The inputs and the matrices are made up, so it needs no model file. With --model, the
 * matrices come from that file instead: at most 1000 rows of one matrix per format.
 *   test_kernels [--hsaco kernels.hsaco] [--model file.gguf] */
#include "hsa_rt.h"
#include "muse_gguf.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* 64 inputs of a matrix as 8-bit numbers: act_q8_64 in ../common/kernel_common.cl */
typedef struct { float scale, sum_x; int8_t q[64]; } act64;

static hsa_ctx rt;
static int bad;

/* Same numbers in every run, from -1 to 1 */
static float rnd(void) {
    static uint32_t s = 12345;
    s = s * 1664525u + 1013904223u;
    return (float)((double)s / 2147483648.0 - 1.0);
}

static void *gpu_alloc(size_t n) {
    void *p = drm_rt_alloc_fine(&rt, n);
    if (!p) { fprintf(stderr, "out of graphics memory\n"); exit(1); }
    memset(p, 0, n);
    return p;
}

static float *gpu_random(size_t n, float mid, float range) {
    float *p = gpu_alloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) p[i] = mid + range * rnd();
    return p;
}

/* Run one kernel and wait for it. gx, gy and gz count groups of wx work items. */
static void run3(const char *name, uint32_t gx, uint32_t gy, uint32_t gz, uint16_t wx, const void *args, size_t size) {
    int k = hsa_rt_find_kernel(&rt, name);
    if (k < 0) exit(1);
    if (rt.kernels[k].prv_sz) { /* the GPU start-up sets up no scratch memory: never run these */
        fprintf(stderr, "%s needs scratch memory\n", name);
        exit(1);
    }
    drm_rt_dispatch(&rt, k, gx * wx, gy, gz, wx, 1, 1, 0, args, size, true);
    drm_rt_sync(&rt);
}

static void run(const char *name, uint32_t gx, uint32_t gy, uint16_t wx, const void *args, size_t size) {
    run3(name, gx, gy, 1, wx, args, size);
}

static void report(const char *name, double err, double limit, const char *unit) {
    int ok = err <= limit; /* false for NaN */
    printf("%-41s %-22s %.1e  %s\n", name, unit, err, ok ? "ok" : "WRONG");
    if (!ok) bad++;
}

/* Largest difference, relative to the typical size of the values */
static double floats_error(const float *got, const double *want, size_t n) {
    double mx = 0, sq = 0;
    for (size_t i = 0; i < n; i++) {
        double e = fabs(got[i] - want[i]);
        if (!(e <= mx)) mx = e;
        sq += want[i] * want[i];
    }
    return mx / sqrt(sq / (double)n);
}

static void check_floats(const char *name, const float *got, const double *want, size_t n, double limit) {
    report(name, floats_error(got, want, n), limit, "error / rms");
}

/* A kernel must not write behind its output */
static void check_untouched(const float *p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (p[i] != 0) { report("  behind the output", fabs(p[i]), 0, "changed"); return; }
    }
}

/* Rounding to 8 bits may be wrong by half a step, and a bit more from the floats before it.
 * `limit` is the largest error allowed, in steps. One scale per `group` values. */
static double q8_error(const int8_t *q, double scale, const double *want, int group, double limit) {
    double mx = 0, big = 0;
    for (int i = 0; i < group; i++) {
        double e = fabs(q[i] * scale - want[i]) / scale;
        if (!(e <= mx)) mx = e;
        if (fabs(want[i]) > big) big = fabs(want[i]);
    }
    if (big == 0) return scale == 0 ? 0 : INFINITY;
    /* the scale must fit the largest value, which may be a bit off too */
    return fabs(scale * 127 / big - 1) < (limit - 0.5) / 40 ? mx : INFINITY;
}

static void check_act64_limit(const char *name, const act64 *got, const double *want, size_t n, double limit) {
    double mx = 0;
    for (size_t g = 0; g < n / 64; g++) {
        double e = q8_error(got[g].q, got[g].scale, want + g * 64, 64, limit), sum = 0;
        for (int i = 0; i < 64; i++) sum += want[g * 64 + i];
        if (!(e <= mx)) mx = e;
        if (!(fabs(got[g].sum_x - sum) < 64 * (limit - 0.5) * got[g].scale)) mx = INFINITY;
    }
    report(name, mx, limit, "error in 8-bit steps");
}

static void check_act64(const char *name, const act64 *got, const double *want, size_t n) {
    check_act64_limit(name, got, want, n, 0.51);
}

/* out = rms_norm(x) * w. w may be NULL. */
static void rms_norm(double *out, const double *x, const float *w, size_t n, double eps) {
    double sq = 0;
    for (size_t i = 0; i < n; i++) sq += x[i] * x[i];
    double inv = 1 / sqrt(sq / (double)n + eps);
    for (size_t i = 0; i < n; i++) out[i] = x[i] * inv * (w ? w[i] : 1);
}

enum { D = 6656, B = 3 };

static void test_quant(void) {
    float *a = gpu_random(D * B, 0, 3), *b = gpu_random(D * B, 0, 3);
    act64 *out = gpu_alloc(D / 64 * B * sizeof(act64));
    double *want = malloc(D * B * sizeof(double));

    struct { void *x, *out; uint32_t K, B; } q = { a, out, D, B };
    run("quant_x_q8", D / 64, B, 32, &q, sizeof(q));
    for (int i = 0; i < D * B; i++) want[i] = a[i];
    check_act64("quant_x_q8", out, want, D * B);

    struct { void *gate, *up, *out; uint32_t K, B; } s = { a, b, out, D, B };
    run("silu_mul_quant_q8", D / 64, B, 32, &s, sizeof(s));
    for (int i = 0; i < D * B; i++) want[i] = a[i] / (1 + exp(-(double)a[i])) * b[i];
    check_act64("silu_mul_quant_q8", out, want, D * B);

    drm_rt_free(&rt, a); drm_rt_free(&rt, b); drm_rt_free(&rt, out); free(want);
}

static void test_norms(void) {
    float *in = gpu_random(D * B, 0, 0.1f), *w1 = gpu_random(D, 1, 0.5f), *w2 = gpu_random(D, 1, 0.5f);
    float *res = gpu_alloc(D * B * 4), *out = gpu_alloc(D * B * 4), *tap = gpu_alloc(D * B * 4);
    act64 *q8 = gpu_alloc(D / 64 * B * sizeof(act64));
    double *x = malloc(D * B * 8), *want_res = malloc(D * B * 8), *want = malloc(D * B * 8);

    struct { void *in, *w, *res, *q8; uint32_t D, B; float eps; } e = { in, w1, res, q8, D, B, 1e-5f };
    run("embed_rms_norm_q8", 1, B, 256, &e, sizeof(e));
    for (int i = 0; i < D * B; i++) x[i] = in[i];
    for (int t = 0; t < B; t++) {
        rms_norm(want_res + t * D, x + t * D, NULL, D, 1e-5);
        rms_norm(want + t * D, want_res + t * D, w1, D, 1e-5);
    }
    check_floats("embed_rms_norm_q8", res, want_res, D * B, 1e-5);
    check_act64("embed_rms_norm_q8", q8, want, D * B);

    /* goes on with res from above */
    struct { void *in, *res, *w1, *w2, *q8, *out, *tap; uint32_t D, B; float eps1, eps2; }
        p = { in, res, w1, w2, q8, out, tap, D, B, 1e-8f, 1e-5f };
    for (int i = 0; i < D * B; i++) want_res[i] = res[i];
    run("post_norm_add_pre_norm_q8", 1, B, 256, &p, sizeof(p));
    for (int t = 0; t < B; t++) {
        rms_norm(want + t * D, x + t * D, w1, D, 1e-8);
        for (int i = t * D; i < (t + 1) * D; i++) want_res[i] += want[i];
        rms_norm(want + t * D, want_res + t * D, w2, D, 1e-5);
    }
    check_floats("post_norm_add_pre_norm_q8", res, want_res, D * B, 1e-5);
    check_floats("  copy of the residual", tap, want_res, D * B, 1e-5);
    check_floats("  output as floats", out, want, D * B, 1e-5);
    check_act64("  output as 8 bits", q8, want, D * B);

    drm_rt_free(&rt, in); drm_rt_free(&rt, w1); drm_rt_free(&rt, w2); drm_rt_free(&rt, res);
    drm_rt_free(&rt, out); drm_rt_free(&rt, tap); drm_rt_free(&rt, q8);
    free(x); free(want_res); free(want);
}

/* Normalize one head of 128 values, and rotate its pairs by the position */
static void norm_rope(double *out, const float *in, const float *w, int rope, uint32_t pos) {
    double x[128];
    for (int i = 0; i < 128; i++) x[i] = in[i];
    rms_norm(out, x, w, 128, 1e-5);
    for (int i = 0; i < 128 && rope; i += 2) {
        double a = pos * pow(500000.0, -i / 128.0), c = cos(a), s = sin(a), u = out[i], v = out[i + 1];
        out[i] = u * c - v * s;
        out[i + 1] = u * s + v * c;
    }
}

static double half_to_double(uint16_t h) { /* normal numbers only */
    return ldexp(1024 + (h & 1023), ((h >> 10) & 31) - 25);
}

/* Checks 128 stored values: 8 bits each, one 16-bit scale per 32. Rounding the scale to 16 bits
 * adds up to 0.06 steps. */
static double kv_error(const uint8_t *layer, size_t data, size_t scales, size_t row, const double *want) {
    double mx = 0;
    for (int g = 0; g < 4; g++) {
        uint16_t h = ((const uint16_t *)(layer + scales))[row * 4 + g];
        double e = q8_error((const int8_t *)layer + data + row * 128 + g * 32, half_to_double(h), want + g * 32, 32, 0.58);
        if (!(e <= mx)) mx = e;
    }
    return mx;
}

enum { PAGE_LAYER = 1114112, RING_LAYER = 2228224 }; /* bytes per layer, as in kernels/common.cl */

/* Writes three tokens in the second layer, across the end of the ring (swa) or of a page */
static void test_keys_values(int swa) {
    float *Q = gpu_random(B * 32 * 128, 0, 2), *K = gpu_random(B * 2 * 128, 0, 2), *V = gpu_random(B * 2 * 128, 0, 2);
    float *wq = gpu_random(128, 1, 0.5f), *wk = gpu_random(128, 1, 0.5f);
    uint8_t *ring = gpu_alloc(2 * RING_LAYER), *page[2] = { gpu_alloc(2 * PAGE_LAYER), gpu_alloc(2 * PAGE_LAYER) };
    uint64_t *pages = gpu_alloc(2 * sizeof(uint64_t));
    double *want = malloc(B * 32 * 128 * 8), k[128], v[128], err = 0;
    uint32_t pos0 = swa ? 4095 : 2047;
    pages[0] = (uint64_t)(uintptr_t)page[0]; pages[1] = (uint64_t)(uintptr_t)page[1];
    for (int h = 0; h < B * 32; h++) norm_rope(want + h * 128, Q + h * 128, wq, swa, pos0 + (uint32_t)h / 32);

    struct { void *Q, *K, *V, *wq, *wk, *pages, *ring; uint32_t layer, swa, pos0, B; float eps, base; }
        a = { Q, K, V, wq, wk, pages, ring, 1, (uint32_t)swa, pos0, B, 1e-5f, 500000.0f };
    run("qk_norm_rope_kv_q8", 34, B, 64, &a, sizeof(a));

    for (uint32_t i = 0; i < B * 2; i++) {
        uint32_t pos = pos0 + i / 2;
        size_t row = (pos & (swa ? 4095 : 2047)) * 2 + i % 2;
        const uint8_t *layer = swa ? ring + RING_LAYER : page[pos >> 11] + PAGE_LAYER;
        norm_rope(k, K + i * 128, wk, swa, pos);
        for (int j = 0; j < 128; j++) v[j] = V[i * 128 + j];
        double e1 = swa ? kv_error(layer, 0, 2097152, row, k) : kv_error(layer, 0, 1048576, row, k);
        double e2 = swa ? kv_error(layer, 1048576, 2162688, row, v) : kv_error(layer, 524288, 1081344, row, v);
        if (!(e1 <= err)) err = e1;
        if (!(e2 <= err)) err = e2;
    }
    /* the kernel works out the angle of the rotation with 32-bit floats: near 4096 they are 5e-4 apart */
    check_floats(swa ? "qk_norm_rope_kv_q8, ring" : "qk_norm_rope_kv_q8, pages", Q, want, B * 32 * 128, swa ? 2e-3 : 1e-5);
    report("  stored keys and values", err, 0.58, "error in 8-bit steps");

    drm_rt_free(&rt, Q); drm_rt_free(&rt, K); drm_rt_free(&rt, V); drm_rt_free(&rt, wq); drm_rt_free(&rt, wk);
    drm_rt_free(&rt, ring); drm_rt_free(&rt, page[0]); drm_rt_free(&rt, page[1]); drm_rt_free(&rt, pages);
    free(want);
}

/* Stored keys and values with made-up contents. One key in 32 resembles all queries of its head and
 * gets most of the weight. So do the keys next to the borders: a kernel that reads one key too many
 * or too few gives a clearly different result. */
enum { PAGES = 5 };
typedef struct { uint8_t *ring, *page[PAGES]; uint64_t *pages; float like[2][128]; } kv_store;

static uint8_t *kv_rows(const kv_store *s, int swa, uint32_t pos, size_t *k_scale, size_t *v_data, size_t *v_scale) {
    *k_scale = swa ? 2097152 : 1048576; *v_data = swa ? 1048576 : 524288; *v_scale = swa ? 2162688 : 1081344;
    return swa ? s->ring + RING_LAYER : s->page[pos / 2048] + PAGE_LAYER; /* the second layer */
}

static void fill_kv(kv_store *s, int swa, uint32_t pos, int important) {
    size_t ks, vd, vs;
    uint8_t *layer = kv_rows(s, swa, pos, &ks, &vd, &vs);
    for (uint32_t h = 0; h < 2; h++) {
        size_t row = (pos % (swa ? 4096 : 2048)) * 2 + h;
        for (int i = 0; i < 128; i++) {
            float k = (important ? 0.5f * s->like[h][i] : 0) + rnd();
            ((int8_t *)layer)[row * 128 + i] = (int8_t)(k * 40);
            ((int8_t *)layer)[vd + row * 128 + i] = (int8_t)(rnd() * 127);
        }
        for (int g = 0; g < 4; g++) { /* scales from 2^-6 to 2^-5 */
            ((uint16_t *)(layer + ks))[row * 4 + g] = (uint16_t)(0x2400 + (int)((rnd() + 1) * 511));
            ((uint16_t *)(layer + vs))[row * 4 + g] = (uint16_t)(0x2400 + (int)((rnd() + 1) * 511));
        }
    }
}

/* The kernels for several tokens first round each head of a query to 8 bits */
static void round_query(float *q) {
    float big = 0;
    for (int i = 0; i < 128; i++) big = fmaxf(big, fabsf(q[i]));
    for (int i = 0; i < 128; i++) q[i] = roundf(q[i] * (127 / big)) * big / 127;
}

/* What one head of one token should give */
static void attention_cpu(double *out, const kv_store *s, int swa, uint32_t pos, uint32_t h, const float *q, const float *gate) {
    double best = -INFINITY, total = 0, sum[128] = { 0 };
    for (uint32_t p = swa && pos >= 2047 ? pos - 2047 : 0; p <= pos; p++) {
        size_t ks, vd, vs, row = (p % (swa ? 4096 : 2048)) * 2 + h / 16;
        const uint8_t *layer = kv_rows(s, swa, p, &ks, &vd, &vs);
        const int8_t *k = (const int8_t *)layer + row * 128, *v = (const int8_t *)layer + vd + row * 128;
        double score = 0;
        for (int g = 0; g < 4; g++) {
            double part = 0;
            for (int i = g * 32; i < g * 32 + 32; i++) part += (double)q[i] * k[i];
            score += part * half_to_double(((const uint16_t *)(layer + ks))[row * 4 + g]);
        }
        score /= sqrt(128);
        if (score > best) {
            double down = exp(best - score);
            total *= down;
            for (int i = 0; i < 128; i++) sum[i] *= down;
            best = score;
        }
        double w = exp(score - best);
        total += w;
        for (int i = 0; i < 128; i++) sum[i] += w * v[i] * half_to_double(((const uint16_t *)(layer + vs))[row * 4 + i / 32]);
    }
    for (int i = 0; i < 128; i++) out[i] = sum[i] / total / (1 + exp(-(double)gate[i]));
}

/* The kernels for `tokens` tokens from position pos0 on */
static void test_attention(int swa, uint32_t pos0, uint32_t tokens) {
    size_t heads = (size_t)tokens * 32;
    kv_store s = { .ring = gpu_alloc(2 * RING_LAYER), .pages = gpu_alloc(PAGES * sizeof(uint64_t)) };
    for (int i = 0; i < 256; i++) s.like[i / 128][i % 128] = 1.5f * rnd();
    for (int p = 0; p < PAGES; p++) s.pages[p] = (uint64_t)(uintptr_t)(s.page[p] = gpu_alloc(2 * PAGE_LAYER));
    uint32_t end = pos0 + tokens, rows = swa ? 4096 : PAGES * 2048;
    for (uint32_t p = 0; p < rows; p++) fill_kv(&s, swa, p, rnd() > 0.94f || p % 2048 == 0 || p % 2048 == 2047);
    for (uint32_t p = pos0; p <= end && p < (swa ? UINT32_MAX : rows); p++) {
        fill_kv(&s, swa, p, 1);
        if (swa && p >= 2048) fill_kv(&s, swa, p - 2048, 1); /* the last one outside the window of p */
    }

    float *Q = gpu_random(heads * 128, 0, 1), *gate = gpu_random(heads * 128, 0, 4);
    for (size_t i = 0; i < heads * 128; i++) Q[i] += s.like[i / 2048 % 2][i % 128];
    act64 *out = gpu_alloc((heads + 32) * 2 * sizeof(act64));
    double *want = malloc(heads * 128 * sizeof(double));
    uint32_t keys = swa && end > 2048 ? 2048 : end, splits = (keys + 255) / 256;
    int many = tokens > 16, few = tokens > 1 && !many && keys > 256;
    #pragma omp parallel for
    for (size_t h = 0; h < heads; h++) {
        float q[128];
        memcpy(q, Q + h * 128, sizeof(q));
        if (many || few) round_query(q);
        attention_cpu(want + h * 128, &s, swa, pos0 + (uint32_t)h / 32, h % 32, q, gate + h * 128);
    }

    const char *kind = swa ? "swa" : "global";
    void *kv = swa ? (void *)s.ring : (void *)s.pages;
    char name[64], label[96];
    if (many || keys <= 256) {
        snprintf(name, sizeof(name), many ? "flash_attn_%s_prefill_wmma_q8" : "flash_attn_%s_gated_q8", kind);
        struct { void *Q, *gate, *kv, *out; uint32_t layer, pos0, B; } a = { Q, gate, kv, out, 1, pos0, tokens };
        if (many) run(name, 2, (tokens + 7) / 8, 256, &a, sizeof(a));
        else run(name, 8, tokens, 128, &a, sizeof(a));
    } else {
        if (splits < 4) splits = 4;
        if (splits > 32) splits = 32;
        size_t parts = heads * splits;
        float *sums = gpu_alloc(parts * 128 * sizeof(float)), *weights = gpu_alloc(parts * 2 * sizeof(float));
        memset(sums, 0xFF, parts * 128 * sizeof(float)); /* NaN: parts without keys must not count */
        memset(weights, 0xFF, parts * 2 * sizeof(float));
        snprintf(name, sizeof(name), few ? "flash_attn_%s_splitk_b8" : "flash_attn_%s_splitk", kind);
        struct { void *Q, *kv, *sums, *weights; uint32_t layer, pos0, B, splits; } a = { Q, kv, sums, weights, 1, pos0, tokens, splits };
        if (few) run3(name, 4, (tokens + 7) / 8, splits, 256, &a, sizeof(a));
        else run3(name, 8, tokens, splits, 128, &a, sizeof(a));
        struct { void *sums, *weights, *gate, *out; uint32_t B, splits; } r = { sums, weights, gate, out, tokens, splits };
        run("flash_attn_splitk_reduce_gated_q8", 32, tokens, 32, &r, sizeof(r));
        drm_rt_free(&rt, sums); drm_rt_free(&rt, weights);
    }
    snprintf(label, sizeof(label), "%s, %u at %u", name, tokens, pos0);
    /* the matrix instruction takes the weights and values as 16-bit floats */
    check_act64_limit(label, out, want, heads * 128, many ? 0.6 : 0.51);
    check_untouched((const float *)(out + heads * 2), 64 * sizeof(act64) / sizeof(float));

    drm_rt_free(&rt, s.ring); drm_rt_free(&rt, s.pages); drm_rt_free(&rt, Q); drm_rt_free(&rt, gate); drm_rt_free(&rt, out);
    for (int p = 0; p < PAGES; p++) drm_rt_free(&rt, s.page[p]);
    free(want);
}

/* Start, first length with parts, the window of 2048, the end of the ring and of a page, and more
 * than 32 parts of 256 keys */
static void test_attentions(void) {
    static const struct { uint32_t pos0, tokens; } cases[] = {
        { 0, 1 }, { 0, 16 }, { 253, 3 }, { 256, 1 }, { 2046, 1 }, { 2047, 1 }, { 2048, 1 }, { 4094, 1 },
        { 4095, 1 }, { 4096, 1 }, { 6144, 1 }, { 8300, 1 },
        { 256, 2 }, { 2040, 16 }, { 4090, 9 }, { 8300, 8 }, { 0, 17 }, { 2040, 20 }, { 3990, 256 }, { 8300, 17 } };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        test_attention(1, cases[i].pos0, cases[i].tokens);
        test_attention(0, cases[i].pos0, cases[i].tokens);
    }
}

/* ffn: 1 if there is also a kernel for the feed-forward part, 2 if that one uses gate_thresh.
 * many: 1 if there are kernels for many tokens. */
static const struct { uint32_t type; const char *name; int ffn, many; } formats[] = {
    { MUSE_T_IQ2_XXS, "iq2xxs", 2, 1 }, { MUSE_T_IQ2_S, "iq2s", 2, 1 }, { MUSE_T_IQ3_XXS, "iq3xxs", 2, 1 },
    { MUSE_T_IQ3_S, "iq3s", 2, 1 }, { MUSE_T_Q4_K, "q4k", 1, 1 }, { MUSE_T_Q3_K, "q3k", 1, 0 },
    { MUSE_T_IQ2_XS, "iq2xs", 0, 0 }, { MUSE_T_Q2_K, "q2k", 0, 0 }, { MUSE_T_Q2_0, "q20", 0, 0 },
    { MUSE_T_IQ1_S, "iq1s", 0, 0 }, { MUSE_T_IQ1_M, "iq1m", 0, 0 }, { MUSE_T_IQ4_XS, "iq4xs", 0, 0 },
    { MUSE_T_Q8_0, "q80", 0, 0 } };

/* Any bits are valid weights, except in the 16-bit float scales: make those 2^-7 to 2^-5, + or - */
static void random_matrix(uint32_t type, uint8_t *w, size_t bytes) {
    for (size_t i = 0; i < bytes; i++) w[i] = (uint8_t)(int)(rnd() * 128);
    size_t block = muse_ggml_block_bytes(type);
    for (uint8_t *b = w; b < w + bytes; b += block) {
        if (type == MUSE_T_IQ1_M) { /* the scale is split over the top 4 bits of four numbers, lowest first */
            uint16_t *h = (uint16_t *)(b + 48);
            h[2] = (uint16_t)(h[2] & 0x7FFF);
            h[3] = (uint16_t)((h[3] & 0x8FFF) | 0x2000);
            continue;
        }
        uint16_t *h = (uint16_t *)(type == MUSE_T_Q3_K ? b + 108 : type == MUSE_T_Q2_K ? b + 80 : b);
        for (int i = 0; i < (type == MUSE_T_Q4_K || type == MUSE_T_Q2_K ? 2 : 1); i++) h[i] = (uint16_t)((h[i] & 0x87FF) + 0x2000);
    }
}

/* Row of a matrix times the inputs */
static double dot(const float *w, const act64 *x, uint32_t k) {
    double sum = 0;
    for (uint32_t g = 0; g < k / 64; g++) {
        double part = 0;
        for (int i = 0; i < 64; i++) part += (double)w[g * 64 + i] * x[g].q[i];
        sum += part * x[g].scale;
    }
    return sum;
}

static void random_inputs(act64 *x, size_t groups) {
    for (size_t g = 0; g < groups; g++) {
        x[g].scale = 0.01f * (1.5f + rnd());
        for (int i = 0; i < 64; i++) x[g].q[i] = (int8_t)(rnd() * 127);
    }
}

/* Inputs in the order of kernels/gemm_wmma256.cl. Every 256 values of a token have one scale. */
typedef struct { int8_t *q; float *scale; } wide_inputs;

static wide_inputs to_wide(const act64 *x, uint32_t K, uint32_t tokens) {
    wide_inputs w = { gpu_alloc(K * tokens), gpu_alloc(K / 256 * tokens * sizeof(float)) };
    for (uint32_t t = 0; t < tokens; t++) {
        for (uint32_t i = 0; i < K; i++) w.q[(i / 16 * tokens + t) * 16 + i % 16] = x[t * (K / 64) + i / 64].q[i % 64];
        for (uint32_t i = 0; i < K / 256; i++) w.scale[i * tokens + t] = x[t * (K / 64) + i * 4].scale;
    }
    return w;
}

static void test_repack(void) {
    enum { TOKENS = 97 };
    act64 *X = gpu_alloc(TOKENS * (D / 64) * sizeof(act64));
    random_inputs(X, TOKENS * (D / 64));
    wide_inputs w = to_wide(X, D, TOKENS); /* only for the memory */
    memset(w.q, 0, D * TOKENS);
    memset(w.scale, 0, D / 256 * TOKENS * sizeof(float));
    struct { void *in, *q, *scale; uint32_t K, B; } a = { X, w.q, w.scale, D, TOKENS };
    run("repack_q8_64_to_256", (TOKENS + 31) / 32, D / 256, 32, &a, sizeof(a));
    double mx = 0;
    for (uint32_t t = 0; t < TOKENS; t++) {
        for (uint32_t i = 0; i < D; i++) {
            const act64 *x = X + t * (D / 64) + i / 256 * 4; /* the new scale is the largest of four */
            double scale = fmax(fmax(x[0].scale, x[1].scale), fmax(x[2].scale, x[3].scale));
            double e = fabs(w.q[(i / 16 * TOKENS + t) * 16 + i % 16] - x[i / 64 % 4].q[i % 64] * x[i / 64 % 4].scale / scale);
            if (w.scale[i / 256 * TOKENS + t] != (float)scale) e = INFINITY;
            if (!(e <= mx)) mx = e;
        }
    }
    report("repack_q8_64_to_256", mx, 0.51, "error in 8-bit steps");
    drm_rt_free(&rt, X); drm_rt_free(&rt, w.q); drm_rt_free(&rt, w.scale);
}

static void test_quant_f16(void) {
    enum { TOKENS = 97 };
    uint16_t *in = gpu_alloc(D * TOKENS * sizeof(uint16_t));
    for (int i = 0; i < D * TOKENS; i++) in[i] = (uint16_t)(0x3000 + (int)((rnd() + 1) * 0xBFF)) ^ (rnd() < 0 ? 0x8000 : 0);
    int8_t *q = gpu_alloc(D * TOKENS);
    float *scale = gpu_alloc(D / 256 * TOKENS * sizeof(float));
    struct { void *in, *q, *scale; uint32_t K, B; } a = { in, q, scale, D, TOKENS };
    run("quant_f16_to_q8_256", D / 256, TOKENS, 64, &a, sizeof(a));
    double mx = 0, want[256];
    int8_t got[256];
    for (int t = 0; t < TOKENS; t++) {
        for (int g = 0; g < D / 256; g++) {
            for (int i = 0; i < 256; i++) {
                want[i] = muse_fp16_to_f32(in[t * D + g * 256 + i]);
                got[i] = q[((g * 16 + i / 16) * TOKENS + t) * 16 + i % 16];
            }
            double e = q8_error(got, scale[g * TOKENS + t], want, 256, 0.51);
            if (!(e <= mx)) mx = e;
        }
    }
    report("quant_f16_to_q8_256", mx, 0.51, "error in 8-bit steps");
    drm_rt_free(&rt, in); drm_rt_free(&rt, q); drm_rt_free(&rt, scale);
}

/* The feed-forward part for 200 tokens. The first half of the rows is the gate, the second half up. */
static void test_ffn_wide(int f, const uint8_t *W, uint32_t N, uint32_t K, const act64 *X, const double *dots) {
    enum { TOKENS = 200 };
    uint32_t half = N / 2;
    uint16_t *Y = gpu_alloc((TOKENS + 1) * half * sizeof(uint16_t));
    wide_inputs x = to_wide(X, K, TOKENS);
    char name[64];
    snprintf(name, sizeof(name), "dense_wmma256_s256_ffn_gu_%s", formats[f].name);
    struct { const void *Wg, *Wu, *q, *scale; void *Y; uint32_t N, K, B; }
        a = { W, W + half * muse_ggml_row_bytes(formats[f].type, K), x.q, x.scale, Y, half, K, TOKENS };
    run(name, (half + 15) / 16, 1, 256, &a, sizeof(a));
    double mx = 0;
    for (uint32_t t = 0; t < TOKENS; t++) {
        double want[100], sq = 0;
        for (uint32_t r = 0; r < half; r++) {
            double gate = dots[t * N + r];
            want[r] = gate / (1 + exp(-gate)) * dots[t * N + half + r];
            want[r] = fmax(-65504, fmin(65504, want[r]));
            sq += want[r] * want[r];
        }
        for (uint32_t r = 0; r < half; r++) {
            double e = fabs(muse_fp16_to_f32(Y[t * half + r]) - want[r]) / (fabs(want[r]) + 0.01 * sqrt(sq / half));
            if (!(e <= mx)) mx = e;
        }
    }
    report(name, mx, 6e-4, "error / value"); /* rounding to 16 bits: up to 4.9e-4 */
    for (uint32_t r = 0; r < half; r++) if (Y[TOKENS * half + r]) { report("  behind the output", 1, 0, "changed"); break; }
    drm_rt_free(&rt, Y); drm_rt_free(&rt, x.q); drm_rt_free(&rt, x.scale);
}

/* The kernels for many tokens, on the first rows of a matrix. The last groups of rows and of tokens
 * are not full. */
static void test_many(int f, const uint8_t *W, uint32_t N, uint32_t K, int wide) {
    static const struct { const char *kernel; uint32_t tokens, rows; int wide; } sizes[] = {
        { "dense_check_b8_%s", 2, 128, 0 }, { "dense_check_b8_%s", 8, 128, 0 },
        { "dense_check_b16_%s", 9, 64, 0 }, { "dense_check_b16_%s", 16, 64, 0 },
        { "dense_gemv_b8_%s", 2, 8, 0 }, { "dense_gemv_b8_%s", 6, 8, 0 }, { "dense_wmma_v8_%s", 7, 32, 0 },
        { "dense_wmma_v16_%s", 9, 32, 0 }, { "dense_wmma_v16_%s", 16, 32, 0 },
        { "dense_wmma128_%s", 17, 64, 0 }, { "dense_wmma128_%s", 96, 64, 0 },
        { "dense_wmma256_s256_%s", 97, 32, 1 }, { "dense_wmma256_s256_%s", 256, 32, 1 } };
    const uint32_t MAXB = wide ? 256 : 96;
    size_t row = muse_ggml_row_bytes(formats[f].type, K), extra = N;
    if (N > 100) N = 100;
    act64 *X = gpu_alloc(MAXB * (K / 64) * sizeof(act64));
    float *Y = gpu_alloc((MAXB * N + extra) * sizeof(float));
    double *want = malloc(MAXB * N * sizeof(double));
    random_inputs(X, MAXB * (K / 64));
    for (uint32_t g = 0; wide && g < MAXB * (K / 64); g++) {
        if (g % 4) X[g].scale = X[g - 1].scale;
        else if (g < K / 64) X[g].scale *= 100; /* token 0 gives large results */
    }
    #pragma omp parallel for
    for (uint32_t r = 0; r < N; r++) {
        float *w = malloc(K * sizeof(float));
        muse_dequant_row(formats[f].type, W + r * row, w, K);
        for (uint32_t t = 0; t < MAXB; t++) want[t * N + r] = dot(w, X + t * (K / 64), K);
        free(w);
    }
    for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++) {
        int check = strstr(sizes[s].kernel, "check") != NULL; /* not for Q4_K, which has its own kernels */
        if (sizes[s].wide != wide || (sizes[s].tokens <= 16 && check == (formats[f].type == MUSE_T_Q4_K))) continue;
        uint32_t tokens = sizes[s].tokens, groups = (N + sizes[s].rows - 1) / sizes[s].rows;
        char name[64], label[80];
        snprintf(name, sizeof(name), sizes[s].kernel, formats[f].name);
        snprintf(label, sizeof(label), "%s, %u tokens", name, tokens);
        memset(Y, 0, (MAXB * N + extra) * sizeof(float));
        if (wide) {
            wide_inputs x = to_wide(X, K, tokens);
            struct { const void *W, *q, *scale; void *Y; uint32_t N, K, B; } a = { W, x.q, x.scale, Y, N, K, tokens };
            run(name, groups, 1, 256, &a, sizeof(a));
            drm_rt_free(&rt, x.q); drm_rt_free(&rt, x.scale);
        } else {
            struct { const void *W, *X; void *Y; uint32_t N, K, B; } a = { W, X, Y, N, K, tokens };
            run(name, groups, 1, 256, &a, sizeof(a));
        }
        double mx = 0;
        for (uint32_t t = 0; t < tokens; t++) {
            double e = floats_error(Y + t * N, want + t * N, N);
            if (!(e <= mx)) mx = e;
        }
        report(label, mx, 1e-4, "error / rms");
        check_untouched(Y + tokens * N, extra);
    }
    if (wide && formats[f].ffn == 2) test_ffn_wide(f, W, N, K, X, want);
    drm_rt_free(&rt, X); drm_rt_free(&rt, Y);
    free(want);
}

static int by_size(const void *a, const void *b) {
    float x = *(const float *)a, y = *(const float *)b;
    return (x < y) - (x > y);
}

static void test_half(void) {
    int wrong = 0;
    for (uint32_t h = 0; h < 0x7C00; h++) { /* every 16-bit float, and numbers next to it */
        float x = muse_fp16_to_f32((uint16_t)h);
        wrong += muse_f32_to_fp16(x) != h || muse_f32_to_fp16(x * 0.9999999f) != h || muse_f32_to_fp16(-x) != (h | 0x8000);
    }
    report("16-bit floats on the CPU", wrong, 0, "wrong");
}

/* The output layer with a made-up matrix: the file with 1 bit per weight and the three kernels */
static void test_output_layer(uint32_t N, uint32_t K) {
    enum { TOKENS = 9, BEST = 192, MAX_BEST = BEST + 64 };
    size_t row = muse_ggml_row_bytes(MUSE_T_IQ3_S, K);
    uint8_t *W = gpu_alloc(N * row);
    random_matrix(MUSE_T_IQ3_S, W, N * row);

    /* a file with only this matrix, and what muse_gguf_open would say about it */
    char path[] = "build/test_XXXXXX", copy[64];
    muse_gguf_tensor t = { .name = "output.weight", .type = MUSE_T_IQ3_S, .ndims = 2, .dims = { K, N }, .nbytes = N * row };
    muse_gguf file = { .fd = mkstemp(path), .n_vocab = N, .n_embd = K, .n_tensors = 1, .tensors = &t };
    snprintf(copy, sizeof(copy), "%s.q1f", path);
    uint64_t bytes = 0;
    muse_blk_q1f *W1 = NULL;
    FILE *in = NULL;
    if (file.fd >= 0 && write(file.fd, W, N * row) == (ssize_t)(N * row) && muse_build_q1f_file(&file, copy) == 0 &&
        muse_q1f_valid(&file, copy, &bytes) && bytes == (uint64_t)N * (K / 256) * sizeof(muse_blk_q1f)) in = fopen(copy, "rb");
    if (in) {
        W1 = gpu_alloc(bytes);
        if (fseek(in, sizeof(muse_q1f_header), SEEK_SET) != 0 || fread(W1, 1, bytes, in) != bytes) bytes = 0;
        fclose(in);
    }
    file.n_vocab = t.dims[1] = N - 1; /* the copy belongs to another matrix now */
    int ok = in && bytes && !muse_q1f_valid(&file, copy, NULL);
    if (file.fd >= 0) { close(file.fd); unlink(path); unlink(copy); }
    report("file with 1 bit per weight", !ok, 0, "failed");
    if (!ok) { drm_rt_free(&rt, W); if (W1) drm_rt_free(&rt, W1); return; }

    act64 *X = gpu_alloc(TOKENS * (K / 64) * sizeof(act64));
    random_inputs(X, TOKENS * (K / 64));
    for (uint32_t g = 0; g < TOKENS * (K / 64); g++) {
        int sum = 0;
        for (int i = 0; i < 64; i++) sum += X[g].q[i];
        X[g].sum_x = (float)sum * X[g].scale;
    }
    float *H = gpu_random(TOKENS * K, 0, 1);
    double *rough = malloc((size_t)N * TOKENS * sizeof(double)), *exact = malloc((size_t)N * TOKENS * sizeof(double));
    #pragma omp parallel for
    for (uint32_t r = 0; r < N; r++) {
        float w[8192];
        muse_dequant_row(MUSE_T_IQ3_S, W + r * row, w, K);
        for (uint32_t b = 0; b < TOKENS; b++) {
            double sum = 0;
            for (uint32_t i = 0; i < K; i++) sum += (double)w[i] * H[b * K + i];
            exact[(size_t)b * N + r] = sum;
        }
        for (uint32_t g = 0; g < K; g += 64) { /* all 64 weights get their mean size */
            double size = 0;
            for (int i = 0; i < 64; i++) size += fabs(w[g + i]) / 64;
            for (int i = 0; i < 64; i++) w[g + i] = (float)(w[g + i] >= 0 ? size : -size);
        }
        for (uint32_t b = 0; b < TOKENS; b++) rough[(size_t)b * N + r] = dot(w, X + b * (K / 64), K);
    }

    /* 1. rough values: all of the first 4096 tokens, then the best of every 32 */
    uint32_t groups = (N + 255) / 256, M = 4096 + (groups - 16) * 8;
    float *value = gpu_alloc((TOKENS + 1) * M * sizeof(float));
    uint32_t *id = gpu_alloc(TOKENS * M * sizeof(uint32_t));
    struct { void *W, *X, *value, *id; uint32_t N, K, B; } a = { W1, X, value, id, N, K, TOKENS };
    run("lm_head_q1f_top", groups, 1, 256, &a, sizeof(a));
    double mx = 0;
    for (uint32_t b = 0; b < TOKENS; b++) {
        const double *want = rough + (size_t)b * N;
        double sq = 0;
        for (uint32_t r = 0; r < N; r++) sq += want[r] * want[r];
        double rms = sqrt(sq / N);
        for (uint32_t i = 0; i < M; i++) {
            uint32_t got = id[b * M + i], first = i, count = 1;
            if (i >= 4096) { first = 4096 + (i - 4096) / 8 * 256 + i % 8; count = 32; }
            double best = -INFINITY;
            for (uint32_t r = first; r < first + count * 8 && r < N; r += 8) best = fmax(best, want[r]);
            int in_place = got >= first && got < first + count * 8 && (got - first) % 8 == 0 && got < N;
            double e = in_place ? fmax(fabs(value[b * M + i] - want[got]), fabs(want[got] - best)) / rms : INFINITY;
            if (!(e <= mx)) mx = e;
        }
    }
    report("lm_head_q1f_top", mx, 3e-3, "error / rms"); /* the mean sizes are 16-bit floats */
    check_untouched(value + TOKENS * M, M);

    /* 2. the best of these */
    uint32_t *best = gpu_alloc(TOKENS * 512 * sizeof(uint32_t)), *count = gpu_alloc(TOKENS * sizeof(uint32_t));
    struct { void *value, *id, *best, *count; uint32_t M, B, target; } s = { value, id, best, count, M, TOKENS, BEST };
    run("lm_select_top_pairs", 1, TOKENS, 256, &s, sizeof(s));
    int missing = 0;
    float *sorted = malloc(M * sizeof(float));
    for (uint32_t b = 0; b < TOKENS; b++) {
        memcpy(sorted, value + b * M, M * sizeof(float));
        qsort(sorted, M, sizeof(float), by_size);
        if (count[b] < BEST || count[b] > MAX_BEST) { missing++; continue; }
        for (uint32_t i = 0; i < M; i++) {
            int times = 0;
            for (uint32_t c = 0; c < count[b]; c++) times += best[b * 512 + c] == id[b * M + i];
            if (times > 1 || (times == 0 && value[b * M + i] >= sorted[BEST - 1])) missing++;
        }
    }
    report("lm_select_top_pairs", missing, 0, "missing or twice");

    /* 3. their exact values, and those of the control tokens and of one more token */
    int32_t *more = gpu_alloc(TOKENS * sizeof(int32_t));
    for (uint32_t b = 0; b < TOKENS; b++) more[b] = b == 0 ? -1 : b == 1 ? (int32_t)N : (int32_t)(N - b);
    uint32_t *out_id = gpu_alloc(TOKENS * 512 * sizeof(uint32_t)), *out_count = gpu_alloc(TOKENS * sizeof(uint32_t));
    float *out = gpu_alloc(TOKENS * 512 * sizeof(float));
    struct { void *W, *H, *best, *count, *more, *out_id, *out, *out_count; uint32_t N, K, B, max; }
        e = { W, H, best, count, more, out_id, out, out_count, N, K, TOKENS, MAX_BEST };
    run("lm_head_stage2_iq3s", (MAX_BEST + 33 + 7) / 8, TOKENS, 256, &e, sizeof(e));
    float got[512];
    double want[512], worst = 0;
    for (uint32_t b = 0; b < TOKENS; b++) {
        uint32_t control = N > 200000 ? 32 : 0, n = count[b] + control + (b > 1);
        int same = out_count[b] == n && n <= 512;
        for (uint32_t i = 0; i < n && same; i++) {
            uint32_t r = i < count[b] ? best[b * 512 + i] : i < count[b] + control ? 200000 + i - count[b] : (uint32_t)more[b];
            same = out_id[b * 512 + i] == r;
            got[i] = out[b * 512 + i];
            want[i] = exact[(size_t)b * N + r];
        }
        double err = same ? floats_error(got, want, n) : INFINITY;
        if (!(err <= worst)) worst = err;
    }
    report("lm_head_stage2_iq3s", worst, 1e-5, "error / rms");

    drm_rt_free(&rt, W); drm_rt_free(&rt, W1); drm_rt_free(&rt, X); drm_rt_free(&rt, H); drm_rt_free(&rt, value);
    drm_rt_free(&rt, id); drm_rt_free(&rt, best); drm_rt_free(&rt, count); drm_rt_free(&rt, more);
    drm_rt_free(&rt, out_id); drm_rt_free(&rt, out_count); drm_rt_free(&rt, out);
    free(rough); free(exact); free(sorted);
}

static void test_matrix(int f, muse_gguf *model) {
    uint32_t type = formats[f].type, N = 1000, K = 6656;
    const muse_gguf_tensor *t = NULL;
    for (uint32_t i = 0; model && i < model->n_tensors; i++) {
        const muse_gguf_tensor *c = &model->tensors[i];
        if (c->type == type && strncmp(c->name, "blk.", 4) == 0 && (!t || c->nbytes > t->nbytes)) t = c;
    }
    if (model && !t) { printf("%-41s not in this file\n", formats[f].name); return; }
    if (t) { K = (uint32_t)t->dims[0]; if (t->dims[1] < N) N = (uint32_t)t->dims[1]; }

    size_t row = muse_ggml_row_bytes(type, K);
    uint8_t *W = gpu_alloc(N * row);
    if (t) {
        uint8_t *all = malloc(t->nbytes);
        if (!all || muse_gguf_read_tensor(model, t, all) != 0) { fprintf(stderr, "cannot read %s\n", t->name); exit(1); }
        memcpy(W, all, N * row);
        free(all);
    } else {
        random_matrix(type, W, N * row);
    }
    act64 *X = gpu_alloc(K / 64 * sizeof(act64)), *Yq = gpu_alloc((N / 2 + 63) / 64 * sizeof(act64));
    random_inputs(X, K / 64);
    float *Y = gpu_alloc(N * sizeof(float)), *tmp = malloc(K * sizeof(float));
    double *want = malloc(N * sizeof(double));
    for (uint32_t i = 0; i < N; i++) {
        muse_dequant_row(type, W + i * row, tmp, K);
        want[i] = dot(tmp, X, K);
    }

    char name[64];
    snprintf(name, sizeof(name), "dense_gemv_%s", formats[f].name);
    struct { void *W, *X, *Y; uint32_t N, K; float thresh; } a = { W, X, Y, N, K, 0 };
    run(name, (N + 7) / 8, 1, 256, &a, sizeof(a));
    check_floats(name, Y, want, N, 1e-4);

    /* the first half of the rows as gate, the second half as up. The last group is not full. */
    uint32_t half = N / 2, groups = (half + 63) / 64;
    double *mid = calloc(groups * 64, sizeof(double));
    for (int skip = 0; skip < formats[f].ffn; skip++) {
        float thresh = skip ? 0.1f : 0;
        for (uint32_t i = 0; i < half; i++) {
            double gate = want[i] / (1 + exp(-want[i]));
            mid[i] = fabs(gate) >= thresh ? gate * want[half + i] : 0;
        }
        snprintf(name, sizeof(name), "ffn_gu_silu_q8_%s", formats[f].name);
        struct { void *gate, *up, *X, *Y; uint32_t N, K; float thresh; } b = { W, W + half * row, X, Yq, half, K, thresh };
        run(name, groups, 1, 256, &b, sizeof(b));
        check_act64(skip ? "  skipping small gates" : name, Yq, mid, groups * 64);
    }
    for (int wide = 0; wide < 2 && formats[f].many; wide++) test_many(f, W, N, K, wide);
    drm_rt_free(&rt, W); drm_rt_free(&rt, X); drm_rt_free(&rt, Y); drm_rt_free(&rt, Yq);
    free(tmp); free(want); free(mid);
}

int main(int argc, char **argv) {
    const char *hsaco = "build/muse_kernels.hsaco", *path = NULL;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--hsaco")) hsaco = argv[i + 1];
        else if (!strcmp(argv[i], "--model")) path = argv[i + 1];
    }
    muse_gguf model;
    if (path && muse_gguf_open(&model, path) != 0) return 1;
    if (drm_rt_init(&rt) != 0 || drm_rt_load_hsaco(&rt, hsaco) <= 0) {
        fprintf(stderr, "no graphics device or kernels\n");
        return 1;
    }
    test_quant();
    test_norms();
    test_keys_values(1);
    test_keys_values(0);
    test_attentions();
    test_repack();
    test_quant_f16();
    for (size_t f = 0; f < sizeof(formats) / sizeof(formats[0]); f++) test_matrix((int)f, path ? &model : NULL);
    test_half();
    test_output_layer(202048, 512); /* all tokens of the model, but shorter rows */
    test_output_layer(5000, 6656);
    if (path) muse_gguf_close(&model);
    drm_rt_shutdown(&rt);
    if (bad) printf("%d WRONG\n", bad);
    else     printf("all correct\n");
    return bad != 0;
}
