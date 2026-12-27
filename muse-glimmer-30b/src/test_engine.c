/* Tests the engine with a small made-up model, which it writes to build/ first.
 *   test_engine [--hsaco kernels.hsaco] */
#include "muse_engine_int.h"
#include "test_common.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static const char *hsaco = "build/muse_kernels.hsaco", *model_path = "build/test_model.gguf", *q1f_path = "build/test_model.gguf.q1f";

/* ---------------- The made-up model ---------------- */

enum { LAYERS = 4, WIDTH = 512, FF = 768, VOCAB = 5120, TENSORS = 3 + LAYERS * 14 };

typedef struct { char name[64]; uint32_t type, N, K; uint8_t *data; } made_tensor;
typedef struct { uint32_t vocab, width; uint8_t window[LAYERS]; made_tensor t[TENSORS]; } made_model;

static made_tensor *made_find(made_model *m, const char *name) {
    for (int i = 0; i < TENSORS; i++) if (!strcmp(m->t[i].name, name)) return &m->t[i];
    fprintf(stderr, "no tensor %s\n", name);
    exit(1);
}

static void made_fill(made_tensor *t) {
    size_t bytes = (size_t)t->N * muse_ggml_row_bytes(t->type, t->K);
    t->data = realloc(t->data, bytes);
    if (t->type == MUSE_T_F32) for (uint32_t i = 0; i < t->K; i++) ((float *)t->data)[i] = 1 + 0.5f * rnd();
    else random_matrix(t->type, t->data, bytes);
}

static void made_add(made_model *m, int *n, int layer, const char *name, uint32_t type, uint32_t N, uint32_t K) {
    made_tensor *t = &m->t[(*n)++];
    *t = (made_tensor){ .type = type, .N = N, .K = K };
    if (layer < 0) snprintf(t->name, sizeof(t->name), "%s.weight", name);
    else snprintf(t->name, sizeof(t->name), "blk.%d.%s.weight", layer, name);
    made_fill(t);
}

/* Four layers with the real attention sizes, but narrow. The formats differ from layer to layer. */
static made_model *make_model(void) {
    static const uint32_t types[] = { MUSE_T_IQ2_XXS, MUSE_T_IQ3_S, MUSE_T_Q4_K, MUSE_T_IQ2_S, MUSE_T_IQ3_XXS };
    made_model *m = calloc(1, sizeof(*m));
    int n = 0, f = 0;
    m->vocab = VOCAB;
    m->width = WIDTH;
    made_add(m, &n, -1, "token_embd", MUSE_T_Q3_K, VOCAB, WIDTH);
    made_add(m, &n, -1, "output", MUSE_T_IQ3_S, VOCAB, WIDTH);
    made_add(m, &n, -1, "output_norm", MUSE_T_F32, 1, WIDTH);
    for (int l = 0; l < LAYERS; l++) {
        m->window[l] = l == 0 || l == 3;
        const struct { const char *name; uint32_t N, K; } mats[] = {
            { "attn_q", 4096, WIDTH }, { "attn_k", 256, WIDTH }, { "attn_v", 256, WIDTH }, { "attn_gate", 4096, WIDTH },
            { "attn_output", WIDTH, 4096 }, { "ffn_down", WIDTH, FF }, { "ffn_gate", FF, WIDTH }, { "ffn_up", FF, WIDTH } };
        for (int i = 0; i < 8; i++) { /* gate and up have the same format, as in the real model */
            made_add(m, &n, l, mats[i].name, types[f % 5], mats[i].N, mats[i].K);
            if (i != 6) f++;
        }
        const char *norms[] = { "attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm", "attn_q_norm", "attn_k_norm" };
        for (int i = 0; i < 6; i++) made_add(m, &n, l, norms[i], MUSE_T_F32, 1, i < 4 ? WIDTH : 128);
    }
    return m;
}

static void free_model(made_model *m) {
    for (int i = 0; i < TENSORS; i++) free(m->t[i].data);
    free(m);
}

static void put(FILE *f, const void *p, size_t n) { if (fwrite(p, 1, n, f) != n) { perror("write"); exit(1); } }
static void put32(FILE *f, uint32_t v) { put(f, &v, 4); }
static void put64(FILE *f, uint64_t v) { put(f, &v, 8); }
static void put_text(FILE *f, const char *s) { put64(f, strlen(s)); put(f, s, strlen(s)); }
static void put_number(FILE *f, const char *key, uint32_t v) { put_text(f, key); put32(f, 4); put32(f, v); }
static void put_padding(FILE *f) { while (ftell(f) % 32) put(f, "", 1); }

/* Writes the model as a GGUF file, without its last `cut` bytes */
static void write_model(const made_model *m, size_t cut) {
    FILE *f = fopen(model_path, "wb");
    if (!f) { perror(model_path); exit(1); }
    put(f, "GGUF", 4); put32(f, 3); put64(f, TENSORS); put64(f, 6);
    put_text(f, "general.architecture"); put32(f, 8); put_text(f, "muse-glimmer");
    put_number(f, "muse-glimmer.block_count", LAYERS);
    put_number(f, "muse-glimmer.embedding_length", m->width);
    put_number(f, "muse-glimmer.feed_forward_length", FF);
    put_text(f, "muse-glimmer.attention.sliding_window_pattern"); put32(f, 9); put32(f, 7); put64(f, LAYERS);
    put(f, m->window, LAYERS);
    put_text(f, "tokenizer.ggml.tokens"); put32(f, 9); put32(f, 8); put64(f, m->vocab);
    for (uint32_t i = 0; i < m->vocab; i++) put64(f, 0); /* empty names */
    uint64_t offset = 0;
    for (int i = 0; i < TENSORS; i++) {
        const made_tensor *t = &m->t[i];
        put_text(f, t->name); put32(f, 4); put64(f, t->K); put64(f, t->N); put64(f, 1); put64(f, 1); put32(f, t->type); put64(f, offset);
        offset += (t->N * muse_ggml_row_bytes(t->type, t->K) + 31) / 32 * 32;
    }
    for (int i = 0; i < TENSORS; i++) {
        put_padding(f);
        put(f, m->t[i].data, m->t[i].N * muse_ggml_row_bytes(m->t[i].type, m->t[i].K));
    }
    long size = ftell(f);
    fclose(f);
    if (cut && truncate(model_path, size - (long)cut) != 0) { perror("truncate"); exit(1); }
}

static muse_engine *load_model(uint32_t max_ctx) {
    return muse_engine_load(&(muse_load_opts){ .gguf_path = model_path, .hsaco_path = hsaco, .max_ctx = max_ctx });
}

/* ---------------- Loading ---------------- */

static bool same(made_model *m, int layer, const char *name, const void *loaded) {
    char full[64];
    if (layer < 0) snprintf(full, sizeof(full), "%s.weight", name);
    else snprintf(full, sizeof(full), "blk.%d.%s.weight", layer, name);
    const made_tensor *t = made_find(m, full);
    return memcmp(t->data, loaded, t->N * muse_ggml_row_bytes(t->type, t->K)) == 0;
}

static void test_load(made_model *m) {
    write_model(m, 0);
    unlink(q1f_path);
    muse_engine *e = load_model(6000);
    if (!e) { report("loading the model", 1, 0, "failed"); return; }
    int wrong = !same(m, -1, "output", e->output) + !same(m, -1, "output_norm", e->output_norm);
    for (int l = 0; l < LAYERS; l++) {
        const muse_layer *L = &e->layers[l];
        const struct { const char *name; const void *p; } parts[] = {
            { "attn_norm", L->attn_norm }, { "post_attention_norm", L->post_attn_norm }, { "attn_q_norm", L->q_norm },
            { "attn_k_norm", L->k_norm }, { "ffn_norm", L->ffn_norm }, { "post_ffw_norm", L->post_ffn_norm },
            { "attn_q", L->q.w }, { "attn_k", L->k.w }, { "attn_v", L->v.w }, { "attn_gate", L->gate.w },
            { "attn_output", L->attn_out.w }, { "ffn_gate", L->ffn_gate.w }, { "ffn_up", L->ffn_up.w }, { "ffn_down", L->ffn_down.w } };
        for (int i = 0; i < 14; i++) wrong += !same(m, l, parts[i].name, parts[i].p);
        wrong += L->window != m->window[l] || L->slot != (uint32_t)(l / 2); /* the layers with a window are 0 and 3 */
    }
    report("weights in graphics memory", wrong, 0, "different");

    /* 6000 tokens need 3 pages, and there is no room for a 4th */
    wrong = e->n_pages != 1;
    wrong += muse_reserve(e, 2048) != 0 || e->n_pages != 1;
    wrong += muse_reserve(e, 2049) != 0 || e->n_pages != 2;
    wrong += muse_reserve(e, 6000) != 0 || e->n_pages != 3;
    wrong += muse_reserve(e, 6145) == 0 || e->n_pages != 3;
    for (uint32_t p = 0; p < e->n_pages; p++) { /* each page can be written to its end */
        uint8_t *page = (uint8_t *)(uintptr_t)e->pages[p];
        memset(page, (int)p + 1, 2 * MUSE_PAGE_LAYER);
    }
    for (uint32_t p = 0; p < e->n_pages; p++) wrong += ((uint8_t *)(uintptr_t)e->pages[p])[2 * MUSE_PAGE_LAYER - 1] != p + 1;
    report("pages for keys and values", wrong, 0, "wrong");
    muse_engine_free(e);
}

/* Loading must fail with a message, not crash. It prints the reason. */
static void check_refused(const made_model *m, const char *why, size_t cut) {
    write_model(m, cut);
    muse_engine *e = load_model(0);
    report(why, e != NULL, 0, "loaded anyway");
    muse_engine_free(e);
}

static void test_refused(made_model *m) {
    made_tensor *t = made_find(m, "blk.2.attn_v.weight"), old = *t;
    check_refused(m, "refused: file cut short", 1000);
    strcpy(t->name, "blk.2.other.weight");
    check_refused(m, "refused: matrix missing", 0);
    strcpy(t->name, old.name);
    t->N = 128;
    check_refused(m, "refused: matrix too small", 0);
    t->N = old.N;
    t->type = MUSE_T_Q5_K;
    t->data = NULL;
    made_fill(t);
    check_refused(m, "refused: format without kernels", 0);
    free(t->data);
    *t = old;
    m->vocab = VOCAB + 5;
    check_refused(m, "refused: vocabulary size", 0);
    m->vocab = VOCAB;
    m->width = 500;
    check_refused(m, "refused: width", 0);
    m->width = WIDTH;
}

/* ---------------- The same model on the CPU ---------------- */

typedef struct { float *w; uint32_t N, K; } cpu_mat;

typedef struct {
    const made_model *m;
    cpu_mat t[TENSORS];
    float *k[LAYERS], *v[LAYERS]; /* stored keys and values: [MAX_POS][2][128] */
} cpu_model;

enum { MAX_POS = 4400 };

static cpu_model *cpu_start(const made_model *m) {
    cpu_model *c = calloc(1, sizeof(*c));
    c->m = m;
    for (int i = 0; i < TENSORS; i++) {
        const made_tensor *t = &m->t[i];
        size_t row = muse_ggml_row_bytes(t->type, t->K);
        c->t[i] = (cpu_mat){ malloc((size_t)t->N * t->K * sizeof(float)), t->N, t->K };
        for (uint32_t r = 0; r < t->N; r++) muse_dequant_row(t->type, t->data + r * row, c->t[i].w + (size_t)r * t->K, t->K);
    }
    for (int l = 0; l < LAYERS; l++) {
        c->k[l] = malloc(MAX_POS * 256 * sizeof(float));
        c->v[l] = malloc(MAX_POS * 256 * sizeof(float));
    }
    return c;
}

static void cpu_free(cpu_model *c) {
    for (int i = 0; i < TENSORS; i++) free(c->t[i].w);
    for (int l = 0; l < LAYERS; l++) { free(c->k[l]); free(c->v[l]); }
    free(c);
}

/* Weights of one layer; layer -1 for the others */
static const cpu_mat *cpu_get(const cpu_model *c, int layer, const char *name) {
    char full[64];
    if (layer < 0) snprintf(full, sizeof(full), "%s.weight", name);
    else snprintf(full, sizeof(full), "blk.%d.%s.weight", layer, name);
    return &c->t[made_find((made_model *)c->m, full) - c->m->t];
}

static float cpu_dot(const float *a, const float *b, uint32_t n) {
    float s = 0;
    #pragma omp simd reduction(+:s)
    for (uint32_t i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

static void cpu_mul(const cpu_model *c, int layer, const char *name, const float *x, float *y) {
    const cpu_mat *m = cpu_get(c, layer, name);
    #pragma omp parallel for
    for (uint32_t r = 0; r < m->N; r++) y[r] = cpu_dot(m->w + (size_t)r * m->K, x, m->K);
}

/* The engine rounds the inputs of every matrix to 8 bits, with one scale per group. half: the scale
 * is a 16-bit float. */
static void cpu_round(float *x, uint32_t n, uint32_t group, bool half) {
    for (uint32_t g = 0; g < n; g += group) {
        float big = 0;
        for (uint32_t i = g; i < g + group; i++) big = fmaxf(big, fabsf(x[i]));
        float scale = half ? muse_fp16_to_f32(muse_f32_to_fp16(big / 127)) : big / 127;
        for (uint32_t i = g; i < g + group; i++) x[i] = big > 0 ? roundf(x[i] * (127 / big)) * scale : 0;
    }
}

static void cpu_norm(float *out, const float *x, const float *w, uint32_t n, float eps) {
    double sq = 0;
    for (uint32_t i = 0; i < n; i++) sq += (double)x[i] * x[i];
    float inv = (float)(1 / sqrt(sq / n + eps));
    for (uint32_t i = 0; i < n; i++) out[i] = x[i] * inv * (w ? w[i] : 1);
}

/* Turns pairs of values by an angle that grows with the position. The angle, in full turns, is worked
 * out in 32-bit floats as in kernels/norms.cl: exact angles differ by up to 5e-4 near position 4096,
 * which would hide small mistakes. */
static void cpu_rope(float *x, uint32_t pos) {
    for (int i = 0; i < 128; i += 2) {
        float turns = (float)pos * exp2f(-((float)i / 128) * log2f(500000)) * 0.15915494309189535f;
        double a = 2 * M_PI * (turns - floorf(turns)), u = x[i], v = x[i + 1];
        x[i] = (float)(u * cos(a) - v * sin(a));
        x[i + 1] = (float)(u * sin(a) + v * cos(a));
    }
}

static void cpu_attention(const cpu_model *c, int l, uint32_t pos, const float *Q, const float *gate, float *out) {
    uint32_t first = c->m->window[l] && pos >= 2047 ? pos - 2047 : 0, n = pos + 1 - first;
    #pragma omp parallel for
    for (int h = 0; h < 32; h++) {
        float *score = malloc(n * sizeof(float)), best = -INFINITY, sum[128] = { 0 };
        double total = 0;
        for (uint32_t i = 0; i < n; i++) {
            score[i] = cpu_dot(Q + h * 128, c->k[l] + ((size_t)(first + i) * 2 + h / 16) * 128, 128) / sqrtf(128);
            best = fmaxf(best, score[i]);
        }
        for (uint32_t i = 0; i < n; i++) {
            float w = expf(score[i] - best);
            const float *v = c->v[l] + ((size_t)(first + i) * 2 + h / 16) * 128;
            total += w;
            for (int j = 0; j < 128; j++) sum[j] += w * v[j];
        }
        for (int j = 0; j < 128; j++) out[h * 128 + j] = (float)(sum[j] / total) / (1 + expf(-gate[h * 128 + j]));
        free(score);
    }
}

/* One token through all layers. out: the normalized output of the last one. */
static void cpu_token(cpu_model *c, int32_t token, uint32_t pos, float *out) {
    float res[WIDTH], x[WIDTH], cur[WIDTH], Q[4096], gate[4096], attn[4096], fg[FF], fu[FF];
    cpu_norm(res, cpu_get(c, -1, "token_embd")->w + (size_t)token * WIDTH, NULL, WIDTH, 1e-5f);
    for (int l = 0; l < LAYERS; l++) {
        float *K = c->k[l] + (size_t)pos * 256, *V = c->v[l] + (size_t)pos * 256;
        cpu_norm(x, res, cpu_get(c, l, "attn_norm")->w, WIDTH, 1e-5f);
        cpu_round(x, WIDTH, 64, false);
        cpu_mul(c, l, "attn_q", x, Q);
        cpu_mul(c, l, "attn_k", x, K);
        cpu_mul(c, l, "attn_v", x, V);
        cpu_mul(c, l, "attn_gate", x, gate);
        for (int h = 0; h < 34; h++) {
            float *head = h < 32 ? Q + h * 128 : K + (h - 32) * 128;
            cpu_norm(head, head, cpu_get(c, l, h < 32 ? "attn_q_norm" : "attn_k_norm")->w, 128, 1e-5f);
            if (c->m->window[l]) cpu_rope(head, pos);
        }
        cpu_round(K, 256, 32, true);
        cpu_round(V, 256, 32, true);
        cpu_attention(c, l, pos, Q, gate, attn);
        cpu_round(attn, 4096, 64, false);
        cpu_mul(c, l, "attn_output", attn, cur);
        cpu_norm(cur, cur, cpu_get(c, l, "post_attention_norm")->w, WIDTH, 1e-8f);
        for (int i = 0; i < WIDTH; i++) res[i] += cur[i];
        cpu_norm(x, res, cpu_get(c, l, "ffn_norm")->w, WIDTH, 1e-5f);
        cpu_round(x, WIDTH, 64, false);
        cpu_mul(c, l, "ffn_gate", x, fg);
        cpu_mul(c, l, "ffn_up", x, fu);
        for (int i = 0; i < FF; i++) fg[i] = fg[i] / (1 + expf(-fg[i])) * fu[i];
        cpu_round(fg, FF, 64, false);
        cpu_mul(c, l, "ffn_down", fg, cur);
        cpu_norm(cur, cur, cpu_get(c, l, "post_ffw_norm")->w, WIDTH, 1e-8f);
        for (int i = 0; i < WIDTH; i++) res[i] += cur[i];
    }
    cpu_norm(out, res, cpu_get(c, -1, "output_norm")->w, WIDTH, 1e-5f);
}

static int32_t random_token(void) { return (int32_t)((rnd() + 1) * 0.4999f * VOCAB); }

/* Typical size of the difference, relative to the typical size of the values */
static double difference(const float *got, const float *want, uint32_t n) {
    double e = 0, sq = 0;
    for (uint32_t i = 0; i < n; i++) { e += pow(got[i] - want[i], 2); sq += pow(want[i], 2); }
    return isfinite(e) ? sqrt(e / sq) : INFINITY;
}

/* Replaces the CPU's keys and values of n tokens with those that the engine stored */
static void take_kv(cpu_model *c, const muse_engine *e, uint32_t pos, uint32_t n) {
    for (int l = 0; l < LAYERS; l++) {
        const muse_layer *L = &e->layers[l];
        for (uint32_t p = pos; p < pos + n; p++) {
            const uint8_t *b = L->window ? e->ring + (size_t)L->slot * MUSE_RING_LAYER
                                         : (const uint8_t *)(uintptr_t)e->pages[p / MUSE_PAGE] + (size_t)L->slot * MUSE_PAGE_LAYER;
            size_t row = p % (L->window ? MUSE_RING : MUSE_PAGE), rows = L->window ? MUSE_RING : MUSE_PAGE;
            /* per layer: keys, values, scales of the keys, scales of the values */
            const int8_t *k = (const int8_t *)b + row * 256, *v = k + rows * 256;
            const uint16_t *ks = (const uint16_t *)(b + rows * 512) + row * 8, *vs = ks + rows * 8;
            for (int i = 0; i < 256; i++) {
                c->k[l][(size_t)p * 256 + i] = k[i] * muse_fp16_to_f32(ks[i / 32]);
                c->v[l][(size_t)p * 256 + i] = v[i] * muse_fp16_to_f32(vs[i / 32]);
            }
        }
    }
}

static int by_size(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* Compares single tokens with the CPU, at the start, where the attention goes over to parts (256), at
 * the end of the window and of a page (2048), and at the end of the ring (4096).
 *
 * Both sides round to 8 bits many times. A tiny difference sometimes rounds one value the other way,
 * and through the next layers that grows to about 5 percent. So the last output says little about a
 * small mistake. The keys and values of layer 1 come before that: they depend on the attention of
 * layer 0, and one key too many or too few there changes them clearly.
 * In the first model, layer 0 has a window. In the second one, it sees all tokens. */
static void test_one_token(made_model *m) {
    static const struct { uint32_t from, to; const char *name; } parts[] = {
        { 0, 64, "tokens 0 to 63" }, { 240, 304, "tokens 240 to 303" }, { 2030, 2094, "tokens 2030 to 2093" },
        { 4078, 4142, "tokens 4078 to 4141" } };
    write_model(m, 0);
    muse_engine *e = load_model(MAX_POS);
    if (!e) { report("loading the model", 1, 0, "failed"); return; }
    cpu_model *c = cpu_start(m);
    printf("layer 0 sees %s:\n", m->window[0] ? "2048 tokens" : "all tokens");
    for (uint32_t p = 0, pos = 0; p < 4; p++) {
        double inner[64], last[64];
        for (; pos < parts[p].to; pos++) {
            int32_t token = random_token();
            float want[WIDTH] = { 0 }, kv[512] = { 0 };
            bool compare = pos >= parts[p].from;
            if (compare) {
                cpu_token(c, token, pos, want);
                memcpy(kv, c->k[1] + (size_t)pos * 256, 256 * sizeof(float));
                memcpy(kv + 256, c->v[1] + (size_t)pos * 256, 256 * sizeof(float));
            }
            bool ok = muse_forward(e, &token, 1, pos, true) == 0;
            take_kv(c, e, pos, 1);
            if (!compare) continue;
            uint32_t i = pos - parts[p].from;
            inner[i] = ok ? fmax(difference(c->k[1] + (size_t)pos * 256, kv, 256), difference(c->v[1] + (size_t)pos * 256, kv + 256, 256)) : INFINITY;
            last[i] = ok ? difference(e->out, want, WIDTH) : INFINITY;
        }
        qsort(inner, 64, sizeof(double), by_size);
        qsort(last, 64, sizeof(double), by_size);
        report(parts[p].name, inner[32], 1e-4, "middle, layer 1");
        report("", last[32], 0.02, "middle, last output");
    }
    cpu_free(c);
    muse_engine_free(e);
}

int main(int argc, char **argv) {
    if (argc == 3 && !strcmp(argv[1], "--hsaco")) hsaco = argv[2];
    made_model *m = make_model();
    test_load(m);
    test_refused(m);
    test_one_token(m);
    for (int l = 0; l < LAYERS; l++) m->window[l] = !m->window[l];
    test_one_token(m);
    free_model(m);
    unlink(model_path);
    unlink(q1f_path);
    if (bad) printf("%d WRONG\n", bad);
    else     printf("all correct\n");
    return bad != 0;
}
