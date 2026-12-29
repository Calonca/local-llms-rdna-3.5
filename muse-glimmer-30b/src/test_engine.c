/* Tests the engine with a small made-up model, which it writes to build/ first.
 *   test_engine [--hsaco kernels.hsaco]
 *   test_engine --short      only loading and a prompt of 300 tokens, for make test-cpu
 *   test_engine --drafter    only the tests with a drafter */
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
    if (t->type == MUSE_T_F32) for (size_t i = 0; i < (size_t)t->N * t->K; i++) ((float *)t->data)[i] = 1 + 0.5f * rnd();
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
    static const uint32_t types[] = { MUSE_T_IQ2_XXS, MUSE_T_IQ4_XS, MUSE_T_IQ3_S, MUSE_T_IQ2_S, MUSE_T_IQ3_XXS,
                                      MUSE_T_Q5_K, MUSE_T_IQ1_S, MUSE_T_IQ2_XS, MUSE_T_Q4_K };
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
        for (int i = 0; i < 8; i++) { /* gate and up have the same format, as in one of the real models */
            made_add(m, &n, l, mats[i].name, types[f % (sizeof(types) / sizeof(types[0]))], mats[i].N, mats[i].K);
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
    t->type = MUSE_T_Q6_K;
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

static uint32_t cpu_type(const cpu_model *c, int layer, const char *name) {
    return c->m->t[cpu_get(c, layer, name) - c->t].type;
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

/* For more than 96 tokens, the engine rounds once more, to one scale per 256 inputs */
static void cpu_round_wide(float *x, uint32_t n, uint32_t tokens) {
    if (tokens <= 96) return;
    for (uint32_t g = 0; g < n; g += 256) {
        float scale[4], most = 0;
        for (int s = 0; s < 4; s++) {
            float big = 0;
            for (uint32_t i = g + s * 64; i < g + s * 64 + 64; i++) big = fmaxf(big, fabsf(x[i]));
            scale[s] = big / 127;
            most = fmaxf(most, scale[s]);
        }
        for (uint32_t i = 0; i < 256 && most > 0; i++) {
            float s = scale[i / 64], q = s > 0 ? roundf(x[g + i] / s) : 0;
            x[g + i] = roundf(q * (s / most)) * most;
        }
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

static float cpu_res[LAYERS][WIDTH]; /* the outputs of the layers for the last cpu_token */

/* One token through all layers. out: the normalized output of the last one.
 * The engine reads it together with others: `tokens` at once, up to position end - 1. */
static void cpu_token(cpu_model *c, int32_t token, uint32_t pos, float *out, uint32_t tokens, uint32_t end) {
    float res[WIDTH], x[WIDTH], cur[WIDTH], Q[4096], gate[4096], attn[4096], fg[FF], fu[FF];
    cpu_norm(res, cpu_get(c, -1, "token_embd")->w + (size_t)token * WIDTH, NULL, WIDTH, 1e-5f);
    for (int l = 0; l < LAYERS; l++) {
        float *K = c->k[l] + (size_t)pos * 256, *V = c->v[l] + (size_t)pos * 256;
        cpu_norm(x, res, cpu_get(c, l, "attn_norm")->w, WIDTH, 1e-5f);
        cpu_round(x, WIDTH, 64, false);
        cpu_round_wide(x, WIDTH, tokens);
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
        if (tokens > 16 || (tokens > 1 && end > 256)) for (int h = 0; h < 32; h++) cpu_round(Q + h * 128, 128, 128, false);
        cpu_attention(c, l, pos, Q, gate, attn);
        cpu_round(attn, 4096, 64, false);
        cpu_round_wide(attn, 4096, tokens);
        cpu_mul(c, l, "attn_output", attn, cur);
        cpu_norm(cur, cur, cpu_get(c, l, "post_attention_norm")->w, WIDTH, 1e-8f);
        for (int i = 0; i < WIDTH; i++) res[i] += cur[i];
        cpu_norm(x, res, cpu_get(c, l, "ffn_norm")->w, WIDTH, 1e-5f);
        cpu_round(x, WIDTH, 64, false);
        cpu_round_wide(x, WIDTH, tokens);
        cpu_mul(c, l, "ffn_gate", x, fg);
        cpu_mul(c, l, "ffn_up", x, fu);
        for (int i = 0; i < FF; i++) fg[i] = fg[i] / (1 + expf(-fg[i])) * fu[i];
        uint32_t gate = cpu_type(c, l, "ffn_gate"), up = cpu_type(c, l, "ffn_up");
        if (tokens > 96 && gate == up && gate != MUSE_T_Q4_K) { /* one kernel does gate and up, with 16-bit floats */
            for (int i = 0; i < FF; i++) fg[i] = muse_fp16_to_f32(muse_f32_to_fp16(fg[i]));
            cpu_round(fg, FF, 256, false);
        } else {
            cpu_round(fg, FF, 64, false);
            cpu_round_wide(fg, FF, tokens);
        }
        cpu_mul(c, l, "ffn_down", fg, cur);
        cpu_norm(cur, cur, cpu_get(c, l, "post_ffw_norm")->w, WIDTH, 1e-8f);
        for (int i = 0; i < WIDTH; i++) res[i] += cur[i];
        memcpy(cpu_res[l], res, sizeof(res));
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
                cpu_token(c, token, pos, want, 1, pos + 1);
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

/* Pieces of 2 to 256 tokens up to position `end`, on both sides of the borders. The others only fill the
 * memory.
 * One value that rounds the other way changes the keys and values of layer 1 by 0.01 to 0.015, so that
 * is allowed for the middle token of a piece. Up to 16 tokens at once, most tokens must be exact. The
 * kernels for more tokens use 16-bit floats for the attention, and nearly always round some value the
 * other way. */
static void test_pieces(made_model *m, const char *label, uint32_t end) {
    static const struct { uint32_t to, step; bool compare; } parts[] = {
        { 2, 2, true }, { 8, 6, true }, { 15, 7, true }, { 23, 8, true }, { 32, 9, true }, { 48, 16, true }, { 65, 17, true },
        { 161, 96, true }, { 258, 97, true }, { 266, 8, true }, { 282, 16, true }, { 299, 17, true }, { 555, 256, true }, { 2032, 256, false },
        { 2048, 16, true }, { 2051, 3, true }, { 2151, 100, true }, { 4088, 256, false }, { 4097, 9, true }, { 4300, 203, true } };
    static const struct { const char *name; uint32_t from, to; double limit; } sizes[] = {
        { "2 to 16 tokens at once", 2, 16, 0.02 }, { "17 to 96", 17, 96, 0.025 }, { "97 to 256", 97, 256, 0.03 } };
    write_model(m, 0);
    muse_engine *e = load_model(MAX_POS);
    if (!e) { report(label, 1, 0, "not loaded"); return; }
    printf("%s:\n", label);
    cpu_model *c = cpu_start(m);
    int32_t tokens[MUSE_MAX_BATCH];
    double worst[3] = { 0 }, inner[MUSE_MAX_BATCH], few[MAX_POS], last = 0;
    uint32_t n_few = 0;
    float *kv = malloc(MUSE_MAX_BATCH * 512 * sizeof(float));
    uint32_t pos = 0;
    for (size_t p = 0; p < sizeof(parts) / sizeof(parts[0]) && pos < end; p++) while (pos < parts[p].to) {
        uint32_t n = parts[p].to - pos < parts[p].step ? parts[p].to - pos : parts[p].step;
        if (n > e->max_batch) n = e->max_batch;
        float want[WIDTH] = { 0 };
        for (uint32_t i = 0; i < n; i++) tokens[i] = random_token();
        for (uint32_t i = 0; i < n && parts[p].compare; i++) {
            cpu_token(c, tokens[i], pos + i, want, n, pos + n);
            memcpy(kv + i * 512, c->k[1] + (size_t)(pos + i) * 256, 256 * sizeof(float));
            memcpy(kv + i * 512 + 256, c->v[1] + (size_t)(pos + i) * 256, 256 * sizeof(float));
        }
        bool ok = muse_forward(e, tokens, n, pos, true) == 0;
        take_kv(c, e, pos, n);
        if (parts[p].compare) {
            for (uint32_t i = 0; i < n; i++)
                inner[i] = ok ? fmax(difference(c->k[1] + (size_t)(pos + i) * 256, kv + i * 512, 256),
                                     difference(c->v[1] + (size_t)(pos + i) * 256, kv + i * 512 + 256, 256)) : INFINITY;
            if (n <= 16) { memcpy(few + n_few, inner, n * sizeof(double)); n_few += n; }
            qsort(inner, n, sizeof(double), by_size);
            for (int s = 0; s < 3; s++) if (n >= sizes[s].from && n <= sizes[s].to && !(inner[n / 2] <= worst[s])) worst[s] = inner[n / 2];
            double d = ok ? difference(e->out, want, WIDTH) : INFINITY;
            if (!(d <= last)) last = d;
        }
        pos += n;
    }
    qsort(few, n_few, sizeof(double), by_size);
    report("2 to 16 tokens at once, together", few[n_few / 2], 1e-4, "middle, layer 1");
    for (int s = 0; s < 3; s++) if (e->max_batch >= sizes[s].from) report(sizes[s].name, worst[s], sizes[s].limit, "worst piece, layer 1");
    report("last output", last, 0.2, "largest difference");
    free(kv);
    cpu_free(c);
    muse_engine_free(e);
}

/* A text that starts like the one before: only the rest is calculated, with the same result. The
 * texts part at a multiple of 256, so that both ways use the same pieces. */
static void test_reuse(made_model *m) {
    static const struct { const char *name; uint32_t first, same, second; int want; } cases[] = {
        { "same start is reused", 300, 256, 400, 256 }, { "the same text again", 257, 257, 257, 256 },
        { "still in the ring", 4500, 2560, 2600, 2560 }, { "not in the ring any more", 4500, 2304, 2400, 0 } };
    write_model(m, 0);
    muse_engine *e = load_model(6000), *fresh = load_model(6000);
    int32_t a[4500], b[4500];
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]) && e && fresh; i++) {
        for (int t = 0; t < 4500; t++) { a[t] = random_token(); b[t] = (uint32_t)t < cases[i].same ? a[t] : (a[t] + 1) % VOCAB; }
        fresh->pos = fresh->oldest = 0; /* forget the last text */
        int ok = muse_engine_read(e, a, cases[i].first) >= 0 && muse_engine_read(e, b, cases[i].second) == cases[i].want &&
                 muse_engine_read(fresh, b, cases[i].second) == 0;
        report(cases[i].name, !ok || memcmp(e->out, fresh->out, WIDTH * sizeof(float)) != 0, 0, "different");
    }
    if (!e || !fresh) report("loading the model", 1, 0, "failed");
    else report("text longer than the context", muse_engine_read(e, a, 6001) != -1, 0, "not refused");
    muse_engine_free(e);
    muse_engine_free(fresh);
}

/* ---------------- The next token ---------------- */

/* Compares the likely tokens with a calculation of all tokens on the CPU. The engine first chooses about
 * 2048 tokens by rough values, with weights of 1 bit. A made-up matrix can be so unlike its rough copy
 * that the most likely token is not among them. So that token only counts if its rough value is one of
 * the best 1500. */
static void test_output(made_model *m, const char *name, int texts) {
    write_model(m, 0);
    muse_engine *e = load_model(MAX_POS);
    if (!e) { report(name, 1, 0, "not loaded"); return; }
    const made_tensor *t = made_find(m, "output.weight");
    const uint32_t N = t->N;
    const size_t row = muse_ggml_row_bytes(t->type, WIDTH);
    double *all = malloc(N * sizeof(double)), *rough = malloc(N * sizeof(double)), worst = 0;
    int wrong_list = 0, wrong_first = 0, counted = 0;
    for (int text = 0; text < texts; text++) {
        int32_t tokens[3] = { random_token(), random_token(), random_token() };
        muse_candidate c[MUSE_MAX_CANDIDATES];
        if (muse_engine_read(e, tokens, 3) < 0) { wrong_list++; break; }
        double mean = 0, most = 0;
        #pragma omp parallel for reduction(max:most)
        for (uint32_t r = 0; r < N; r++) {
            float w[WIDTH];
            double sum = 0;
            muse_dequant_row(t->type, t->data + r * row, w, WIDTH);
            for (int i = 0; i < WIDTH; i++) sum += (double)w[i] * e->out[i];
            rough[r] = 0;
            for (int g = 0; g < WIDTH; g += 64) {
                double size = 0, x = 0;
                for (int i = g; i < g + 64; i++) { size += fabsf(w[i]) / 64; x += w[i] >= 0 ? e->out[i] : -e->out[i]; }
                rough[r] += size * x;
            }
            all[r] = sum;
            most = fmax(most, fabs(sum));
        }
        /* The model caps its output at 20. With a scale that fits the made-up weights, no token gets there. */
        e->gguf.logit_scale = (float)(15 / most);
        for (uint32_t r = 0; r < N; r++) {
            all[r] = 20 * tanh(all[r] * e->gguf.logit_scale / 20);
            mean += all[r] * all[r] / N;
        }
        int n = muse_candidates(e, c);
        uint32_t best = 0;
        for (uint32_t r = 0; r < N; r++) if (all[r] > all[best]) best = r;
        uint32_t better = 0;
        for (uint32_t r = 0; r < N; r++) better += rough[r] > rough[best];
        /* From token 4096 on, only the one with the highest rough value of every 32 gets on the list */
        if (best >= 4096) for (uint32_t r = best / 256 * 256 + best % 8; r < N && r / 256 == best / 256; r += 8) if (rough[r] > rough[best]) better = N;
        if (better < 1500) { counted++; wrong_first += (uint32_t)c[0].id != best; }
        wrong_list += n < 192;
        int control = 0;
        for (int i = 0; i < n; i++) {
            if (c[i].id < 0 || (uint32_t)c[i].id >= N || (i && c[i].logit > c[i - 1].logit)) { wrong_list++; break; }
            for (int j = 0; j < i; j++) wrong_list += c[j].id == c[i].id;
            control += c[i].id >= 200000 && c[i].id < 200032;
            worst = fmax(worst, fabs(c[i].logit - all[c[i].id]) / sqrt(mean));
        }
        wrong_list += control != (N > 200000 ? 32 : 0);
        /* the most likely token, and the same one again */
        uint64_t random = 1;
        muse_sampling greedy = { 0 };
        wrong_first += muse_engine_next(e, &greedy, &random) != c[0].id || muse_engine_next(e, &greedy, &random) != c[0].id;
    }
    printf("%s, %d of %d texts counted:\n", name, counted, texts);
    report("  the most likely token", wrong_first, 0, "wrong");
    report("  order, no token twice, control tokens", wrong_list, 0, "wrong");
    report("  values", worst, 1e-5, "error / rms");
    free(all);
    free(rough);
    muse_engine_free(e);
}

/* Picks many tokens from a list with known chances. Needs no graphics card. */
static void test_sampling(void) {
    static const float logits[6] = { 2, 1, 0.5f, 0, -1, -3 };
    static const struct { const char *name; muse_sampling s; int left; } cases[] = {
        { "temperature 1", { .temperature = 1 }, 6 }, { "temperature 0.5", { .temperature = 0.5f }, 6 },
        { "temperature 0", { .temperature = 0, .top_k = 3 }, 1 }, { "top_k 3", { .temperature = 1, .top_k = 3 }, 3 },
        { "min_p 0.2", { .temperature = 1, .min_p = 0.2f }, 3 },   /* e^-1.5 = 0.22, e^-2 = 0.14 */
        { "top_p 0.8", { .temperature = 1, .top_p = 0.8f }, 3 },   /* 0.56 + 0.21 + 0.12 */
        { "top_k 4 and top_p 0.7", { .temperature = 1, .top_k = 4, .top_p = 0.7f }, 2 } };
    enum { PICKS = 200000 };
    uint64_t random = 42;
    for (size_t k = 0; k < sizeof(cases) / sizeof(cases[0]); k++) {
        muse_candidate c[6];
        int count[6] = { 0 };
        for (int i = 0; i < 6; i++) c[i] = (muse_candidate){ .id = 10 + i, .logit = logits[i] };
        int n = muse_chances(c, 6, &cases[k].s);
        for (int i = 0; i < PICKS; i++) count[muse_pick(c, n, &random) - 10]++;
        double sum = 0, worst = n == cases[k].left ? 0 : INFINITY, t = cases[k].s.temperature;
        for (int i = 0; i < n; i++) sum += t > 0 ? exp(logits[i] / t) : 1;
        for (int i = 0; i < 6; i++) {
            double want = i < n ? (t > 0 ? exp(logits[i] / t) : 1) / sum : 0;
            worst = fmax(worst, fabs((double)count[i] / PICKS - want));
        }
        report(cases[k].name, worst, 0.005, "share of the picks");
    }
    /* a token in the text gets less likely, whether its value is above or below 0, and only once */
    muse_candidate c[6];
    for (int i = 0; i < 6; i++) c[i] = (muse_candidate){ .id = 10 + i, .logit = logits[i] };
    muse_repeat_penalty(c, 6, (int32_t[]){ 10, 10, 14, 99 }, 4, 2.5f);
    static const int order[6] = { 11, 10, 12, 13, 14, 15 };
    int wrong = c[1].logit != 2 / 2.5f || c[4].logit != -2.5f;
    for (int i = 0; i < 6; i++) wrong += c[i].id != order[i];
    report("repeat penalty", wrong, 0, "wrong");
}

static void change_format(made_model *m, const char *name, uint32_t type) {
    made_tensor *t = made_find(m, name);
    t->type = type;
    made_fill(t);
}

#include "test_drafter.h"

int main(int argc, char **argv) {
    if (argc == 3 && !strcmp(argv[1], "--hsaco")) hsaco = argv[2];
    const bool only_drafter = argc == 2 && !strcmp(argv[1], "--drafter");
    bool all = !(argc == 2 && !strcmp(argv[1], "--short"));
    made_model *m = make_model();
    if (only_drafter) { test_drafter(m, true); goto end; }
    test_load(m);
    test_refused(m);
    test_pieces(m, "many tokens at once", all ? 4300 : 300);
    test_output(m, "next token", all ? 20 : 2);
    test_sampling();
    test_drafter(m, all);
    if (!all) goto end;
    test_reuse(m);
    test_one_token(m);
    for (int l = 0; l < LAYERS; l++) m->window[l] = !m->window[l];
    test_one_token(m);
    /* gate and up differ, then formats without a kernel for many tokens */
    change_format(m, "blk.0.ffn_up.weight", MUSE_T_IQ3_S);
    change_format(m, "blk.1.ffn_up.weight", MUSE_T_Q4_K);
    test_pieces(m, "gate and up in different formats", 4300);
    change_format(m, "blk.0.attn_v.weight", MUSE_T_Q8_0);
    change_format(m, "blk.0.ffn_gate.weight", MUSE_T_Q3_K);
    change_format(m, "blk.2.attn_output.weight", MUSE_T_IQ1_M);
    test_pieces(m, "formats without a kernel for many tokens", 299);
    change_format(m, "output.weight", MUSE_T_IQ3_XXS);
    test_output(m, "next token, IQ3_XXS", 5);
    /* an output matrix that the CPU has to multiply, then as many tokens as the real model has */
    static const uint32_t types[] = { MUSE_T_IQ2_XXS, MUSE_T_Q8_0, MUSE_T_IQ4_XS };
    for (int i = 0; i < 3; i++) {
        change_format(m, "output.weight", types[i]);
        test_output(m, muse_ggml_type_name(types[i]), 5);
    }
    m->vocab = made_find(m, "token_embd.weight")->N = made_find(m, "output.weight")->N = 202048;
    change_format(m, "token_embd.weight", MUSE_T_Q3_K);
    change_format(m, "output.weight", MUSE_T_IQ3_S);
    test_output(m, "next token of 202048", 5);
    change_format(m, "output.weight", MUSE_T_Q4_K);
    test_output(m, "next token of 202048, Q4_K", 5);
end:
    free_model(m);
    unlink(model_path);
    unlink(q1f_path);
    if (bad) printf("%d WRONG\n", bad);
    else     printf("all correct\n");
    return bad != 0;
}
