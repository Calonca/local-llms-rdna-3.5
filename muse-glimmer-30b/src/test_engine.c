/* Tests the engine with a small made-up model, which it writes to build/ first.
 *   test_engine [--hsaco kernels.hsaco] */
#include "muse_engine_int.h"
#include "test_common.h"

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
        put_text(f, t->name); put32(f, 2); put64(f, t->K); put64(f, t->N); put32(f, t->type); put64(f, offset);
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

int main(int argc, char **argv) {
    if (argc == 3 && !strcmp(argv[1], "--hsaco")) hsaco = argv[2];
    made_model *m = make_model();
    test_load(m);
    test_refused(m);
    free_model(m);
    unlink(model_path);
    unlink(q1f_path);
    if (bad) printf("%d WRONG\n", bad);
    else     printf("all correct\n");
    return bad != 0;
}
