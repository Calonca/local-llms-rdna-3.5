/* Loads a model into graphics memory, and gives the memory back */
#define _GNU_SOURCE
#include "muse_engine_int.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

/* The weight formats that have kernels. ffn: also one for the feed-forward part. */
static const struct { uint32_t type; const char *name; bool ffn; } formats[] = {
    { MUSE_T_IQ2_XXS, "iq2xxs", true }, { MUSE_T_IQ2_S, "iq2s", true }, { MUSE_T_IQ3_XXS, "iq3xxs", true },
    { MUSE_T_IQ3_S, "iq3s", true }, { MUSE_T_Q4_K, "q4k", true }, { MUSE_T_Q3_K, "q3k", true },
    { MUSE_T_IQ2_XS, "iq2xs", false }, { MUSE_T_Q2_K, "q2k", false }, { MUSE_T_Q2_0, "q20", false },
    { MUSE_T_IQ1_S, "iq1s", false }, { MUSE_T_IQ1_M, "iq1m", false }, { MUSE_T_IQ4_XS, "iq4xs", false },
    { MUSE_T_Q8_0, "q80", false } };

static int find_kernel(muse_engine *e, const char *start, const char *format, bool *ok) {
    char name[64];
    snprintf(name, sizeof(name), "%s%s", start, format);
    int k = hsa_rt_find_kernel(&e->rt, name);
    if (k < 0 || e->rt.kernels[k].prv_sz) { /* the GPU start-up sets up no scratch memory */
        fprintf(stderr, "[muse] cannot use the kernel %s\n", name);
        *ok = false;
    }
    return k;
}

static bool find_kernels(muse_engine *e) {
    bool ok = true;
    for (int t = 0; t < MUSE_N_TYPES; t++) e->k_one[t] = e->k_ffn_one[t] = -1;
    for (size_t i = 0; i < sizeof(formats) / sizeof(formats[0]); i++) {
        uint32_t t = formats[i].type;
        e->k_one[t] = find_kernel(e, "dense_gemv_", formats[i].name, &ok);
        if (formats[i].ffn) e->k_ffn_one[t] = find_kernel(e, "ffn_gu_silu_q8_", formats[i].name, &ok);
    }
    static const char *attention[ATTN_KINDS] = { "gated_q8", "splitk" };
    for (int i = 0; i < ATTN_KINDS; i++) {
        e->k_window[i] = find_kernel(e, "flash_attn_swa_", attention[i], &ok);
        e->k_global[i] = find_kernel(e, "flash_attn_global_", attention[i], &ok);
    }
    e->k_embed      = find_kernel(e, "embed_rms_norm_q8", "", &ok);
    e->k_store_kv   = find_kernel(e, "qk_norm_rope_kv_q8", "", &ok);
    e->k_join_parts = find_kernel(e, "flash_attn_splitk_reduce_gated_q8", "", &ok);
    e->k_add_norm   = find_kernel(e, "post_norm_add_pre_norm_q8", "", &ok);
    e->k_silu_mul   = find_kernel(e, "silu_mul_quant_q8", "", &ok);
    return ok;
}

/* The kernels have these sizes built in */
static bool sizes_ok(const muse_gguf *g) {
    const char *bad = NULL;
    uint32_t groups = (g->n_vocab + 255) / 256, last = g->n_vocab % 256;
    if (g->n_head != 32 || g->n_head_kv != 2 || g->head_dim != 128) bad = "attention heads";
    else if (g->swa_window != MUSE_WINDOW) bad = "window";
    else if (g->n_layer == 0 || g->n_layer > MUSE_MAX_LAYERS) bad = "number of layers";
    else if (g->n_embd == 0 || g->n_embd % 256 || g->n_embd > 8192) bad = "width";
    else if (g->n_ff == 0 || g->n_ff % 256 || g->n_ff > 65536) bad = "feed-forward size";
    /* lm_head_q1f_top in kernels/lm_head.cl needs 8 tokens in the last of its groups, or all 256 */
    else if (groups == 0 || (last && (groups <= 16 || last < 8))) bad = "vocabulary size";
    if (bad) fprintf(stderr, "[muse] the engine cannot run a model with this %s\n", bad);
    return !bad;
}

static void *alloc(muse_engine *e, size_t bytes) { return drm_rt_alloc_device(&e->rt, bytes, false); }

/* Finds a tensor of N rows of K values */
static const muse_gguf_tensor *find_tensor(const muse_engine *e, const char *name, uint32_t N, uint32_t K) {
    const muse_gguf_tensor *t = muse_gguf_find(&e->gguf, name);
    if (!t) fprintf(stderr, "[muse] the file has no %s\n", name);
    else if (t->dims[0] != K || t->dims[1] != N || t->dims[2] != 1 || t->dims[3] != 1) {
        fprintf(stderr, "[muse] %s has the wrong size\n", name);
        t = NULL;
    }
    return t;
}

/* Copies a tensor to graphics memory: the part reserved for the graphics card first, then the rest */
static void *load(muse_engine *e, const muse_gguf_tensor *t, bool reserved) {
    void *p = drm_rt_alloc_device(&e->rt, t->nbytes, reserved);
    return p && muse_gguf_read_tensor(&e->gguf, t, p) == 0 ? p : NULL;
}

static bool load_norm(muse_engine *e, float **out, const char *name, uint32_t n) {
    const muse_gguf_tensor *t = find_tensor(e, name, 1, n);
    if (t && t->type != MUSE_T_F32) { fprintf(stderr, "[muse] %s is not F32\n", name); return false; }
    return t && (*out = load(e, t, true));
}

static bool load_mat(muse_engine *e, muse_mat *m, const char *name, uint32_t N, uint32_t K) {
    const muse_gguf_tensor *t = find_tensor(e, name, N, K);
    if (!t) return false;
    if (t->type >= MUSE_N_TYPES || e->k_one[t->type] < 0) {
        fprintf(stderr, "[muse] %s: there is no kernel for the format %s\n", name, muse_ggml_type_name(t->type));
        return false;
    }
    *m = (muse_mat){ load(e, t, true), t->type, N, K };
    return m->w != NULL;
}

static bool load_layer(muse_engine *e, uint32_t il) {
    muse_layer *L = &e->layers[il];
    const uint32_t D = e->D;
    const struct { const char *name; float **out; uint32_t n; } norms[] = {
        { "attn_norm", &L->attn_norm, D }, { "post_attention_norm", &L->post_attn_norm, D },
        { "attn_q_norm", &L->q_norm, 128 }, { "attn_k_norm", &L->k_norm, 128 },
        { "ffn_norm", &L->ffn_norm, D }, { "post_ffw_norm", &L->post_ffn_norm, D } };
    const struct { const char *name; muse_mat *out; uint32_t N, K; } mats[] = {
        { "attn_q", &L->q, e->q_dim, D }, { "attn_k", &L->k, e->kv_dim, D }, { "attn_v", &L->v, e->kv_dim, D },
        { "attn_gate", &L->gate, e->q_dim, D }, { "attn_output", &L->attn_out, D, e->q_dim },
        { "ffn_gate", &L->ffn_gate, e->n_ff, D }, { "ffn_up", &L->ffn_up, e->n_ff, D },
        { "ffn_down", &L->ffn_down, D, e->n_ff } };
    char name[96];
    L->window = e->gguf.is_swa[il];
    L->slot = L->window ? e->n_window++ : e->n_global++;
    for (size_t i = 0; i < sizeof(norms) / sizeof(norms[0]); i++) {
        snprintf(name, sizeof(name), "blk.%u.%s.weight", il, norms[i].name);
        if (!load_norm(e, norms[i].out, name, norms[i].n)) return false;
    }
    for (size_t i = 0; i < sizeof(mats) / sizeof(mats[0]); i++) {
        snprintf(name, sizeof(name), "blk.%u.%s.weight", il, mats[i].name);
        if (!load_mat(e, mats[i].out, name, mats[i].N, mats[i].K)) return false;
    }
    return true;
}

/* The 1-bit copy of the output matrix, written first if needed */
static bool load_q1f(muse_engine *e, const char *path) {
    uint64_t bytes = 0;
    if (!muse_q1f_valid(&e->gguf, path, &bytes)) {
        fprintf(stderr, "[muse] writing %s, needed once per model\n", path);
        if (muse_build_q1f_file(&e->gguf, path) != 0 || !muse_q1f_valid(&e->gguf, path, &bytes)) return false;
    }
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return false; }
    e->output_q1f = drm_rt_alloc_device(&e->rt, bytes, true);
    bool ok = e->output_q1f && fseek(f, sizeof(muse_q1f_header), SEEK_SET) == 0 && fread(e->output_q1f, 1, bytes, f) == bytes;
    if (!ok) fprintf(stderr, "[muse] cannot load %s\n", path);
    fclose(f);
    return ok;
}

int muse_reserve(muse_engine *e, uint32_t n) {
    uint32_t need = (n + MUSE_PAGE - 1) / MUSE_PAGE;
    if (need > e->max_pages) { fprintf(stderr, "[muse] no room for %u tokens\n", n); return -1; }
    while (e->n_pages < need) {
        void *page = alloc(e, (size_t)e->n_global * MUSE_PAGE_LAYER);
        if (!page) { fprintf(stderr, "[muse] out of memory for keys and values\n"); return -1; }
        e->pages[e->n_pages++] = (uint64_t)(uintptr_t)page;
    }
    return 0;
}

static bool alloc_work(muse_engine *e) {
    const size_t B = MUSE_MAX_BATCH, F = sizeof(float), D = e->D, ff = e->n_ff, q = e->q_dim, kv = e->kv_dim;
    e->max_pages = (e->max_ctx + MUSE_PAGE - 1) / MUSE_PAGE;
    return (e->ring = alloc(e, (size_t)e->n_window * MUSE_RING_LAYER)) &&
           (e->pages = drm_rt_alloc_fine(&e->rt, e->max_pages * sizeof(uint64_t))) &&
           (e->embd = drm_rt_alloc_fine(&e->rt, B * D * F)) &&
           (e->res = alloc(e, B * D * F)) && (e->cur = alloc(e, B * D * F)) &&
           (e->x = alloc(e, B * D / 64 * sizeof(muse_act))) && (e->attn = alloc(e, B * q / 64 * sizeof(muse_act))) &&
           (e->mid = alloc(e, B * ff / 64 * sizeof(muse_act))) &&
           (e->Q = alloc(e, B * q * F)) && (e->gate = alloc(e, B * q * F)) &&
           (e->K = alloc(e, B * kv * F)) && (e->V = alloc(e, B * kv * F)) &&
           (e->ffn_gate = alloc(e, B * ff * F)) && (e->ffn_up = alloc(e, B * ff * F)) &&
           (e->part_o = alloc(e, 16 * 32 * MUSE_MAX_PARTS * 128 * F)) &&
           (e->part_ml = alloc(e, 16 * 32 * MUSE_MAX_PARTS * 2 * F)) && (e->out = drm_rt_alloc_fine(&e->rt, D * F)) && muse_reserve(e, 1) == 0;
}

static bool load_all(muse_engine *e, const muse_load_opts *opts) {
    const muse_gguf *g = &e->gguf;
    if (!sizes_ok(g)) return false;
    e->D = g->n_embd;
    e->n_ff = g->n_ff;
    e->q_dim = g->n_head * g->head_dim;
    e->kv_dim = g->n_head_kv * g->head_dim;
    e->max_ctx = opts->max_ctx ? opts->max_ctx : 131072;

    if (!(e->t_embd = find_tensor(e, "token_embd.weight", g->n_vocab, e->D)) ||
        !(e->t_output = find_tensor(e, "output.weight", g->n_vocab, e->D))) return false;
    void *map = mmap(NULL, g->file_size, PROT_READ, MAP_PRIVATE, g->fd, 0);
    if (map == MAP_FAILED) { perror("[muse] mmap"); return false; }
    e->map = map;
    madvise(map, g->file_size, MADV_RANDOM);

    if (drm_rt_init(&e->rt) != 0) { fprintf(stderr, "[muse] no usable graphics card\n"); return false; }
    if (drm_rt_load_hsaco(&e->rt, opts->hsaco_path) <= 0) {
        fprintf(stderr, "[muse] cannot load the kernels from %s\n", opts->hsaco_path);
        return false;
    }
    if (!find_kernels(e)) return false;

    char path[4096];
    int len = snprintf(path, sizeof(path), "%s%s", opts->q1f_path ? opts->q1f_path : opts->gguf_path, opts->q1f_path ? "" : ".q1f");
    if (len < 0 || (size_t)len >= sizeof(path) || !load_q1f(e, path)) return false;
    if (e->t_output->type == MUSE_T_IQ3_S && !(e->output = load(e, e->t_output, false))) return false;
    if (!load_norm(e, &e->output_norm, "output_norm.weight", e->D)) return false;
    for (uint32_t il = 0; il < g->n_layer; il++) if (!load_layer(e, il)) return false;
    return alloc_work(e);
}

muse_engine *muse_engine_load(const muse_load_opts *opts) {
    muse_engine *e = calloc(1, sizeof(*e));
    if (!e) return NULL;
    if (muse_gguf_open(&e->gguf, opts->gguf_path) != 0) { free(e); return NULL; }
    if (load_all(e, opts)) return e;
    fprintf(stderr, "[muse] cannot load %s\n", opts->gguf_path);
    muse_engine_free(e);
    return NULL;
}

void muse_engine_free(muse_engine *e) {
    if (!e) return;
    drm_rt_shutdown(&e->rt); /* also gives back all graphics memory */
    if (e->map) munmap((void *)e->map, e->gguf.file_size);
    muse_gguf_close(&e->gguf);
    free(e);
}
