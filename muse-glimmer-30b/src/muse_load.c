/* Loads a model into graphics memory, and gives the memory back */
#define _GNU_SOURCE
#include "muse_engine_int.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

/* The weight formats that have kernels. ffn: also one for the feed-forward part. many: also for many
 * tokens. */
static const struct { uint32_t type; const char *name; bool ffn, many; } formats[] = {
    { MUSE_T_IQ2_XXS, "iq2xxs", true, true }, { MUSE_T_IQ2_S, "iq2s", true, true }, { MUSE_T_IQ3_XXS, "iq3xxs", true, true },
    { MUSE_T_IQ3_S, "iq3s", true, true }, { MUSE_T_Q4_K, "q4k", true, true }, { MUSE_T_Q3_K, "q3k", true, false },
    { MUSE_T_IQ2_XS, "iq2xs", false, true }, { MUSE_T_Q2_K, "q2k", false, false }, { MUSE_T_Q2_0, "q20", false, false },
    { MUSE_T_IQ1_S, "iq1s", false, true }, { MUSE_T_IQ1_M, "iq1m", false, false }, { MUSE_T_IQ4_XS, "iq4xs", false, true },
    { MUSE_T_Q5_K, "q5k", false, true }, { MUSE_T_Q8_0, "q80", false, false } };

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
    for (int t = 0; t < MUSE_N_TYPES; t++) e->k_one[t] = e->k_ffn_one[t] = e->k_ffn_wide[t] = e->k_exact[t] = -1;
    for (size_t i = 0; i < sizeof(formats) / sizeof(formats[0]); i++) {
        uint32_t t = formats[i].type;
        e->k_one[t] = find_kernel(e, "dense_gemv_", formats[i].name, &ok);
        if (formats[i].ffn) e->k_ffn_one[t] = find_kernel(e, "ffn_gu_silu_q8_", formats[i].name, &ok);
        if (!formats[i].many) continue;
        static const struct { const char *name; uint32_t rows; } few[3][3] = {
            { { "dense_check_b8_", 128 }, { "dense_check_b8_", 128 }, { "dense_check_b16_", 64 } },
            { { "dense_gemv_b8_", 8 }, { "dense_wmma_v8_", 32 }, { "dense_wmma_v16_", 32 } },
            { { "dense_wmma128_", 64 }, { "dense_wmma128_", 64 }, { "dense_wmma128_", 64 } } };
        /* Q4_K has its own kernels for up to 16 tokens. Q5_K has none: the model file that has it
         * uses it only for small matrices, and the kernel for 17 to 96 tokens does these too. */
        int own = t == MUSE_T_Q4_K ? 1 : t == MUSE_T_Q5_K ? 2 : 0;
        for (int j = 0; j < 3; j++) e->k_many[t][j] = (muse_many){ find_kernel(e, few[own][j].name, formats[i].name, &ok), few[own][j].rows };
        e->k_many[t][3] = (muse_many){ find_kernel(e, "dense_wmma128_", formats[i].name, &ok), 64 };
        e->k_many[t][4] = (muse_many){ find_kernel(e, "dense_wmma256_s256_", formats[i].name, &ok), 32 };
        if (formats[i].ffn && !own) e->k_ffn_wide[t] = find_kernel(e, "dense_wmma256_s256_ffn_gu_", formats[i].name, &ok);
    }
    static const char *attention[ATTN_KINDS] = { "gated_q8", "splitk", "prefill_wmma_q8" };
    for (int i = 0; i < ATTN_KINDS; i++) {
        e->k_window[i] = find_kernel(e, "flash_attn_swa_", attention[i], &ok);
        e->k_global[i] = find_kernel(e, "flash_attn_global_", attention[i], &ok);
    }
    e->k_attn_few   = find_kernel(e, "flash_attn_few_wmma", "", &ok);
    e->k_widen      = find_kernel(e, "repack_q8_64_to_256", "", &ok);
    e->k_quant_wide = find_kernel(e, "quant_f16_to_q8_256", "", &ok);
    e->k_embed      = find_kernel(e, "embed_rms_norm_q8", "", &ok);
    e->k_store_kv   = find_kernel(e, "qk_norm_rope_kv_q8", "", &ok);
    e->k_join_parts = find_kernel(e, "flash_attn_splitk_reduce_gated_q8", "", &ok);
    e->k_add_norm   = find_kernel(e, "post_norm_add_pre_norm_q8", "", &ok);
    e->k_silu_mul   = find_kernel(e, "silu_mul_quant_q8", "", &ok);
    e->k_rough      = find_kernel(e, "lm_head_q1f_top", "", &ok);
    e->k_rough_many = find_kernel(e, "lm_head_q1f_top_wmma", "", &ok);
    e->k_select     = find_kernel(e, "lm_select_top_pairs", "", &ok);
    e->k_exact[MUSE_T_IQ3_S]   = find_kernel(e, "lm_head_stage2_", "iq3s", &ok);
    e->k_exact[MUSE_T_IQ3_XXS] = find_kernel(e, "lm_head_stage2_", "iq3xxs", &ok);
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
    if (!e->k_many[t->type][0].rows) e->max_batch = 16; /* the one-token kernel takes long for many */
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

/* A buffer for values between the kernels. Its size is kept for sizes_fit. */
static bool work(muse_engine *e, void *out, size_t bytes, bool cpu) {
    void *p = cpu ? drm_rt_alloc_fine(&e->rt, bytes) : alloc(e, bytes);
    memcpy(out, &p, sizeof(p));
    if (p) e->work[e->n_work++] = (muse_work){ p, bytes };
    return p != NULL;
}

/* lm_head_q1f_top gives all of the first 4096 tokens, then the best 8 of every 256 */
static uint32_t n_rough(const muse_engine *e) {
    uint32_t groups = (e->gguf.n_vocab + 255) / 256;
    return groups > 16 ? 4096 + (groups - 16) * 8 : groups * 256;
}

static bool alloc_work(muse_engine *e) {
    const size_t B = MUSE_MAX_BATCH, F = sizeof(float), D = e->D, ff = e->n_ff, q = e->q_dim, kv = e->kv_dim, P = 16 * 32 * MUSE_MAX_PARTS;
    size_t wide = ff > q ? ff : q; /* the widest inputs of a matrix */
    if (D > wide) wide = D;
    e->max_pages = (e->max_ctx + MUSE_PAGE - 1) / MUSE_PAGE;
    e->n_rough = n_rough(e);
    const size_t O = e->max_outputs, C = O * MUSE_MAX_CANDIDATES;
    bool ok = work(e, &e->rough, O * e->n_rough * F, false) && work(e, &e->rough_id, O * e->n_rough * 4, false) &&
              work(e, &e->best, C * 4, true) && work(e, &e->n_best, O * 4, true) && work(e, &e->more, O * 4, true) &&
              work(e, &e->exact_id, C * 4, true) && work(e, &e->exact, C * F, true) && work(e, &e->n_exact, O * 4, true);
    for (size_t i = 0; ok && i < O; i++) e->more[i] = -1;
    return ok && work(e, &e->ring, (size_t)e->n_window * MUSE_RING_LAYER, false) && work(e, &e->pages, e->max_pages * sizeof(uint64_t), true) &&
           work(e, &e->embd, B * D * F, true) && work(e, &e->res, B * D * F, false) && work(e, &e->cur, B * D * F, false) &&
           work(e, &e->x, B * D / 64 * sizeof(muse_act), false) && work(e, &e->attn, B * q / 64 * sizeof(muse_act), false) &&
           work(e, &e->mid, B * ff / 64 * sizeof(muse_act), false) &&
           work(e, &e->Q, B * q * F, false) && work(e, &e->gate, B * q * F, false) &&
           work(e, &e->K, B * kv * F, false) && work(e, &e->V, B * kv * F, false) &&
           work(e, &e->ffn_gate, B * ff * F, false) && work(e, &e->ffn_up, B * ff * F, false) &&
           work(e, &e->wide_q, B * wide, false) && work(e, &e->wide_scale, B * wide / 256 * F, false) &&
           work(e, &e->part_o, P * 128 * F, false) && work(e, &e->part_ml, P * 2 * F, false) &&
           work(e, &e->out, O * D * F, true) && muse_reserve(e, 1) == 0;
}

static bool fits(const muse_engine *e, const void *p, size_t bytes) {
    for (int i = 0; i < e->n_work; i++) if (e->work[i].p == p) return bytes <= e->work[i].bytes;
    return false;
}

/* A kernel that writes behind a buffer damages others, and can stop the graphics card. So this goes
 * through the matrices as they were loaded, and compares what the kernels touch for the largest
 * number of tokens with the size of the buffers. */
static bool sizes_fit(const muse_engine *e) {
    const size_t B = e->max_batch, F = sizeof(float), O = e->max_outputs, C = O * MUSE_MAX_CANDIDATES;
    bool ok = fits(e, e->ring, (size_t)e->n_window * MUSE_RING_LAYER) && fits(e, e->pages, (size_t)e->max_pages * sizeof(uint64_t)) &&
              fits(e, e->part_o, (size_t)16 * 32 * MUSE_MAX_PARTS * 128 * F) && fits(e, e->part_ml, (size_t)16 * 32 * MUSE_MAX_PARTS * 2 * F) &&
              fits(e, e->embd, B * e->D * F) && fits(e, e->res, B * e->D * F) && fits(e, e->out, O * e->D * F) &&
              fits(e, e->rough, O * n_rough(e) * F) && fits(e, e->rough_id, O * n_rough(e) * 4) && fits(e, e->x, O * e->D / 64 * sizeof(muse_act)) &&
              fits(e, e->best, C * 4) && fits(e, e->exact_id, C * 4) && fits(e, e->exact, C * F);
    for (uint32_t il = 0; il < e->gguf.n_layer && ok; il++) {
        const muse_layer *L = &e->layers[il];
        const struct { const muse_mat *m; const muse_act *in; const float *out; } uses[] = {
            { &L->q, e->x, e->Q }, { &L->k, e->x, e->K }, { &L->v, e->x, e->V }, { &L->gate, e->x, e->gate },
            { &L->attn_out, e->attn, e->cur }, { &L->ffn_gate, e->x, e->ffn_gate }, { &L->ffn_up, e->x, e->ffn_up },
            { &L->ffn_down, e->mid, e->cur } };
        for (size_t i = 0; i < sizeof(uses) / sizeof(uses[0]); i++) {
            const size_t N = uses[i].m->N, K = uses[i].m->K;
            ok = ok && K % 256 == 0 && fits(e, uses[i].in, B * K / 64 * sizeof(muse_act)) && fits(e, uses[i].out, B * N * F) &&
                 fits(e, e->wide_q, B * K) && fits(e, e->wide_scale, B * K / 256 * F);
        }
        ok = ok && L->slot < (L->window ? e->n_window : e->n_global);
    }
    if (!ok) fprintf(stderr, "[muse] the buffers are too small for this model\n");
    return ok;
}

/* Kilobytes in the lines of /proc/meminfo that start with this name, in bytes */
static uint64_t meminfo(const char *name) {
    char line[256];
    unsigned long long kb = 0;
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    while (fgets(line, sizeof(line), f))
        if (!strncmp(line, name, strlen(name)) && sscanf(line + strlen(name), ": %llu", &kb) == 1) break;
    fclose(f);
    return (uint64_t)kb << 10;
}

/* Linux stops programs when memory runs out, and not always the one that took it. So this looks before
 * anything is loaded, and counts the keys and values of the longest text that is allowed. */
static bool enough_memory(const muse_engine *e) {
    const uint64_t pages = (e->max_ctx + MUSE_PAGE - 1) / MUSE_PAGE, mib = 1 << 20;
    uint32_t window = 0;
    for (uint32_t il = 0; il < e->gguf.n_layer; il++) window += e->gguf.is_swa[il];
    const uint64_t weights = e->gguf.file_size - e->t_embd->nbytes; /* the input table stays in the file */
    const uint64_t on_card = weights + muse_drafter_weights(e);
    const uint64_t need = weights + muse_drafter_bytes(e) + (uint64_t)e->gguf.n_vocab * e->D / 6 +
                          window * (uint64_t)MUSE_RING_LAYER + pages * (e->gguf.n_layer - window) * MUSE_PAGE_LAYER + 512 * mib;
    /* vram_cap is what was free on the card at the start, without 512 MB for the desktop. Only weights go there. */
    const uint64_t card = e->rt.vram_cap < on_card ? e->rt.vram_cap : on_card;
    /* The graphics driver keeps memory of programs that have ended, and gives it to the next one */
    const uint64_t system = meminfo("MemAvailable") + meminfo("GPUReclaim"), spare = 1024 * mib;
    if (!system || need + spare <= system + card) return true;
    fprintf(stderr, "[muse] not enough memory: the model%s and a context of %u tokens need %.1f GB, and %.1f GB should stay free for "
            "other programs. There are %.1f GB: %.1f GB on the card and %.1f GB of system memory. Close programs%s or take a smaller context.\n",
            e->drafter ? ", the drafter" : "", e->max_ctx, (double)need / 1e9, (double)spare / 1e9, (double)(system + card) / 1e9,
            (double)card / 1e9, (double)system / 1e9, e->drafter ? ", leave out the drafter" : "");
    return false;
}

static bool load_all(muse_engine *e, const muse_load_opts *opts) {
    const muse_gguf *g = &e->gguf;
    if (!sizes_ok(g)) return false;
    e->D = g->n_embd;
    e->n_ff = g->n_ff;
    e->q_dim = g->n_head * g->head_dim;
    e->kv_dim = g->n_head_kv * g->head_dim;
    e->max_ctx = opts->max_ctx ? opts->max_ctx : 131072;
    e->max_batch = MUSE_MAX_BATCH;
    e->max_outputs = 1;
    if (opts->drafter_path) {
        if (muse_drafter_open(e, opts->drafter_path) != 0) return false;
        e->n_draft = opts->n_draft ? opts->n_draft : MUSE_MAX_DRAFT;
        if (e->n_draft > MUSE_MAX_DRAFT) e->n_draft = MUSE_MAX_DRAFT;
        /* Up to 8 tokens, so 7 guesses, go through the same kernels. More are worth it only if the drafter is sure. */
        e->least_draft = 5;
        e->draft_limit = 0.4f;
        e->max_outputs = e->n_draft + 1;
    }
    if (opts->n_outputs > e->max_outputs) e->max_outputs = opts->n_outputs < MUSE_MAX_BATCH ? opts->n_outputs : MUSE_MAX_BATCH;
    if (!(e->tokens = malloc(e->max_ctx * sizeof(int32_t)))) return false;

    if (!(e->t_embd = find_tensor(e, "token_embd.weight", g->n_vocab, e->D)) ||
        !(e->t_output = find_tensor(e, "output.weight", g->n_vocab, e->D))) return false;
    void *map = mmap(NULL, g->file_size, PROT_READ, MAP_PRIVATE, g->fd, 0);
    if (map == MAP_FAILED) { perror("[muse] mmap"); return false; }
    e->map = map;
    madvise(map, g->file_size, MADV_RANDOM);

    if (drm_rt_init(&e->rt) != 0) { fprintf(stderr, "[muse] no usable graphics card\n"); return false; }
    if (!enough_memory(e)) return false;
    if (drm_rt_load_hsaco(&e->rt, opts->hsaco_path) <= 0) {
        fprintf(stderr, "[muse] cannot load the kernels from %s\n", opts->hsaco_path);
        return false;
    }
    if (!find_kernels(e)) return false;

    char path[4096];
    int len = snprintf(path, sizeof(path), "%s%s", opts->q1f_path ? opts->q1f_path : opts->gguf_path, opts->q1f_path ? "" : ".q1f");
    if (len < 0 || (size_t)len >= sizeof(path) || !load_q1f(e, path)) return false;
    if (e->t_output->type < MUSE_N_TYPES && e->k_exact[e->t_output->type] >= 0 && !(e->output = load(e, e->t_output, false))) return false;
    if (!load_norm(e, &e->output_norm, "output_norm.weight", e->D)) return false;
    for (uint32_t il = 0; il < g->n_layer; il++) if (!load_layer(e, il)) return false;
    return alloc_work(e) && sizes_fit(e) && (!e->drafter || muse_drafter_load(e) == 0);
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
    muse_drafter_free(e);
    muse_gguf_close(&e->gguf);
    free(e->tokens);
    free(e);
}
