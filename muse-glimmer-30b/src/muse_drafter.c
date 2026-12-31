/* The drafter: a small model (DFlash 2) that guesses several tokens at once. The kernels are described in
 * kernels/drafter.cl.
 *
 * It has no token embeddings and no output matrix, and uses those of the big model. It sees the text only
 * through the outputs of some layers of the big model ("taps"). fc turns the taps of a token into one
 * input, and every layer of the drafter makes keys and values from it.
 *
 * It uses the working memory of the big model, which is free at that time. */
#include "muse_drafter.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

static void run(muse_engine *e, int k, uint32_t gx, uint32_t gy, uint16_t size, const void *args, size_t bytes, bool wait) {
    drm_rt_dispatch(&e->rt, k, gx * size, gy, 1, size, 1, 1, 0, args, bytes, wait);
}

/* ---------------- Loading ---------------- */

static const muse_gguf_tensor *find(const muse_drafter *d, const char *name, uint32_t N, uint32_t K) {
    const muse_gguf_tensor *t = muse_gguf_find(&d->gguf, name);
    if (!t) fprintf(stderr, "[muse] the drafter has no %s\n", name);
    else if (t->dims[0] != K || t->dims[1] * t->dims[2] != N || t->dims[3] != 1) {
        fprintf(stderr, "[muse] the drafter's %s has the wrong size\n", name);
        t = NULL;
    }
    return t;
}

static const char *const tables[2] = { "selector_predecessor.weight", "selector_successor.weight" };

int muse_drafter_open(muse_engine *e, const char *path) {
    muse_drafter *d = e->drafter = calloc(1, sizeof(*d));
    if (!d) return -1;
    if (muse_gguf_open_drafter(&d->gguf, &d->info, path) != 0) { free(d); e->drafter = NULL; return -1; }
    const muse_drafter_info *i = &d->info;
    const char *bad = NULL;
    /* The kernels and the working memory of the big model have these sizes built in */
    if (i->n_embd != e->D || d->gguf.n_vocab != e->gguf.n_vocab) bad = "belongs to another model";
    else if (i->n_layer == 0 || i->n_layer > DRAFTER_LAYERS) bad = "has too many layers";
    else if (i->n_ff == 0 || i->n_ff % 256 || i->n_ff > e->n_ff) bad = "has another feed-forward size";
    else if (i->n_head != 32 || i->n_head_kv != DRAFTER_KV / 128 || i->head_dim != 128) bad = "has other attention heads";
    else if (i->window != MUSE_WINDOW || i->causal) bad = "has another kind of attention";
    else if (i->conv_tokens != 2 || i->conv_group != 16 || i->rank != DRAFTER_RANK || i->top_k != MUSE_DRAFT_TOP) bad = "is no DFlash 2 drafter of the known shape";
    else if (i->logit_scale != 0 || i->final_logit_softcap != 0) bad = "scales its output, which the engine does not do";
    else if (i->block < 2 || i->mask_id < 0 || (uint32_t)i->mask_id >= e->gguf.n_vocab) bad = "has no mask token or block size";
    else if (i->n_taps == 0 || i->n_taps > DRAFTER_TAPS) bad = "needs too many layers of the model";
    else if (!(i->rms_eps > 0) || !(i->rope_freq_base > 1)) bad = "lacks settings";
    /* tap l is the input of layer l of the big model, so the output of layer l - 1 */
    for (uint32_t k = 0; k < i->n_taps && !bad; k++) if (i->taps[k] == 0 || i->taps[k] >= e->gguf.n_layer) bad = "needs a layer that the model does not have";
    if (bad) fprintf(stderr, "[muse] %s: this drafter %s\n", path, bad);
    return bad ? -1 : 0;
}

uint64_t muse_drafter_weights(const muse_engine *e) {
    uint64_t bytes = 0;
    if (!e->drafter) return 0;
    const muse_gguf *g = &e->drafter->gguf;
    for (uint32_t i = 0; i < g->n_tensors; i++)
        if (strcmp(g->tensors[i].name, tables[0]) && strcmp(g->tensors[i].name, tables[1])) bytes += g->tensors[i].nbytes;
    return bytes;
}

static size_t taps_bytes(const muse_engine *e) { return (size_t)MUSE_MAX_BATCH * e->drafter->info.n_taps * (e->D / 64) * sizeof(muse_act); }

uint64_t muse_drafter_bytes(const muse_engine *e) {
    if (!e->drafter) return 0;
    /* The tables of the selector stay in the file, but writing is slow if they are not in memory */
    return muse_drafter_weights(e) + 2 * (uint64_t)e->gguf.n_vocab * DRAFTER_RANK * 2 + e->drafter->info.n_layer * (uint64_t)DRAFTER_RING + taps_bytes(e);
}

static void *load(muse_engine *e, const char *name, uint32_t type, uint32_t N, uint32_t K) {
    const muse_gguf_tensor *t = find(e->drafter, name, N, K);
    if (t && t->type != type) {
        fprintf(stderr, "[muse] the drafter's %s is %s, not %s\n", name, muse_ggml_type_name(t->type), type == MUSE_T_F32 ? "F32" : "BF16");
        t = NULL;
    }
    void *p = t ? drm_rt_alloc_device(&e->rt, t->nbytes, true) : NULL;
    return p && muse_gguf_read_tensor(&e->drafter->gguf, t, p) == 0 ? p : NULL;
}

static bool load_mat(muse_engine *e, muse_mat *m, const char *name, uint32_t N, uint32_t K) {
    const muse_gguf_tensor *t = find(e->drafter, name, N, K);
    if (t && (t->type >= MUSE_N_TYPES || !e->k_many[t->type][0].rows)) {
        fprintf(stderr, "[muse] the drafter's %s: there is no kernel for many tokens in the format %s\n", name, muse_ggml_type_name(t->type));
        t = NULL;
    }
    if (!t) return false;
    *m = (muse_mat){ drm_rt_alloc_device(&e->rt, t->nbytes, true), t->type, N, K };
    return m->w && muse_gguf_read_tensor(&e->drafter->gguf, t, m->w) == 0;
}

static bool load_layer(muse_engine *e, uint32_t il) {
    drafter_layer *L = &e->drafter->layers[il];
    const uint32_t D = e->D, ff = e->drafter->info.n_ff;
    /* The *_conv_base tensors are [2 sides, 2 tokens, D], *_conv_proj makes the part that depends on the text */
    const struct { const char *name; void *out; uint32_t type, N, K; } parts[] = {
        { "attn_norm.weight", &L->attn_norm, MUSE_T_F32, 1, D }, { "ffn_norm.weight", &L->ffn_norm, MUSE_T_F32, 1, D },
        { "attn_q_norm.weight", &L->q_norm, MUSE_T_F32, 1, 128 }, { "attn_k_norm.weight", &L->k_norm, MUSE_T_F32, 1, 128 },
        { "attn_conv_base", &L->attn_mix, MUSE_T_F32, 4, D }, { "ffn_conv_base", &L->ffn_mix, MUSE_T_F32, 4, D },
        { "attn_conv_proj.weight", &L->attn_dyn, MUSE_T_BF16, D / 4, D }, { "ffn_conv_proj.weight", &L->ffn_dyn, MUSE_T_BF16, D / 4, D } };
    const struct { const char *name; muse_mat *out; uint32_t N, K; } mats[] = {
        { "attn_q", &L->q, 4096, D }, { "attn_k", &L->k, DRAFTER_KV, D }, { "attn_v", &L->v, DRAFTER_KV, D }, { "attn_output", &L->attn_out, D, 4096 },
        { "ffn_gate", &L->ffn_gate, ff, D }, { "ffn_up", &L->ffn_up, ff, D }, { "ffn_down", &L->ffn_down, D, ff } };
    char name[96];
    for (size_t i = 0; i < sizeof(parts) / sizeof(parts[0]); i++) {
        snprintf(name, sizeof(name), "blk.%u.%s", il, parts[i].name);
        void *p = load(e, name, parts[i].type, parts[i].N, parts[i].K);
        if (!p) return false;
        memcpy(parts[i].out, &p, sizeof(p));
    }
    for (size_t i = 0; i < sizeof(mats) / sizeof(mats[0]); i++) {
        snprintf(name, sizeof(name), "blk.%u.%s.weight", il, mats[i].name);
        if (!load_mat(e, mats[i].out, name, mats[i].N, mats[i].K)) return false;
    }
    return true;
}

/* The two tables of the selector are only read by the CPU, a few rows per guess */
static bool map_tables(muse_drafter *d) {
    const uint16_t **out[2] = { &d->before, &d->after };
    void *map = mmap(NULL, d->gguf.file_size, PROT_READ, MAP_PRIVATE, d->gguf.fd, 0);
    if (map == MAP_FAILED) { perror("[muse] mmap"); return false; }
    d->map = map;
    for (int i = 0; i < 2; i++) {
        const muse_gguf_tensor *t = find(d, tables[i], d->gguf.n_vocab, DRAFTER_RANK);
        if (!t) return false;
        if (t->type != MUSE_T_BF16) { fprintf(stderr, "[muse] the drafter's %s is not BF16\n", tables[i]); return false; }
        const size_t at = d->gguf.data_offset + t->offset, page = at & ~(size_t)4095;
        *out[i] = (const uint16_t *)(const void *)(d->map + at);
        madvise((uint8_t *)map + page, t->nbytes + (at - page), MADV_WILLNEED);
    }
    return true;
}

int muse_drafter_load(muse_engine *e) {
    muse_drafter *d = e->drafter;
    const struct { const char *name; int *k; } kernels[] = {
        { "drafter_tap", &d->k_tap }, { "dense_bf16", &d->k_bf16 }, { "drafter_norm", &d->k_norm }, { "drafter_mix_before", &d->k_mix_before },
        { "drafter_mix_after", &d->k_mix_after }, { "drafter_rope", &d->k_rope }, { "drafter_attention", &d->k_attention } };
    for (size_t i = 0; i < sizeof(kernels) / sizeof(kernels[0]); i++) {
        *kernels[i].k = hsa_rt_find_kernel(&e->rt, kernels[i].name);
        if (*kernels[i].k < 0 || e->rt.kernels[*kernels[i].k].prv_sz) { fprintf(stderr, "[muse] cannot use the kernel %s\n", kernels[i].name); return -1; }
    }
    const uint32_t D = e->D;
    bool ok = map_tables(d) && load_mat(e, &d->fc, "fc.weight", D, d->info.n_taps * D) &&
              (d->fc_norm = load(e, "enc.output_norm.weight", MUSE_T_F32, 1, D)) &&
              (d->output_norm = load(e, "output_norm.weight", MUSE_T_F32, 1, D)) &&
              (d->selector = load(e, "selector_hidden.weight", MUSE_T_BF16, DRAFTER_RANK, D));
    for (uint32_t il = 0; il < d->info.n_layer && ok; il++) ok = load_layer(e, il);
    ok = ok && (d->taps = drm_rt_alloc_device(&e->rt, taps_bytes(e), false)) &&
         (d->ring = drm_rt_alloc_device(&e->rt, (size_t)d->info.n_layer * DRAFTER_RING, false)) &&
         (d->gate = drm_rt_alloc_fine(&e->rt, MUSE_MAX_DRAFT * DRAFTER_RANK * sizeof(float)));
    if (!ok) { fprintf(stderr, "[muse] cannot load the drafter\n"); return -1; }
    if (e->n_draft >= d->info.block) e->n_draft = d->info.block - 1;
    e->guess = muse_guess;
    return 0;
}

void muse_drafter_free(muse_engine *e) {
    muse_drafter *d = e->drafter;
    if (!d) return;
    if (d->map) munmap((void *)d->map, d->gguf.file_size);
    muse_gguf_close(&d->gguf);
    free(d);
    e->drafter = NULL;
}

/* ---------------- The text ---------------- */

void muse_drafter_tap(muse_engine *e, uint32_t il, uint32_t n) {
    const muse_drafter *d = e->drafter;
    for (uint32_t k = 0; k < d->info.n_taps; k++) {
        if (d->info.taps[k] != il + 1) continue;
        struct { const void *x; void *out; uint32_t D, n, taps, tap; } a = { e->res, d->taps, e->D, n, d->info.n_taps, k };
        run(e, d->k_tap, e->D / 64, n, 32, &a, sizeof(a), true);
    }
}

static void rms_norm(muse_engine *e, const float *x, const float *w, float *out, muse_act *out_q8, uint32_t n) {
    struct { const void *x, *w; void *out, *out_q8; uint32_t D, n; float eps; } a = { x, w, out, out_q8, e->D, n, e->drafter->info.rms_eps };
    run(e, e->drafter->k_norm, 1, n, 256, &a, sizeof(a), true);
}

/* ring: NULL for the block, else only the keys and values of the text */
static void rope(muse_engine *e, const drafter_layer *L, uint8_t *ring, uint32_t n, uint32_t pos) {
    struct { void *Q, *K, *V, *q_norm, *k_norm, *ring; uint32_t pos, n; float eps, base; }
        a = { e->Q, e->K, e->V, L->q_norm, L->k_norm, ring, pos, n, e->drafter->info.rms_eps, e->drafter->info.rope_freq_base };
    run(e, e->drafter->k_rope, ring ? 8 : 40, n, 64, &a, sizeof(a), true);
}

/* Tokens that turn out not to belong to the text are stored too. The next ones overwrite them, and the
 * drafter only looks at what comes before its block. */
void muse_drafter_store(muse_engine *e, uint32_t n, uint32_t pos) {
    const muse_drafter *d = e->drafter;
    for (uint32_t t = 0; t < n; t += DRAFTER_PIECE) {
        const uint32_t m = n - t < DRAFTER_PIECE ? n - t : DRAFTER_PIECE;
        muse_multiply(e, &d->fc, d->taps + (size_t)t * (d->fc.K / 64), e->cur, m, true);
        rms_norm(e, e->cur, d->fc_norm, NULL, e->mid, m);
        for (uint32_t il = 0; il < d->info.n_layer; il++) {
            muse_multiply(e, &d->layers[il].k, e->mid, e->K, m, true);
            muse_multiply(e, &d->layers[il].v, e->mid, e->V, m, false);
            rope(e, &d->layers[il], d->ring + (size_t)il * DRAFTER_RING, m, pos + t);
        }
    }
}

/* ---------------- The guesses ---------------- */

static void mul_bf16(muse_engine *e, const void *W, const float *X, float *Y, uint32_t N, uint32_t n) {
    struct { const void *W, *X; void *Y; uint32_t N, K, n; } a = { W, X, Y, N, e->D, n };
    run(e, e->drafter->k_bf16, (N + 7) / 8, 1, 256, &a, sizeof(a), true);
}

/* The start of a part of a layer: cur -> x, and gate gets the numbers for both mixes */
static void mix_before(muse_engine *e, const void *dyn, const float *base, uint32_t n) {
    mul_bf16(e, dyn, e->cur, e->gate, e->D / 4, n);
    struct { const void *x, *dyn, *base; void *out; uint32_t D, n; } a = { e->cur, e->gate, base, e->x, e->D, n };
    run(e, e->drafter->k_mix_before, e->D / 64, n, 32, &a, sizeof(a), true);
}

/* The end: ffn_up is added to res, and normalized for the next part */
static void mix_after(muse_engine *e, const float *base, const float *norm, float *out, muse_act *out_q8, uint32_t n, bool last) {
    struct { const void *x, *dyn, *base; void *res; const void *w; void *out, *out_q8; uint32_t D, n, skip; float eps; }
        a = { e->ffn_up, e->gate, base, e->res, norm, out, out_q8, e->D, n, last, e->drafter->info.rms_eps };
    run(e, e->drafter->k_mix_after, 1, n, 256, &a, sizeof(a), true);
}

/* Runs the drafter for `token` at the end of the text and n mask tokens behind it. The results for the mask
 * tokens go to `out` and x, as the ones of the big model do. */
static void forward(muse_engine *e, int32_t token, uint32_t n) {
    const muse_drafter *d = e->drafter;
    const uint32_t D = e->D, ff = d->info.n_ff, block = n + 1;
    const uint8_t *table = e->map + e->gguf.data_offset + e->t_embd->offset;
    const size_t row = muse_ggml_row_bytes(e->t_embd->type, D);
    /* The big model normalizes the embeddings, the drafter takes them as they are */
    for (uint32_t t = 0; t < block; t++) {
        if (t < 2) muse_dequant_row(e->t_embd->type, table + (size_t)(t ? d->info.mask_id : token) * row, e->res + (size_t)t * D, D);
        else memcpy(e->res + (size_t)t * D, e->res + D, D * sizeof(float));
    }
    rms_norm(e, e->res, d->layers[0].attn_norm, e->cur, NULL, block);
    for (uint32_t il = 0; il < d->info.n_layer; il++) {
        const drafter_layer *L = &d->layers[il];
        const bool last = il + 1 == d->info.n_layer;
        mix_before(e, L->attn_dyn, L->attn_mix, block);
        muse_multiply(e, &L->q, e->x, e->Q, block, true);
        muse_multiply(e, &L->k, e->x, e->K, block, false);
        muse_multiply(e, &L->v, e->x, e->V, block, false);
        rope(e, L, NULL, block, e->pos);
        struct { const void *Q, *K, *V, *ring; void *out; uint32_t pos, n; }
            a = { e->Q, e->K, e->V, d->ring + (size_t)il * DRAFTER_RING, e->attn, e->pos, block };
        run(e, d->k_attention, 8, block, 256, &a, sizeof(a), true);
        muse_multiply(e, &L->attn_out, e->attn, e->ffn_up, block, true);
        mix_after(e, L->attn_mix, L->ffn_norm, e->cur, NULL, block, false);

        mix_before(e, L->ffn_dyn, L->ffn_mix, block);
        muse_multiply(e, &L->ffn_gate, e->x, e->ffn_gate, block, true);
        muse_multiply(e, &L->ffn_up, e->x, e->ffn_up, block, false);
        struct { void *gate, *up, *out; uint32_t K, n; } s = { e->ffn_gate, e->ffn_up, e->mid, ff, block };
        run(e, e->k_silu_mul, ff / 64, block, 32, &s, sizeof(s), true);
        muse_multiply(e, &L->ffn_down, e->mid, e->ffn_up, block, true);
        mix_after(e, L->ffn_mix, last ? d->output_norm : d->layers[il + 1].attn_norm, last ? e->out : e->cur, last ? e->x : NULL, block, last);
    }
    mul_bf16(e, d->selector, e->out, d->gate, DRAFTER_RANK, n);
}

static float bf16(uint16_t v) {
    union { uint32_t u; float f; } x = { .u = (uint32_t)v << 16 };
    return x.f;
}

/* Keeps the k candidates with the highest values, in no order */
static int keep_best(muse_candidate *c, int n, int k) {
    if (n <= k) return n;
    for (int i = k; i < n; i++) {
        int least = 0;
        for (int j = 1; j < k; j++) if (c[j].logit < c[least].logit) least = j;
        if (c[i].logit > c[least].logit) c[least] = c[i];
    }
    return k;
}

/* The selector: how likely a token is also depends on the one before it. The value of token b after token a
 * is the plain output for b + the sum of before[a] * gate * after[b]. The chances come from this sum as it
 * is: the scale and the limit of the big model's output do not belong to the drafter. This walks through the guesses, and
 * picks one after the other as the big model would, so that it agrees with most of them.
 *
 * It stops when a guess would hardly be used: only if all guesses before it are right, too. The chance for that is
 * about the product of the drafter's own chances. This is decided before the token is drawn. With the drawn
 * token in the decision, the text would no longer have the chances of the big model.
 * Returns the number of guesses, or -1. */
int muse_guess(muse_engine *e, int32_t token, uint32_t n) {
    const muse_drafter *d = e->drafter;
    forward(e, token, n);
    muse_find_candidates(e, n);
    int32_t last = token;
    float used = 1; /* the chance that all guesses so far are right */
    for (uint32_t t = 0; t < n; t++) {
        muse_candidate c[MUSE_MAX_CANDIDATES];
        const uint16_t *a = d->before + (size_t)last * DRAFTER_RANK;
        float with[DRAFTER_RANK];
        for (int r = 0; r < DRAFTER_RANK; r++) with[r] = bf16(a[r]) * d->gate[t * DRAFTER_RANK + r];
        int k = keep_best(c, muse_list_candidates(e, t, c, true), MUSE_DRAFT_TOP);
        for (int i = 0; i < k; i++) {
            const uint16_t *b = d->after + (size_t)c[i].id * DRAFTER_RANK;
            float sum = c[i].logit;
            for (int r = 0; r < DRAFTER_RANK; r++) sum += with[r] * bf16(b[r]);
            c[i].logit = sum;
        }
        muse_sort_candidates(c, k);
        float all = 0;
        for (int i = 0; i < k; i++) all += expf(c[i].logit - c[0].logit);
        e->draft[t].sure = 1 / all;
        used /= all;
        if (t >= e->least_draft && used < e->draft_limit) return (int)t;
        k = muse_apply_sampling(e, c, k, e->pos + 1 + t, &e->sampling);
        if (k == 0) return -1;
        muse_draft *out = &e->draft[t];
        memcpy(out->from, c, (size_t)k * sizeof(*c));
        out->n = k;
        out->id = last = e->tokens[e->pos + 1 + t] = muse_pick(c, k, &e->draft_random);
    }
    return (int)n;
}
