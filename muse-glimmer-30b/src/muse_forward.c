/* Runs the layers of the model on the graphics card. The kernels are described in kernels/. */
#include "muse_engine_int.h"

#include <stdio.h>
#include <string.h>

/* Queue a kernel: gx * gy * gz groups of `size` work items. wait: only after all kernels before it. */
static void run(muse_engine *e, int k, uint32_t gx, uint32_t gy, uint32_t gz, uint16_t size, const void *args, size_t bytes, bool wait) {
    drm_rt_dispatch(&e->rt, k, gx * size, gy, gz, size, 1, 1, 0, args, bytes, wait);
}

/* The kernels for more than WIDE tokens want the inputs in another order (kernels/gemm_wmma256.cl).
 * Call this first, for all matrices that have the inputs X. */
enum { WIDE = 96 };
static void prepare(muse_engine *e, const muse_act *X, uint32_t K, uint32_t n) {
    if (n <= WIDE) return;
    struct { const void *X; void *q, *scale; uint32_t K, n; } a = { X, e->wide_q, e->wide_scale, K, n };
    run(e, e->k_widen, (n + 31) / 32, K / 256, 1, 32, &a, sizeof(a), true);
}

/* Y = W * X for n tokens. For more than WIDE tokens, X is only the same as in prepare(). */
static void mat(muse_engine *e, const muse_mat *m, const muse_act *X, float *Y, uint32_t n, bool wait) {
    const muse_many *many = &e->k_many[m->type][n <= 6 ? 0 : n <= 8 ? 1 : n <= 16 ? 2 : n <= WIDE ? 3 : 4];
    if (n > WIDE) {
        struct { const void *W, *q, *scale; void *Y; uint32_t N, K, n; } a = { m->w, e->wide_q, e->wide_scale, Y, m->N, m->K, n };
        run(e, many->k, (m->N + many->rows - 1) / many->rows, 1, 1, 256, &a, sizeof(a), wait);
    } else if (n > 1 && many->rows) {
        struct { const void *W, *X; void *Y; uint32_t N, K, n; } a = { m->w, X, Y, m->N, m->K, n };
        run(e, many->k, (m->N + many->rows - 1) / many->rows, 1, 1, 256, &a, sizeof(a), wait);
    } else {
        for (uint32_t t = 0; t < n; t++) {
            struct { const void *W, *X; void *Y; uint32_t N, K; float thresh; }
                a = { m->w, X + (size_t)t * (m->K / 64), Y + (size_t)t * m->N, m->N, m->K, 0 };
            run(e, e->k_one[m->type], (m->N + 7) / 8, 1, 1, 256, &a, sizeof(a), wait && t == 0);
        }
    }
}

void muse_multiply(muse_engine *e, const muse_mat *m, const muse_act *X, float *Y, uint32_t n, bool wait) { mat(e, m, X, Y, n, wait); }

/* Normalizes and turns the queries, and stores the keys and values */
static void store_kv(muse_engine *e, const muse_layer *L, uint32_t n, uint32_t pos) {
    struct { void *Q, *K, *V, *q_norm, *k_norm, *pages, *ring; uint32_t slot, window, pos, n; float eps, base; }
        a = { e->Q, e->K, e->V, L->q_norm, L->k_norm, e->pages, e->ring, L->slot, L->window, pos, n,
              e->gguf.rms_eps, e->gguf.rope_freq_base };
    run(e, e->k_store_kv, 34, n, 1, 64, &a, sizeof(a), true);
}

/* one_by_one: calculate as for single tokens. ATTN_FEW reads the keys only once for several tokens, but
 * rounds the queries to 8 bits. */
static void attention(muse_engine *e, const muse_layer *L, uint32_t n, uint32_t pos, bool one_by_one) {
    const int *k = L->window ? e->k_window : e->k_global;
    void *kv = L->window ? (void *)e->ring : (void *)e->pages;
    uint32_t keys = pos + n;
    if (L->window && keys > MUSE_WINDOW) keys = MUSE_WINDOW;
    if (n > 16 || keys <= 256) {
        struct { void *Q, *gate, *kv, *out; uint32_t slot, pos, n; } a = { e->Q, e->gate, kv, e->attn, L->slot, pos, n };
        if (n > 16) run(e, k[ATTN_MANY], 2, (n + 7) / 8, 1, 256, &a, sizeof(a), true);
        else run(e, k[ATTN_ONE], 8, n, 1, 128, &a, sizeof(a), true);
        return;
    }
    uint32_t parts = (keys + 255) / 256;
    if (parts < 4) parts = 4;
    if (parts > MUSE_MAX_PARTS) parts = MUSE_MAX_PARTS;
    struct { void *Q, *kv, *o, *ml; uint32_t slot, pos, n, parts; } a = { e->Q, kv, e->part_o, e->part_ml, L->slot, pos, n, parts };
    if (n > 1 && !one_by_one) run(e, k[ATTN_FEW], 4, (n + 7) / 8, parts, 256, &a, sizeof(a), true);
    else run(e, k[ATTN_PARTS], 8, n, parts, 128, &a, sizeof(a), true);
    struct { void *o, *ml, *gate, *out; uint32_t n, parts; } j = { e->part_o, e->part_ml, e->gate, e->attn, n, parts };
    run(e, e->k_join_parts, 32, n, 1, 32, &j, sizeof(j), true);
}

/* mid = SiLU(gate * x) * (up * x), for more than WIDE tokens also in the order of prepare() */
static void feed_forward(muse_engine *e, const muse_layer *L, uint32_t n) {
    const bool same = L->ffn_gate.type == L->ffn_up.type;
    prepare(e, e->x, e->D, n);
    if (n > WIDE && same && e->k_ffn_wide[L->ffn_gate.type] >= 0) {
        struct { const void *gate, *up, *q, *scale; void *Y; uint32_t N, K, n; }
            a = { L->ffn_gate.w, L->ffn_up.w, e->wide_q, e->wide_scale, e->ffn_gate, e->n_ff, e->D, n };
        run(e, e->k_ffn_wide[L->ffn_gate.type], (e->n_ff + 15) / 16, 1, 1, 256, &a, sizeof(a), true);
        struct { void *Y, *q, *scale; uint32_t K, n; } b = { e->ffn_gate, e->wide_q, e->wide_scale, e->n_ff, n };
        run(e, e->k_quant_wide, e->n_ff / 256, n, 1, 64, &b, sizeof(b), true);
        return;
    }
    if (n == 1 && same && e->k_ffn_one[L->ffn_gate.type] >= 0) {
        struct { const void *gate, *up, *X; void *Y; uint32_t N, K; float thresh; }
            a = { L->ffn_gate.w, L->ffn_up.w, e->x, e->mid, e->n_ff, e->D, 0 };
        run(e, e->k_ffn_one[L->ffn_gate.type], (e->n_ff + 63) / 64, 1, 1, 256, &a, sizeof(a), true);
        return;
    }
    mat(e, &L->ffn_gate, e->x, e->ffn_gate, n, true);
    mat(e, &L->ffn_up, e->x, e->ffn_up, n, false);
    struct { void *gate, *up, *out; uint32_t K, n; } a = { e->ffn_gate, e->ffn_up, e->mid, e->n_ff, n };
    run(e, e->k_silu_mul, e->n_ff / 64, n, 1, 32, &a, sizeof(a), true);
    prepare(e, e->mid, e->n_ff, n);
}

/* res += rms_norm(cur) * post, for n tokens from `first` on. x and out get rms_norm(res) * pre; either
 * can be NULL. */
static void add_and_norm(muse_engine *e, uint32_t first, uint32_t n, const float *post, const float *pre, muse_act *x, float *out) {
    struct { void *cur, *res; const void *post, *pre; void *x, *out, *copy; uint32_t D, n; float post_eps, pre_eps; }
        a = { e->cur + (size_t)first * e->D, e->res + (size_t)first * e->D, post, pre, x, out, NULL, e->D, n, e->gguf.post_norm_eps, e->gguf.rms_eps };
    run(e, e->k_add_norm, 1, n, 1, 256, &a, sizeof(a), true);
}

int muse_forward(muse_engine *e, const int32_t *tokens, uint32_t n, uint32_t pos, uint32_t n_out) {
    if (n == 0 || n > e->max_batch || n_out > n || n_out > e->max_outputs || muse_reserve(e, pos + n) != 0) return -1;
    for (uint32_t t = 0; t < n; t++) {
        if (tokens[t] < 0 || (uint32_t)tokens[t] >= e->gguf.n_vocab) { fprintf(stderr, "[muse] no token %d\n", tokens[t]); return -1; }
        const uint8_t *row = e->map + e->gguf.data_offset + e->t_embd->offset + (size_t)tokens[t] * muse_ggml_row_bytes(e->t_embd->type, e->D);
        muse_dequant_row(e->t_embd->type, row, e->embd + (size_t)t * e->D, e->D);
    }
    struct { void *embd, *norm, *res, *x; uint32_t D, n; float eps; }
        a = { e->embd, e->layers[0].attn_norm, e->res, e->x, e->D, n, e->gguf.rms_eps };
    run(e, e->k_embed, 1, n, 1, 256, &a, sizeof(a), true);

    for (uint32_t il = 0; il < e->gguf.n_layer; il++) {
        const muse_layer *L = &e->layers[il];
        prepare(e, e->x, e->D, n);
        mat(e, &L->q, e->x, e->Q, n, true);
        mat(e, &L->k, e->x, e->K, n, false);
        mat(e, &L->v, e->x, e->V, n, false);
        mat(e, &L->gate, e->x, e->gate, n, false);
        store_kv(e, L, n, pos);
        attention(e, L, n, pos, n_out > 1);
        prepare(e, e->attn, e->q_dim, n);
        mat(e, &L->attn_out, e->attn, e->cur, n, true);
        add_and_norm(e, 0, n, L->post_attn_norm, L->ffn_norm, e->x, NULL);
        feed_forward(e, L, n);
        mat(e, &L->ffn_down, e->mid, e->cur, n, true);
        if (il + 1 < e->gguf.n_layer) add_and_norm(e, 0, n, L->post_ffn_norm, e->layers[il + 1].attn_norm, e->x, NULL);
        else if (n_out) add_and_norm(e, n - n_out, n_out, L->post_ffn_norm, e->output_norm, e->x, e->out);
        if (e->drafter) muse_drafter_tap(e, il, n);
        /* Linux stops work on the graphics card that takes longer than 2 seconds */
        if ((n > 16 || e->max_batch < MUSE_MAX_BATCH) && il % 8 == 7) drm_rt_sync(&e->rt);
    }
    if (e->drafter) muse_drafter_store(e, n, pos);
    drm_rt_sync(&e->rt);
    e->out_pos = pos + n - n_out;
    e->n_out = n_out;
    e->n_ahead = 0;
    e->found = false;
    return 0;
}

void muse_engine_while_reading(muse_engine *e, bool (*go_on)(void *arg, uint32_t done, uint32_t n), void *arg) {
    e->go_on = go_on;
    e->go_on_arg = arg;
}

int muse_engine_read(muse_engine *e, const int32_t *tokens, uint32_t n) {
    if (n == 0 || n > e->max_ctx) { fprintf(stderr, "[muse] cannot read %u tokens, the most is %u\n", n, e->max_ctx); return -1; }
    /* At least the last token is read again, for the output */
    uint32_t same = 0;
    while (same < e->pos && same + 1 < n && e->tokens[same] == tokens[same]) same++;
    if (e->drafter && e->picked && same == e->pos && n == same + 1) return muse_read_ahead(e, tokens[same]) == 0 ? (int)same : -1;
    e->picked = false;
    e->draft_random = 0;
    /* The next token sees 2047 before it. A longer text may have overwritten them in the ring. */
    if (e->oldest > 0 && same < e->oldest + MUSE_WINDOW - 1) same = 0;
    e->pos = same;
    if (same == 0) e->oldest = 0;
    while (e->pos < n) {
        uint32_t k = n - e->pos < e->max_batch ? n - e->pos : e->max_batch;
        if (muse_forward(e, tokens + e->pos, k, e->pos, e->pos + k == n) != 0) return -1;
        memcpy(e->tokens + e->pos, tokens + e->pos, k * sizeof(int32_t));
        e->pos += k;
        if (e->pos > MUSE_RING && e->pos - MUSE_RING > e->oldest) e->oldest = e->pos - MUSE_RING;
        if (e->pos < n && e->go_on && !e->go_on(e->go_on_arg, e->pos, n)) return -2;
    }
    return (int)same;
}
