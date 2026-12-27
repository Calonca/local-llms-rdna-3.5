/* Runs the layers of the model on the graphics card. The kernels are described in kernels/. */
#include "muse_engine_int.h"

#include <stdio.h>

/* Queue a kernel: gx * gy * gz groups of `size` work items. wait: only after all kernels before it. */
static void run(muse_engine *e, int k, uint32_t gx, uint32_t gy, uint32_t gz, uint16_t size, const void *args, size_t bytes, bool wait) {
    drm_rt_dispatch(&e->rt, k, gx * size, gy, gz, size, 1, 1, 0, args, bytes, wait);
}

/* Y = W * X */
static void mat(muse_engine *e, const muse_mat *m, const muse_act *X, float *Y, bool wait) {
    struct { const void *W, *X; void *Y; uint32_t N, K; float thresh; } a = { m->w, X, Y, m->N, m->K, 0 };
    run(e, e->k_one[m->type], (m->N + 7) / 8, 1, 1, 256, &a, sizeof(a), wait);
}

/* Normalizes and turns the queries, and stores the keys and values */
static void store_kv(muse_engine *e, const muse_layer *L, uint32_t n, uint32_t pos) {
    struct { void *Q, *K, *V, *q_norm, *k_norm, *pages, *ring; uint32_t slot, window, pos, n; float eps, base; }
        a = { e->Q, e->K, e->V, L->q_norm, L->k_norm, e->pages, e->ring, L->slot, L->window, pos, n,
              e->gguf.rms_eps, e->gguf.rope_freq_base };
    run(e, e->k_store_kv, 34, n, 1, 64, &a, sizeof(a), true);
}

static void attention(muse_engine *e, const muse_layer *L, uint32_t n, uint32_t pos) {
    const int *k = L->window ? e->k_window : e->k_global;
    void *kv = L->window ? (void *)e->ring : (void *)e->pages;
    uint32_t keys = pos + n;
    if (L->window && keys > MUSE_WINDOW) keys = MUSE_WINDOW;
    if (keys <= 256) {
        struct { void *Q, *gate, *kv, *out; uint32_t slot, pos, n; } a = { e->Q, e->gate, kv, e->attn, L->slot, pos, n };
        run(e, k[ATTN_ONE], 8, n, 1, 128, &a, sizeof(a), true);
        return;
    }
    uint32_t parts = (keys + 255) / 256;
    if (parts < 4) parts = 4;
    if (parts > MUSE_MAX_PARTS) parts = MUSE_MAX_PARTS;
    struct { void *Q, *kv, *o, *ml; uint32_t slot, pos, n, parts; } a = { e->Q, kv, e->part_o, e->part_ml, L->slot, pos, n, parts };
    run(e, k[ATTN_PARTS], 8, n, parts, 128, &a, sizeof(a), true);
    struct { void *o, *ml, *gate, *out; uint32_t n, parts; } j = { e->part_o, e->part_ml, e->gate, e->attn, n, parts };
    run(e, e->k_join_parts, 32, n, 1, 32, &j, sizeof(j), true);
}

/* mid = SiLU(gate * x) * (up * x) */
static void feed_forward(muse_engine *e, const muse_layer *L, uint32_t n) {
    if (L->ffn_gate.type == L->ffn_up.type && e->k_ffn_one[L->ffn_gate.type] >= 0) {
        struct { const void *gate, *up, *X; void *Y; uint32_t N, K; float thresh; }
            a = { L->ffn_gate.w, L->ffn_up.w, e->x, e->mid, e->n_ff, e->D, 0 };
        run(e, e->k_ffn_one[L->ffn_gate.type], (e->n_ff + 63) / 64, 1, 1, 256, &a, sizeof(a), true);
        return;
    }
    mat(e, &L->ffn_gate, e->x, e->ffn_gate, true);
    mat(e, &L->ffn_up, e->x, e->ffn_up, false);
    struct { void *gate, *up, *out; uint32_t K, n; } a = { e->ffn_gate, e->ffn_up, e->mid, e->n_ff, n };
    run(e, e->k_silu_mul, e->n_ff / 64, n, 1, 32, &a, sizeof(a), true);
}

/* res += rms_norm(cur) * post. x and out get rms_norm(res) * pre; either can be NULL. */
static void add_and_norm(muse_engine *e, uint32_t n, const float *post, const float *pre, muse_act *x, float *out) {
    struct { void *cur, *res; const void *post, *pre; void *x, *out, *copy; uint32_t D, n; float post_eps, pre_eps; }
        a = { e->cur, e->res, post, pre, x, out, NULL, e->D, n, e->gguf.post_norm_eps, e->gguf.rms_eps };
    run(e, e->k_add_norm, 1, n, 1, 256, &a, sizeof(a), true);
}

int muse_forward(muse_engine *e, const int32_t *tokens, uint32_t n, uint32_t pos, bool want_out) {
    if (n != 1 || muse_reserve(e, pos + n) != 0) return -1;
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
        mat(e, &L->q, e->x, e->Q, true);
        mat(e, &L->k, e->x, e->K, false);
        mat(e, &L->v, e->x, e->V, false);
        mat(e, &L->gate, e->x, e->gate, false);
        store_kv(e, L, n, pos);
        attention(e, L, n, pos);
        mat(e, &L->attn_out, e->attn, e->cur, true);
        add_and_norm(e, n, L->post_attn_norm, L->ffn_norm, e->x, NULL);
        feed_forward(e, L, n);
        mat(e, &L->ffn_down, e->mid, e->cur, true);
        if (il + 1 < e->gguf.n_layer) add_and_norm(e, n, L->post_ffn_norm, e->layers[il + 1].attn_norm, e->x, NULL);
        else add_and_norm(e, n, L->post_ffn_norm, e->output_norm, want_out ? e->x : NULL, want_out ? e->out : NULL);
    }
    drm_rt_sync(&e->rt);
    return 0;
}
