/* What the files of the engine share. Programs use muse_engine.h. */
#ifndef MUSE_ENGINE_INT_H
#define MUSE_ENGINE_INT_H

#include "hsa_rt.h"
#include "muse_engine.h"
#include "muse_gguf.h"

enum {
    MUSE_MAX_LAYERS = 64,
    MUSE_MAX_BATCH  = 256,     /* tokens at once */
    MUSE_MAX_PARTS  = 32,      /* parts of the keys in kernels/attention.cl */
    MUSE_N_TYPES    = 64,      /* size of tables with one entry per weight format */
    MUSE_RING       = 4096,    /* tokens in the ring of a layer with a window */
    MUSE_WINDOW     = 2048,
    MUSE_PAGE       = 2048,    /* tokens per page of the other layers */
    MUSE_RING_LAYER = 2228224, /* bytes per layer, as in kernels/common.cl */
    MUSE_PAGE_LAYER = 1114112,
};

/* 64 inputs of a matrix: act_q8_64 in ../common/kernel_common.cl */
typedef struct { float scale, sum_x; int8_t q[64]; } muse_act;

typedef struct {
    void    *w;
    uint32_t type, N, K; /* N rows of K weights */
} muse_mat;

typedef struct {
    float   *attn_norm, *post_attn_norm, *q_norm, *k_norm, *ffn_norm, *post_ffn_norm;
    muse_mat q, k, v, gate, attn_out, ffn_gate, ffn_up, ffn_down;
    uint32_t window; /* 1: sees the last 2048 tokens, 0: sees all */
    uint32_t slot;   /* its place in the ring or in the pages */
} muse_layer;

struct muse_engine {
    hsa_ctx   rt;
    muse_gguf gguf;
    uint32_t  D, n_ff, q_dim, kv_dim, max_ctx;
    uint32_t  n_window, n_global; /* layers of each kind */

    /* Kernels for one token, by weight format; -1 if there is none */
    int k_one[MUSE_N_TYPES], k_ffn_one[MUSE_N_TYPES];

    muse_layer    layers[MUSE_MAX_LAYERS];
    float        *output_norm;
    muse_blk_q1f *output_q1f;
    void         *output;       /* output.weight if it is IQ3_S, else NULL */

    /* The file, mapped: token_embd.weight is read from here row by row */
    const uint8_t          *map;
    const muse_gguf_tensor *t_embd, *t_output;

    /* Keys and values */
    uint8_t  *ring;
    uint64_t *pages; /* addresses for the kernels */
    uint32_t  n_pages, max_pages;

    /* Working memory for MUSE_MAX_BATCH tokens */
    float    *embd;               /* [D], the only one that the CPU writes */
    float    *res, *cur;          /* [D] */
    muse_act *x, *attn, *mid;     /* 8-bit inputs: [D], [q_dim], [n_ff] */
    float    *Q, *K, *V, *gate;   /* [q_dim], [kv_dim], [kv_dim], [q_dim] */
    float    *ffn_gate, *ffn_up;  /* [n_ff] */
    float    *part_o, *part_ml;   /* parts of the attention, for up to 16 tokens */
};

/* Makes room for the keys and values of n tokens. Returns -1, with a message, if that fails. */
int muse_reserve(muse_engine *e, uint32_t n);

#endif /* MUSE_ENGINE_INT_H */
