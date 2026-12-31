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
    MUSE_MAX_DRAFT  = 15,      /* tokens that the drafter guesses at once */
    MUSE_DRAFT_TOP  = 16,      /* likely tokens per guess */
};

/* With at most 256 keys; one token with more keys, in parts; more than 16 tokens */
enum { ATTN_ONE, ATTN_PARTS, ATTN_MANY, ATTN_KINDS };

/* A kernel for many tokens. A group does `rows` rows. rows = 0: there is none. */
typedef struct { int k; uint32_t rows; } muse_many;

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

/* A token that can come next */
typedef struct { int32_t id; float logit, chance; } muse_candidate;
enum { MUSE_MAX_CANDIDATES = 2176 };

/* A guessed token, and the chances it was drawn from. n = 0: they are used up. */
typedef struct {
    int32_t        id;
    int            n;
    float          sure; /* the drafter's chance for its most likely token, at temperature 1 */
    muse_candidate from[MUSE_DRAFT_TOP];
} muse_draft;

typedef struct muse_drafter muse_drafter; /* muse_drafter.c */

/* A buffer and its size */
typedef struct { const void *p; size_t bytes; } muse_work;

struct muse_engine {
    hsa_ctx   rt;
    muse_gguf gguf;
    uint32_t  D, n_ff, q_dim, kv_dim, max_ctx;
    uint32_t  n_window, n_global; /* layers of each kind */

    /* Kernels for one token, by weight format; -1 if there is none */
    int k_one[MUSE_N_TYPES], k_ffn_one[MUSE_N_TYPES];
    /* For 2 to 6, 7 or 8, 9 to 16, 17 to 96, and 97 to 256 tokens */
    muse_many k_many[MUSE_N_TYPES][5];
    int       k_ffn_wide[MUSE_N_TYPES]; /* the feed-forward part for 97 to 256 */
    int       k_widen, k_quant_wide;
    uint32_t  max_batch; /* 256, or 16 if a matrix has only the kernel for one token */
    /* Attention, for layers with a window and for the others */
    int k_window[ATTN_KINDS], k_global[ATTN_KINDS];
    int k_attn_few; /* 2 to 16 tokens with more keys, for both */
    int k_embed, k_store_kv, k_join_parts, k_add_norm, k_silu_mul;
    int k_rough, k_rough_many, k_select, k_exact[MUSE_N_TYPES]; /* the output layer */

    muse_layer    layers[MUSE_MAX_LAYERS];
    float        *output_norm;
    muse_blk_q1f *output_q1f;
    void         *output;       /* output.weight if there is a k_exact for its format, else NULL */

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
    int8_t   *wide_q;             /* 8-bit inputs for more than 96 tokens: [q_dim] or [n_ff] */
    float    *wide_scale;
    float    *part_o, *part_ml;   /* parts of the attention, for up to 16 tokens */
    float    *out;                /* [D], the last layer's output, normalized, for max_outputs tokens. For the CPU too. */

    /* The output layer (kernels/lm_head.cl), for up to max_outputs tokens */
    float    *rough;              /* [n_rough] and which token each value belongs to */
    uint32_t *rough_id, n_rough;
    uint32_t *best, *n_best;      /* [MUSE_MAX_CANDIDATES], the tokens with the highest rough values */
    int32_t  *more;               /* one more token for the exact values; -1: none */
    uint32_t *exact_id, *n_exact; /* [MUSE_MAX_CANDIDATES] */
    float    *exact;

    muse_work work[32];
    int       n_work;

    bool    (*go_on)(void *arg, uint32_t done, uint32_t n); /* see muse_engine_while_reading */
    void     *go_on_arg;

    /* The text so far */
    int32_t  *tokens;
    uint32_t  pos;    /* tokens with stored keys and values */
    uint32_t  oldest; /* the first one that is still in the ring */

    /* The tokens that `out` and x belong to: n_out, from position out_pos on */
    uint32_t  max_outputs, out_pos, n_out;
    bool      found; /* the output layer has worked on them */

    /* With a drafter (muse_ahead.c): the last tokens that were read together are one of the text, at
     * out_pos, and n_ahead guesses. They count as read when the text gets the same tokens. */
    muse_drafter *drafter;       /* NULL: none */
    uint32_t      n_draft;       /* guesses at once */
    uint32_t      least_draft;   /* after so many guesses, muse_guess stops when the chance that all are right */
    float         draft_limit;   /* falls below this */
    uint32_t      n_ahead;
    muse_draft    draft[MUSE_MAX_DRAFT];
    int         (*guess)(muse_engine *e, int32_t token, uint32_t n); /* muse_guess. The tests replace it. Returns the number of guesses, or -1. */
    bool          picked;        /* muse_engine_next was called after the last muse_engine_read */
    muse_sampling sampling;      /* of that call */
    uint64_t      draft_random;  /* 0: not set yet for this text */
    uint64_t      n_drafted, n_accepted;
};

/* Makes room for the keys and values of n tokens. Returns -1, with a message, if that fails. */
int muse_reserve(muse_engine *e, uint32_t n);

/* Runs the model for n tokens, the first at position pos, and stores their keys and values. The ones
 * before pos must be stored already. Also fills `out` and x for the last n_out tokens, at most max_outputs.
 * n is at most max_batch. Returns -1, with a message, if a token does not exist or memory runs out. */
int muse_forward(muse_engine *e, const int32_t *tokens, uint32_t n, uint32_t pos, uint32_t n_out);

/* Y = W * X for n tokens. Not for more than 96 tokens. wait: only after all kernels before it. */
void muse_multiply(muse_engine *e, const muse_mat *m, const muse_act *X, float *Y, uint32_t n, bool wait);

/* The parts of muse_engine_next. All lists have the most likely token first.
 * The likely tokens after the text. c has room for MUSE_MAX_CANDIDATES. */
int     muse_candidates(muse_engine *e, muse_candidate *c);
void    muse_repeat_penalty(muse_candidate *c, int n, const int32_t *text, uint32_t len, float penalty);
/* Fills in the chances. Returns how many tokens are left. */
int     muse_chances(muse_candidate *c, int n, const muse_sampling *s);
int32_t muse_pick(const muse_candidate *c, int n, uint64_t *random);
float   muse_random(uint64_t *random); /* from 0 up to 1 */

/* muse_candidates in two steps: the kernels, for the first n_texts tokens in `out` and x, then the list
 * for one of them. raw: in no order, and with the plain sums instead of the logits. */
void    muse_find_candidates(muse_engine *e, uint32_t n_texts);
int     muse_list_candidates(const muse_engine *e, uint32_t text, muse_candidate *c, bool raw);
float   muse_to_logit(const muse_engine *e, float raw);
void    muse_sort_candidates(muse_candidate *c, int n);

/* The drafter (muse_drafter.c). It is opened first, so that its size can count in the memory check.
 * All return -1, with a message, if something fails. */
int      muse_drafter_open(muse_engine *e, const char *path);
uint64_t muse_drafter_weights(const muse_engine *e); /* bytes on the graphics card */
uint64_t muse_drafter_bytes(const muse_engine *e);   /* everything */
int      muse_drafter_load(muse_engine *e);
void     muse_drafter_free(muse_engine *e);

/* Inside muse_forward: keep the output of layer il, and at the end store the drafter's keys and values */
void     muse_drafter_tap(muse_engine *e, uint32_t il, uint32_t n);
void     muse_drafter_store(muse_engine *e, uint32_t n, uint32_t pos);

/* Guesses the n tokens after the text and `token`, into e->draft and behind them in e->tokens */
int      muse_guess(muse_engine *e, int32_t token, uint32_t n);

/* Reading and picking with a drafter (muse_ahead.c). Reads the next token of the text, and guesses. */
int      muse_read_ahead(muse_engine *e, int32_t token);
/* Picks a token from p, whose chances add up to 1. Takes the guess if there is one, as often as p allows. */
int32_t  muse_pick_ahead(muse_engine *e, muse_candidate *p, int n, uint64_t *random);
/* d was drawn from the chances q. Returns d or another token, so that every token has its chance in p.
 * Changes p. */
int32_t  muse_check_draft(muse_candidate *p, int n, const muse_candidate *q, int n_q, int32_t d, uint64_t *random);
/* The list becomes what the settings leave of it, for the token after the first len of the text */
int      muse_apply_sampling(const muse_engine *e, muse_candidate *c, int n, uint32_t len, const muse_sampling *s);

#endif /* MUSE_ENGINE_INT_H */
