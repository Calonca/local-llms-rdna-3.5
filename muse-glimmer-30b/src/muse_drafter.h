/* What a loaded drafter consists of, for muse_drafter.c and the tests */
#ifndef MUSE_DRAFTER_H
#define MUSE_DRAFTER_H

#include "muse_engine_int.h"

enum {
    DRAFTER_LAYERS = 8,
    DRAFTER_TAPS   = 8,
    DRAFTER_KV     = 1024, /* 8 heads of 128 */
    DRAFTER_RANK   = 256,  /* numbers per token in the selector */
    DRAFTER_RING   = 4 * MUSE_RING * DRAFTER_KV, /* bytes per layer: keys, then values, as 16-bit floats */
    DRAFTER_PIECE  = 64,   /* tokens at once in muse_drafter_store, so that K and V of the big model have room */
};

typedef struct {
    float    *attn_norm, *q_norm, *k_norm, *ffn_norm, *attn_mix, *ffn_mix;
    void     *attn_dyn, *ffn_dyn; /* BF16 */
    muse_mat  q, k, v, attn_out, ffn_gate, ffn_up, ffn_down;
} drafter_layer;

struct muse_drafter {
    muse_gguf         gguf;
    muse_drafter_info info;
    drafter_layer     layers[DRAFTER_LAYERS];
    muse_mat          fc;
    float            *fc_norm, *output_norm;
    void             *selector;      /* BF16 [DRAFTER_RANK, D] */
    muse_act         *taps;          /* [MUSE_MAX_BATCH, n_taps, D / 64] */
    uint8_t          *ring;          /* [n_layer, DRAFTER_RING] */
    float            *gate;          /* [MUSE_MAX_DRAFT, DRAFTER_RANK], for the CPU */
    const uint8_t    *map;           /* the file, for the two tables of the selector: BF16 [tokens, DRAFTER_RANK] */
    const uint16_t   *before, *after;
    int k_tap, k_bf16, k_norm, k_mix_before, k_mix_after, k_rope, k_attention;
};

#endif /* MUSE_DRAFTER_H */
