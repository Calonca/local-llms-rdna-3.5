#ifndef Q4F_DFLASH2_H
#define Q4F_DFLASH2_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include "hsa_rt.h"

#define DF2_MAX_LAYERS  8
#define DF2_MAX_TAPS    8
#define DF2_SWA_WIN     2048u
#define DF2_INJECT_TILE 256u
#define DF2_MAX_BLOCK   8u
#define DF2_TOP_K       16u

typedef struct dflash2_ctx dflash2_ctx;

/* Create and load Sagittarius-A DFlash2 drafter from GGUF (repacks MXFP4 GPU weights into VRAM). */
bool         dflash2_type_ok(const char *name, uint32_t n_dims, uint32_t type); /* says what is wrong if it is not */
dflash2_ctx *dflash2_create(hsa_ctx *hsa, const char *gguf_path);
void         dflash2_destroy(dflash2_ctx *df);

/* Query model metadata */
uint32_t dflash2_block_size(const dflash2_ctx *df);
int32_t  dflash2_mask_token_id(const dflash2_ctx *df);
int      dflash2_tap_index(const dflash2_ctx *df, uint32_t trunk_layer); /* returns 0..4 or -1 */
uint32_t dflash2_ctx_len(const dflash2_ctx *df);

/* Reset SWA-2048 ring KV cache */
void     dflash2_reset(dflash2_ctx *df);

/* Only the last n tokens before the current position are in the cache (those before them were not injected) */
void     dflash2_keep_last(dflash2_ctx *df, uint32_t n);

/* Save/restore 10 MiB SWA-2048 ring KV cache (for checkpoints & multi-session KV swap) */
size_t   dflash2_kv_bytes(const dflash2_ctx *df);
void     dflash2_save_kv(dflash2_ctx *df, void *dst, uint32_t *out_ctx_len);
void     dflash2_restore_kv(dflash2_ctx *df, const void *src, uint32_t ctx_len);

/* Target trunk hook: accumulate fc slice k (0..4) from cur_f32[B, 2048] into df->buf_fc_acc.
 * t_start: starting token index inside cur_f32 to process; n_toks: number of tokens to accumulate. */
void dflash2_tap_layer(dflash2_ctx *df, int tap_k, const float *cur_f32, uint32_t t_start, uint32_t n_toks);
void dflash2_tap_layer_q8(dflash2_ctx *df, int tap_k, const void *cur_q8, uint32_t t_start, uint32_t n_toks, bool barrier);

/* Inject n_toks accumulated fc features (from buf_fc_acc[src_t0..src_t0+n_toks-1] at positions pos0..pos0+n_toks-1) into SWA-2048 ring KV */
void dflash2_inject(dflash2_ctx *df, uint32_t pos0, uint32_t n_toks);
void dflash2_inject_offset(dflash2_ctx *df, uint32_t src_t0, uint32_t pos0, uint32_t n_toks);

/* Run 5-layer DFlash2 parallel block forward for [anchor_tok, mask x n_draft] at pos0..pos0+n_draft.
 * Writes normed hidden states for positions 1..n_draft into out_h_f32[n_draft, 2048] and out_h_q8[n_draft, 32],
 * and computes selector gates into internal buf_gate[n_draft, 256] (does NOT sync — caller queues LM head next). */
void dflash2_forward_block(dflash2_ctx *df,
                           const float *anchor_embd,
                           const float *mask_embd,
                           uint32_t pos0,
                           uint32_t n_draft,
                           float *out_h_f32,
                           void  *out_h_q8);

/* CPU selector walk (~5 us) after target LM head has scored candidates for positions 0..n_draft-1.
 * cand_ids: [n_draft, stride] candidate token IDs; cand_logits: [n_draft, stride] exact LM head logits;
 * cand_cnts: [n_draft] number of candidates scored per position.
 * For each position i = 0..n_draft-1: extracts top-16 unary candidates, adds bigram selector score
 * dot(succ[cand], prev[pred] * gate[i]), and outputs top-16 sorted ids & total scores (or picks greedy/sampled). */
void dflash2_selector_step(const dflash2_ctx *df,
                           uint32_t pos_idx,       /* 0 .. n_draft-1 */
                           int32_t  pred_tok,      /* anchor_tok for pos_idx=0, else prev chosen */
                           const uint32_t *cand_ids,
                           const float    *cand_logits,
                           uint32_t n_cands,
                           int32_t  out_top_ids[DF2_TOP_K],
                           float    out_top_scores[DF2_TOP_K],
                           uint32_t *out_k);

#endif /* Q4F_DFLASH2_H */
