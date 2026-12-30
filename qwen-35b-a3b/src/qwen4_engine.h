#ifndef Q4F_QWEN4_ENGINE_H
#define Q4F_QWEN4_ENGINE_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include "q4f_format.h"
#include "hsa_rt.h"
#include "ple_cache.h"
#include "tokenizer.h"

#define Q4_MAX_BATCH     16
#define Q4_PREFILL_BATCH 1024
#define Q4_MIX_TILE      256
#define Q4_MAX_DRAFT     8
#define Q4_MAX_CANDS     512
#define Q4_SCREEN_CANDS  256 /* tokens that the 1-bit screening passes on to the exact scoring, about; the kernel allows no more */

typedef enum {
    Q4_LM_EXACT_FULL  = 0, /* Full 248K Q5_K (reference verification) */
    Q4_LM_2STAGE_Q1F  = 1, /* 79.5 MB Q1F screen -> top-486 exact Q5_K */
    Q4_LM_2STAGE_Q2F  = 2, /* 159 MB Q2F screen -> top-486 exact Q5_K */
} q4_lm_mode;

#define Q4_MAX_DRY_SPANS 32

typedef struct {
    uint32_t start;
    uint32_t end;
} q4_tok_span;

typedef struct {
    float    temp;              /* 0.0 = greedy */
    int      top_k;             /* default 20 */
    float    top_p;             /* default 0.95 */
    float    min_p;             /* drop tokens less likely than min_p times the best one (0 = off) */
    float    presence_penalty;  /* OpenAI presence_penalty (subtracted once if seen in window) */
    float    frequency_penalty; /* OpenAI frequency_penalty (subtracted per occurrence in window) */
    int      repeat_last_n;     /* generated-token window for penalties (0 -> default 192) */
    /* Assistant-only DRY (Don't Repeat Yourself) anti-loop penalty (0 = disabled).
     * Scans only current generation + recent previous assistant turns (NEVER toolResult spans,
     * so edit.oldText / file quoting stays verbatim). */
    float    dry_multiplier;    /* e.g. 0.8f */
    float    dry_base;          /* e.g. 1.75f */
    int      dry_think_len;     /* min matching suffix len inside <think> (e.g. 4) */
    int      dry_out_len;       /* min matching suffix len outside <think> (e.g. 14) */
    int      dry_window;        /* lookback token horizon (e.g. 8192) */
    const q4_tok_span *dry_asst_spans;
    int      dry_n_asst_spans;
    uint64_t rng_state;
} q4_sampler_cfg;

typedef struct {
    int    n_draft;          /* 0 = no MTP, 1..8 = MTP draft tokens */
    int    lm_mode;          /* q4_lm_mode */
    int    use_ple_prefetch; /* 1 = async PLE prefetch during drafting */
    double t_prefill_ms;
    double t_decode_ms;
    int    n_prefill_tok;
    int    n_decode_tok;
    int    n_verify_steps;
    int    n_draft_gen;
    int    n_draft_acc;
    double t_verify_ms;
    double t_draft_ms;
    double t_ple_ms;
} q4_gen_stats;

typedef struct qwen4_engine qwen4_engine;

typedef struct {
    const char *q4f_path;
    const char *shard1_gguf_path;
    const char *ngram_gguf_path;
    const char *hsaco_path;
    const char *dflash_gguf_path; /* Optional Sagittarius-A DFlash2 drafter GGUF (NULL = native MTP) */
    uint32_t    max_ctx;   /* e.g., 16384 or 32768 */
    int         lm_mode;   /* q4_lm_mode */
    int         output_rows_mb; /* memory for rows of the output table: 0 = none, -1 = the whole table (output_rows.h) */
} qwen4_cfg;

qwen4_engine *qwen4_create(const qwen4_cfg *cfg);
void          qwen4_destroy(qwen4_engine *eng);

const q4_tokenizer *qwen4_get_tokenizer(const qwen4_engine *eng);
const q4f_header   *qwen4_get_header(const qwen4_engine *eng);

/* Reset conversation KV + recurrent state to empty */
void qwen4_reset_state(qwen4_engine *eng);

/* Prefix cache checkpoint: save / restore committed state at current pos (for multi-turn clients) */
void qwen4_save_checkpoint(qwen4_engine *eng);
/* Target token position at which prefill saves a checkpoint (set BEFORE <|im_start|>assistant\n<think>) */
void qwen4_set_ckpt_pos(qwen4_engine *eng, uint32_t pos);
/* Optional thinking-token budget: forces think_end_tok cleanly so output never truncates inside <think> */
void qwen4_set_think_budget(qwen4_engine *eng, int max_think_tokens, int32_t think_end_tok);
/* If enable=true, apply sampler presence/frequency penalties ONLY while inside <think>,
 * clearing them to 0 after think_end_tok so code/JSON/XML tool calls are never distorted */
void qwen4_set_think_only_penalty(qwen4_engine *eng, bool enable);
/* Returns longest common prefix length with current sequence; rewinds/restores if possible */
uint32_t qwen4_prepare_prefix(qwen4_engine *eng, const int32_t *tokens, uint32_t n_tokens);
/* Access committed/active history token sequence (length written to *out_len) */
const int32_t *qwen4_get_hist_tokens(const qwen4_engine *eng, uint32_t *out_len);
/* Current number of allocated 2048-token KV pages (0 if legacy dense FP16 mode) */
uint32_t qwen4_get_kv_pages(const qwen4_engine *eng);
/* Engine's effective max context length (after internal clamping) */
uint32_t qwen4_get_max_ctx(const qwen4_engine *eng);

/* Optional prefill progress callback invoked periodically during prefill. Non-zero stops the prefill after the
 * current block. The engine then stands at the end of that block, and the next request can go on from there. */
typedef int (*q4_prefill_cb)(uint32_t done_tok, uint32_t total_tok, double elapsed_ms, void *ud);
void qwen4_set_prefill_cb(qwen4_engine *eng, q4_prefill_cb cb, void *ud);

/* Native Qwen4 multimodal image embeddings + 3D IMROPE ([11, 11, 10, 0]) */
#define Q4_MAX_IMAGES 16
typedef struct {
    uint32_t     start_pos; /* sequence position of first <|image_pad|> token */
    uint32_t     n_tokens;  /* grid_h * grid_w */
    uint32_t     grid_h;    /* merged visual grid height */
    uint32_t     grid_w;    /* merged visual grid width */
    uint64_t     hash;      /* content hash for prefix-cache matching */
    const float *embd;      /* [n_tokens, 2048] FP32 visual embeddings (may be NULL if prefix-cached) */
} q4_image_span;

/* Configure active image spans and update 3D IMROPE table before prefix matching & prefill.
 * Pass n_images=0 for text-only turns (O(1) no-op when already in 1D RoPE mode). */
void qwen4_set_images(qwen4_engine *eng, const q4_image_span *imgs, int n_images);

/* Run prefill on tokens[start_pos .. n_tokens-1] (full sequence passed for PLE n-gram context).
 * Computes logits & h_nextn for the last token (tokens[n_tokens-1]).
 * Returns sampled first generated token, or -1 if it failed or the callback stopped it (then
 * stats->n_prefill_tok has the number of tokens that were read) */
int32_t qwen4_prefill_and_sample_first(qwen4_engine *eng,
                                       const int32_t *seq_tokens, uint32_t start_pos, uint32_t n_tokens,
                                       q4_sampler_cfg *scfg, q4_gen_stats *stats);

/* Streaming token callback: return non-zero to abort generation early */
typedef int (*q4_token_cb)(int32_t token_id, void *ud);

/* Generate up to max_tokens starting from `first_tok` (already sampled from prefill).
 * Uses MTP speculative decoding when n_draft > 0.
 * seq_tokens must have capacity >= cur_len + max_tokens + 16.
 * Returns number of newly emitted tokens (including first_tok). */
int qwen4_generate(qwen4_engine *eng,
                   int32_t *seq_tokens, uint32_t cur_len, int32_t first_tok,
                   int max_tokens, int n_draft, q4_lm_mode lm_mode,
                   const int32_t *stop_ids, int n_stop_ids,
                   q4_sampler_cfg *scfg, q4_token_cb cb, void *cb_ud,
                   q4_gen_stats *stats);

#endif /* Q4F_QWEN4_ENGINE_H */
