#ifndef Q4F_PLE_CACHE_H
#define Q4F_PLE_CACHE_H

#include <stdint.h>
#include <stddef.h>
#include "q4f_format.h"

/*
 * Fast PLE (Per-Layer N-Gram Embedding) Cache & Async Prefetcher
 * - Reads 128-dim Q8_0 rows (4 blocks x 34 bytes = 136 bytes/row) from the 21.76 GB ngram GGUF
 * - 4-way set-associative in-RAM LRU cache (~128 MB -> ~850K cached rows)
 * - Parallel pread across 4 threads when cache misses occur
 * - Async prefetch API: submit predicted draft tokens while GPU runs blk.40 / blk.0
 */

typedef struct ple_cache ple_cache;

ple_cache *ple_cache_create(const char *ngram_gguf_path, const q4f_header *hdr);
void       ple_cache_destroy(ple_cache *pc);

/* Compute the 16 row indices for token `tok` with predecessors `prev1` (t-1), `prev2` (t-2)
 * (-1 if before start of sequence). Matches qwen4exp.cpp lines 1461-1486 bit-for-bit. */
void ple_compute_row_ids(const ple_cache *pc, int32_t tok, int32_t prev1, int32_t prev2, uint32_t out_rows[16]);

/* Kick off asynchronous background pread into RAM cache for a token's 16 rows */
void ple_cache_prefetch_async(ple_cache *pc, int32_t tok, int32_t prev1, int32_t prev2);

/* Kick off asynchronous background pread for a contiguous range of prompt tokens [pos0 .. pos0+count-1] */
void ple_cache_prefetch_range(ple_cache *pc, const int32_t *seq_tokens, uint32_t pos0, uint32_t count);

/* Gather & dequantize B tokens' PLE embeddings -> out_emb[B, 2048] (float32).
 * token_hist[0..hist_len-1] contains the full sequence up to pos0 + B - 1 (new tokens at pos0..pos0+B-1). */
void ple_cache_gather_batch(ple_cache *pc, const int32_t *seq_tokens, uint32_t pos0, uint32_t B, float *out_emb);
void ple_cache_gather_tree(ple_cache *pc, const int32_t *seq_tokens, uint32_t pos0, uint32_t B,
                           uint32_t k_split, uint32_t branch_split, float *out_emb);

void ple_cache_stats(const ple_cache *pc, uint64_t *hits, uint64_t *misses);

#endif /* Q4F_PLE_CACHE_H */
