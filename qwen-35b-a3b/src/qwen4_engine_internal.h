#ifndef QWEN4_ENGINE_INTERNAL_H
#define QWEN4_ENGINE_INTERNAL_H

#define _GNU_SOURCE
#include "qwen4_engine.h"
#include "dflash2.h"
#include "output_rows.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <assert.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>

static inline double q4e_now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t f = ((uint32_t)b) << 16;
    float o; memcpy(&o, &f, 4); return o;
}

static inline float fp16_to_f32_cpu(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else { e = 113; while (!(m & 0x400u)) { m <<= 1; e--; } f = s | (e << 23) | ((m & 0x3FFu) << 13); }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112) << 23) | (m << 13);
    }
    float o; memcpy(&o, &f, 4); return o;
}

static inline void get_sc_min_k4_cpu(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else       { *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

/* ---------------- Weight structs ---------------- */

typedef struct {
    void    *hc_attn_norm;
    void    *hc_attn_down_inject;
    void    *hc_attn_up;
    void    *hc_ffn_norm;
    void    *hc_ffn_down_inject;
    void    *hc_ffn_up;

    /* Linear attention (Gated DeltaNet) */
    void    *attn_qkv_gate;
    void    *ssm_beta_alpha;
    void    *ssm_conv1d;
    void    *ssm_dt;
    void    *ssm_a;
    void    *ssm_norm;
    void    *ssm_out;

    /* Full attention (QSA) */
    void    *attn_q;
    void    *attn_k;
    void    *attn_v;
    void    *attn_output;
    void    *attn_q_norm;
    void    *attn_k_norm;
    void    *idx_q_proj;
    void    *idx_k_proj;
    void    *idx_q_norm;
    void    *idx_k_norm;

    /* PLE (blk.1 only) */
    void    *ple_key;
    void    *ple_value;
    void    *ple_norm_key;
    void    *ple_norm_query;
    void    *ple_norm_conv;
    void    *ple_conv1d;

    /* MoE + Shared Expert */
    void    *ffn_gate_inp;
    void    *ffn_gate_exps;
    void    *ffn_up_exps;
    void    *ffn_down_exps;
    uint32_t gate_up_type;
    uint32_t down_type;

    void    *ffn_gate_inp_shexp;
    void    *ffn_gate_shexp;
    void    *ffn_up_shexp;
    void    *ffn_down_shexp;

    /* Per-tensor dense format flags (0 = Q4F, 1 = Q3F, 2 = Q8F) */
    uint8_t  fmt_hc_attn_dn, fmt_hc_attn_up;
    uint8_t  fmt_hc_ffn_dn,  fmt_hc_ffn_up;
    uint8_t  fmt_qkv_gate,   fmt_ssm_out;
    uint8_t  fmt_attn_q,     fmt_attn_k, fmt_attn_v, fmt_attn_out;
    uint8_t  fmt_ple_key,    fmt_ple_val;
    uint8_t  fmt_shexp_gu,   fmt_shexp_dn;
    uint8_t  fmt_eh_proj,    fmt_nextn_hc_dn, fmt_nextn_hc_up;

    /* MTP nextn (blk.40 only) */
    void    *nextn_eh_proj;
    void    *nextn_enorm;
    void    *nextn_hnorm;
    void    *nextn_hc_head_norm;
    void    *nextn_hc_head_down;
    void    *nextn_hc_head_up;
} layer_weights;

typedef struct {
    int quant_x_q8;
    int gemm_q4f_k2048;
    int gemm_q4f_k2048_2r;
    int gemm_q4f_wmma;
    int gemm_q4f_smallk;
    int hc_down_k8192_q4f;
    int hc_up_gate_mix_q4f;
    int hc_up_gate_mix_quant_q4f;
    int hc_up_gate_mix_f32_quant_q4f;
    int hc_up_gate_mix_f32_quant_q4f_wmma;
    int gemm_q3f_k2048;
    int gemm_q3f_k2048_2r;
    int gemm_q3f_k4096_2r;
    int gemm_q3f_k4096_1r;
    int gemm_q3f_smallk;
    int hc_up_gate_mix_q3f;
    int hc_up_gate_mix_quant_q3f;
    int hc_up_gate_mix_f32_quant_q3f;
    int shexp_gate_up_silu_q3f;
    int shexp_gate_up_silu_q8_q3f;
    int shexp_gate_up_silu_q8_q4f;
    int gemm_q2lm_k2048;
    int hc_up_gate_mix_q8f;
    int hc_up_gate_mix_f32_quant_q8f;
    int hc_up_gate_mix_f32_quant_q8f_wmma;
    int gemm_q8f_k2048;
    int gemm_q8f_wmma;
    int hc_down_k8192_q8f;
    int gemm_q8f_smallk;
    int shexp_gate_up_silu_q8_q8f;
    int moe_gu_iq4xs_indirect;
    int moe_dn_q4k_indirect;
    int moe_gu_iq4xs_wmma_indirect;
    int moe_dn_q4k_wmma_indirect;
    int moe_gu_iq3s_indirect;
    int moe_dn_iq3s_indirect;
    int moe_gu_iq3s_wmma_indirect;
    int moe_dn_iq3s_wmma_indirect;
    int rms_norm_f32;
    int rms_norm_quant_q8;
    int gdn_conv_silu;
    int gdn_recurrent_fused;
    int gdn_rec_fp16_wg512;
    int gdn_rec_fp16_v2;
    int attn_qk_norm_rope_kv;
    int kv_compact_alt;
    int indexer_update_and_q;
    int indexer_pool_blocks;
    int indexer_score_pools;
    int qsa_select_top_cells;
    int flash_attn_gqa_gated;
    int flash_attn_gqa_gated_q8;
    int flash_attn_gqa_splitk;
    int flash_attn_splitk_reduce_q8;
    int attn_qk_norm_rope_kv_paged;
    int kv_compact_alt_paged;
    int indexer_update_and_q_ring;
    int indexer_pool_blocks_paged;
    int indexer_score_pools_paged;
    int indexer_score_pools_paged_shared;
    int flash_attn_gqa_gated_q8_paged;
    int moe_sum_prompt;
    int hc_up_prompt_q4f;
    int hc_up_prompt_q8f;
    int gemm_prompt_q4f;
    int gemm_prompt_q8f;
    int gdn_prompt_wmma;
    int attn_prompt_q16;
    int attn_prompt_union;
    int flash_attn_prompt_wmma_q8;
    int flash_attn_gqa_splitk_paged;
    int flash_attn_gqa8_b4_splitk_paged;
    int ple_apply_fused;
    int moe_router_group;
    int moe_router_stage1;
    int moe_router_stage2;
    int moe_gu[16]; /* indexed by q4f_type */
    int moe_dn[16]; /* indexed by q4f_type */
    int moe_gu_wmma[16]; /* RDNA 3.5 WMMA 16x16x16 MoE prefill (B >= 64) */
    int moe_dn_wmma[16];
    int moe_gu_prompt[16], moe_dn_prompt[16]; /* the same for the IQ formats, faster */
    int shexp_gate_up_silu_q4f;
    int moe_shexp_hc_combine;
    int moe_shexp_hc_combine_rms_q8;
    int mtp_prep_eh;
    int mtp_prep_eh_q8;
    int lm_head_q1f_screen;
    int lm_head_q1f_top;
    int lm_head_q1f_top_b1;
    int lm_head_q2f_screen;
    int lm_head_q2lm_screen;
    int lm_head_q2lm_top;
    int lm_select_top_pairs;
    int lm_head_q5k_exact;
    int top2_per_chunk1024;
    int lm_hist_max;
    int lm_hist_build;
    int lm_hist_collect;
} kernel_ids;

struct qwen4_engine {
    q4f_header     hdr;
    hsa_ctx        hsa;
    kernel_ids     K;
    q4_tokenizer  *tok;
    ple_cache     *ple;

    /* mmap of shard 1 GGUF for CPU token_embd lookup (BF16 / Q5_K / Q6_K / Q8_0 / IQ4_NL / F32) */
    int            s1_fd;
    size_t         s1_sz;
    const uint8_t *s1_map;
    const uint8_t *tok_embd_raw;
    uint32_t       tok_embd_ggml_type;

    /* mmap of .q4f for zero-GPU-RAM CPU Stage-2 exact Q5_K/Q6_K scoring & v5 MoE slab reads */
    int            q4f_fd;
    size_t         q4f_sz;
    const uint8_t *q4f_map;
    const uint8_t *output_q5k_mmap;
    uint8_t        output_is_q6k;
    output_rows   *out_rows;

    /* Bounded GPU LRU Expert Cache (for v5 Q4F_T_MOE_SLAB / Q4F_T_MOE_SLAB_IQ3S) */
    uint8_t        moe_cached;
    uint32_t       moe_slab_bytes;
    uint32_t       moe_n_cached_layers;
    uint64_t       moe_slab_file_off[40];
    void          *exp_pool_allocs[32];
    int            n_exp_pool_allocs;
    uint32_t       exp_n_slots;
    uint8_t      **exp_slot_ptrs;
    int32_t        exp_to_slot[40][256];
    int32_t       *slot_to_key;
    int32_t       *lru_prev;
    int32_t       *lru_next;
    int32_t        lru_head;
    int32_t        lru_tail;
    uint32_t      *slot_stamp;
    uint8_t       *slot_hot;
    uint32_t       lru_epoch;
    uint64_t      *d_exp_ptrs;     /* [256] GPU fine-grain indirect slab pointers per unique slot u */
    uint64_t       exp_hits;
    uint64_t       exp_misses;
    double         exp_miss_ms;
    uint64_t       exp_dec_hits;
    uint64_t       exp_dec_misses;
    double         exp_dec_miss_ms;

    /* Weight allocations to free on destroy */
    void         **w_allocs;
    int            n_w_allocs;

    layer_weights  layers[41];
    void          *output_hc_norm;
    void          *output_hc_down;
    void          *output_hc_up;
    void          *output_q5k;
    void          *output_q1f;
    void          *output_q2f;
    void          *output_q2lm;
    void          *output_draft;
    uint8_t        draft_is_q2lm;

    /* Mapping from layer il -> linear index (0..29) or full-attn index (0..10, 10=MTP) */
    int            recr_idx[41];
    int            attn_idx[41];

    /* Precomputed RoPE [max_ctx, 32] (cos, sin) */
    uint32_t       max_ctx;
    float         *rope_cs;

#define Q4_KV_PAGE_SHIFT    11u
#define Q4_KV_PAGE_TOKENS   2048u
#define Q4_KV_MAX_PAGES     64u         /* legacy fixed page count (superseded by dynamic table below) */
#define Q4_KV_MAX_CTX_TOKENS 1048576u   /* model native context_length; KV page table is dynamically sized */
#define Q4_KV_LAYER_STRIDE  2359296u    /* 2.25 MiB per layer per page (Q8_0 K + Q8_0 V + FP16 idx_k_pool) */
#define Q4_KV_PAGE_BYTES    (11ULL * Q4_KV_LAYER_STRIDE) /* 25,952,256 B = 24.75 MiB/page (1.55 GiB @ 128k) */
#define Q4_KV_KEEP_WARM     4u          /* Keep 4 warm pages (8k tok, 80 MiB) on reset */
#define Q4_POOL_LIST        8208u       /* 16 tokens select at most 16 * 512 different pools, and see at most 5 that are not complete */
#define Q4_IDX_RAW_RING     512u        /* 512-token ring buffer for idx_k_raw (supports B<=256 prefill) */

    /* KV & Indexer caches (11 full-attn layers: 0..9 trunk, 10 = blk.40 MTP) */
    uint8_t        kv_paged;       /* 1 = lazy paged Q8_0 K + Q4_1 V (default); 0 = legacy dense FP16 */
    uint8_t      **kv_pages;       /* [max_kv_pages] dynamic page pointer table (calloc'd at create) */
    uint64_t      *d_kv_pages;     /* [max_kv_pages] GPU pointer table (cached GTT) */
    uint32_t       n_kv_pages;
    uint32_t       max_kv_pages;
    uint16_t      *k_cache[11];    /* legacy dense [max_ctx, 2, 256] fp16 */
    uint16_t      *v_cache[11];    /* legacy dense [max_ctx, 2, 256] fp16 */
    uint16_t      *idx_k_raw[11];  /* [64, 128] ring (paged) or [max_ctx, 128] (legacy) fp16 */
    uint16_t      *idx_k_pool[11]; /* legacy dense [max_ctx/4, 128] fp16 */
    uint32_t       pooled_blks[11];/* # of 4-token blocks pooled so far */

    /* Recurrent SSM (FP16 by default via Q4_SSM_FP16=1 -> -61 MB) & Conv states (30 linear layers) */
    uint8_t        ssm_fp16;
    void          *ssm_state[30];  /* [32, 128, 128] fp16 (30 MB) or fp32 (60 MB) */
    float         *conv_state[30]; /* [3, 8192] */
    float         *conv_pend[30];  /* [16, 8192] */
    float         *ssm_pend_k[30]; /* [16, 32, 128] per-v-head private (no cross-WG race) */
    float         *ssm_pend_v[30]; /* [16, 32, 128] */
    float         *ssm_pend_gb[30];/* [16, 32, 2] */

    /* PLE conv state (blk.1) */
    float         *ple_conv_st;    /* [9, 8192] */
    float         *ple_conv_pend;  /* [16, 8192] */

    /* GPU Scratch buffers */
    float         *buf_ssm_fork;   /* [32, 128, 128] 2 MB shared across all 30 GDN layers for tree fork */
    float         *buf_res_hc;
    float         *buf_h_nextn;
    float         *buf_mtp_h;
    float         *buf_mtp_tok_e;
    float         *buf_mtp_eh;
    float         *buf_xn;
    float         *buf_lo;
    float         *buf_inject;
    float         *buf_cur;
    float         *buf_ple_emb;
    float         *buf_ple_key;
    float         *buf_ple_val;
    void          *buf_xq8_8k;
    void          *buf_xq8_mix;
    void          *buf_xq8_lo;
    void          *buf_xq8_shexp;
    void          *buf_xq8_moe;
    float         *buf_qkvz;
    float         *buf_ba;
    float         *buf_qkv_conv;
    float         *buf_attn_out;
    float         *buf_attn_po;    /* [8, 16, 16, 256] = 2 MB split-K flash attn scratch */
    float         *buf_attn_pml;   /* [16, 16, 16, 2] = 32 KB split-K (m, l) scratch */
    float         *buf_q_full;
    float         *buf_k_in;
    float         *buf_v_in;
    float         *buf_q_rope;
    float         *buf_gate_sig;
    float         *buf_idx_k;
    float         *buf_idx_q;
    float         *buf_idx_q_r;
    float         *buf_idx_scores;
    int32_t       *buf_sel_cells;
    void          *buf_q16;        /* [Q4_MIX_TILE, 16, 256] fp16 queries of the prompt attention */
    void          *buf_pool_list;  /* [Q4_MIX_TILE / 16, Q4_POOL_LIST, 4] selected pools of 16 tokens */
    uint32_t      *buf_pool_cnt;   /* [Q4_MIX_TILE / 16] */
    float         *buf_router;
    uint32_t      *buf_exp_cnt;
    uint32_t      *buf_router_ep;
    float         *buf_router_w;
    uint32_t      *buf_n_uniq;
    uint32_t      *buf_u_eid;
    uint32_t      *buf_u_cnt;
    uint32_t      *buf_u_off;
    uint32_t      *buf_u_tidx;
    uint32_t      *buf_u_slot;
    float         *buf_u_w;
    float         *buf_shexp_gate;
    float         *buf_shexp_hid;
    float         *buf_shexp_out;
    float         *buf_moe_hid;
    float         *buf_moe_part;
    q4_lm_mode     lm_mode;        /* from qwen4_create(): buf_logits has room for this mode only */
    float         *buf_logits;
    float         *buf_chunk_max;  /* [Q4_MAX_BATCH, 256] */
    uint32_t      *buf_hist_cnt;   /* [Q4_MAX_BATCH, 66] (fine-grain CPU readable) */
    uint32_t      *buf_cand_ids;   /* [Q4_MAX_BATCH, 512] (fine-grain CPU readable) */
    float         *buf_cand_vals;  /* [Q4_MAX_BATCH, 512] (fine-grain CPU readable) */
    float         *buf_cand_exact; /* [Q4_MAX_BATCH, 512] (fine-grain CPU readable) */

    /* Active sequence tracking & prefix checkpoint */
    int32_t       *hist_tokens;
    uint32_t       cur_pos;
    uint32_t       mtp_pos;
    uint32_t       pending_rep;
    uint32_t       pending_rep_idx; /* packed 4-bit replay slot indices for tree alt-branch wins (0=identity) */

    /* Optional Sagittarius-A DFlash2 parallel block drafter */
    dflash2_ctx   *dflash;
    float          df_mask_embd[2048];
    uint32_t       df_tap_t0;
    uint32_t       df_tap_n;

    /* 2-slot lazy prefix checkpoint ring (allocated only on first qwen4_save_checkpoint) */
#define Q4_MAX_CKPTS 2
    struct {
        uint32_t  pos;
        int32_t  *tokens;
        void     *ssm_all;      /* 30 * 32 * 128 * 128 fp16 (30 MB) or fp32 (60 MB) */
        float    *conv_all;
        float    *ple_conv;
        uint16_t *idx_raw_tail; /* 11 * 4 * 128 fp16 unpooled ring tail */
        float     mtp_h[8192];
        uint8_t  *df_kv;        /* optional 10 MiB DFlash2 ring KV snapshot */
        uint32_t  df_ctx_len;
    } ckpts[Q4_MAX_CKPTS];
    int            ckpt_next;
    uint32_t       ckpt_target_pos;

    /* Multi-session RAM-backed KV + SSM swap slots (prevents concurrent sessions from wiping 30k+ KV cache) */
#define Q4_MAX_SWAPS 2
    struct kv_swap_slot {
        uint32_t  pos;            /* cur_pos (0 = empty) */
        uint32_t  mtp_pos;
        uint32_t  n_pages;
        uint32_t  pooled_blks[11];
        uint32_t  pending_rep;
        uint32_t  pending_rep_idx;
        uint32_t  pend_slots;     /* 0..16 uncommitted MTP replay slots saved */
        uint64_t  last_used_seq;
        size_t    total_bytes;

        int32_t  *tokens;
        uint8_t  *kv_data;        /* [n_pages * Q4_KV_PAGE_BYTES] */
        void     *ssm_all;        /* [30 * ssm_layer_bytes] */
        float    *conv_all;       /* [30 * 3 * 8192] */
        float    *ple_conv;       /* [9 * 8192] */
        uint16_t *idx_raw_tail;   /* [11 * 4 * 128] */
        float     mtp_h[8192];

        float    *conv_pend_all;  /* [30 * pend_slots * 8192] */
        float    *ssm_pk_all;     /* [30 * pend_slots * 32 * 128] */
        float    *ssm_pv_all;     /* [30 * pend_slots * 32 * 128] */
        float    *ssm_pgb_all;    /* [30 * pend_slots * 32 * 2] */
        float    *ple_pend;       /* [pend_slots * 8192] */
        uint8_t  *df_kv;          /* optional 10 MiB DFlash2 ring KV */
        uint32_t  df_ctx_len;

        /* Up to Q4_MAX_CKPTS clean checkpoints sharing the same kv_data (survives abort + switch) */
        struct swap_ckpt {
            uint32_t  pos;
            void     *ssm_all;
            float    *conv_all;
            float    *ple_conv;
            uint16_t *idx_tail;
            float     mtp_h[8192];
            uint8_t  *df_kv;
            uint32_t  df_ctx_len;
        } ckpts[Q4_MAX_CKPTS];
        int       n_ckpts;
        q4_image_span imgs[Q4_MAX_IMAGES];
        int       n_imgs;
    } swaps[Q4_MAX_SWAPS];
    uint64_t       swap_lru_seq;

    /* Single-request thinking-token budget (forces think_end_tok before hitting max_tokens) */
    int            think_budget;
    int32_t        think_end_tok;
    bool           think_only_penalty;

    /* Optional prefill progress callback + intra-chunk pipelined progress state */
    q4_prefill_cb  prefill_cb;
    void          *prefill_cb_ud;
    uint32_t       pf_cb_base;
    uint32_t       pf_cb_total;
    double         pf_cb_t0;
    bool           pf_stop;     /* the callback asked to stop */

    /* Multimodal image embedding injection + 3D IMROPE state */
    q4_image_span  cur_imgs[Q4_MAX_IMAGES];
    int            n_cur_imgs;
    q4_image_span  hist_imgs[Q4_MAX_IMAGES];
    int            n_hist_imgs;
    q4_image_span  rope_imgs[Q4_MAX_IMAGES];
    int            n_rope_imgs;
    bool           mrope_dirty;
    uint32_t       mrope_dirty_end;
    int32_t        mrope_tail_delta;
};

/* ---------------- Sampling / penalty internal types ---------------- */

static inline uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s ? *s : 0x9E3779B97F4A7C15ULL;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *s = x;
    return x * 2685821657736338717ULL;
}

static inline float rand_u01(uint64_t *rng) {
    return (float)((double)(xorshift64(rng) >> 11) / (double)(1ULL << 53));
}

typedef struct {
    const int32_t *seq;             /* full seq_tokens[0 .. cur_total-1] */
    uint32_t       gen_start;       /* start of current assistant generation */
    uint32_t       cur_total;       /* valid length in seq (predicting token at cur_total) */
    bool           in_think;        /* true while inside <think>, false after </think> */
    bool           think_only_pres; /* apply presence/frequency only when in_think */
} penalty_ctx;

typedef struct {
    int32_t  id[512];
    uint16_t cnt[512];
    bool     pres_active;
    float    pres;
    float    freq;
    int32_t  dry_id[64];
    float    dry_pen[64];
    int      dry_n;
    bool     active;
} penalty_ht;

typedef struct { int32_t id; float val; } cand_pair;

typedef struct {
    int32_t id[64];
    float   p[64];
    int     n;
} cand_dist;

static inline float penalty_ht_apply(const penalty_ht *ht, int32_t tok, float logit) {
    if (!ht->active) return logit;
    if (ht->pres_active) {
        uint32_t h = ((uint32_t)tok * 2654435761u) & 511u;
        while (ht->id[h] != -1) {
            if (ht->id[h] == tok) { logit -= ht->pres + ht->freq * (float)ht->cnt[h]; break; }
            h = (h + 1u) & 511u;
        }
    }
    for (int i = 0; i < ht->dry_n; i++) {
        if (ht->dry_id[i] == tok) { logit -= ht->dry_pen[i]; break; }
    }
    return logit;
}

static inline float dist_prob(const cand_dist *d, int32_t id) {
    for (int i = 0; i < d->n; i++) if (d->id[i] == id) return d->p[i];
    return 0.0f;
}

/* ---------------- Kernel dispatch helpers ---------------- */

static inline void disp_quant(qwen4_engine *e, void *x, void *out, uint32_t K, uint32_t B, bool barrier) {
    struct __attribute__((packed)) { void *x; void *out; uint32_t K; uint32_t B; } a = { x, out, K, B };
    hsa_rt_dispatch(&e->hsa, e->K.quant_x_q8, (K >> 6) * 32u, B, 1, 32, 1, 1, 0, &a, sizeof(a), barrier);
}

/* Dense products of a prompt: 128 x 128 per group. False if the product is too small for that. */
static inline bool disp_dense_prompt(qwen4_engine *e, void *W, uint8_t fmt, void *X, void *Y, void *inj,
                                     uint32_t N, uint32_t K, uint32_t B, uint32_t mode, uint32_t y_stride, bool barrier) {
    int kid = (fmt == 2u) ? e->K.gemm_prompt_q8f : (fmt == 0u) ? e->K.gemm_prompt_q4f : -1;
    if (kid < 0 || B < 64u || N < 128u || (K & 255u) != 0u || getenv("Q4_NO_PROMPT_GEMM")) return false;
    struct __attribute__((packed)) {
        void *W; void *X; void *Y; void *inj; uint32_t N; uint32_t K; uint32_t B; uint32_t mode; uint32_t ys;
    } a = { W, X, Y, inj, N, K, B, mode, y_stride };
    hsa_rt_dispatch(&e->hsa, kid, ((N + 127u) >> 7) * 512u, (B + 127u) >> 7, 1, 512, 1, 1, 0, &a, sizeof(a), barrier);
    return true;
}

static inline void disp_dense_k2048(qwen4_engine *e, void *W, uint8_t fmt, void *X, void *Y, void *inj,
                                    uint32_t N, uint32_t K, uint32_t B, uint32_t mode, bool barrier) {
    struct __attribute__((packed)) {
        void *W; void *X; void *Y; void *inj; uint32_t N; uint32_t K; uint32_t B; uint32_t mode; uint32_t ys;
    } a = { W, X, Y, inj, N, K, B, mode, N };
    if (disp_dense_prompt(e, W, fmt, X, Y, inj, N, K, B, mode, N, barrier)) return;
    if (fmt == 2u) {
        /* Lossless Q8F path (v5 UD-IQ4_XS dense + routers/idx/ba/hc_out) */
        if (B >= 16u && (K & 255u) == 0u && e->K.gemm_q8f_wmma >= 0) {
            hsa_rt_dispatch(&e->hsa, e->K.gemm_q8f_wmma, ((N + 63u) >> 6) * 128u, (B + 63u) >> 6, 1, 128, 1, 1, 0, &a, sizeof(a), barrier);
            return;
        }
        hsa_rt_dispatch(&e->hsa, e->K.gemm_q8f_k2048, ((N + 7u) >> 3) * 256u, 1, 1, 256, 1, 1, 0, &a, sizeof(a), barrier);
        return;
    }
    uint8_t is_q3 = (fmt == 1u) ? 1u : 0u;
    if (is_q3 && K == 2048u && (mode == 0u || mode == 2u) && e->K.gemm_q3f_k2048_2r >= 0) {
        /* 2-row/wave register-blocked Q3F_v2 (16 rows/WG, 62 VGPRs, 24 waves/WGP) */
        hsa_rt_dispatch(&e->hsa, e->K.gemm_q3f_k2048_2r, ((N + 15u) >> 4) * 256u, 1, 1, 256, 1, 1, 0, &a, sizeof(a), barrier);
        return;
    }
    if (is_q3 && K == 4096u && (mode == 0u || mode == 2u)) {
        if (B > 8u && e->K.gemm_q3f_k4096_1r >= 0) {
            /* Prefill B>8: 1-row/wave holds BOTH K=4096 halves in registers ONCE across all B=128 */
            hsa_rt_dispatch(&e->hsa, e->K.gemm_q3f_k4096_1r, ((N + 7u) >> 3) * 256u, 1, 1, 256, 1, 1, 0, &a, sizeof(a), barrier);
            return;
        }
        if (e->K.gemm_q3f_k4096_2r >= 0) {
            /* Decode B<=8: 2-row/wave register-blocked Q3F_v2 K=4096 (ssm_out + attn_output) */
            hsa_rt_dispatch(&e->hsa, e->K.gemm_q3f_k4096_2r, ((N + 15u) >> 4) * 256u, 1, 1, 256, 1, 1, 0, &a, sizeof(a), barrier);
            return;
        }
    }
    if (!is_q3 && B >= 16u && (K & 255u) == 0u && e->K.gemm_q4f_wmma >= 0) {
        /* Prefill path: RDNA 3.5 v_wmma_i32_16x16x16_iu8 (64x64 2x2 WMMA) */
        hsa_rt_dispatch(&e->hsa, e->K.gemm_q4f_wmma, ((N + 63u) >> 6) * 128u, (B + 63u) >> 6, 1, 128, 1, 1, 0, &a, sizeof(a), barrier);
        return;
    }
    if (!is_q3 && B <= 8u && (K == 2048u || K == 4096u) && (mode == 0u || mode == 2u) && e->K.gemm_q4f_k2048_2r >= 0) {
        /* Decode B<=8: 2-row/wave Q4F GEMM (16 rows/WG, halves X loads vs 1-row/wave) */
        hsa_rt_dispatch(&e->hsa, e->K.gemm_q4f_k2048_2r, ((N + 15u) >> 4) * 256u, 1, 1, 256, 1, 1, 0, &a, sizeof(a), barrier);
        return;
    }
    int kid = is_q3 ? e->K.gemm_q3f_k2048 : e->K.gemm_q4f_k2048;
    /* 8 waves/WG (256 threads) for LDS-cached multi-token Q4F/Q3F GEMM */
    hsa_rt_dispatch(&e->hsa, kid, ((N + 7u) >> 3) * 256u, 1, 1, 256, 1, 1, 0, &a, sizeof(a), barrier);
}

static inline void disp_hc_down(qwen4_engine *e, void *W, uint8_t fmt, void *X, void *Y, void *inj,
                                uint32_t N, uint32_t B, bool barrier) {
    if (fmt == 2u && B <= 15u && e->K.hc_down_k8192_q8f >= 0) {
        struct __attribute__((packed)) { void *W; void *X; void *Y; void *inj; uint32_t B; } a = { W, X, Y, inj, B };
        hsa_rt_dispatch(&e->hsa, e->K.hc_down_k8192_q8f, 64u * 256u, 1, 1, 256, 1, 1, 0, &a, sizeof(a), barrier);
        return;
    }
    if (fmt == 0u && B <= 15u && e->K.hc_down_k8192_q4f >= 0) {
        struct __attribute__((packed)) { void *W; void *X; void *Y; void *inj; uint32_t B; } a = { W, X, Y, inj, B };
        hsa_rt_dispatch(&e->hsa, e->K.hc_down_k8192_q4f, 64u * 256u, 1, 1, 256, 1, 1, 0, &a, sizeof(a), barrier);
        return;
    }
    disp_dense_k2048(e, W, fmt, X, Y, inj, N, 8192u, B, 1u, barrier);
}

/* Fused quant(lo_f32) + hc_up + sigmoid + stream mix + quant(mixed) — avoids all 84 disp_quant(buf_lo) */
static inline void disp_hc_up_f32_quant(qwen4_engine *e, void *W_up, uint8_t fmt,
                                        void *lo_f32, void *xn, void *mixed, void *mixed_q8,
                                        uint32_t B, bool barrier) {
    int kp = (fmt == 2u) ? e->K.hc_up_prompt_q8f : (fmt == 0u) ? e->K.hc_up_prompt_q4f : -1;
    if (kp >= 0 && B >= 64u && !getenv("Q4_NO_PROMPT_HC")) {
        disp_quant(e, lo_f32, e->buf_xq8_lo, 256, B, barrier);
        struct __attribute__((packed)) { void *W; void *lo; void *xn; void *m; void *mq; uint32_t B; } a = {
            W_up, e->buf_xq8_lo, xn, mixed, mixed_q8, B
        };
        hsa_rt_dispatch(&e->hsa, kp, (2048u / 128u) * 512u, (B + 127u) >> 7, 1, 512, 1, 1, 0, &a, sizeof(a), true);
        return;
    }
    if (fmt == 2u) {
        struct __attribute__((packed)) { void *W; void *lo; void *xn; void *m; void *mq; uint32_t B; } a = {
            W_up, lo_f32, xn, mixed, mixed_q8, B
        };
        if (B >= 16u && e->K.hc_up_gate_mix_f32_quant_q8f_wmma >= 0) {
            hsa_rt_dispatch(&e->hsa, e->K.hc_up_gate_mix_f32_quant_q8f_wmma, (2048u / 64u) * 128u, (B + 31u) >> 5, 1, 128, 1, 1, 0, &a, sizeof(a), barrier);
        } else {
            hsa_rt_dispatch(&e->hsa, e->K.hc_up_gate_mix_f32_quant_q8f, (2048u / 64u) * 256u, 1, 1, 256, 1, 1, 0, &a, sizeof(a), barrier);
        }
        return;
    }
    if (fmt == 0u) {
        struct __attribute__((packed)) { void *W; void *lo; void *xn; void *m; void *mq; uint32_t B; } a = {
            W_up, lo_f32, xn, mixed, mixed_q8, B
        };
        if (B >= 16u && e->K.hc_up_gate_mix_f32_quant_q4f_wmma >= 0) {
            hsa_rt_dispatch(&e->hsa, e->K.hc_up_gate_mix_f32_quant_q4f_wmma, (2048u / 64u) * 128u, (B + 31u) >> 5, 1, 128, 1, 1, 0, &a, sizeof(a), barrier);
        } else {
            hsa_rt_dispatch(&e->hsa, e->K.hc_up_gate_mix_f32_quant_q4f, (2048u / 64u) * 512u, 1, 1, 512, 1, 1, 0, &a, sizeof(a), barrier);
        }
    } else if (e->K.hc_up_gate_mix_f32_quant_q3f >= 0) {
        struct __attribute__((packed)) { void *W; void *lo; void *xn; void *m; void *mq; uint32_t B; } a = {
            W_up, lo_f32, xn, mixed, mixed_q8, B
        };
        hsa_rt_dispatch(&e->hsa, e->K.hc_up_gate_mix_f32_quant_q3f, (2048u / 64u) * 256u, 1, 1, 256, 1, 1, 0, &a, sizeof(a), barrier);
    } else {
        disp_quant(e, lo_f32, e->buf_xq8_lo, 256, B, barrier);
        struct __attribute__((packed)) { void *W; void *lo; void *xn; void *m; uint32_t B; } a = {
            W_up, e->buf_xq8_lo, xn, mixed, B
        };
        hsa_rt_dispatch(&e->hsa, e->K.hc_up_gate_mix_q3f, (2048u / 32u) * 128u, 1, 1, 128, 1, 1, 0, &a, sizeof(a), true);
        disp_quant(e, mixed, mixed_q8, 2048, B, true);
    }
}

static inline void disp_q4f_k2048(qwen4_engine *e, void *W, void *X, void *Y, void *inj,
                                  uint32_t N, uint32_t K, uint32_t B, uint32_t mode, bool barrier) {
    disp_dense_k2048(e, W, 0, X, Y, inj, N, K, B, mode, barrier);
}

static inline void disp_dense_smallk(qwen4_engine *e, void *W, uint8_t fmt, void *X, void *Y,
                                     uint32_t N, uint32_t K, uint32_t B, bool barrier) {
    if (disp_dense_prompt(e, W, fmt, X, Y, NULL, N, K, B, 0u, N, barrier)) return;
    if (fmt == 2u) {
        if (B >= 16u && (K & 255u) == 0u && e->K.gemm_q8f_wmma >= 0) {
            struct __attribute__((packed)) {
                void *W; void *X; void *Y; void *inj; uint32_t N; uint32_t K; uint32_t B; uint32_t mode; uint32_t ys;
            } aw = { W, X, Y, NULL, N, K, B, 0u, N };
            hsa_rt_dispatch(&e->hsa, e->K.gemm_q8f_wmma, ((N + 63u) >> 6) * 128u, (B + 63u) >> 6, 1, 128, 1, 1, 0, &aw, sizeof(aw), barrier);
            return;
        }
        struct __attribute__((packed)) { void *W; void *X; void *Y; uint32_t N; uint32_t K; uint32_t B; } a = { W, X, Y, N, K, B };
        hsa_rt_dispatch(&e->hsa, e->K.gemm_q8f_smallk, ((N + 31u) >> 5) * 256u, 1, 1, 256, 1, 1, 0, &a, sizeof(a), barrier);
        return;
    }
    uint8_t is_q3 = (fmt == 1u) ? 1u : 0u;
    if (!is_q3 && B >= 32u && (K & 255u) == 0u && e->K.gemm_q4f_wmma >= 0) {
        struct __attribute__((packed)) {
            void *W; void *X; void *Y; void *inj; uint32_t N; uint32_t K; uint32_t B; uint32_t mode; uint32_t ys;
        } aw = { W, X, Y, NULL, N, K, B, 0u, N };
        hsa_rt_dispatch(&e->hsa, e->K.gemm_q4f_wmma, ((N + 63u) >> 6) * 128u, (B + 63u) >> 6, 1, 128, 1, 1, 0, &aw, sizeof(aw), barrier);
        return;
    }
    struct __attribute__((packed)) { void *W; void *X; void *Y; uint32_t N; uint32_t K; uint32_t B; } a = { W, X, Y, N, K, B };
    uint32_t rows_per_wg = 256u / (K >> 6);
    if (is_q3 && e->hdr.version >= 2u) rows_per_wg *= 2u; /* gemm_q3f2_smallk is 2 rows/subgroup */
    int kid = is_q3 ? e->K.gemm_q3f_smallk : e->K.gemm_q4f_smallk;
    hsa_rt_dispatch(&e->hsa, kid, ((N + rows_per_wg - 1u) / rows_per_wg) * 256u, 1, 1, 256, 1, 1, 0, &a, sizeof(a), barrier);
}

static inline void disp_q8f_k2048(qwen4_engine *e, void *W, void *X, void *Y,
                                  uint32_t N, uint32_t K, uint32_t B, uint32_t mode, bool barrier) {
    disp_dense_k2048(e, W, 2u, X, Y, NULL, N, K, B, mode, barrier);
}

static inline void disp_rms(qwen4_engine *e, void *x, void *w, void *y, uint32_t dim, uint32_t n_rows, uint32_t w_mod, bool barrier) {
    struct __attribute__((packed)) { void *x; void *w; void *y; uint32_t dim; uint32_t nr; uint32_t wm; float eps; } a = {
        x, w, y, dim, n_rows, w_mod, e->hdr.rms_eps
    };
    hsa_rt_dispatch(&e->hsa, e->K.rms_norm_f32, n_rows * 256u, 1, 1, 256, 1, 1, 0, &a, sizeof(a), barrier);
}

static inline void disp_rms_quant(qwen4_engine *e, void *x, void *w, void *y, void *y_q8, uint32_t n_rows, uint32_t w_mod, bool barrier) {
    struct __attribute__((packed)) { void *x; void *w; void *y; void *yq; uint32_t nr; uint32_t wm; float eps; } a = {
        x, w, y, y_q8, n_rows, w_mod, e->hdr.rms_eps
    };
    hsa_rt_dispatch(&e->hsa, e->K.rms_norm_quant_q8, n_rows * 256u, 1, 1, 256, 1, 1, 0, &a, sizeof(a), barrier);
}

/* ---------------- Internal cross-module entry points ---------------- */

/* qwen4_engine_cpu.c */
void     q4e_fast_copy_from_gpu(void *dst, const void *src, size_t n);
size_t   q4e_read_mem_available_bytes(void);
bool     q4e_gguf_find_tensor(const uint8_t *m, size_t sz, const char *target_name, uint32_t *type, uint64_t *file_off);
bool     q4e_ngram_table_ok(const char *path, const q4f_header *hdr); /* says what is wrong if it is not */
void     q4e_dequant_tok_embd_row(const qwen4_engine *e, int32_t id, float *dst2048);
void     q4e_cpu_score_lm_cands(const qwen4_engine *e, const float *x_batch, uint32_t B);

/* qwen4_engine_load.c */
uint32_t q4e_resolve_moe_experts(qwen4_engine *e, int il, uint32_t B, bool *has_sc_out, bool *has_wm_out);

/* qwen4_engine_state.c */
void     q4e_ensure_kv_pages(qwen4_engine *e, uint32_t max_exclusive_pos);
void     q4e_fill_rope_1d(qwen4_engine *e, uint32_t p0, uint32_t count, int32_t delta);

/* qwen4_engine_forward.c */
void     q4e_load_single_tok_embd(qwen4_engine *e, int32_t id, float *dst2048);
/* NULL if the engine's buffers can take this batch, or else what is wrong with it */
const char *q4e_batch_error(const qwen4_engine *e, uint32_t pos0, uint32_t B, uint32_t n_rep, uint32_t commit_all,
                            bool scores_for_all, q4_lm_mode lm_mode);
/* Returns false, and does nothing, if q4e_batch_error() finds something */
bool     q4e_forward_trunk_batch(qwen4_engine *e,
                                 const int32_t *seq_tokens, uint32_t pos0, uint32_t B,
                                 uint32_t n_rep, uint32_t commit_all,
                                 uint32_t rep_indices, uint32_t k_split, uint32_t branch_split,
                                 bool compute_lm_head, bool last_only, q4_lm_mode lm_mode,
                                 double *t_ple_ms_out);
void     q4e_forward_mtp_kv_fill(qwen4_engine *e, const int32_t *next_toks,
                                 const float *h_trunk_batch, uint32_t mtp_pos0, uint32_t B);
int32_t  q4e_forward_mtp_draft_step(qwen4_engine *e, int32_t tok_id, const float *h_in, uint32_t pos,
                                    bool update_h_out, q4_sampler_cfg *scfg, const penalty_ctx *pctx,
                                    cand_dist *out_dist, int32_t *out_top2, float *out_margin);

/* qwen4_engine_sample.c */
void     q4e_penalty_ht_build(penalty_ht *ht, const q4_sampler_cfg *scfg, const penalty_ctx *pctx);
void     q4e_truncate_dist(const cand_pair *cp, int n, const q4_sampler_cfg *scfg, cand_dist *out);
void     q4e_build_cand_dist(const uint32_t *cids, const float *cexa, uint32_t n_cands,
                             const q4_sampler_cfg *scfg, const penalty_ctx *pctx, cand_dist *out);
void     q4e_build_token_dist(const qwen4_engine *e, uint32_t t_idx, q4_lm_mode lm_mode,
                              const q4_sampler_cfg *scfg, const penalty_ctx *pctx, cand_dist *out);
int32_t  q4e_sample_from_dist(const cand_dist *d, uint64_t *rng);
int32_t  q4e_sample_residual_dist(const cand_dist *p_tgt, const cand_dist *p_dft, uint64_t *rng);
int32_t  q4e_sample_from_token_output(const qwen4_engine *e, uint32_t t_idx, q4_lm_mode lm_mode,
                                      q4_sampler_cfg *scfg, const penalty_ctx *pctx);

#endif /* QWEN4_ENGINE_INTERNAL_H */
