#ifndef Q4F_FORMAT_H
#define Q4F_FORMAT_H

#include <stdint.h>
#include <stddef.h>

#define Q4F_MAGIC   0x31463451u /* "Q4F1" */
#define Q4F_VERSION 1u

/* Names of the types in GGUF files, for messages */
static inline const char *ggml_type_name(uint32_t type) {
    static const char *names[] = {
        [0] = "F32", [1] = "F16", [2] = "Q4_0", [3] = "Q4_1", [6] = "Q5_0", [7] = "Q5_1", [8] = "Q8_0",
        [10] = "Q2_K", [11] = "Q3_K", [12] = "Q4_K", [13] = "Q5_K", [14] = "Q6_K", [16] = "IQ2_XXS", [17] = "IQ2_XS",
        [18] = "IQ3_XXS", [19] = "IQ1_S", [20] = "IQ4_NL", [21] = "IQ3_S", [22] = "IQ2_S", [23] = "IQ4_XS",
        [29] = "IQ1_M", [30] = "BF16", [39] = "MXFP4",
    };
    return type < sizeof(names) / sizeof(names[0]) && names[type] ? names[type] : "an unknown type";
}

enum q4f_type {
    Q4F_T_F32     = 0,  /* raw float32 */
    Q4F_T_BF16    = 1,  /* raw bfloat16 (uint16_t) */
    Q4F_T_Q8F     = 2,  /* 256 weights -> 272 bytes: uint16_t d[8] (fp16) + int8_t qs[256] */
    Q4F_T_Q4F     = 3,  /* 256 weights -> 144 bytes: uint16_t d[4] + uint16_t m[4] + uint8_t qs[128] (v_dot4 packed) */
    Q4F_T_Q1F     = 4,  /* 256 weights ->  36 bytes? No, 256 weights -> 40 bytes: uint16_t d[4] (per 64) + uint32_t bits[8] */
    Q4F_T_Q5_K    = 5,  /* exact GGML block_q5_K: 256 weights -> 176 bytes */
    Q4F_T_IQ1_S   = 6,  /* exact GGML block_iq1_s: 256 weights -> 50 bytes */
    Q4F_T_IQ1_M   = 7,  /* exact GGML block_iq1_m: 256 weights -> 56 bytes */
    Q4F_T_IQ2_XXS = 8,  /* exact GGML block_iq2_xxs: 256 weights -> 66 bytes */
    Q4F_T_IQ2_XS  = 9,  /* exact GGML block_iq2_xs: 256 weights -> 74 bytes */
    Q4F_T_IQ2_S   = 10, /* exact GGML block_iq2_s: 256 weights -> 82 bytes */
    Q4F_T_IQ3_XXS = 11, /* exact GGML block_iq3_xxs: 256 weights -> 98 bytes */
    Q4F_T_IQ3_S   = 12, /* exact GGML block_iq3_s: 256 weights -> 110 bytes */
    Q4F_T_Q3F     = 13, /* 3-bit asymmetric: 256 weights -> 112 bytes: d[4]+m[4]+ql[16]+qh[8] (16-byte aligned) */
    Q4F_T_Q2F     = 14, /* 2-bit asymmetric: 256 weights -> 80 bytes: d[4]+m[4]+qs[16] */
    Q4F_T_Q2LM    = 15, /* 2-bit Lloyd-Max symmetric {-10,-3,+3,+10}: 256 weights -> 72 bytes: d[4]+qs[16] */
    Q4F_T_Q6_K    = 16, /* exact GGML block_q6_K: 256 weights -> 210 bytes */
    Q4F_T_Q4_K    = 17, /* exact GGML block_q4_K: 256 weights -> 144 bytes */
    Q4F_T_IQ4_XS  = 18, /* exact GGML block_iq4_xs: 256 weights -> 136 bytes */
    Q4F_T_MOE_SLAB      = 19, /* expert-major contiguous slab: 256 x 1,703,936 B [gate IQ4_XS | up IQ4_XS | down Q4_K] */
    Q4F_T_MOE_SLAB_IQ3S = 20, /* expert-major contiguous slab: 256 x 1,351,680 B [gate IQ3_S  | up IQ3_S  | down IQ3_S] */
};

#define Q4F_SLAB_GATE_OFF   0u
#define Q4F_SLAB_GATE_BYTES 557056u   /* 512 * (2048/256) * 136 = IQ4_XS */
#define Q4F_SLAB_UP_OFF     557056u
#define Q4F_SLAB_UP_BYTES   557056u   /* 512 * (2048/256) * 136 = IQ4_XS */
#define Q4F_SLAB_DOWN_OFF   1114112u
#define Q4F_SLAB_DOWN_BYTES 589824u   /* 2048 * (512/256) * 144 = Q4_K */
#define Q4F_SLAB_EXP_BYTES  1703936u  /* 1.625 MiB = 416 * 4096 B (exact 4 KiB page aligned) */

#define Q4F_IQ3S_GATE_OFF   0u
#define Q4F_IQ3S_GATE_BYTES 450560u   /* 512 * (2048/256) * 110 = IQ3_S */
#define Q4F_IQ3S_UP_OFF     450560u
#define Q4F_IQ3S_UP_BYTES   450560u   /* 512 * (2048/256) * 110 = IQ3_S */
#define Q4F_IQ3S_DOWN_OFF   901120u
#define Q4F_IQ3S_DOWN_BYTES 450560u   /* 2048 * (512/256) * 110 = IQ3_S */
#define Q4F_IQ3S_EXP_BYTES  1351680u  /* 1.289 MiB = 330 * 4096 B (exact 4 KiB page aligned) */

/*
 * Block layouts (all multiples of 256 weights):
 *
 * Q8F (272 bytes / 256 weights, 16-byte aligned):
 *   uint16_t d[8];    // 8 x fp16 scale, one per 32 weights
 *   int8_t   qs[256]; // signed int8 weights, w = fp16(d[i/32]) * qs[i]
 *
 * Q4F (144 bytes / 256 weights, 16-byte aligned):
 *   uint16_t d[4];    // 4 x fp16 scale, one per 64 weights
 *   uint16_t m[4];    // 4 x fp16 min,   one per 64 weights
 *   uint32_t qs[32];  // 32 uint32 words (8 words per 64-weight group)
 *                     // Word w holds 8 weights [8*k .. 8*k+7]:
 *                     //   (w & 0x0F0F0F0F)         -> bytes [0..3] = q[0..3] in [0..15]
 *                     //   ((w >> 4) & 0x0F0F0F0F)  -> bytes [0..3] = q[4..7] in [0..15]
 *                     // w_val = fp16(d[g]) * q + fp16(m[g])
 *
 * Q1F (40 bytes / 256 weights, 8-byte aligned; 8 blocks per row = 320 bytes = 64-byte aligned):
 *   uint16_t d[4];    // 4 x fp16 scale (mean abs per 64 weights)
 *   uint32_t bits[8]; // 256 sign bits (bit j of bits[k] = 1 if w >= 0 else 0 -> sign = +1 or -1)
 *
 * Q2F (80 bytes / 256 weights, 16-byte aligned):
 *   uint16_t d[4];    // 4 x fp16 scale per 64 weights
 *   uint16_t m[4];    // 4 x fp16 min   per 64 weights
 *   uint32_t qs[16];  // 16 uint32 words (4 words per 64-weight group)
 *                     // Word w holds 16 weights:
 *                     //   (w & 0x03030303)        -> q[0..3]
 *                     //   ((w >> 2) & 0x03030303) -> q[4..7]
 *                     //   ((w >> 4) & 0x03030303) -> q[8..11]
 *                     //   ((w >> 6) & 0x03030303) -> q[12..15]
 */

typedef struct {
    uint16_t d[8];
    int8_t   qs[256];
} q4f_block_q8f;

typedef struct {
    uint16_t d[4];
    uint16_t m[4];
    uint32_t qs[32];
} q4f_block_q4f;

typedef struct {
    uint16_t d[4];
    uint32_t bits[8];
} q4f_block_q1f;

typedef struct {
    uint16_t d[4];
    uint16_t m[4];
    uint32_t qs[16];
} q4f_block_q2f;

typedef struct {
    uint16_t d[4];
    uint16_t m[4];
    uint32_t ql[16];
    uint32_t qh[8];
} q4f_block_q3f;

typedef struct {
    uint16_t d[4];
    uint32_t qs[16];
} q4f_block_q2lm;

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t n_tensors;
    uint32_t n_layer;          /* 40 trunk layers */
    uint32_t n_layer_all;      /* 41 (including blk.40 MTP) */
    uint32_t n_embd;           /* 2048 */
    uint32_t n_vocab;          /* 248320 */
    uint32_t n_head;           /* 16 */
    uint32_t n_head_kv;        /* 2 */
    uint32_t head_dim;         /* 256 */
    uint32_t rope_dim;         /* 64 */
    float    rope_freq_base;   /* 10000000.0f */
    float    rms_eps;          /* 1e-6f */
    uint32_t n_expert;         /* 256 */
    uint32_t n_expert_used;    /* 8 */
    uint32_t n_ff_exp;         /* 512 */
    uint32_t n_ff_shexp;       /* 512 */
    uint32_t ssm_conv_kernel;  /* 4 */
    uint32_t ssm_state_size;   /* 128 */
    uint32_t ssm_group_count;  /* 16 */
    uint32_t ssm_dt_rank;      /* 32 */
    uint32_t ssm_inner_size;   /* 4096 */
    uint32_t hc_count;         /* 4 */
    uint32_t hc_low_rank;      /* 256 */
    uint32_t idx_n_head;       /* 4 */
    uint32_t idx_head_dim;     /* 128 */
    uint32_t idx_top_k;        /* 2048 */
    uint32_t idx_kpool;        /* 4 */
    uint32_t ple_layer;        /* 1 */
    uint32_t ple_ngram_size;   /* 3 */
    uint32_t ple_heads_per_ngram; /* 8 */
    uint32_t ple_n_heads;      /* 16 */
    uint32_t ple_head_dim;     /* 128 */
    uint32_t ple_conv_kernel;  /* 4 */
    uint32_t ple_eos_token_id; /* 248044 */
    uint32_t eos_token_id;     /* 248046 */
    uint32_t draft_vocab_size; /* 32768 */
    uint64_t ple_multipliers[4];
    uint32_t ple_head_offsets[16];
    uint32_t ple_head_vocab_sizes[16];
    uint8_t  is_recurrent[64];
    uint8_t  compress_ratios[64];
    uint64_t token_embd_gguf_off; /* byte offset of token_embd.weight in shard 1 GGUF */
    uint64_t ple_table_gguf_off;  /* byte offset of per_layer_token_embd.weight in shard 2 GGUF */
    uint64_t ple_table_rows;      /* 160003584 */
    uint64_t data_offset;         /* start of 256-byte-aligned tensor data in .q4f */
} q4f_header;

typedef struct {
    char     name[64];
    uint32_t type;      /* enum q4f_type */
    uint32_t ndims;
    uint64_t dims[4];   /* ggml order: dims[0]=ne0 (innermost K), dims[1]=ne1 (N), dims[2]=ne2 (n_exp) */
    uint64_t offset;    /* offset relative to data_offset */
    uint64_t nbytes;
} q4f_tensor_desc;

static inline size_t q4f_type_block_bytes(uint32_t t) {
    switch (t) {
        case Q4F_T_Q8F:     return sizeof(q4f_block_q8f); /* 272 */
        case Q4F_T_Q4F:     return sizeof(q4f_block_q4f); /* 144 */
        case Q4F_T_Q1F:     return sizeof(q4f_block_q1f); /*  40 */
        case Q4F_T_Q2F:     return sizeof(q4f_block_q2f);  /*  80 */
        case Q4F_T_Q3F:     return sizeof(q4f_block_q3f);  /* 112 */
        case Q4F_T_Q2LM:    return sizeof(q4f_block_q2lm); /*  72 */
        case Q4F_T_Q5_K:    return 176;
        case Q4F_T_IQ1_S:   return 50;
        case Q4F_T_IQ1_M:   return 56;
        case Q4F_T_IQ2_XXS: return 66;
        case Q4F_T_IQ2_XS:  return 74;
        case Q4F_T_IQ2_S:   return 82;
        case Q4F_T_IQ3_XXS: return 98;
        case Q4F_T_IQ3_S:   return 110;
        case Q4F_T_Q6_K:    return 210;
        case Q4F_T_Q4_K:    return 144;
        case Q4F_T_IQ4_XS:  return 136;
        default: return 0;
    }
}

#endif /* Q4F_FORMAT_H */
