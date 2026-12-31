#define _GNU_SOURCE
#include "dflash2.h"
#include "q4f_format.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

typedef struct {
    void *attn_norm;      /* F32 [2048] */
    void *attn_conv_base; /* F32 [2, 2, 2048] */
    void *attn_conv_proj; /* blk_mxfp4_64 [512, 32] */
    void *attn_q;         /* blk_mxfp4_64 [2048, 32] */
    void *attn_k;         /* blk_mxfp4_64 [256, 32] */
    void *attn_v;         /* blk_mxfp4_64 [256, 32] */
    void *attn_q_norm;    /* F32 [128] */
    void *attn_k_norm;    /* F32 [128] */
    void *attn_output;    /* blk_mxfp4_64 [2048, 32] */
    void *ffn_norm;       /* F32 [2048] */
    void *ffn_conv_base;  /* F32 [2, 2, 2048] */
    void *ffn_conv_proj;  /* blk_mxfp4_64 [512, 32] */
    void *ffn_gate;       /* blk_mxfp4_64 [6144, 32] */
    void *ffn_up;         /* blk_mxfp4_64 [6144, 32] */
    void *ffn_down;       /* blk_mxfp4_64 [2048, 96] */
} df2_layer;

struct dflash2_ctx {
    hsa_ctx *hsa;

    /* Kernel IDs */
    int k_gemm_mxfp4;
    int k_gemm_mxfp4_q8;
    int k_ffn_gu_silu;
    int k_ffn_gu_silu_q8;
    int k_conv2;
    int k_conv2_q8;
    int k_conv2_res_rms_q8;
    int k_qk_norm_rope;
    int k_swa_attn;
    int k_swa_attn_q8;
    int k_swa_attn_splitk;
    int k_swa_attn_reduce_q8;
    int k_rms_f32;
    int k_rms_q8;

    /* Hyperparameters from GGUF */
    uint32_t n_layer;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t head_dim;
    uint32_t block_size;
    uint32_t swa_win;
    uint32_t selector_rank;
    uint32_t selector_top_k;
    int32_t  mask_token_id;
    float    rope_freq_base;
    float    rms_eps;
    uint32_t n_taps;
    uint32_t target_layers[DF2_MAX_TAPS];

    /* Precomputed 64-dim RoPE inverse frequencies (head_dim=128 -> 64 NEOX pairs) */
    double   inv_freq[64];

    /* mmap of GGUF for CPU-resident selector_predecessor & selector_successor (68 MB total) */
    int            fd;
    size_t         file_sz;
    const uint8_t *file_map;
    const uint8_t *sel_prev_mxfp4; /* [n_vocab, 256] -> 8*17 = 136 B/row */
    const uint8_t *sel_next_mxfp4; /* [n_vocab, 256] -> 8*17 = 136 B/row */
    uint32_t       sel_vocab;

    /* Single contiguous GPU weight slab (VRAM preferred, ~145 MiB) */
    void      *w_slab;
    void      *enc_output_norm; /* F32 [2048] */
    void      *fc_w;            /* blk_mxfp4_64 [2048, 160] */
    void      *output_norm;     /* F32 [2048] */
    void      *selector_hidden; /* blk_mxfp4_64 [256, 32] */
    df2_layer  layers[DF2_MAX_LAYERS];

    /* SWA-2048 Ring KV Cache (10 MiB total: 5 * 2 * 2048 * 256 * 2 bytes FP16) */
    uint16_t  *ring_k[DF2_MAX_LAYERS];
    uint16_t  *ring_v[DF2_MAX_LAYERS];
    uint32_t   ctx_len;

    /* Scratch buffers */
    float     *buf_fc_acc;   /* [1024, 2048] FP32 (8 MiB, accumulates fc across 5 target layers) */
    float     *buf_g;        /* [256, 2048] FP32 (2 MiB, enc.output_norm output for inject) */
    void      *buf_g_q8;     /* [256, 32] act_q8_64 */
    float     *buf_rope_inj; /* [256, 64, 2] FP32 (128 KiB, dedicated for inject) */
    float     *buf_rope_blk; /* [8, 64, 2] FP32 (4 KiB, dedicated for draft block) */
    float     *buf_h;        /* [8, 2048] FP32 */
    float     *buf_h2;       /* [8, 2048] FP32 */
    float     *buf_x;        /* [8, 2048] FP32 */
    void      *buf_x_q8;     /* [8, 32] act_q8_64 */
    void      *buf_xc_q8;    /* [8, 32] act_q8_64 */
    float     *buf_dyn;      /* [8, 512] FP32 */
    float     *buf_q_in;     /* [8, 2048] FP32 */
    float     *buf_k_in;     /* [256, 256] FP32 */
    float     *buf_v_in;     /* [256, 256] FP32 */
    float     *buf_q_rot;    /* [8, 16, 128] FP32 */
    uint16_t  *buf_blk_k;    /* [8, 2, 128] FP16 */
    uint16_t  *buf_blk_v;    /* [8, 2, 128] FP16 */
    void      *buf_attn_q8;  /* [8, 32] act_q8_64 */
    float     *buf_attn_po;  /* [8, 16, 16, 128] FP32 (1 MiB Split-K partial O) */
    float     *buf_attn_pml; /* [8, 16, 16, 2] FP32 (16 KiB Split-K partial m,l) */
    void      *buf_ffn_q8;   /* [8, 96] act_q8_64 */
    float     *buf_gate;     /* [8, 256] FP32 (fine-grain CPU readable) */
};

/* ---------------- Minimal GGUF parser helpers ---------------- */

static uint32_t rd32(const uint8_t *p, size_t *o) { uint32_t v; memcpy(&v, p + *o, 4); *o += 4; return v; }
static uint64_t rd64(const uint8_t *p, size_t *o) { uint64_t v; memcpy(&v, p + *o, 8); *o += 8; return v; }
static float    rdf32(const uint8_t *p, size_t *o) { float v;   memcpy(&v, p + *o, 4); *o += 4; return v; }

static void skip_gguf_val(const uint8_t *p, size_t *o, uint32_t vt) {
    switch (vt) {
        case 0: case 1: case 7: *o += 1; break;
        case 2: case 3:         *o += 2; break;
        case 4: case 5: case 6: *o += 4; break;
        case 10: case 11: case 12: *o += 8; break;
        case 8: { uint64_t ln = rd64(p, o); *o += (size_t)ln; break; }
        case 9: {
            uint32_t et = rd32(p, o);
            uint64_t ln = rd64(p, o);
            for (uint64_t i = 0; i < ln; i++) skip_gguf_val(p, o, et);
            break;
        }
        default: break;
    }
}

/* Lossless repack of GGML MXFP4 (17B/32 weights, split nibbles) -> blk_mxfp4_64 (36B/64 weights, contiguous nibbles) */
static void repack_mxfp4_to_64(const uint8_t *src, uint32_t *dst, uint32_t N, uint32_t K) {
    uint32_t n_b32 = K / 32u;
    uint32_t n_b64 = K / 64u;
    for (uint32_t r = 0; r < N; r++) {
        const uint8_t *rs = src + (size_t)r * n_b32 * 17u;
        uint32_t      *rd = dst + (size_t)r * n_b64 * 9u;
        for (uint32_t b = 0; b < n_b64; b++) {
            const uint8_t *s0 = rs + (size_t)(b * 2u + 0u) * 17u;
            const uint8_t *s1 = rs + (size_t)(b * 2u + 1u) * 17u;
            uint32_t *out = rd + (size_t)b * 9u;
            out[0] = (uint32_t)s0[0] | ((uint32_t)s1[0] << 8);
            const uint8_t *src_qs[2] = { s0 + 1, s1 + 1 };
            for (int h = 0; h < 2; h++) {
                uint8_t nib[32];
                for (int j = 0; j < 16; j++) {
                    nib[j]      = src_qs[h][j] & 0x0Fu;
                    nib[j + 16] = src_qs[h][j] >> 4;
                }
                for (int u = 0; u < 4; u++) {
                    uint32_t w = 0u;
                    for (int p = 0; p < 8; p++) w |= ((uint32_t)nib[u * 8 + p] << (p * 4));
                    out[1 + h * 4 + u] = w;
                }
            }
        }
    }
}

typedef struct {
    char     name[96];
    uint32_t dims[4];
    uint32_t nd;
    uint32_t type;
    uint64_t off;
    size_t   gpu_bytes;
    size_t   slab_off;
    bool     on_gpu;
} df2_tinfo;

static void bind_df2_tensor(dflash2_ctx *df, const char *name, void *ptr) {
    if (strcmp(name, "enc.output_norm.weight") == 0) { df->enc_output_norm = ptr; return; }
    if (strcmp(name, "fc.weight") == 0)              { df->fc_w            = ptr; return; }
    if (strcmp(name, "output_norm.weight") == 0)     { df->output_norm     = ptr; return; }
    if (strcmp(name, "selector_hidden.weight") == 0) { df->selector_hidden = ptr; return; }
    if (strncmp(name, "blk.", 4) != 0) return;
    int il = atoi(name + 4);
    if (il < 0 || il >= DF2_MAX_LAYERS) return;
    const char *sub = strchr(name + 4, '.');
    if (!sub) return;
    sub++;
    df2_layer *L = &df->layers[il];
    if      (strcmp(sub, "attn_norm.weight") == 0)      L->attn_norm      = ptr;
    else if (strcmp(sub, "attn_conv_base") == 0)        L->attn_conv_base = ptr;
    else if (strcmp(sub, "attn_conv_proj.weight") == 0) L->attn_conv_proj = ptr;
    else if (strcmp(sub, "attn_q.weight") == 0)         L->attn_q         = ptr;
    else if (strcmp(sub, "attn_k.weight") == 0)         L->attn_k         = ptr;
    else if (strcmp(sub, "attn_v.weight") == 0)         L->attn_v         = ptr;
    else if (strcmp(sub, "attn_q_norm.weight") == 0)    L->attn_q_norm    = ptr;
    else if (strcmp(sub, "attn_k_norm.weight") == 0)    L->attn_k_norm    = ptr;
    else if (strcmp(sub, "attn_output.weight") == 0)    L->attn_output    = ptr;
    else if (strcmp(sub, "ffn_norm.weight") == 0)       L->ffn_norm       = ptr;
    else if (strcmp(sub, "ffn_conv_base") == 0)         L->ffn_conv_base  = ptr;
    else if (strcmp(sub, "ffn_conv_proj.weight") == 0)  L->ffn_conv_proj  = ptr;
    else if (strcmp(sub, "ffn_gate.weight") == 0)       L->ffn_gate       = ptr;
    else if (strcmp(sub, "ffn_up.weight") == 0)         L->ffn_up         = ptr;
    else if (strcmp(sub, "ffn_down.weight") == 0)       L->ffn_down       = ptr;
}

bool dflash2_type_ok(const char *name, uint32_t n_dims, uint32_t type) {
    const uint32_t want = n_dims == 2u ? 39u : 0u; /* all matrices in MXFP4, the rest in F32 */
    if (type == want) return true;
    fprintf(stderr, "[dflash2] %s is %s (ggml type %u), but the engine reads only %s there\n",
            name, ggml_type_name(type), type, ggml_type_name(want));
    return false;
}

dflash2_ctx *dflash2_create(hsa_ctx *hsa, const char *gguf_path) {
    int fd = open(gguf_path, O_RDONLY);
    if (fd < 0) { perror("open dflash2 gguf"); return NULL; }
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return NULL; }
    size_t fsz = (size_t)st.st_size;
    const uint8_t *map = mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { perror("mmap dflash2"); close(fd); return NULL; }
    if (fsz < 24 || memcmp(map, "GGUF", 4) != 0) {
        fprintf(stderr, "[dflash2] Bad GGUF magic in %s\n", gguf_path);
        munmap((void *)map, fsz); close(fd); return NULL;
    }

    dflash2_ctx *df = calloc(1, sizeof(dflash2_ctx));
    df->hsa       = hsa;
    df->fd        = fd;
    df->file_sz   = fsz;
    df->file_map  = map;

    /* Lookup DFlash2 kernels */
    df->k_gemm_mxfp4     = hsa_rt_find_kernel(hsa, "gemm_mxfp4");
    df->k_gemm_mxfp4_q8  = hsa_rt_find_kernel(hsa, "gemm_mxfp4_q8");
    df->k_ffn_gu_silu    = hsa_rt_find_kernel(hsa, "dflash2_ffn_gu_silu_mxfp4");
    df->k_ffn_gu_silu_q8 = hsa_rt_find_kernel(hsa, "dflash2_ffn_gu_silu_mxfp4_q8");
    df->k_conv2             = hsa_rt_find_kernel(hsa, "dflash2_conv2");
    df->k_conv2_q8          = hsa_rt_find_kernel(hsa, "dflash2_conv2_q8");
    df->k_conv2_res_rms_q8  = hsa_rt_find_kernel(hsa, "dflash2_conv2_res_rms_q8");
    df->k_qk_norm_rope      = hsa_rt_find_kernel(hsa, "dflash2_qk_norm_rope");
    df->k_swa_attn          = hsa_rt_find_kernel(hsa, "dflash2_swa_attn");
    df->k_swa_attn_q8       = hsa_rt_find_kernel(hsa, "dflash2_swa_attn_q8");
    df->k_swa_attn_splitk   = hsa_rt_find_kernel(hsa, "dflash2_swa_attn_splitk");
    df->k_swa_attn_reduce_q8= hsa_rt_find_kernel(hsa, "dflash2_swa_attn_reduce_q8");
    df->k_rms_f32           = hsa_rt_find_kernel(hsa, "rms_norm_f32");
    df->k_rms_q8         = hsa_rt_find_kernel(hsa, "rms_norm_quant_q8");
    if (df->k_gemm_mxfp4_q8 < 0 || df->k_ffn_gu_silu_q8 < 0 || df->k_conv2 < 0 ||
        df->k_conv2_q8 < 0 || df->k_qk_norm_rope < 0 || df->k_swa_attn_q8 < 0) {
        fprintf(stderr, "[dflash2] Missing DFlash2 GPU kernels in HSACO!\n");
        munmap((void *)map, fsz); close(fd); free(df); return NULL;
    }

    /* Defaults */
    df->n_layer        = 5;
    df->n_embd         = 2048;
    df->n_ff           = 6144;
    df->n_head         = 16;
    df->n_head_kv      = 2;
    df->head_dim       = 128;
    df->block_size     = 8;
    df->swa_win        = DF2_SWA_WIN;
    df->selector_rank  = 256;
    df->selector_top_k = 16;
    df->mask_token_id  = 248077;
    df->rope_freq_base = 1e7f;
    df->rms_eps        = 1e-6f;
    uint32_t alignment = 32u;

    size_t o = 4;
    (void)rd32(map, &o); /* version */
    uint64_t n_tensors = rd64(map, &o);
    uint64_t n_kv      = rd64(map, &o);

    for (uint64_t i = 0; i < n_kv; i++) {
        uint64_t kl = rd64(map, &o);
        char key[128];
        size_t cp = (kl < sizeof(key) - 1) ? (size_t)kl : (sizeof(key) - 1);
        memcpy(key, map + o, cp); key[cp] = 0; o += (size_t)kl;
        uint32_t vt = rd32(map, &o);

        if      (strcmp(key, "general.alignment") == 0 && vt == 4) alignment = rd32(map, &o);
        else if (strcmp(key, "dflash.block_count") == 0 && vt == 4) df->n_layer = rd32(map, &o);
        else if (strcmp(key, "dflash.embedding_length") == 0 && vt == 4) df->n_embd = rd32(map, &o);
        else if (strcmp(key, "dflash.feed_forward_length") == 0 && vt == 4) df->n_ff = rd32(map, &o);
        else if (strcmp(key, "dflash.attention.head_count") == 0 && vt == 4) df->n_head = rd32(map, &o);
        else if (strcmp(key, "dflash.attention.head_count_kv") == 0 && vt == 4) df->n_head_kv = rd32(map, &o);
        else if (strcmp(key, "dflash.attention.key_length") == 0 && vt == 4) df->head_dim = rd32(map, &o);
        else if (strcmp(key, "dflash.block_size") == 0 && vt == 4) df->block_size = rd32(map, &o);
        else if (strcmp(key, "dflash.attention.sliding_window") == 0 && vt == 4) df->swa_win = rd32(map, &o);
        else if (strcmp(key, "dflash.selector_rank") == 0 && vt == 4) df->selector_rank = rd32(map, &o);
        else if (strcmp(key, "dflash.selector_top_k") == 0 && vt == 4) df->selector_top_k = rd32(map, &o);
        else if (strcmp(key, "dflash.rope.freq_base") == 0 && vt == 6) df->rope_freq_base = rdf32(map, &o);
        else if (strcmp(key, "dflash.attention.layer_norm_rms_epsilon") == 0 && vt == 6) df->rms_eps = rdf32(map, &o);
        else if (strcmp(key, "tokenizer.ggml.mask_token_id") == 0 && (vt == 4 || vt == 5)) df->mask_token_id = (int32_t)rd32(map, &o);
        else if (strcmp(key, "dflash.target_layers") == 0 && vt == 9) {
            uint32_t et = rd32(map, &o);
            uint64_t ln = rd64(map, &o);
            df->n_taps = (ln < DF2_MAX_TAPS) ? (uint32_t)ln : DF2_MAX_TAPS;
            for (uint64_t j = 0; j < ln; j++) {
                uint32_t v = (et == 4 || et == 5) ? rd32(map, &o) : 0u;
                if (j < DF2_MAX_TAPS) df->target_layers[j] = v;
            }
        } else {
            skip_gguf_val(map, &o, vt);
        }
    }

    df2_tinfo *tinfos = calloc(n_tensors, sizeof(df2_tinfo));
    size_t slab_bytes = 0;
    for (uint64_t i = 0; i < n_tensors; i++) {
        uint64_t nl = rd64(map, &o);
        size_t cp = (nl < sizeof(tinfos[i].name) - 1) ? (size_t)nl : (sizeof(tinfos[i].name) - 1);
        memcpy(tinfos[i].name, map + o, cp); tinfos[i].name[cp] = 0; o += (size_t)nl;
        tinfos[i].nd = rd32(map, &o);
        for (uint32_t d = 0; d < tinfos[i].nd; d++) {
            uint64_t dim = rd64(map, &o);
            if (d < 4) tinfos[i].dims[d] = (uint32_t)dim;
        }
        tinfos[i].type = rd32(map, &o);
        tinfos[i].off  = rd64(map, &o);
        if (!dflash2_type_ok(tinfos[i].name, tinfos[i].nd, tinfos[i].type)) {
            free(tinfos); munmap((void *)map, fsz); close(fd); free(df); return NULL;
        }

        bool cpu_sel = (strcmp(tinfos[i].name, "selector_predecessor.weight") == 0 ||
                        strcmp(tinfos[i].name, "selector_successor.weight") == 0);
        if (cpu_sel) {
            tinfos[i].on_gpu = false;
            df->sel_vocab = tinfos[i].dims[1];
        } else {
            tinfos[i].on_gpu = true;
            uint64_t ne = 1;
            for (uint32_t d = 0; d < tinfos[i].nd; d++) ne *= tinfos[i].dims[d];
            if (tinfos[i].type == 0u) { /* F32 */
                tinfos[i].gpu_bytes = (size_t)ne * 4u;
            } else { /* MXFP4 -> blk_mxfp4_64 (36 B / 64 elems) */
                uint32_t K = tinfos[i].dims[0], N = tinfos[i].dims[1];
                tinfos[i].gpu_bytes = (size_t)N * (K / 64u) * 36u;
            }
            tinfos[i].slab_off = slab_bytes;
            slab_bytes += (tinfos[i].gpu_bytes + 255ULL) & ~255ULL;
        }
    }
    size_t data_off = (o + (size_t)alignment - 1u) & ~((size_t)alignment - 1u);

    /* Allocate single GPU weight slab (prefer VRAM) */
    bool prefer_vram = (hsa->drm != NULL);
    df->w_slab = hsa_rt_alloc_device(hsa, slab_bytes, prefer_vram);
    if (!df->w_slab) {
        fprintf(stderr, "[dflash2] Failed allocating %.1f MiB GPU weight slab\n", slab_bytes / (1024.0 * 1024.0));
        free(tinfos); munmap((void *)map, fsz); close(fd); free(df); return NULL;
    }

    /* Repack MXFP4 & copy all GPU weights using a CPU bounce buffer (WC VRAM safe) */
    size_t max_tb = 0;
    for (uint64_t i = 0; i < n_tensors; i++) if (tinfos[i].gpu_bytes > max_tb) max_tb = tinfos[i].gpu_bytes;
    uint8_t *bounce = malloc(max_tb + 64u);

    for (uint64_t i = 0; i < n_tensors; i++) {
        const uint8_t *src = map + data_off + (size_t)tinfos[i].off;
        if (!tinfos[i].on_gpu) {
            if (strcmp(tinfos[i].name, "selector_predecessor.weight") == 0) df->sel_prev_mxfp4 = src;
            if (strcmp(tinfos[i].name, "selector_successor.weight") == 0)   df->sel_next_mxfp4 = src;
            continue;
        }
        uint8_t *dst = (uint8_t *)df->w_slab + tinfos[i].slab_off;
        if (tinfos[i].type == 39u) {
            uint32_t K = tinfos[i].dims[0], N = (tinfos[i].nd > 1) ? tinfos[i].dims[1] : 1u;
            repack_mxfp4_to_64(src, (uint32_t *)bounce, N, K);
            memcpy(dst, bounce, tinfos[i].gpu_bytes);
        } else {
            memcpy(dst, src, tinfos[i].gpu_bytes);
        }
        bind_df2_tensor(df, tinfos[i].name, dst);
    }
    free(bounce);
    free(tinfos);

    /* Pre-fault selector tables (67.5 MB clean read-only pages) so decode avoids minor page faults */
    if (df->sel_prev_mxfp4 && df->sel_next_mxfp4) {
        size_t sel_sz = (size_t)df->sel_vocab * (df->selector_rank / 32u) * 17u;
        uintptr_t p0 = (uintptr_t)df->sel_prev_mxfp4 & ~4095ULL;
        uintptr_t p1 = ((uintptr_t)df->sel_next_mxfp4 + sel_sz + 4095ULL) & ~4095ULL;
        if (p1 > p0) {
            madvise((void *)p0, p1 - p0, MADV_WILLNEED);
            volatile uint8_t sink = 0;
            const uint8_t *bp = (const uint8_t *)p0;
            for (size_t off = 0; off < (size_t)(p1 - p0); off += 4096u) sink ^= bp[off];
            (void)sink;
        }
    }

    /* Precompute exact 64-pair RoPE inverse frequencies (head_dim = 128) */
    for (uint32_t i = 0; i < 64u; i++) {
        df->inv_freq[i] = pow((double)df->rope_freq_base, -2.0 * (double)i / 128.0);
    }

    /* Allocate 10 MiB SWA-2048 ring KV cache (5 layers * 2 * 2048 * 256 * 2 bytes) */
    size_t kv_layer_bytes = (size_t)DF2_SWA_WIN * 2u * 128u * sizeof(uint16_t);
    for (uint32_t il = 0; il < df->n_layer; il++) {
        df->ring_k[il] = hsa_rt_alloc_device(hsa, kv_layer_bytes, prefer_vram);
        df->ring_v[il] = hsa_rt_alloc_device(hsa, kv_layer_bytes, prefer_vram);
    }

    /* Allocate compact GPU scratch buffers (~11 MiB total) */
    #define AD(sz) hsa_rt_alloc_device(hsa, (sz), false)
    df->buf_fc_acc   = AD(1024u * 2048u * sizeof(float));
    df->buf_g        = AD(DF2_INJECT_TILE * 2048u * sizeof(float));
    df->buf_g_q8     = AD(DF2_INJECT_TILE * 32u * 72u);
    df->buf_rope_inj = AD(DF2_INJECT_TILE * 128u * sizeof(float));
    df->buf_rope_blk = AD(DF2_MAX_BLOCK * 128u * sizeof(float));
    df->buf_h        = AD(DF2_MAX_BLOCK * 2048u * sizeof(float));
    df->buf_h2       = AD(DF2_MAX_BLOCK * 2048u * sizeof(float));
    df->buf_x        = AD(DF2_MAX_BLOCK * 2048u * sizeof(float));
    df->buf_x_q8     = AD(DF2_MAX_BLOCK * 32u * 72u);
    df->buf_xc_q8    = AD(DF2_MAX_BLOCK * 32u * 72u);
    df->buf_dyn      = AD(DF2_MAX_BLOCK * 512u  * sizeof(float));
    df->buf_q_in     = AD(DF2_MAX_BLOCK * 2048u * sizeof(float));
    df->buf_k_in     = AD(DF2_INJECT_TILE * 256u * sizeof(float));
    df->buf_v_in     = AD(DF2_INJECT_TILE * 256u * sizeof(float));
    df->buf_q_rot    = AD(DF2_MAX_BLOCK * 16u * 128u * sizeof(float));
    df->buf_blk_k    = AD(DF2_MAX_BLOCK * 2u * 128u * sizeof(uint16_t));
    df->buf_blk_v    = AD(DF2_MAX_BLOCK * 2u * 128u * sizeof(uint16_t));
    df->buf_attn_q8  = AD(DF2_MAX_BLOCK * 32u * 72u);
    df->buf_attn_po  = AD(DF2_MAX_BLOCK * 16u * 16u * 128u * sizeof(float));
    df->buf_attn_pml = AD(DF2_MAX_BLOCK * 16u * 16u * 2u * sizeof(float));
    df->buf_ffn_q8   = AD(DF2_MAX_BLOCK * 96u * 72u);
    df->buf_gate     = hsa_rt_alloc_fine(hsa, DF2_MAX_BLOCK * 256u * sizeof(float));
    #undef AD

    dflash2_reset(df);
    fprintf(stderr, "[dflash2] Loaded Sagittarius-A DFlash2 (%uL, blk=%u, swa=%u, mask=%d, GPU=%.1f MiB, taps=[%u,%u,%u,%u,%u])\n",
            df->n_layer, df->block_size, df->swa_win, df->mask_token_id,
            (slab_bytes + df->n_layer * 2u * kv_layer_bytes) / (1024.0 * 1024.0),
            df->target_layers[0], df->target_layers[1], df->target_layers[2],
            df->target_layers[3], df->target_layers[4]);
    return df;
}

void dflash2_destroy(dflash2_ctx *df) {
    if (!df) return;
    hsa_rt_sync(df->hsa);
    hsa_rt_free(df->hsa, df->w_slab);
    for (uint32_t il = 0; il < df->n_layer; il++) {
        hsa_rt_free(df->hsa, df->ring_k[il]);
        hsa_rt_free(df->hsa, df->ring_v[il]);
    }
    hsa_rt_free(df->hsa, df->buf_fc_acc);
    hsa_rt_free(df->hsa, df->buf_g);
    hsa_rt_free(df->hsa, df->buf_g_q8);
    hsa_rt_free(df->hsa, df->buf_rope_inj);
    hsa_rt_free(df->hsa, df->buf_rope_blk);
    hsa_rt_free(df->hsa, df->buf_h);
    hsa_rt_free(df->hsa, df->buf_h2);
    hsa_rt_free(df->hsa, df->buf_x);
    hsa_rt_free(df->hsa, df->buf_x_q8);
    hsa_rt_free(df->hsa, df->buf_xc_q8);
    hsa_rt_free(df->hsa, df->buf_dyn);
    hsa_rt_free(df->hsa, df->buf_q_in);
    hsa_rt_free(df->hsa, df->buf_k_in);
    hsa_rt_free(df->hsa, df->buf_v_in);
    hsa_rt_free(df->hsa, df->buf_q_rot);
    hsa_rt_free(df->hsa, df->buf_blk_k);
    hsa_rt_free(df->hsa, df->buf_blk_v);
    hsa_rt_free(df->hsa, df->buf_attn_q8);
    hsa_rt_free(df->hsa, df->buf_attn_po);
    hsa_rt_free(df->hsa, df->buf_attn_pml);
    hsa_rt_free(df->hsa, df->buf_ffn_q8);
    hsa_rt_free(df->hsa, df->buf_gate);
    if (df->file_map) munmap((void *)df->file_map, df->file_sz);
    if (df->fd >= 0) close(df->fd);
    free(df);
}

uint32_t dflash2_block_size(const dflash2_ctx *df)    { return df ? df->block_size : 0u; }
int32_t  dflash2_mask_token_id(const dflash2_ctx *df) { return df ? df->mask_token_id : 248077; }
uint32_t dflash2_ctx_len(const dflash2_ctx *df)       { return df ? df->ctx_len : 0u; }

int dflash2_tap_index(const dflash2_ctx *df, uint32_t trunk_layer) {
    if (!df) return -1;
    for (uint32_t k = 0; k < df->n_taps; k++) {
        if (df->target_layers[k] == trunk_layer) return (int)k;
    }
    return -1;
}

void dflash2_reset(dflash2_ctx *df) {
    if (!df) return;
    df->ctx_len = 0u;
}

void dflash2_keep_last(dflash2_ctx *df, uint32_t n) {
    if (df && df->ctx_len > n) df->ctx_len = n;
}

size_t dflash2_kv_bytes(const dflash2_ctx *df) {
    if (!df) return 0u;
    return (size_t)df->n_layer * 2u * DF2_SWA_WIN * 2u * 128u * sizeof(uint16_t);
}

void dflash2_save_kv(dflash2_ctx *df, void *dst, uint32_t *out_ctx_len) {
    if (!df || !dst) return;
    size_t lsz = (size_t)DF2_SWA_WIN * 2u * 128u * sizeof(uint16_t);
    uint8_t *p = (uint8_t *)dst;
    for (uint32_t il = 0; il < df->n_layer; il++) {
        memcpy(p, df->ring_k[il], lsz); p += lsz;
        memcpy(p, df->ring_v[il], lsz); p += lsz;
    }
    if (out_ctx_len) *out_ctx_len = df->ctx_len;
}

void dflash2_restore_kv(dflash2_ctx *df, const void *src, uint32_t ctx_len) {
    if (!df || !src) return;
    size_t lsz = (size_t)DF2_SWA_WIN * 2u * 128u * sizeof(uint16_t);
    const uint8_t *p = (const uint8_t *)src;
    for (uint32_t il = 0; il < df->n_layer; il++) {
        memcpy(df->ring_k[il], p, lsz); p += lsz;
        memcpy(df->ring_v[il], p, lsz); p += lsz;
    }
    df->ctx_len = ctx_len;
    df->hsa->need_sys_acq = true;
}

/* ---------------- Dispatch helpers ---------------- */

static inline void df_disp_gemm(dflash2_ctx *df, void *W, const void *X, void *Y,
                                uint32_t N, uint32_t K, uint32_t stride_blks, uint32_t blk_off,
                                uint32_t B, uint32_t add_mode, bool barrier)
{
    struct __attribute__((packed)) {
        void *W; const void *X; void *Y;
        uint32_t N, K, sb, bo, B, am;
    } a = { W, X, Y, N, K, stride_blks, blk_off, B, add_mode };
    hsa_rt_dispatch(df->hsa, df->k_gemm_mxfp4, ((N + 7u) >> 3) * 256u, 1, 1, 256, 1, 1, 0, &a, sizeof(a), barrier);
}

static inline void df_disp_rms(dflash2_ctx *df, const void *x, void *w, void *y, uint32_t B, bool barrier) {
    struct __attribute__((packed)) { const void *x; void *w; void *y; uint32_t dim, nr, wm; float eps; } a = {
        x, w, y, 2048u, B, 1u, df->rms_eps
    };
    hsa_rt_dispatch(df->hsa, df->k_rms_f32, B * 256u, 1, 1, 256, 1, 1, 0, &a, sizeof(a), barrier);
}

static inline void df_disp_gemm_q8(dflash2_ctx *df, void *W, const void *X_q8, void *Y,
                                   uint32_t N, uint32_t K, uint32_t stride_blks, uint32_t blk_off,
                                   uint32_t B, uint32_t add_mode, bool barrier)
{
    struct __attribute__((packed)) {
        void *W; const void *X; void *Y;
        uint32_t N, K, sb, bo, B, am;
    } a = { W, X_q8, Y, N, K, stride_blks, blk_off, B, add_mode };
    hsa_rt_dispatch(df->hsa, df->k_gemm_mxfp4_q8, ((N + 15u) >> 4) * 256u, 1, 1, 256, 1, 1, 0, &a, sizeof(a), barrier);
}

static inline void df_disp_rms_q8(dflash2_ctx *df, const void *x, void *w, void *y, void *yq, uint32_t B, bool barrier) {
    struct __attribute__((packed)) { const void *x; void *w; void *y; void *yq; uint32_t nr, wm; float eps; } a = {
        x, w, y, yq, B, 1u, df->rms_eps
    };
    hsa_rt_dispatch(df->hsa, df->k_rms_q8, B * 256u, 1, 1, 256, 1, 1, 0, &a, sizeof(a), barrier);
}

static void df_fill_rope_cs(dflash2_ctx *df, float *dst_buf, uint32_t pos0, uint32_t B) {
    for (uint32_t t = 0; t < B; t++) {
        double p = (double)(pos0 + t);
        float *dst = dst_buf + (size_t)t * 128u;
        for (uint32_t i = 0; i < 64u; i++) {
            double th = p * df->inv_freq[i];
            dst[i * 2u + 0u] = (float)cos(th);
            dst[i * 2u + 1u] = (float)sin(th);
        }
    }
    df->hsa->need_sys_acq = true;
}

void dflash2_tap_layer(dflash2_ctx *df, int tap_k, const float *cur_f32, uint32_t t_start, uint32_t n_toks) {
    if (!df || tap_k < 0 || (uint32_t)tap_k >= df->n_taps || n_toks == 0u) return;
    /* Accumulate fc[:, k*2048 : (k+1)*2048] @ cur_f32[t_start .. t_start+n_toks-1] -> buf_fc_acc[0..n_toks-1] */
    df_disp_gemm(df, df->fc_w, cur_f32 + (size_t)t_start * 2048u, df->buf_fc_acc,
                 2048u, 2048u, df->n_taps * 32u, (uint32_t)tap_k * 32u,
                 n_toks, (tap_k > 0) ? 1u : 0u, true);
}

void dflash2_tap_layer_q8(dflash2_ctx *df, int tap_k, const void *cur_q8, uint32_t t_start, uint32_t n_toks, bool barrier) {
    if (!df || tap_k < 0 || (uint32_t)tap_k >= df->n_taps || n_toks == 0u) return;
    const uint8_t *src = (const uint8_t *)cur_q8 + (size_t)t_start * 32u * 72u;
    df_disp_gemm_q8(df, df->fc_w, src, df->buf_fc_acc,
                    2048u, 2048u, df->n_taps * 32u, (uint32_t)tap_k * 32u,
                    n_toks, (tap_k > 0) ? 1u : 0u, barrier);
}

void dflash2_inject_offset(dflash2_ctx *df, uint32_t src_t0, uint32_t pos0, uint32_t n_toks) {
    if (!df || n_toks == 0u) return;
    for (uint32_t t0 = 0; t0 < n_toks; t0 += DF2_INJECT_TILE) {
        uint32_t bt = (n_toks - t0 < DF2_INJECT_TILE) ? (n_toks - t0) : DF2_INJECT_TILE;
        if (t0 > 0u) hsa_rt_sync(df->hsa);
        df_fill_rope_cs(df, df->buf_rope_inj, pos0 + t0, bt);

        /* g = RMSNorm(fc_acc[src_t0+t0..], enc.output_norm) -> direct act_q8_64 */
        df_disp_rms_q8(df, df->buf_fc_acc + (size_t)(src_t0 + t0) * 2048u, df->enc_output_norm, df->buf_g, df->buf_g_q8, bt, true);

        if (bt <= 32u && df->n_layer <= 8u) {
            /* Decode fast path: overlap ALL 10 K/V GEMMs across 5 layers, then ALL 5 QK-RoPE stores */
            for (uint32_t il = 0; il < df->n_layer; il++) {
                const df2_layer *L = &df->layers[il];
                float *ki = df->buf_k_in + (size_t)il * bt * 256u;
                float *vi = df->buf_v_in + (size_t)il * bt * 256u;
                df_disp_gemm_q8(df, L->attn_k, df->buf_g_q8, ki, 256u, 2048u, 32u, 0u, bt, 0u, (il == 0u));
                df_disp_gemm_q8(df, L->attn_v, df->buf_g_q8, vi, 256u, 2048u, 32u, 0u, bt, 0u, false);
            }
            for (uint32_t il = 0; il < df->n_layer; il++) {
                const df2_layer *L = &df->layers[il];
                float *ki = df->buf_k_in + (size_t)il * bt * 256u;
                float *vi = df->buf_v_in + (size_t)il * bt * 256u;
                struct __attribute__((packed)) {
                    void *qi; void *ki; void *vi; void *qnw; void *knw; void *rcs;
                    void *qo; void *kd; void *vd; uint32_t p0, B, mode; float eps;
                } ar = { NULL, ki, vi, NULL, L->attn_k_norm, df->buf_rope_inj,
                         NULL, df->ring_k[il], df->ring_v[il], pos0 + t0, bt, 0u, df->rms_eps };
                hsa_rt_dispatch(df->hsa, df->k_qk_norm_rope, 2u * 128u, bt, 1, 128, 1, 1, 0, &ar, sizeof(ar), (il == 0u));
            }
        } else {
            for (uint32_t il = 0; il < df->n_layer; il++) {
                const df2_layer *L = &df->layers[il];
                df_disp_gemm_q8(df, L->attn_k, df->buf_g_q8, df->buf_k_in, 256u, 2048u, 32u, 0u, bt, 0u, true);
                df_disp_gemm_q8(df, L->attn_v, df->buf_g_q8, df->buf_v_in, 256u, 2048u, 32u, 0u, bt, 0u, false);
                struct __attribute__((packed)) {
                    void *qi; void *ki; void *vi; void *qnw; void *knw; void *rcs;
                    void *qo; void *kd; void *vd; uint32_t p0, B, mode; float eps;
                } ar = { NULL, df->buf_k_in, df->buf_v_in, NULL, L->attn_k_norm, df->buf_rope_inj,
                         NULL, df->ring_k[il], df->ring_v[il], pos0 + t0, bt, 0u, df->rms_eps };
                hsa_rt_dispatch(df->hsa, df->k_qk_norm_rope, 2u * 128u, bt, 1, 128, 1, 1, 0, &ar, sizeof(ar), true);
            }
        }
    }
    if (pos0 == 0u) df->ctx_len = n_toks;
    else            df->ctx_len += n_toks;
    if (df->ctx_len > DF2_SWA_WIN) df->ctx_len = DF2_SWA_WIN;
}

void dflash2_inject(dflash2_ctx *df, uint32_t pos0, uint32_t n_toks) {
    dflash2_inject_offset(df, 0u, pos0, n_toks);
}

void dflash2_forward_block(dflash2_ctx *df,
                           const float *anchor_embd,
                           const float *mask_embd,
                           uint32_t pos0,
                           uint32_t n_draft,
                           float *out_h_f32,
                           void  *out_h_q8)
{
    uint32_t B = 1u + n_draft;
    if (B > DF2_MAX_BLOCK) B = DF2_MAX_BLOCK;

    /* 1. Populate input block embeddings [anchor, mask x n_draft] & exact RoPE cos/sin on CPU (~3 us) */
    memcpy(df->buf_h, anchor_embd, 2048u * sizeof(float));
    for (uint32_t t = 1u; t < B; t++) {
        memcpy(df->buf_h + (size_t)t * 2048u, mask_embd, 2048u * sizeof(float));
    }
    df_fill_rope_cs(df, df->buf_rope_blk, pos0, B);

    /* 2. Run all 5 DFlash2 layers via sdot4_ss Q8 MXFP4 and fused conv2_res_rms_q8 */
    bool fused_cr = (df->k_conv2_res_rms_q8 >= 0);
    df_disp_rms_q8(df, df->buf_h, df->layers[0].attn_norm, df->buf_x, df->buf_x_q8, B, true);
    for (uint32_t il = 0; il < df->n_layer; il++) {
        const df2_layer *L = &df->layers[il];

        /* Attention sub-block (buf_x & buf_x_q8 already normalized) */
        if (il > 0u && !fused_cr) {
            df_disp_rms_q8(df, df->buf_h, L->attn_norm, df->buf_x, df->buf_x_q8, B, true);
        }
        df_disp_gemm_q8(df, L->attn_conv_proj, df->buf_x_q8, df->buf_dyn, 512u, 2048u, 32u, 0u, B, 0u, true);
        {
            struct __attribute__((packed)) {
                void *hid; void *dyn; void *base; void *oq8; uint32_t B;
            } ac = { df->buf_x, df->buf_dyn, L->attn_conv_base, df->buf_xc_q8, B };
            hsa_rt_dispatch(df->hsa, df->k_conv2_q8, 32u * 32u, B, 1, 32, 1, 1, 0, &ac, sizeof(ac), true);
        }
        df_disp_gemm_q8(df, L->attn_q, df->buf_xc_q8, df->buf_q_in, 2048u, 2048u, 32u, 0u, B, 0u, true);
        df_disp_gemm_q8(df, L->attn_k, df->buf_xc_q8, df->buf_k_in,  256u, 2048u, 32u, 0u, B, 0u, false);
        df_disp_gemm_q8(df, L->attn_v, df->buf_xc_q8, df->buf_v_in,  256u, 2048u, 32u, 0u, B, 0u, false);
        {
            struct __attribute__((packed)) {
                void *qi; void *ki; void *vi; void *qnw; void *knw; void *rcs;
                void *qo; void *kd; void *vd; uint32_t p0, B, mode; float eps;
            } ar = { df->buf_q_in, df->buf_k_in, df->buf_v_in, L->attn_q_norm, L->attn_k_norm, df->buf_rope_blk,
                     df->buf_q_rot, df->buf_blk_k, df->buf_blk_v, pos0, B, 1u, df->rms_eps };
            hsa_rt_dispatch(df->hsa, df->k_qk_norm_rope, 18u * 128u, B, 1, 128, 1, 1, 0, &ar, sizeof(ar), true);
        }
        if (df->k_swa_attn_splitk >= 0 && df->k_swa_attn_reduce_q8 >= 0 && df->ctx_len >= 64u && !getenv("Q4_NO_FAST_ATTN")) {
            uint32_t nsp = (df->ctx_len >= 512u) ? 16u : 8u;
            struct __attribute__((packed)) {
                void *Q; void *rk; void *rv; void *bk; void *bv; void *po; void *pml;
                uint32_t p0, cl, B, nsp;
            } as = { df->buf_q_rot, df->ring_k[il], df->ring_v[il], df->buf_blk_k, df->buf_blk_v,
                     df->buf_attn_po, df->buf_attn_pml, pos0, df->ctx_len, B, nsp };
            hsa_rt_dispatch(df->hsa, df->k_swa_attn_splitk, nsp * 256u, 2u, (B + 7u) >> 3, 256, 1, 1, 0, &as, sizeof(as), true);
            struct __attribute__((packed)) {
                void *po; void *pml; void *Oq8; uint32_t B, nsp;
            } ar2 = { df->buf_attn_po, df->buf_attn_pml, df->buf_attn_q8, B, nsp };
            hsa_rt_dispatch(df->hsa, df->k_swa_attn_reduce_q8, 16u * 64u, B, 1, 64, 1, 1, 0, &ar2, sizeof(ar2), true);
        } else {
            struct __attribute__((packed)) {
                void *Q; void *rk; void *rv; void *bk; void *bv; void *Oq8; uint32_t p0, cl, B;
            } aa = { df->buf_q_rot, df->ring_k[il], df->ring_v[il], df->buf_blk_k, df->buf_blk_v,
                     df->buf_attn_q8, pos0, df->ctx_len, B };
            hsa_rt_dispatch(df->hsa, df->k_swa_attn_q8, 16u * 128u, B, 1, 128, 1, 1, 0, &aa, sizeof(aa), true);
        }
        df_disp_gemm_q8(df, L->attn_output, df->buf_attn_q8, df->buf_x, 2048u, 2048u, 32u, 0u, B, 0u, true);
        if (fused_cr) {
            /* Fused conv2(side=1) + res_add(buf_h -> buf_h2) + ffn_norm + Q8 quant */
            struct __attribute__((packed)) {
                void *h; void *d; void *b; void *ri; void *nw; void *ro; void *no; void *nq; uint32_t B, sk; float eps;
            } ac = { df->buf_x, df->buf_dyn, L->attn_conv_base, df->buf_h, L->ffn_norm,
                     df->buf_h2, df->buf_x, df->buf_x_q8, B, 0u, df->rms_eps };
            /* Note: buf_x is BOTH input and norm_out -> safe ONLY per-t? NO t uses hp=hidden[t-1] Write norm_out to buf_q_in */
            ac.no = df->buf_q_in;
            hsa_rt_dispatch(df->hsa, df->k_conv2_res_rms_q8, B * 256u, 1, 1, 256, 1, 1, 0, &ac, sizeof(ac), true);
        } else {
            struct __attribute__((packed)) {
                void *hid; void *dyn; void *base; void *res; void *out; uint32_t B, side;
            } ac = { df->buf_x, df->buf_dyn, L->attn_conv_base, df->buf_h, df->buf_h2, B, 1u };
            hsa_rt_dispatch(df->hsa, df->k_conv2, 8u * 256u, B, 1, 256, 1, 1, 0, &ac, sizeof(ac), true);
            df_disp_rms_q8(df, df->buf_h2, L->ffn_norm, df->buf_q_in, df->buf_x_q8, B, true);
        }

        /* FFN sub-block (buf_q_in holds ffn_norm(buf_h2), buf_x_q8 holds Q8) */
        df_disp_gemm_q8(df, L->ffn_conv_proj, df->buf_x_q8, df->buf_dyn, 512u, 2048u, 32u, 0u, B, 0u, true);
        {
            struct __attribute__((packed)) {
                void *hid; void *dyn; void *base; void *oq8; uint32_t B;
            } ac = { df->buf_q_in, df->buf_dyn, L->ffn_conv_base, df->buf_xc_q8, B };
            hsa_rt_dispatch(df->hsa, df->k_conv2_q8, 32u * 32u, B, 1, 32, 1, 1, 0, &ac, sizeof(ac), true);
        }
        {
            struct __attribute__((packed)) {
                void *Wg; void *Wu; void *Xq8; void *Oq8; uint32_t N, B;
            } af = { L->ffn_gate, L->ffn_up, df->buf_xc_q8, df->buf_ffn_q8, df->n_ff, B };
            hsa_rt_dispatch(df->hsa, df->k_ffn_gu_silu_q8, (df->n_ff >> 6) * 256u, 1, 1, 256, 1, 1, 0, &af, sizeof(af), true);
        }
        df_disp_gemm_q8(df, L->ffn_down, df->buf_ffn_q8, df->buf_q_in, 2048u, df->n_ff, df->n_ff >> 6, 0u, B, 0u, true);
        if (fused_cr) {
            bool last_l = (il + 1u == df->n_layer);
            void *nw = last_l ? df->output_norm : df->layers[il + 1u].attn_norm;
            void *ro = last_l ? NULL            : df->buf_h;
            void *no = last_l ? out_h_f32       : df->buf_x;
            void *nq = last_l ? out_h_q8        : df->buf_x_q8;
            struct __attribute__((packed)) {
                void *h; void *d; void *b; void *ri; void *nw; void *ro; void *no; void *nq; uint32_t B, sk; float eps;
            } ac = { df->buf_q_in, df->buf_dyn, L->ffn_conv_base, df->buf_h2, nw,
                     ro, no, nq, B, last_l ? 1u : 0u, df->rms_eps };
            hsa_rt_dispatch(df->hsa, df->k_conv2_res_rms_q8, B * 256u, 1, 1, 256, 1, 1, 0, &ac, sizeof(ac), true);
        } else {
            struct __attribute__((packed)) {
                void *hid; void *dyn; void *base; void *res; void *out; uint32_t B, side;
            } ac = { df->buf_q_in, df->buf_dyn, L->ffn_conv_base, df->buf_h2, df->buf_h, B, 1u };
            hsa_rt_dispatch(df->hsa, df->k_conv2, 8u * 256u, B, 1, 256, 1, 1, 0, &ac, sizeof(ac), true);
        }
    }

    /* 3. Final output_norm (already fused on last layer) + selector_hidden gate */
    uint32_t B_lm = B - 1u;
    if (!fused_cr) {
        df_disp_rms_q8(df, df->buf_h + 2048u, df->output_norm, out_h_f32, out_h_q8, B_lm, true);
    }
    df_disp_gemm_q8(df, df->selector_hidden, out_h_q8, df->buf_gate, 256u, 2048u, 32u, 0u, B_lm, 0u, true);
}

/* ---------------- CPU Bigram Selector Walk (~5 us) ---------------- */

static inline float cpu_e8m0_half(uint8_t x) {
    uint32_t bits = (x < 2u) ? (0x00200000u << x) : ((uint32_t)(x - 1u) << 23);
    float f; memcpy(&f, &bits, 4); return f;
}

#if !defined(__AVX2__)
static const float k_fp4_cpu[16] = {
    0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
    0.0f,-1.0f,-2.0f,-3.0f,-4.0f,-6.0f,-8.0f,-12.0f
};
#endif

static inline void dequant_mxfp4_256(const uint8_t *row_136b, float out[256]) {
#if defined(__AVX2__)
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i msk = _mm_set1_epi8(0x0F);
    for (int b = 0; b < 8; b++) {
        const uint8_t *blk = row_136b + b * 17;
        __m256 vsc = _mm256_set1_ps(cpu_e8m0_half(blk[0]));
        __m128i raw = _mm_loadu_si128((const __m128i *)(blk + 1));
        __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, msk));
        __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), msk));
        float *dst = out + b * 32;
        _mm256_storeu_ps(dst +  0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), vsc));
        _mm256_storeu_ps(dst +  8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), vsc));
        _mm256_storeu_ps(dst + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), vsc));
        _mm256_storeu_ps(dst + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), vsc));
    }
#else
    for (int b = 0; b < 8; b++) {
        const uint8_t *blk = row_136b + b * 17;
        float sc = cpu_e8m0_half(blk[0]);
        const uint8_t *qs = blk + 1;
        float *dst = out + b * 32;
        for (int j = 0; j < 16; j++) {
            dst[j]      = k_fp4_cpu[qs[j] & 0x0Fu] * sc;
            dst[j + 16] = k_fp4_cpu[qs[j] >> 4]    * sc;
        }
    }
#endif
}

static inline float dot_mxfp4_256(const uint8_t *row_136b, const float cond[256]) {
#if defined(__AVX2__)
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i msk = _mm_set1_epi8(0x0F);
    __m256 tot = _mm256_setzero_ps();
    for (int b = 0; b < 8; b++) {
        const uint8_t *blk = row_136b + b * 17;
        __m256 vsc = _mm256_set1_ps(cpu_e8m0_half(blk[0]));
        __m128i raw = _mm_loadu_si128((const __m128i *)(blk + 1));
        __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, msk));
        __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), msk));
        const float *x = cond + b * 32;
        __m256 s = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), _mm256_loadu_ps(x + 0));
        s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), _mm256_loadu_ps(x + 8), s);
        s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), _mm256_loadu_ps(x + 16), s);
        s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), _mm256_loadu_ps(x + 24), s);
        tot = _mm256_fmadd_ps(s, vsc, tot);
    }
    __m128 lo128 = _mm256_castps256_ps128(tot);
    __m128 hi128 = _mm256_extractf128_ps(tot, 1);
    __m128 s4 = _mm_add_ps(lo128, hi128);
    __m128 sh = _mm_movehdup_ps(s4);
    __m128 s2 = _mm_add_ps(s4, sh);
    return _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(sh, s2)));
#else
    float acc = 0.0f;
    for (int b = 0; b < 8; b++) {
        const uint8_t *blk = row_136b + b * 17;
        float sc = cpu_e8m0_half(blk[0]);
        const uint8_t *qs = blk + 1;
        const float *x0 = cond + b * 32;
        const float *x1 = x0 + 16;
        float s = 0.0f;
        for (int j = 0; j < 16; j++) {
            s += k_fp4_cpu[qs[j] & 0x0Fu] * x0[j] + k_fp4_cpu[qs[j] >> 4] * x1[j];
        }
        acc += s * sc;
    }
    return acc;
#endif
}

void dflash2_selector_step(const dflash2_ctx *df,
                           uint32_t pos_idx,
                           int32_t  pred_tok,
                           const uint32_t *cand_ids,
                           const float    *cand_logits,
                           uint32_t n_cands,
                           int32_t  out_top_ids[DF2_TOP_K],
                           float    out_top_scores[DF2_TOP_K],
                           uint32_t *out_k)
{
    uint32_t K = df->selector_top_k;
    if (K > DF2_TOP_K) K = DF2_TOP_K;
    if (n_cands < K) K = n_cands;
    if (K == 0u) { if (out_k) *out_k = 0u; return; }

    /* 1. Extract top-K unary candidates by LM head logit */
    int32_t top_id[DF2_TOP_K];
    float   top_u[DF2_TOP_K];
    uint32_t cnt = 0u;
    for (uint32_t i = 0; i < n_cands; i++) {
        int32_t id = (int32_t)cand_ids[i];
        float   v  = cand_logits[i];
        if (cnt < K) {
            uint32_t p = cnt++;
            while (p > 0u && top_u[p - 1u] < v) {
                top_id[p] = top_id[p - 1u]; top_u[p] = top_u[p - 1u]; p--;
            }
            top_id[p] = id; top_u[p] = v;
        } else if (v > top_u[K - 1u]) {
            uint32_t p = K - 1u;
            while (p > 0u && top_u[p - 1u] < v) {
                top_id[p] = top_id[p - 1u]; top_u[p] = top_u[p - 1u]; p--;
            }
            top_id[p] = id; top_u[p] = v;
        }
    }

    /* 2. Build cond[256] = selector_predecessor[pred_tok] * gate[pos_idx] */
    float cond[256];
    uint32_t pt = (pred_tok >= 0 && (uint32_t)pred_tok < df->sel_vocab) ? (uint32_t)pred_tok : 0u;
    dequant_mxfp4_256(df->sel_prev_mxfp4 + (size_t)pt * 136u, cond);
    const float *gate = df->buf_gate + (size_t)pos_idx * 256u;
    for (int r = 0; r < 256; r++) cond[r] *= gate[r];

    /* 3. Score each candidate k = 0..K-1: unary + dot(selector_successor[cand], cond) */
    for (uint32_t k = 0; k < cnt; k++) {
        uint32_t cid = (top_id[k] >= 0 && (uint32_t)top_id[k] < df->sel_vocab) ? (uint32_t)top_id[k] : 0u;
        float pair = dot_mxfp4_256(df->sel_next_mxfp4 + (size_t)cid * 136u, cond);
        out_top_ids[k]    = top_id[k];
        out_top_scores[k] = top_u[k] + pair;
    }
    if (out_k) *out_k = cnt;
}
