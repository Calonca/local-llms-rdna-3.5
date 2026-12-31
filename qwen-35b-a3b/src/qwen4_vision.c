#define _GNU_SOURCE
#include "qwen4_vision.h"
#include "q4f_format.h"

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <immintrin.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define STBI_NO_STDIO
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define Q4V_MAX_LAYERS 32

static double v_now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct {
    const float    *ln1_w;
    const float    *ln1_b;
    const uint16_t *qkv_w;      /* BF16 [3*D, D] */
    const float    *qkv_b;      /* FP32 [3*D] */
    const uint16_t *out_w;      /* BF16 [D, D] */
    const float    *out_b;      /* FP32 [D] */
    const float    *ln2_w;
    const float    *ln2_b;
    const uint16_t *ffn_up_w;   /* BF16 [FF, D] */
    const float    *ffn_up_b;   /* FP32 [FF] */
    const uint16_t *ffn_dn_w;   /* BF16 [D, FF] */
    const float    *ffn_dn_b;   /* FP32 [D] */
} q4v_layer;

struct q4_vision_ctx {
    int            fd;
    const uint8_t *map;
    size_t         map_sz;

    uint32_t       patch_size;   /* 16 */
    uint32_t       merge_size;   /* 2 */
    uint32_t       image_size;   /* 768 -> pos grid = 48x48 */
    uint32_t       pos_grid;     /* 48 */
    uint32_t       n_embd;       /* 1152 */
    uint32_t       n_ff;         /* 4304 */
    uint32_t       n_layers;     /* 27 */
    uint32_t       n_heads;      /* 16 */
    uint32_t       d_head;       /* 72 */
    uint32_t       proj_dim;     /* 2048 */
    float          ln_eps;       /* 1e-6 */
    float          mean[3];
    float          std[3];

    const float    *patch_w0;    /* FP32 [D, 3, 16, 16] */
    const float    *patch_w1;    /* FP32 [D, 3, 16, 16] */
    const float    *patch_b;     /* FP32 [D] */
    const float    *pos_embd;    /* FP32 [48*48, D] */

    q4v_layer       layers[Q4V_MAX_LAYERS];

    const float    *post_ln_w;   /* FP32 [D] */
    const float    *post_ln_b;   /* FP32 [D] */
    const uint16_t *mm0_w;       /* BF16 [4*D, 4*D] */
    const float    *mm0_b;       /* FP32 [4*D] */
    const uint16_t *mm2_w;       /* BF16 [proj_dim, 4*D] */
    const float    *mm2_b;       /* FP32 [proj_dim] */
};

/* ---------------- Minimal GGUF v3 parser ---------------- */

typedef struct {
    const uint8_t *p;
    const uint8_t *end;
} bin_r;

static bool br_u32(bin_r *r, uint32_t *out) {
    if (r->p + 4 > r->end) return false;
    memcpy(out, r->p, 4); r->p += 4; return true;
}
static bool br_u64(bin_r *r, uint64_t *out) {
    if (r->p + 8 > r->end) return false;
    memcpy(out, r->p, 8); r->p += 8; return true;
}
static bool br_f32(bin_r *r, float *out) {
    if (r->p + 4 > r->end) return false;
    memcpy(out, r->p, 4); r->p += 4; return true;
}
static bool br_str(bin_r *r, char *buf, size_t cap) {
    uint64_t len = 0;
    if (!br_u64(r, &len) || r->p + len > r->end) return false;
    size_t cp = (len < cap - 1) ? (size_t)len : (cap - 1);
    if (cp > 0) memcpy(buf, r->p, cp);
    buf[cp] = '\0';
    r->p += len;
    return true;
}
static bool br_skip_val(bin_r *r, uint32_t vt) {
    switch (vt) {
        case 0: case 1: case 7: r->p += 1; return r->p <= r->end;
        case 2: case 3:         r->p += 2; return r->p <= r->end;
        case 4: case 5: case 6: r->p += 4; return r->p <= r->end;
        case 10: case 11: case 12: r->p += 8; return r->p <= r->end;
        case 8: { uint64_t n = 0; if (!br_u64(r, &n) || r->p + n > r->end) return false; r->p += n; return true; }
        case 9: {
            uint32_t at = 0; uint64_t al = 0;
            if (!br_u32(r, &at) || !br_u64(r, &al)) return false;
            for (uint64_t i = 0; i < al; i++) if (!br_skip_val(r, at)) return false;
            return true;
        }
        default: return false;
    }
}

q4_vision_ctx *q4_vision_create(const char *mmproj_gguf_path) {
    if (!mmproj_gguf_path || !mmproj_gguf_path[0]) return NULL;
    int fd = open(mmproj_gguf_path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "[q4-vision] Cannot open %s\n", mmproj_gguf_path);
        return NULL;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 64) { close(fd); return NULL; }
    size_t sz = (size_t)st.st_size;
    void *map = mmap(NULL, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { close(fd); return NULL; }

    q4_vision_ctx *v = calloc(1, sizeof(*v));
    if (!v) { munmap(map, sz); close(fd); return NULL; }
    v->fd = fd; v->map = (const uint8_t *)map; v->map_sz = sz;
    /* Defaults matching Qwen4-35B-A3B mmproj */
    v->patch_size = 16; v->merge_size = 2; v->image_size = 768;
    v->n_embd = 1152; v->n_ff = 4304; v->n_layers = 27;
    v->n_heads = 16; v->proj_dim = 2048; v->ln_eps = 1e-6f;
    v->mean[0] = v->mean[1] = v->mean[2] = 0.5f;
    v->std[0]  = v->std[1]  = v->std[2]  = 0.5f;

    bin_r r = { v->map, v->map + sz };
    if (memcmp(r.p, "GGUF", 4) != 0) { q4_vision_destroy(v); return NULL; }
    r.p += 4;
    uint32_t ver = 0; uint64_t n_tensors = 0, n_kv = 0;
    if (!br_u32(&r, &ver) || !br_u64(&r, &n_tensors) || !br_u64(&r, &n_kv)) {
        q4_vision_destroy(v); return NULL;
    }

    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; i++) {
        char key[256]; uint32_t vt = 0;
        if (!br_str(&r, key, sizeof(key)) || !br_u32(&r, &vt)) { q4_vision_destroy(v); return NULL; }
        if (strcmp(key, "general.alignment") == 0 && vt == 4) { uint32_t a = 32; br_u32(&r, &a); if (a) alignment = a; }
        else if (strcmp(key, "clip.vision.patch_size") == 0 && vt == 4) br_u32(&r, &v->patch_size);
        else if (strcmp(key, "clip.vision.spatial_merge_size") == 0 && vt == 4) br_u32(&r, &v->merge_size);
        else if (strcmp(key, "clip.vision.image_size") == 0 && vt == 4) br_u32(&r, &v->image_size);
        else if (strcmp(key, "clip.vision.embedding_length") == 0 && vt == 4) br_u32(&r, &v->n_embd);
        else if (strcmp(key, "clip.vision.feed_forward_length") == 0 && vt == 4) br_u32(&r, &v->n_ff);
        else if (strcmp(key, "clip.vision.block_count") == 0 && vt == 4) br_u32(&r, &v->n_layers);
        else if (strcmp(key, "clip.vision.attention.head_count") == 0 && vt == 4) br_u32(&r, &v->n_heads);
        else if (strcmp(key, "clip.vision.projection_dim") == 0 && vt == 4) br_u32(&r, &v->proj_dim);
        else if (strcmp(key, "clip.vision.attention.layer_norm_epsilon") == 0 && vt == 6) br_f32(&r, &v->ln_eps);
        else if ((strcmp(key, "clip.vision.image_mean") == 0 || strcmp(key, "clip.vision.image_std") == 0) && vt == 9) {
            uint32_t at = 0; uint64_t al = 0;
            br_u32(&r, &at); br_u64(&r, &al);
            float *dst = (key[18] == 'm') ? v->mean : v->std;
            for (uint64_t j = 0; j < al; j++) {
                float val = 0.5f;
                if (at == 6) br_f32(&r, &val); else br_skip_val(&r, at);
                if (j < 3) dst[j] = val;
            }
        } else {
            if (!br_skip_val(&r, vt)) { q4_vision_destroy(v); return NULL; }
        }
    }
    if (v->n_layers > Q4V_MAX_LAYERS || v->n_heads == 0 || (v->n_embd % v->n_heads) != 0) {
        q4_vision_destroy(v); return NULL;
    }
    v->d_head   = v->n_embd / v->n_heads;
    v->pos_grid = v->image_size / v->patch_size;

    typedef struct { char name[128]; uint32_t type; uint64_t off; } tinfo;
    tinfo *tis = calloc((size_t)n_tensors, sizeof(*tis));
    if (!tis) { q4_vision_destroy(v); return NULL; }
    for (uint64_t i = 0; i < n_tensors; i++) {
        uint32_t nd = 0;
        if (!br_str(&r, tis[i].name, sizeof(tis[i].name)) || !br_u32(&r, &nd)) {
            free(tis); q4_vision_destroy(v); return NULL;
        }
        for (uint32_t d = 0; d < nd; d++) { uint64_t dm; br_u64(&r, &dm); }
        br_u32(&r, &tis[i].type);
        br_u64(&r, &tis[i].off);
    }

    size_t hdr_bytes = (size_t)(r.p - v->map);
    size_t data_off  = (hdr_bytes + (size_t)alignment - 1u) & ~((size_t)alignment - 1u);
    const uint8_t *base = v->map + data_off;

    for (uint64_t i = 0; i < n_tensors; i++) {
        const char *nm = tis[i].name;
        const void *ptr = base + tis[i].off;
        const size_t len = strlen(nm);
        const bool mat = len > 7 && strcmp(nm + len - 7, ".weight") == 0 &&
                         (strncmp(nm, "mm.", 3) == 0 || strstr(nm, ".attn_") || strstr(nm, ".ffn_"));
        const uint32_t want = mat ? 30u : 0u; /* the large matrices in BF16, the rest in F32 */
        if (tis[i].type != want) {
            fprintf(stderr, "[q4-vision] %s in %s is %s (ggml type %u), but the engine reads only %s there\n",
                    nm, mmproj_gguf_path, ggml_type_name(tis[i].type), tis[i].type, ggml_type_name(want));
            free(tis); q4_vision_destroy(v); return NULL;
        }
        if      (strcmp(nm, "v.patch_embd.weight")   == 0) v->patch_w0  = (const float *)ptr;
        else if (strcmp(nm, "v.patch_embd.weight.1") == 0) v->patch_w1  = (const float *)ptr;
        else if (strcmp(nm, "v.patch_embd.bias")     == 0) v->patch_b   = (const float *)ptr;
        else if (strcmp(nm, "v.position_embd.weight")== 0) v->pos_embd  = (const float *)ptr;
        else if (strcmp(nm, "v.post_ln.weight")      == 0) v->post_ln_w = (const float *)ptr;
        else if (strcmp(nm, "v.post_ln.bias")        == 0) v->post_ln_b = (const float *)ptr;
        else if (strcmp(nm, "mm.0.weight")           == 0) v->mm0_w     = (const uint16_t *)ptr;
        else if (strcmp(nm, "mm.0.bias")             == 0) v->mm0_b     = (const float *)ptr;
        else if (strcmp(nm, "mm.2.weight")           == 0) v->mm2_w     = (const uint16_t *)ptr;
        else if (strcmp(nm, "mm.2.bias")             == 0) v->mm2_b     = (const float *)ptr;
        else if (strncmp(nm, "v.blk.", 6) == 0) {
            int il = atoi(nm + 6);
            const char *dot = strchr(nm + 6, '.');
            if (il >= 0 && il < (int)v->n_layers && dot) {
                const char *sub = dot + 1;
                q4v_layer *L = &v->layers[il];
                if      (strcmp(sub, "ln1.weight")      == 0) L->ln1_w    = (const float *)ptr;
                else if (strcmp(sub, "ln1.bias")        == 0) L->ln1_b    = (const float *)ptr;
                else if (strcmp(sub, "attn_qkv.weight") == 0) L->qkv_w    = (const uint16_t *)ptr;
                else if (strcmp(sub, "attn_qkv.bias")   == 0) L->qkv_b    = (const float *)ptr;
                else if (strcmp(sub, "attn_out.weight") == 0) L->out_w    = (const uint16_t *)ptr;
                else if (strcmp(sub, "attn_out.bias")   == 0) L->out_b    = (const float *)ptr;
                else if (strcmp(sub, "ln2.weight")      == 0) L->ln2_w    = (const float *)ptr;
                else if (strcmp(sub, "ln2.bias")        == 0) L->ln2_b    = (const float *)ptr;
                else if (strcmp(sub, "ffn_up.weight")   == 0) L->ffn_up_w = (const uint16_t *)ptr;
                else if (strcmp(sub, "ffn_up.bias")     == 0) L->ffn_up_b = (const float *)ptr;
                else if (strcmp(sub, "ffn_down.weight") == 0) L->ffn_dn_w = (const uint16_t *)ptr;
                else if (strcmp(sub, "ffn_down.bias")   == 0) L->ffn_dn_b = (const float *)ptr;
            }
        }
    }
    free(tis);

    if (!v->patch_w0 || !v->patch_w1 || !v->patch_b || !v->pos_embd ||
        !v->post_ln_w || !v->mm0_w || !v->mm2_w || !v->layers[0].qkv_w || !v->layers[v->n_layers - 1].ffn_dn_w) {
        fprintf(stderr, "[q4-vision] Incomplete mmproj tensors in %s\n", mmproj_gguf_path);
        q4_vision_destroy(v);
        return NULL;
    }

    /* Keep pages evicted until first image arrives */
    madvise((void *)v->map, v->map_sz, MADV_DONTNEED);
    fprintf(stderr, "[q4-vision] Indexed mmproj (%uL, d=%u, ff=%u, heads=%u, patch=%u, merge=%u -> proj=%u, lazy mmap %.1f MiB)\n",
            v->n_layers, v->n_embd, v->n_ff, v->n_heads, v->patch_size, v->merge_size, v->proj_dim,
            (double)v->map_sz / (1024.0 * 1024.0));
    return v;
}

void q4_vision_destroy(q4_vision_ctx *v) {
    if (!v) return;
    if (v->map) munmap((void *)v->map, v->map_sz);
    if (v->fd >= 0) close(v->fd);
    free(v);
}

void q4_vision_out_free(q4_vision_out *out) {
    if (!out) return;
    free(out->embd);
    memset(out, 0, sizeof(*out));
}

/* ---------------- Image smart-resize + bicubic resampler ---------------- */

static void smart_resize(int h, int w, int factor, int min_pixels, int max_pixels, int *out_h, int *out_w) {
    if (h < factor) h = factor;
    if (w < factor) w = factor;
    double aspect = (double)(h > w ? h : w) / (double)(h < w ? h : w);
    if (aspect > 200.0) {
        if (h > w) h = w * 200; else w = h * 200;
    }
    int h_bar = ((int)llround((double)h / factor)) * factor;
    int w_bar = ((int)llround((double)w / factor)) * factor;
    if (h_bar < factor) h_bar = factor;
    if (w_bar < factor) w_bar = factor;
    if ((int64_t)h_bar * w_bar > max_pixels) {
        double beta = sqrt(((double)h * (double)w) / (double)max_pixels);
        h_bar = ((int)floor((double)h / beta / factor)) * factor;
        w_bar = ((int)floor((double)w / beta / factor)) * factor;
        if (h_bar < factor) h_bar = factor;
        if (w_bar < factor) w_bar = factor;
    } else if ((int64_t)h_bar * w_bar < min_pixels) {
        double beta = sqrt((double)min_pixels / ((double)h * (double)w));
        h_bar = ((int)ceil((double)h * beta / factor)) * factor;
        w_bar = ((int)ceil((double)w * beta / factor)) * factor;
    }
    *out_h = h_bar;
    *out_w = w_bar;
}

/* Pillow-compatible separable bicubic filter (a = -0.5, scale-aware support for clean downsampling) */
static inline float bicubic_kernel(float x) {
    x = fabsf(x);
    if (x < 1.0f) return ((1.5f * x - 2.5f) * x) * x + 1.0f;
    if (x < 2.0f) return ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f;
    return 0.0f;
}

static void resize_rgb_bicubic_norm(const uint8_t *src, int sw, int sh,
                                    float *dst_planar, int dw, int dh,
                                    const float mean[3], const float std[3])
{
    /* Pass 1: horizontal -> tmp[sh, dw, 3] */
    float *tmp = malloc((size_t)sh * (size_t)dw * 3u * sizeof(float));
    float scale_x = (float)sw / (float)dw;
    float filt_x  = (scale_x > 1.0f) ? scale_x : 1.0f;
    float supp_x  = 2.0f * filt_x;

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < sh; y++) {
        const uint8_t *srow = src + (size_t)y * (size_t)sw * 3u;
        float *trow = tmp + (size_t)y * (size_t)dw * 3u;
        for (int dx = 0; dx < dw; dx++) {
            float center = ((float)dx + 0.5f) * scale_x;
            int xmin = (int)floorf(center - supp_x);
            int xmax = (int)ceilf(center + supp_x);
            if (xmin < 0) xmin = 0;
            if (xmax > sw) xmax = sw;
            float r = 0.0f, g = 0.0f, b = 0.0f, wsum = 0.0f;
            for (int sx = xmin; sx < xmax; sx++) {
                float w = bicubic_kernel(((float)sx + 0.5f - center) / filt_x);
                r += w * (float)srow[sx * 3 + 0];
                g += w * (float)srow[sx * 3 + 1];
                b += w * (float)srow[sx * 3 + 2];
                wsum += w;
            }
            float inv = (wsum != 0.0f) ? (1.0f / wsum) : 0.0f;
            trow[dx * 3 + 0] = r * inv;
            trow[dx * 3 + 1] = g * inv;
            trow[dx * 3 + 2] = b * inv;
        }
    }

    /* Pass 2: vertical -> planar RGB [3, dh, dw], normalized to (pix/255 - mean) / std */
    float scale_y = (float)sh / (float)dh;
    float filt_y  = (scale_y > 1.0f) ? scale_y : 1.0f;
    float supp_y  = 2.0f * filt_y;
    size_t plane  = (size_t)dw * (size_t)dh;
    float inv_std[3] = { 1.0f / (255.0f * std[0]), 1.0f / (255.0f * std[1]), 1.0f / (255.0f * std[2]) };
    float off_m[3]   = { mean[0] / std[0], mean[1] / std[1], mean[2] / std[2] };

    #pragma omp parallel for schedule(static)
    for (int dy = 0; dy < dh; dy++) {
        float center = ((float)dy + 0.5f) * scale_y;
        int ymin = (int)floorf(center - supp_y);
        int ymax = (int)ceilf(center + supp_y);
        if (ymin < 0) ymin = 0;
        if (ymax > sh) ymax = sh;
        for (int dx = 0; dx < dw; dx++) {
            float r = 0.0f, g = 0.0f, b = 0.0f, wsum = 0.0f;
            for (int sy = ymin; sy < ymax; sy++) {
                float w = bicubic_kernel(((float)sy + 0.5f - center) / filt_y);
                const float *p = tmp + ((size_t)sy * (size_t)dw + (size_t)dx) * 3u;
                r += w * p[0]; g += w * p[1]; b += w * p[2];
                wsum += w;
            }
            float inv = (wsum != 0.0f) ? (1.0f / wsum) : 0.0f;
            float vr = r * inv; if (vr < 0.0f) vr = 0.0f; else if (vr > 255.0f) vr = 255.0f;
            float vg = g * inv; if (vg < 0.0f) vg = 0.0f; else if (vg > 255.0f) vg = 255.0f;
            float vb = b * inv; if (vb < 0.0f) vb = 0.0f; else if (vb > 255.0f) vb = 255.0f;
            size_t idx = (size_t)dy * (size_t)dw + (size_t)dx;
            dst_planar[0u * plane + idx] = vr * inv_std[0] - off_m[0];
            dst_planar[1u * plane + idx] = vg * inv_std[1] - off_m[1];
            dst_planar[2u * plane + idx] = vb * inv_std[2] - off_m[2];
        }
    }
    free(tmp);
}

/* ---------------- SIMD math kernels (AVX-512 BF16 native on Zen 5) ---------------- */

static inline uint16_t f32_to_bf16_scalar(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static inline float bf16_to_f32_scalar(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f; memcpy(&f, &u, 4);
    return f;
}

static void f32_to_bf16_buf(const float *src, uint16_t *dst, size_t n) {
#if defined(__AVX512BF16__) && defined(__AVX512F__)
    size_t i = 0;
    for (; i + 32u <= n; i += 32u) {
        __m512 a = _mm512_loadu_ps(src + i);
        __m512 b = _mm512_loadu_ps(src + i + 16u);
        __m512bh bh = _mm512_cvtne2ps_pbh(b, a);
        _mm512_storeu_si512((__m512i *)(dst + i), (__m512i)bh);
    }
    for (; i < n; i++) dst[i] = f32_to_bf16_scalar(src[i]);
#else
    for (size_t i = 0; i < n; i++) dst[i] = f32_to_bf16_scalar(src[i]);
#endif
}

/* Register-blocked 4x4 BF16 GEMM: Y[M, N] = X_f32[M, K] @ W_bf16[N, K]^T + bias[N] */
static void bf16_gemm_nt(const float *X_f32, const uint16_t *W_bf16, const float *bias,
                         float *Y, uint16_t *X_bf16_scratch,
                         uint32_t M, uint32_t N, uint32_t K)
{
    #pragma omp parallel for schedule(static)
    for (uint32_t m = 0; m < M; m++) {
        f32_to_bf16_buf(X_f32 + (size_t)m * K, X_bf16_scratch + (size_t)m * K, K);
    }

#if defined(__AVX512BF16__) && defined(__AVX512F__)
    const uint32_t n_tiles = (N + 3u) >> 2;
    const uint32_t m_tiles = (M + 3u) >> 2;

    /* Parallelize over N tiles (outer) so each thread keeps W[n0..n0+3] hot in L1 across all M rows */
    #pragma omp parallel for schedule(static)
    for (uint32_t nt = 0; nt < n_tiles; nt++) {
        uint32_t n0 = nt * 4u;
        uint32_t nn = (N - n0 < 4u) ? (N - n0) : 4u;
        for (uint32_t mt = 0; mt < m_tiles; mt++) {
            uint32_t m0 = mt * 4u;
            uint32_t mn = (M - m0 < 4u) ? (M - m0) : 4u;

        if (mn == 4u && nn == 4u) {
            const uint16_t *x0 = X_bf16_scratch + (size_t)(m0 + 0u) * K;
            const uint16_t *x1 = X_bf16_scratch + (size_t)(m0 + 1u) * K;
            const uint16_t *x2 = X_bf16_scratch + (size_t)(m0 + 2u) * K;
            const uint16_t *x3 = X_bf16_scratch + (size_t)(m0 + 3u) * K;
            const uint16_t *w0 = W_bf16 + (size_t)(n0 + 0u) * K;
            const uint16_t *w1 = W_bf16 + (size_t)(n0 + 1u) * K;
            const uint16_t *w2 = W_bf16 + (size_t)(n0 + 2u) * K;
            const uint16_t *w3 = W_bf16 + (size_t)(n0 + 3u) * K;

            __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps(), c02 = _mm512_setzero_ps(), c03 = _mm512_setzero_ps();
            __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps(), c12 = _mm512_setzero_ps(), c13 = _mm512_setzero_ps();
            __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps(), c22 = _mm512_setzero_ps(), c23 = _mm512_setzero_ps();
            __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps(), c32 = _mm512_setzero_ps(), c33 = _mm512_setzero_ps();

            uint32_t k = 0;
            for (; k + 32u <= K; k += 32u) {
                __m512bh vx0 = (__m512bh)_mm512_loadu_si512((const __m512i *)(x0 + k));
                __m512bh vx1 = (__m512bh)_mm512_loadu_si512((const __m512i *)(x1 + k));
                __m512bh vx2 = (__m512bh)_mm512_loadu_si512((const __m512i *)(x2 + k));
                __m512bh vx3 = (__m512bh)_mm512_loadu_si512((const __m512i *)(x3 + k));
                __m512bh vw0 = (__m512bh)_mm512_loadu_si512((const __m512i *)(w0 + k));
                c00 = _mm512_dpbf16_ps(c00, vx0, vw0); c10 = _mm512_dpbf16_ps(c10, vx1, vw0);
                c20 = _mm512_dpbf16_ps(c20, vx2, vw0); c30 = _mm512_dpbf16_ps(c30, vx3, vw0);
                __m512bh vw1 = (__m512bh)_mm512_loadu_si512((const __m512i *)(w1 + k));
                c01 = _mm512_dpbf16_ps(c01, vx0, vw1); c11 = _mm512_dpbf16_ps(c11, vx1, vw1);
                c21 = _mm512_dpbf16_ps(c21, vx2, vw1); c31 = _mm512_dpbf16_ps(c31, vx3, vw1);
                __m512bh vw2 = (__m512bh)_mm512_loadu_si512((const __m512i *)(w2 + k));
                c02 = _mm512_dpbf16_ps(c02, vx0, vw2); c12 = _mm512_dpbf16_ps(c12, vx1, vw2);
                c22 = _mm512_dpbf16_ps(c22, vx2, vw2); c32 = _mm512_dpbf16_ps(c32, vx3, vw2);
                __m512bh vw3 = (__m512bh)_mm512_loadu_si512((const __m512i *)(w3 + k));
                c03 = _mm512_dpbf16_ps(c03, vx0, vw3); c13 = _mm512_dpbf16_ps(c13, vx1, vw3);
                c23 = _mm512_dpbf16_ps(c23, vx2, vw3); c33 = _mm512_dpbf16_ps(c33, vx3, vw3);
            }
            float s[4][4] = {
                { _mm512_reduce_add_ps(c00), _mm512_reduce_add_ps(c01), _mm512_reduce_add_ps(c02), _mm512_reduce_add_ps(c03) },
                { _mm512_reduce_add_ps(c10), _mm512_reduce_add_ps(c11), _mm512_reduce_add_ps(c12), _mm512_reduce_add_ps(c13) },
                { _mm512_reduce_add_ps(c20), _mm512_reduce_add_ps(c21), _mm512_reduce_add_ps(c22), _mm512_reduce_add_ps(c23) },
                { _mm512_reduce_add_ps(c30), _mm512_reduce_add_ps(c31), _mm512_reduce_add_ps(c32), _mm512_reduce_add_ps(c33) },
            };
            if (k < K) {
                const uint16_t *xs[4] = { x0, x1, x2, x3 };
                const uint16_t *ws[4] = { w0, w1, w2, w3 };
                for (uint32_t r = 0; r < 4u; r++)
                    for (uint32_t c = 0; c < 4u; c++)
                        for (uint32_t kk = k; kk < K; kk++)
                            s[r][c] += bf16_to_f32_scalar(xs[r][kk]) * bf16_to_f32_scalar(ws[c][kk]);
            }
            for (uint32_t r = 0; r < 4u; r++) {
                float *yr = Y + (size_t)(m0 + r) * N + n0;
                for (uint32_t c = 0; c < 4u; c++) {
                    yr[c] = s[r][c] + (bias ? bias[n0 + c] : 0.0f);
                }
            }
        } else {
            for (uint32_t r = 0; r < mn; r++) {
                const uint16_t *xr = X_bf16_scratch + (size_t)(m0 + r) * K;
                for (uint32_t c = 0; c < nn; c++) {
                    const uint16_t *wc = W_bf16 + (size_t)(n0 + c) * K;
                    __m512 acc = _mm512_setzero_ps();
                    uint32_t k = 0;
                    for (; k + 32u <= K; k += 32u) {
                        acc = _mm512_dpbf16_ps(acc,
                            (__m512bh)_mm512_loadu_si512((const __m512i *)(xr + k)),
                            (__m512bh)_mm512_loadu_si512((const __m512i *)(wc + k)));
                    }
                    float sum = _mm512_reduce_add_ps(acc);
                    for (; k < K; k++) sum += bf16_to_f32_scalar(xr[k]) * bf16_to_f32_scalar(wc[k]);
                    Y[(size_t)(m0 + r) * N + (n0 + c)] = sum + (bias ? bias[n0 + c] : 0.0f);
                }
            }
        }
        }
    }
#else
    #pragma omp parallel for collapse(2) schedule(static)
    for (uint32_t m = 0; m < M; m++) {
        for (uint32_t n = 0; n < N; n++) {
            const float *xr = X_f32 + (size_t)m * K;
            const uint16_t *wn = W_bf16 + (size_t)n * K;
            float sum = bias ? bias[n] : 0.0f;
            for (uint32_t k = 0; k < K; k++) sum += xr[k] * bf16_to_f32_scalar(wn[k]);
            Y[(size_t)m * N + n] = sum;
        }
    }
#endif
}

static void layer_norm_rows(const float *x, const float *w, const float *b,
                            float *y, uint32_t M, uint32_t D, float eps)
{
    #pragma omp parallel for schedule(static)
    for (uint32_t m = 0; m < M; m++) {
        const float *xr = x + (size_t)m * D;
        float *yr = y + (size_t)m * D;
        float sum = 0.0f;
        for (uint32_t i = 0; i < D; i++) sum += xr[i];
        float mean = sum / (float)D;
        float var = 0.0f;
        for (uint32_t i = 0; i < D; i++) { float d = xr[i] - mean; var += d * d; }
        float inv = 1.0f / sqrtf(var / (float)D + eps);
        for (uint32_t i = 0; i < D; i++) {
            yr[i] = (xr[i] - mean) * inv * w[i] + b[i];
        }
    }
}

static void gelu_inplace(float *x, size_t n) {
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i++) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
    }
}

static void add_inplace(float *dst, const float *src, size_t n) {
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i++) dst[i] += src[i];
}

/* ---------------- Full Qwen4 ViT + qwen3vl_merger encode ---------------- */

bool q4_vision_encode_bytes(q4_vision_ctx *v, const uint8_t *img_bytes, size_t len, q4_vision_out *out) {
    if (!v || !img_bytes || len == 0 || !out) return false;
    memset(out, 0, sizeof(*out));
    double t0 = v_now_s();

    int sw = 0, sh = 0, ch = 0;
    stbi_uc *rgb = stbi_load_from_memory(img_bytes, (int)len, &sw, &sh, &ch, 3);
    if (!rgb || sw <= 0 || sh <= 0) {
        fprintf(stderr, "[q4-vision] stbi_load_from_memory failed (%zu bytes)\n", len);
        return false;
    }

    int factor = (int)(v->patch_size * v->merge_size); /* 32 */
    int max_pixels = 768 * 768; /* 576 visual tokens default; crisp for UI screenshots & fast on CPU */
    const char *env_mp = getenv("Q4_VISION_MAX_PIXELS");
    if (env_mp && atoi(env_mp) >= 65536) max_pixels = atoi(env_mp);
    int dh = 0, dw = 0;
    smart_resize(sh, sw, factor, 64 * 64, max_pixels, &dh, &dw);

    uint32_t ny = (uint32_t)dh / v->patch_size;
    uint32_t nx = (uint32_t)dw / v->patch_size;
    uint32_t gh = ny / v->merge_size;
    uint32_t gw = nx / v->merge_size;
    uint32_t n_patches = ny * nx;
    uint32_t n_merged  = gh * gw;
    uint32_t D         = v->n_embd;
    uint32_t FF        = v->n_ff;
    uint32_t H         = v->n_heads;
    uint32_t DH        = v->d_head;

    /* 1. Bicubic resize + RGB normalization */
    float *planar = malloc(3u * (size_t)dw * (size_t)dh * sizeof(float));
    resize_rgb_bicubic_norm(rgb, sw, sh, planar, dw, dh, v->mean, v->std);
    stbi_image_free(rgb);

    /* 2. Patch embedding (sum of temporal W0 + W1 for static image) + bilinear pos_embd in 2x2 block order */
    float *hidden = malloc((size_t)n_patches * D * sizeof(float));
    uint32_t *pos_y = malloc((size_t)n_patches * sizeof(uint32_t));
    uint32_t *pos_x = malloc((size_t)n_patches * sizeof(uint32_t));
    uint32_t ps = v->patch_size;
    uint32_t pdim = 3u * ps * ps; /* 768 */

    /* Extract patches in 2x2 spatial-merge block order: [n_patches, 768] */
    float *patches = malloc((size_t)n_patches * pdim * sizeof(float));
    size_t plane = (size_t)dw * (size_t)dh;
    uint32_t idx = 0;
    for (uint32_t ty = 0; ty < gh; ty++) {
        for (uint32_t tx = 0; tx < gw; tx++) {
            for (uint32_t dy = 0; dy < v->merge_size; dy++) {
                for (uint32_t dx = 0; dx < v->merge_size; dx++) {
                    uint32_t py_b = ty * v->merge_size + dy;
                    uint32_t px_b = tx * v->merge_size + dx;
                    pos_y[idx] = py_b;
                    pos_x[idx] = px_b;
                    float *dst = patches + (size_t)idx * pdim;
                    for (uint32_t c = 0; c < 3u; c++) {
                        for (uint32_t r = 0; r < ps; r++) {
                            const float *srow = planar + c * plane + (size_t)(py_b * ps + r) * (size_t)dw + px_b * ps;
                            memcpy(dst + (c * ps + r) * ps, srow, ps * sizeof(float));
                        }
                    }
                    idx++;
                }
            }
        }
    }
    free(planar);

    /* Combined static-image patch weights (W0 + W1) -> hidden[n_patches, D] + bias + bilinear pos_embd */
    float *w_sum = malloc((size_t)D * pdim * sizeof(float));
    for (size_t i = 0; i < (size_t)D * pdim; i++) w_sum[i] = v->patch_w0[i] + v->patch_w1[i];

    uint32_t pg = v->pos_grid; /* 48 */
    #pragma omp parallel for schedule(static)
    for (uint32_t p = 0; p < n_patches; p++) {
        const float *xp = patches + (size_t)p * pdim;
        float *hp = hidden + (size_t)p * D;
        /* Bilinear align_corners interpolation of v.position_embd [pg, pg, D] */
        float fy = (ny > 1u) ? ((float)pos_y[p] * (float)(pg - 1u) / (float)(ny - 1u)) : 0.0f;
        float fx = (nx > 1u) ? ((float)pos_x[p] * (float)(pg - 1u) / (float)(nx - 1u)) : 0.0f;
        uint32_t y0 = (uint32_t)fy, y1 = (y0 + 1u < pg) ? (y0 + 1u) : (pg - 1u);
        uint32_t x0 = (uint32_t)fx, x1 = (x0 + 1u < pg) ? (x0 + 1u) : (pg - 1u);
        float wy = fy - (float)y0, wx = fx - (float)x0;
        float w00 = (1.0f - wy) * (1.0f - wx), w01 = (1.0f - wy) * wx;
        float w10 = wy * (1.0f - wx),          w11 = wy * wx;
        const float *pe00 = v->pos_embd + (size_t)(y0 * pg + x0) * D;
        const float *pe01 = v->pos_embd + (size_t)(y0 * pg + x1) * D;
        const float *pe10 = v->pos_embd + (size_t)(y1 * pg + x0) * D;
        const float *pe11 = v->pos_embd + (size_t)(y1 * pg + x1) * D;
        for (uint32_t d = 0; d < D; d++) {
            const float *wd = w_sum + (size_t)d * pdim;
            float acc = v->patch_b[d] + w00 * pe00[d] + w01 * pe01[d] + w10 * pe10[d] + w11 * pe11[d];
            for (uint32_t k = 0; k < pdim; k++) acc += xp[k] * wd[k];
            hp[d] = acc;
        }
    }
    free(w_sum);
    free(patches);

    /* 3. Precompute exact GGML_ROPE_TYPE_VISION 2D RoPE cos/sin tables (half-split d_head=72 -> 18y + 18x pairs) */
    uint32_t q_rot = DH / 4u; /* 18 */
    uint32_t half_dh = DH / 2u; /* 36 */
    float *cos_tbl = malloc((size_t)n_patches * half_dh * sizeof(float));
    float *sin_tbl = malloc((size_t)n_patches * half_dh * sizeof(float));
    float inv_freq[32];
    for (uint32_t i = 0; i < q_rot; i++) {
        inv_freq[i] = powf(10000.0f, -2.0f * (float)i / (float)half_dh);
    }
    for (uint32_t p = 0; p < n_patches; p++) {
        float *ct = cos_tbl + (size_t)p * half_dh;
        float *st = sin_tbl + (size_t)p * half_dh;
        float py = (float)pos_y[p], px = (float)pos_x[p];
        for (uint32_t i = 0; i < q_rot; i++) {
            float ay = py * inv_freq[i];
            float ax = px * inv_freq[i];
            ct[i]         = cosf(ay); st[i]         = sinf(ay);
            ct[q_rot + i] = cosf(ax); st[q_rot + i] = sinf(ax);
        }
    }
    free(pos_y);
    free(pos_x);

    /* 4. Scratch buffers for 27 ViT layers */
    size_t max_k = (FF > D * 4u) ? FF : (D * 4u);
    float    *buf_ln   = malloc((size_t)n_patches * D * sizeof(float));
    float    *buf_qkv  = malloc((size_t)n_patches * (3u * D) * sizeof(float));
    float    *buf_attn = malloc((size_t)n_patches * D * sizeof(float));
    float    *buf_ff   = malloc((size_t)n_patches * FF * sizeof(float));
    uint16_t *buf_xbf  = malloc((size_t)n_patches * max_k * sizeof(uint16_t));
    /* Head-major Q, K, V [H, n_patches, DH] for L1-friendly attention */
    float    *Q_hm     = malloc((size_t)H * n_patches * DH * sizeof(float));
    float    *K_hm     = malloc((size_t)H * n_patches * DH * sizeof(float));
    float    *V_hm     = malloc((size_t)H * n_patches * DH * sizeof(float));

    const float attn_scale = 1.0f / sqrtf((float)DH);

    for (uint32_t il = 0; il < v->n_layers; il++) {
        const q4v_layer *L = &v->layers[il];

        /* LN1 + QKV */
        layer_norm_rows(hidden, L->ln1_w, L->ln1_b, buf_ln, n_patches, D, v->ln_eps);
        bf16_gemm_nt(buf_ln, L->qkv_w, L->qkv_b, buf_qkv, buf_xbf, n_patches, 3u * D, D);

        /* Pack Q, K, V into head-major [H, n_patches, DH] + apply exact 2D Vision RoPE on Q, K */
        #pragma omp parallel for collapse(2) schedule(static)
        for (uint32_t h = 0; h < H; h++) {
            for (uint32_t p = 0; p < n_patches; p++) {
                const float *qsrc = buf_qkv + (size_t)p * (3u * D) + 0u * D + h * DH;
                const float *ksrc = buf_qkv + (size_t)p * (3u * D) + 1u * D + h * DH;
                const float *vsrc = buf_qkv + (size_t)p * (3u * D) + 2u * D + h * DH;
                const float *ct   = cos_tbl + (size_t)p * half_dh;
                const float *st   = sin_tbl + (size_t)p * half_dh;
                float *qdst = Q_hm + ((size_t)h * n_patches + p) * DH;
                float *kdst = K_hm + ((size_t)h * n_patches + p) * DH;
                float *vdst = V_hm + ((size_t)h * n_patches + p) * DH;
                for (uint32_t i = 0; i < half_dh; i++) {
                    float c = ct[i], s = st[i];
                    float q0 = qsrc[i], q1 = qsrc[i + half_dh];
                    qdst[i]           = q0 * c - q1 * s;
                    qdst[i + half_dh] = q0 * s + q1 * c;
                    float k0 = ksrc[i], k1 = ksrc[i + half_dh];
                    kdst[i]           = k0 * c - k1 * s;
                    kdst[i + half_dh] = k0 * s + k1 * c;
                }
                memcpy(vdst, vsrc, DH * sizeof(float));
            }
        }

        /* Full bidirectional multi-head self-attention -> buf_attn[n_patches, D] */
        #pragma omp parallel for collapse(2) schedule(static)
        for (uint32_t h = 0; h < H; h++) {
            for (uint32_t q = 0; q < n_patches; q++) {
                const float *qp = Q_hm + ((size_t)h * n_patches + q) * DH;
                const float *kh = K_hm + (size_t)h * n_patches * DH;
                const float *vh = V_hm + (size_t)h * n_patches * DH;
                float *odst     = buf_attn + (size_t)q * D + h * DH;

                /* Online softmax over all n_patches keys (zero heap alloc) */
                float o[96]; /* DH == 72 <= 96 */
                memset(o, 0, DH * sizeof(float));
                float m = -1e30f, l = 0.0f;
                for (uint32_t k = 0; k < n_patches; k++) {
                    const float *kp = kh + (size_t)k * DH;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < DH; d++) dot += qp[d] * kp[d];
                    float sc = dot * attn_scale;
                    const float *vp = vh + (size_t)k * DH;
                    if (sc > m) {
                        float alpha = (l > 0.0f) ? expf(m - sc) : 0.0f;
                        for (uint32_t d = 0; d < DH; d++) o[d] = o[d] * alpha + vp[d];
                        l = l * alpha + 1.0f;
                        m = sc;
                    } else {
                        float w = expf(sc - m);
                        for (uint32_t d = 0; d < DH; d++) o[d] += vp[d] * w;
                        l += w;
                    }
                }
                float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
                for (uint32_t d = 0; d < DH; d++) odst[d] = o[d] * inv_l;
            }
        }

        /* Out projection + residual */
        bf16_gemm_nt(buf_attn, L->out_w, L->out_b, buf_ln, buf_xbf, n_patches, D, D);
        add_inplace(hidden, buf_ln, (size_t)n_patches * D);

        /* LN2 + FFN (GELU) + residual */
        layer_norm_rows(hidden, L->ln2_w, L->ln2_b, buf_ln, n_patches, D, v->ln_eps);
        bf16_gemm_nt(buf_ln, L->ffn_up_w, L->ffn_up_b, buf_ff, buf_xbf, n_patches, FF, D);
        gelu_inplace(buf_ff, (size_t)n_patches * FF);
        bf16_gemm_nt(buf_ff, L->ffn_dn_w, L->ffn_dn_b, buf_ln, buf_xbf, n_patches, D, FF);
        add_inplace(hidden, buf_ln, (size_t)n_patches * D);
    }

    free(Q_hm); free(K_hm); free(V_hm);
    free(cos_tbl); free(sin_tbl);
    free(buf_qkv); free(buf_attn); free(buf_ff);

    /* 5. Post-LN [n_patches, 1152] -> already 2x2-merged [n_merged, 4608] -> mm.0 -> GELU -> mm.2 [n_merged, 2048] */
    layer_norm_rows(hidden, v->post_ln_w, v->post_ln_b, buf_ln, n_patches, D, v->ln_eps);
    free(hidden);

    uint32_t dm = 4u * D; /* 4608 */
    float *mm_mid = malloc((size_t)n_merged * dm * sizeof(float));
    float *embd   = malloc((size_t)n_merged * v->proj_dim * sizeof(float));
    bf16_gemm_nt(buf_ln, v->mm0_w, v->mm0_b, mm_mid, buf_xbf, n_merged, dm, dm);
    gelu_inplace(mm_mid, (size_t)n_merged * dm);
    bf16_gemm_nt(mm_mid, v->mm2_w, v->mm2_b, embd, buf_xbf, n_merged, v->proj_dim, dm);

    free(buf_ln);
    free(mm_mid);
    free(buf_xbf);

    /* Release BF16 mmproj pages back to Linux immediately so decode keeps RAM headroom */
    madvise((void *)v->map, v->map_sz, MADV_DONTNEED);

    out->embd     = embd;
    out->n_tokens = n_merged;
    out->grid_h   = gh;
    out->grid_w   = gw;
    out->img_w    = (uint32_t)dw;
    out->img_h    = (uint32_t)dh;
    out->enc_ms   = (v_now_s() - t0) * 1e3;
    fprintf(stderr, "[q4-vision] Encoded %dx%d -> %ux%u (%ux%u=%u visual tok) in %.1f ms\n",
            sw, sh, dw, dh, gh, gw, n_merged, out->enc_ms);
    return true;
}
