#define _GNU_SOURCE
#include "muse_gguf.h"
#include "iq_tables.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>

/* Values too large become the largest number */
uint16_t muse_f32_to_fp16(float x) {
    uint32_t f;
    memcpy(&f, &x, 4);
    uint32_t s = (f >> 16) & 0x8000u;
    int32_t  e = (int32_t)((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = f & 0x7FFFFFu;
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;
        m |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - e);
        uint32_t rb = 1u << (shift - 1);
        return (uint16_t)(s | ((m + rb) >> shift));
    } else if (e >= 31) {
        return (uint16_t)(s | 0x7BFFu);
    }
    uint32_t h = s + ((uint32_t)e << 10) + ((m + 0x1000u) >> 13); /* + because rounding up can reach the next power of 2 */
    if ((h & 0x7C00u) == 0x7C00u) h = s | 0x7BFFu;
    return (uint16_t)h;
}

float muse_fp16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else {
            e = 127 - 14;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            m &= 0x3FFu;
            f = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t f = ((uint32_t)b) << 16;
    float out;
    memcpy(&out, &f, 4);
    return out;
}

size_t muse_ggml_block_elems(uint32_t type) {
    switch (type) {
        case MUSE_T_F32: case MUSE_T_F16: case MUSE_T_BF16: return 1;
        case MUSE_T_Q8_0: return 32;
        case MUSE_T_Q2_0: return 64;
        case MUSE_T_Q2_K: case MUSE_T_Q3_K: case MUSE_T_Q4_K: case MUSE_T_Q5_K: case MUSE_T_Q6_K:
        case MUSE_T_IQ2_XXS: case MUSE_T_IQ2_XS: case MUSE_T_IQ3_XXS: case MUSE_T_IQ1_S: case MUSE_T_IQ1_M:
        case MUSE_T_IQ3_S: case MUSE_T_IQ2_S: case MUSE_T_IQ4_XS: return 256;
        default: return 1;
    }
}

size_t muse_ggml_block_bytes(uint32_t type) {
    switch (type) {
        case MUSE_T_F32:     return 4;
        case MUSE_T_F16:     return 2;
        case MUSE_T_BF16:    return 2;
        case MUSE_T_Q8_0:    return 34;
        case MUSE_T_Q2_K:    return 84;
        case MUSE_T_Q3_K:    return 110;
        case MUSE_T_Q4_K:    return 144;
        case MUSE_T_Q5_K:    return 176;
        case MUSE_T_Q6_K:    return 210;
        case MUSE_T_IQ2_XXS: return 66;
        case MUSE_T_IQ2_XS:  return 74;
        case MUSE_T_IQ3_XXS: return 98;
        case MUSE_T_IQ1_S:   return 50;
        case MUSE_T_IQ3_S:   return 110;
        case MUSE_T_IQ2_S:   return 82;
        case MUSE_T_IQ4_XS:  return 136;
        case MUSE_T_IQ1_M:   return 56;
        case MUSE_T_Q2_0:    return 18;
        default: return 0;
    }
}

size_t muse_ggml_row_bytes(uint32_t type, uint64_t k) {
    size_t be = muse_ggml_block_elems(type);
    size_t bb = muse_ggml_block_bytes(type);
    return (size_t)(k / be) * bb;
}

const char *muse_ggml_type_name(uint32_t type) {
    switch (type) {
        case MUSE_T_F32:     return "F32";
        case MUSE_T_F16:     return "F16";
        case MUSE_T_BF16:    return "BF16";
        case MUSE_T_Q8_0:    return "Q8_0";
        case MUSE_T_Q2_K:    return "Q2_K";
        case MUSE_T_Q3_K:    return "Q3_K";
        case MUSE_T_Q4_K:    return "Q4_K";
        case MUSE_T_Q5_K:    return "Q5_K";
        case MUSE_T_Q6_K:    return "Q6_K";
        case MUSE_T_IQ2_XXS: return "IQ2_XXS";
        case MUSE_T_IQ2_XS:  return "IQ2_XS";
        case MUSE_T_IQ3_XXS: return "IQ3_XXS";
        case MUSE_T_IQ1_S:   return "IQ1_S";
        case MUSE_T_IQ3_S:   return "IQ3_S";
        case MUSE_T_IQ2_S:   return "IQ2_S";
        case MUSE_T_IQ4_XS:  return "IQ4_XS";
        case MUSE_T_IQ1_M:   return "IQ1_M";
        case MUSE_T_Q2_0:    return "Q2_0";
        default: return "UNK";
    }
}

/* ---------------- Buffered streaming GGUF header reader (zero mmap bloat) ---------------- */

typedef struct {
    int      fd;
    uint64_t file_size;
    uint64_t file_pos;
    uint8_t  buf[65536];
    size_t   pos;
    size_t   len;
    bool     failed; /* set by the first read past the end; checked once at the end */
} freader;

static int fr_fill(freader *r) {
    ssize_t n = pread(r->fd, r->buf, sizeof(r->buf), (off_t)r->file_pos);
    if (n <= 0) return -1;
    r->file_pos += (uint64_t)n;
    r->pos = 0;
    r->len = (size_t)n;
    return 0;
}

static uint64_t fr_tell(const freader *r) {
    return r->file_pos - (r->len - r->pos);
}

static int fr_read(freader *r, void *dst, size_t n) {
    uint8_t *out = (uint8_t *)dst;
    while (n > 0) {
        if (r->pos == r->len && fr_fill(r) != 0) { r->failed = true; return -1; }
        size_t avail = r->len - r->pos;
        size_t take = n < avail ? n : avail;
        memcpy(out, r->buf + r->pos, take);
        r->pos += take;
        out += take;
        n -= take;
    }
    return 0;
}

static int fr_skip(freader *r, uint64_t n) {
    size_t avail = r->len - r->pos;
    if (n <= avail) { r->pos += (size_t)n; return 0; }
    uint64_t cur = fr_tell(r);
    if (r->failed || n > r->file_size - cur) { r->failed = true; return -1; } /* never wrap around */
    r->file_pos = cur + n;
    r->pos = r->len = 0;
    return 0;
}

static uint8_t  fr_u8(freader *r)  { uint8_t v = 0;  fr_read(r, &v, 1); return v; }
static uint32_t fr_u32(freader *r) { uint32_t v = 0; fr_read(r, &v, 4); return v; }
static uint64_t fr_u64(freader *r) { uint64_t v = 0; fr_read(r, &v, 8); return v; }
static float    fr_f32(freader *r) { float v = 0;    fr_read(r, &v, 4); return v; }

static size_t gguf_scalar_sz(uint32_t vt) {
    switch (vt) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

static void fr_skip_array(freader *r, uint64_t cnt, uint32_t et) {
    size_t sz = gguf_scalar_sz(et);
    if (sz == 0 || cnt > r->file_size / sz) r->failed = true;
    else fr_skip(r, cnt * sz);
}

static void fr_skip_val(freader *r, uint32_t vt) {
    if (vt == 8) { uint64_t l = fr_u64(r); fr_skip(r, l); return; }
    if (vt == 9) {
        uint32_t et = fr_u32(r);
        uint64_t cnt = fr_u64(r);
        if (et == 8) {
            for (uint64_t i = 0; i < cnt && !r->failed; i++) { uint64_t l = fr_u64(r); fr_skip(r, l); }
        } else {
            fr_skip_array(r, cnt, et);
        }
        return;
    }
    fr_skip(r, gguf_scalar_sz(vt));
}

static double fr_read_num(freader *r, uint32_t vt) {
    if (vt == 4) return (double)fr_u32(r);
    if (vt == 5) { int32_t v = 0; fr_read(r, &v, 4); return (double)v; }
    if (vt == 6) return (double)fr_f32(r);
    if (vt == 7) return (double)fr_u8(r);
    if (vt == 10) return (double)fr_u64(r);
    if (vt == 12) { double v = 0; fr_read(r, &v, 8); return v; }
    fr_skip_val(r, vt);
    return 0.0;
}

/* Returns false for a key that the engine does not need, without reading its value */
static bool read_drafter_key(muse_drafter_info *d, freader *r, const char *key, uint32_t vt) {
    const struct { const char *key; uint32_t *out; } whole[] = {
        { "dflash.block_count", &d->n_layer }, { "dflash.embedding_length", &d->n_embd }, { "dflash.feed_forward_length", &d->n_ff },
        { "dflash.attention.head_count", &d->n_head }, { "dflash.attention.head_count_kv", &d->n_head_kv },
        { "dflash.attention.key_length", &d->head_dim }, { "dflash.attention.sliding_window", &d->window },
        { "dflash.attention.causal", &d->causal }, { "dflash.block_size", &d->block }, { "dflash.conv_kernel_size", &d->conv_tokens },
        { "dflash.conv_group_size", &d->conv_group }, { "dflash.selector_rank", &d->rank }, { "dflash.selector_top_k", &d->top_k } };
    const struct { const char *key; float *out; } real[] = {
        { "dflash.attention.layer_norm_rms_epsilon", &d->rms_eps }, { "dflash.rope.freq_base", &d->rope_freq_base },
        { "dflash.logit_scale", &d->logit_scale }, { "dflash.final_logit_softcapping", &d->final_logit_softcap } };
    for (size_t i = 0; i < sizeof(whole) / sizeof(whole[0]); i++)
        if (!strcmp(key, whole[i].key)) { *whole[i].out = (uint32_t)fr_read_num(r, vt); return true; }
    for (size_t i = 0; i < sizeof(real) / sizeof(real[0]); i++)
        if (!strcmp(key, real[i].key)) { *real[i].out = (float)fr_read_num(r, vt); return true; }
    if (!strcmp(key, "tokenizer.ggml.mask_token_id")) { d->mask_id = (int32_t)fr_read_num(r, vt); return true; }
    if (strcmp(key, "dflash.target_layers") != 0 || vt != 9) return false;
    uint32_t et = fr_u32(r);
    uint64_t count = fr_u64(r);
    for (uint64_t i = 0; i < count && !r->failed; i++) {
        uint32_t layer = (uint32_t)fr_read_num(r, et);
        if (i < 8) d->taps[i] = layer;
    }
    d->n_taps = count < 1000 ? (uint32_t)count : 1000;
    return true;
}

/* d: NULL for a model, else the file must be a drafter */
static int open_file(muse_gguf *g, muse_drafter_info *d, const char *path) {
    memset(g, 0, sizeof(*g));
    if (d) memset(d, 0, sizeof(*d));
    g->fd = open(path, O_RDONLY);
    if (g->fd < 0) { perror("muse_gguf_open"); return -1; }
    struct stat st;
    if (fstat(g->fd, &st) != 0) { close(g->fd); g->fd = -1; return -1; }
    g->file_size = (uint64_t)st.st_size;

    /* Muse Glimmer 1.5 values, for keys a file leaves out */
    g->n_layer = 52;
    g->n_embd  = 6656;
    g->n_ff    = 19968;
    g->n_head  = 32;
    g->n_head_kv = 2;
    g->head_dim = 128;
    g->n_vocab  = 202048;
    g->swa_window = 2048;
    g->rms_eps = 1e-5f;
    g->post_norm_eps = 1e-8f;
    g->rope_freq_base = 500000.0f;
    g->logit_scale = 0.1961161345243454f;
    g->final_logit_softcap = 20.0f;
    g->bos_id = 200000;
    g->eos_id = 200001;
    g->eom_id = 200007;
    g->eot_id = 200008;
    g->start_id = 200022;
    g->message_id = 200023;
    for (uint32_t i = 0; i < 64; i++) g->is_swa[i] = ((i % 4u) != 3u) ? 1u : 0u;

    freader r;
    memset(&r, 0, sizeof(r));
    r.fd = g->fd;
    r.file_size = g->file_size;

    char magic[4] = {0};
    if (fr_read(&r, magic, 4) != 0 || memcmp(magic, "GGUF", 4) != 0) {
        fprintf(stderr, "[muse_gguf] Invalid GGUF magic in %s\n", path);
        muse_gguf_close(g);
        return -1;
    }
    uint32_t ver = fr_u32(&r);
    (void)ver;
    uint64_t n_tensors = fr_u64(&r);
    uint64_t n_kv      = fr_u64(&r);
    uint32_t alignment = 32;

    char key[256];
    char arch[32] = {0};
    for (uint64_t i = 0; i < n_kv && !r.failed; i++) {
        uint64_t klen = fr_u64(&r);
        if (klen < sizeof(key)) {
            fr_read(&r, key, (size_t)klen);
            key[klen] = '\0';
        } else {
            fr_skip(&r, klen);
            key[0] = '\0';
        }
        uint32_t vt = fr_u32(&r);

        if (strcmp(key, "general.architecture") == 0 && vt == 8) {
            uint64_t l = fr_u64(&r);
            if (l < sizeof(arch)) fr_read(&r, arch, (size_t)l);
            else fr_skip(&r, l);
        } else if (strcmp(key, "general.alignment") == 0) {
            alignment = (uint32_t)fr_read_num(&r, vt);
        } else if (strcmp(key, "muse-glimmer.block_count") == 0) {
            g->n_layer = (uint32_t)fr_read_num(&r, vt);
        } else if (strcmp(key, "muse-glimmer.embedding_length") == 0) {
            g->n_embd = (uint32_t)fr_read_num(&r, vt);
        } else if (strcmp(key, "muse-glimmer.feed_forward_length") == 0) {
            g->n_ff = (uint32_t)fr_read_num(&r, vt);
        } else if (strcmp(key, "muse-glimmer.attention.head_count") == 0) {
            g->n_head = (uint32_t)fr_read_num(&r, vt);
        } else if (strcmp(key, "muse-glimmer.attention.head_count_kv") == 0) {
            g->n_head_kv = (uint32_t)fr_read_num(&r, vt);
        } else if (strcmp(key, "muse-glimmer.attention.key_length") == 0) {
            g->head_dim = (uint32_t)fr_read_num(&r, vt);
        } else if (strcmp(key, "muse-glimmer.rope.freq_base") == 0) {
            g->rope_freq_base = (float)fr_read_num(&r, vt);
        } else if (strcmp(key, "muse-glimmer.attention.layer_norm_rms_epsilon") == 0) {
            g->rms_eps = (float)fr_read_num(&r, vt);
        } else if (strcmp(key, "muse-glimmer.final_logit_softcapping") == 0) {
            g->final_logit_softcap = (float)fr_read_num(&r, vt);
        } else if (strcmp(key, "muse-glimmer.logit_scale") == 0) {
            g->logit_scale = (float)fr_read_num(&r, vt);
        } else if (strcmp(key, "muse-glimmer.attention.sliding_window") == 0) {
            g->swa_window = (uint32_t)fr_read_num(&r, vt);
        } else if (strcmp(key, "muse-glimmer.attention.sliding_window_pattern") == 0 && vt == 9) {
            uint32_t et = fr_u32(&r);
            uint64_t cnt = fr_u64(&r);
            if (et == 7) {
                for (uint64_t j = 0; j < cnt && !r.failed; j++) {
                    uint8_t b = fr_u8(&r);
                    if (j < 128) g->is_swa[j] = b ? 1u : 0u;
                }
            } else {
                fr_skip_array(&r, cnt, et);
            }
        } else if (strcmp(key, "tokenizer.ggml.bos_token_id") == 0) {
            g->bos_id = (int32_t)fr_read_num(&r, vt);
        } else if (strcmp(key, "tokenizer.ggml.eos_token_id") == 0) {
            g->eos_id = (int32_t)fr_read_num(&r, vt);
        } else if (strcmp(key, "tokenizer.ggml.eot_token_id") == 0) {
            g->eot_id = (int32_t)fr_read_num(&r, vt);
        } else if (strcmp(key, "tokenizer.ggml.tokens") == 0 && vt == 9) {
            uint32_t et = fr_u32(&r);
            uint64_t cnt = fr_u64(&r);
            g->n_vocab = (uint32_t)cnt;
            if (et == 8) {
                for (uint64_t j = 0; j < cnt && !r.failed; j++) { uint64_t l = fr_u64(&r); fr_skip(&r, l); }
            } else {
                fr_skip_array(&r, cnt, et);
            }
        } else if (!d || !read_drafter_key(d, &r, key, vt)) {
            fr_skip_val(&r, vt);
        }
    }

    if (r.failed || strcmp(arch, d ? "dflash" : "muse-glimmer") != 0) {
        fprintf(stderr, "[muse_gguf] %s: %s\n", path, r.failed ? "the file is cut short" : d ? "not a DFlash drafter" : "not a Muse Glimmer model");
        muse_gguf_close(g);
        return -1;
    }
    /* A tensor entry takes at least 24 bytes, so a larger count can only come from a damaged file */
    if (n_tensors > g->file_size / 24u || alignment == 0 || (alignment & (alignment - 1u)) != 0) {
        fprintf(stderr, "[muse_gguf] %s: damaged header\n", path);
        muse_gguf_close(g);
        return -1;
    }
    g->n_tensors = (uint32_t)n_tensors;
    g->tensors = calloc(n_tensors, sizeof(muse_gguf_tensor));
    if (!g->tensors) { muse_gguf_close(g); return -1; }

    for (uint64_t i = 0; i < n_tensors && !r.failed; i++) {
        muse_gguf_tensor *t = &g->tensors[i];
        uint64_t nlen = fr_u64(&r);
        if (nlen < sizeof(t->name)) {
            fr_read(&r, t->name, (size_t)nlen);
            t->name[nlen] = '\0';
        } else {
            fr_read(&r, t->name, sizeof(t->name) - 1);
            t->name[sizeof(t->name) - 1] = '\0';
            fr_skip(&r, nlen - (sizeof(t->name) - 1));
        }
        t->ndims = fr_u32(&r);
        uint64_t ne = 1;
        bool too_big = t->ndims == 0 || t->ndims > 4;
        for (uint32_t d = 0; d < t->ndims && !too_big; d++) {
            t->dims[d] = fr_u64(&r);
            too_big = __builtin_mul_overflow(ne, t->dims[d], &ne);
        }
        for (uint32_t d = t->ndims; d < 4; d++) t->dims[d] = 1;
        t->type   = fr_u32(&r);
        t->offset = fr_u64(&r);
        size_t be = muse_ggml_block_elems(t->type);
        size_t bb = muse_ggml_block_bytes(t->type);
        if (r.failed || too_big || ne > g->file_size * 8u) {
            fprintf(stderr, "[muse_gguf] %s: damaged header\n", path);
            muse_gguf_close(g);
            return -1;
        }
        if (bb == 0 || t->dims[0] % be != 0) {
            fprintf(stderr, "[muse_gguf] %s: cannot read type %u\n", t->name, t->type);
            muse_gguf_close(g);
            return -1;
        }
        t->nbytes = (ne / be) * bb;
    }

    uint64_t pos = fr_tell(&r);
    uint64_t mask = (uint64_t)alignment - 1ULL;
    g->data_offset = (pos + mask) & ~mask;
    for (uint32_t i = 0; i < g->n_tensors; i++) {
        const muse_gguf_tensor *t = &g->tensors[i];
        if (r.failed || g->data_offset > g->file_size || t->offset > g->file_size - g->data_offset ||
            t->nbytes > g->file_size - g->data_offset - t->offset) {
            fprintf(stderr, "[muse_gguf] %s: the file is cut short\n", path);
            muse_gguf_close(g);
            return -1;
        }
    }
    return 0;
}

int muse_gguf_open(muse_gguf *g, const char *path) { return open_file(g, NULL, path); }
int muse_gguf_open_drafter(muse_gguf *g, muse_drafter_info *d, const char *path) { return open_file(g, d, path); }

void muse_gguf_close(muse_gguf *g) {
    if (g->fd >= 0) close(g->fd);
    g->fd = -1;
    free(g->tensors);
    g->tensors = NULL;
    g->n_tensors = 0;
}

const muse_gguf_tensor *muse_gguf_find(const muse_gguf *g, const char *name) {
    for (uint32_t i = 0; i < g->n_tensors; i++) {
        if (strcmp(g->tensors[i].name, name) == 0) return &g->tensors[i];
    }
    return NULL;
}

int muse_gguf_read_tensor(const muse_gguf *g, const muse_gguf_tensor *t, void *dst) {
    uint8_t *p = (uint8_t *)dst;
    uint64_t off = g->data_offset + t->offset;
    uint64_t rem = t->nbytes;
    while (rem > 0) {
        size_t chunk = rem > (8ULL << 20) ? (8ULL << 20) : (size_t)rem;
        ssize_t n = pread(g->fd, p, chunk, (off_t)off);
        if (n <= 0) { perror("muse_gguf_read_tensor pread"); return -1; }
        p += n;
        off += (uint64_t)n;
        rem -= (uint64_t)n;
    }
    return 0;
}

/* ---------------- Exact GGML CPU Row Dequantizer ---------------- */

#define QK_K 256
#define K_SCALE_SIZE 12

typedef struct __attribute__((packed)) { uint16_t d; int8_t qs[32]; } ggml_block_q8_0;
typedef struct __attribute__((packed)) { uint8_t scales[QK_K/16]; uint8_t qs[QK_K/4]; uint16_t d; uint16_t dmin; } ggml_block_q2_K;
typedef struct __attribute__((packed)) { uint8_t hmask[QK_K/8]; uint8_t qs[QK_K/4]; uint8_t scales[K_SCALE_SIZE]; uint16_t d; } ggml_block_q3_K;
typedef struct __attribute__((packed)) { uint16_t d; uint16_t dmin; uint8_t scales[K_SCALE_SIZE]; uint8_t qs[QK_K/2]; } ggml_block_q4_K;
typedef struct __attribute__((packed)) { uint16_t d; uint16_t dmin; uint8_t scales[K_SCALE_SIZE]; uint8_t qh[QK_K/8]; uint8_t qs[QK_K/2]; } ggml_block_q5_K;
typedef struct __attribute__((packed)) { uint8_t ql[QK_K/2]; uint8_t qh[QK_K/4]; int8_t scales[QK_K/16]; uint16_t d; } ggml_block_q6_K;
typedef struct __attribute__((packed)) { uint16_t d; uint16_t scales_h; uint8_t scales_l[QK_K/64]; uint8_t qs[QK_K/2]; } ggml_block_iq4_xs;
typedef struct __attribute__((packed)) { uint16_t d; uint8_t qs[QK_K/4]; uint8_t qh[QK_K/32]; uint8_t signs[QK_K/8]; uint8_t scales[QK_K/64]; } ggml_block_iq3_s;
typedef struct __attribute__((packed)) { uint16_t d; uint8_t qs[3*QK_K/8]; } ggml_block_iq3_xxs;
typedef struct __attribute__((packed)) { uint16_t d; uint8_t qs[QK_K/4]; uint8_t qh[QK_K/32]; uint8_t scales[QK_K/32]; } ggml_block_iq2_s;
typedef struct __attribute__((packed)) { uint16_t d; uint16_t qs[QK_K/8]; uint8_t scales[QK_K/32]; } ggml_block_iq2_xs;
typedef struct __attribute__((packed)) { uint16_t d; uint16_t qs[QK_K/8]; } ggml_block_iq2_xxs;

static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63; *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4);
    }
}

void muse_dequant_row(uint32_t ggml_type, const void *src, float *dst, int64_t k) {
    switch (ggml_type) {
    case MUSE_T_F32:
        memcpy(dst, src, (size_t)k * 4);
        return;
    case MUSE_T_F16: {
        const uint16_t *p = (const uint16_t *)src;
        for (int64_t i = 0; i < k; i++) dst[i] = muse_fp16_to_f32(p[i]);
        return;
    }
    case MUSE_T_BF16: {
        const uint16_t *p = (const uint16_t *)src;
        for (int64_t i = 0; i < k; i++) dst[i] = bf16_to_f32(p[i]);
        return;
    }
    case MUSE_T_Q8_0: {
        const ggml_block_q8_0 *x = (const ggml_block_q8_0 *)src;
        int64_t nb = k / 32;
        for (int64_t i = 0; i < nb; i++) {
            float d = muse_fp16_to_f32(x[i].d);
            for (int j = 0; j < 32; j++) dst[i * 32 + j] = d * x[i].qs[j];
        }
        return;
    }
    case MUSE_T_Q2_K: {
        const ggml_block_q2_K *x = (const ggml_block_q2_K *)src;
        int64_t nb = k / 256;
        float *y = dst;
        for (int64_t i = 0; i < nb; i++) {
            float d = muse_fp16_to_f32(x[i].d), mn = muse_fp16_to_f32(x[i].dmin);
            const uint8_t *q = x[i].qs;
            int is = 0;
            for (int n = 0; n < 256; n += 128) {
                int shift = 0;
                for (int j = 0; j < 4; j++) {
                    uint8_t sc = x[i].scales[is++];
                    float dl = d * (sc & 0xF), ml = mn * (sc >> 4);
                    for (int l = 0; l < 16; l++) *y++ = dl * (float)((q[l] >> shift) & 3) - ml;
                    sc = x[i].scales[is++];
                    dl = d * (sc & 0xF); ml = mn * (sc >> 4);
                    for (int l = 0; l < 16; l++) *y++ = dl * (float)((q[l + 16] >> shift) & 3) - ml;
                    shift += 2;
                }
                q += 32;
            }
        }
        return;
    }
    case MUSE_T_Q3_K: {
        const ggml_block_q3_K *x = (const ggml_block_q3_K *)src;
        int64_t nb = k / 256;
        float *y = dst;
        for (int64_t i = 0; i < nb; i++) {
            float d_all = muse_fp16_to_f32(x[i].d);
            const uint8_t *q = x[i].qs, *hm = x[i].hmask, *s = x[i].scales;
            int sc[16];
            for (int t = 0; t < 16; t++) {
                int lo4 = (t < 8) ? (s[t] & 15) : (s[t - 8] >> 4);
                int hi2 = (s[8 + (t & 3)] >> (2 * (t >> 2))) & 3;
                sc[t] = (lo4 | (hi2 << 4)) - 32;
            }
            uint8_t m = 1;
            int is = 0;
            for (int n = 0; n < 256; n += 128) {
                int shift = 0;
                for (int j = 0; j < 4; j++) {
                    float dl = d_all * (float)sc[is++];
                    for (int l = 0; l < 16; l++) *y++ = dl * (float)((int)((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
                    dl = d_all * (float)sc[is++];
                    for (int l = 0; l < 16; l++) *y++ = dl * (float)((int)((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
                    shift += 2;
                    m <<= 1;
                }
                q += 32;
            }
        }
        return;
    }
    case MUSE_T_Q4_K: {
        const ggml_block_q4_K *x = (const ggml_block_q4_K *)src;
        int64_t nb = k / 256;
        float *y = dst;
        for (int64_t i = 0; i < nb; i++) {
            const uint8_t *q = x[i].qs;
            float d = muse_fp16_to_f32(x[i].d), mn = muse_fp16_to_f32(x[i].dmin);
            int is = 0; uint8_t sc, m;
            for (int j = 0; j < 256; j += 64) {
                get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
                float d1 = d * sc, m1 = mn * m;
                get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
                float d2 = d * sc, m2 = mn * m;
                for (int l = 0; l < 32; l++) *y++ = d1 * (q[l] & 0xF) - m1;
                for (int l = 0; l < 32; l++) *y++ = d2 * (q[l] >> 4)  - m2;
                q += 32; is += 2;
            }
        }
        return;
    }
    case MUSE_T_Q5_K: {
        const ggml_block_q5_K *x = (const ggml_block_q5_K *)src;
        int64_t nb = k / 256;
        float *y = dst;
        for (int64_t i = 0; i < nb; i++) {
            const uint8_t *ql = x[i].qs, *qh = x[i].qh;
            float d = muse_fp16_to_f32(x[i].d), mn = muse_fp16_to_f32(x[i].dmin);
            int is = 0; uint8_t sc, m, u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64) {
                get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
                float d1 = d * sc, m1 = mn * m;
                get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
                float d2 = d * sc, m2 = mn * m;
                for (int l = 0; l < 32; l++) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
                for (int l = 0; l < 32; l++) *y++ = d2 * ((ql[l] >> 4)  + (qh[l] & u2 ? 16 : 0)) - m2;
                ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
            }
        }
        return;
    }
    case MUSE_T_Q6_K: {
        const ggml_block_q6_K *x = (const ggml_block_q6_K *)src;
        int64_t nb = k / 256;
        float *y = dst;
        for (int64_t i = 0; i < nb; i++) {
            float d = muse_fp16_to_f32(x[i].d);
            const uint8_t *ql = x[i].ql, *qh = x[i].qh;
            const int8_t *sc = x[i].scales;
            for (int n = 0; n < 256; n += 128) {
                for (int l = 0; l < 32; l++) {
                    int is = l / 16;
                    int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    int8_t q3 = (int8_t)((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    int8_t q4 = (int8_t)((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    y[l +  0] = d * sc[is + 0] * q1;
                    y[l + 32] = d * sc[is + 2] * q2;
                    y[l + 64] = d * sc[is + 4] * q3;
                    y[l + 96] = d * sc[is + 6] * q4;
                }
                y += 128; ql += 64; qh += 32; sc += 8;
            }
        }
        return;
    }
    case MUSE_T_IQ4_XS: {
        const ggml_block_iq4_xs *x = (const ggml_block_iq4_xs *)src;
        int64_t nb = k / 256;
        float *y = dst;
        for (int64_t i = 0; i < nb; i++) {
            const uint8_t *qs = x[i].qs;
            float d = muse_fp16_to_f32(x[i].d);
            for (int ib = 0; ib < 8; ib++) {
                int ls = ((x[i].scales_l[ib/2] >> (4*(ib%2))) & 0xf) | (((x[i].scales_h >> (2*ib)) & 3) << 4);
                float dl = d * (ls - 32);
                for (int j = 0; j < 16; j++) {
                    y[j +  0] = dl * kvalues_iq4nl[qs[j] & 0xf];
                    y[j + 16] = dl * kvalues_iq4nl[qs[j] >>  4];
                }
                y += 32; qs += 16;
            }
        }
        return;
    }
    case MUSE_T_IQ3_S: {
        const ggml_block_iq3_s *x = (const ggml_block_iq3_s *)src;
        int64_t nb = k / 256;
        float *y = dst;
        for (int64_t i = 0; i < nb; i++) {
            float d = muse_fp16_to_f32(x[i].d);
            const uint8_t *qs = x[i].qs, *qh = x[i].qh, *signs = x[i].signs;
            for (int ib32 = 0; ib32 < 8; ib32 += 2) {
                float db1 = d * (1 + 2 * (x[i].scales[ib32/2] & 0xf));
                float db2 = d * (1 + 2 * (x[i].scales[ib32/2] >>  4));
                for (int l = 0; l < 4; l++) {
                    const uint8_t *g1 = (const uint8_t *)(iq3s_grid + (qs[2*l+0] | ((qh[0] << (8-2*l)) & 256)));
                    const uint8_t *g2 = (const uint8_t *)(iq3s_grid + (qs[2*l+1] | ((qh[0] << (7-2*l)) & 256)));
                    for (int j = 0; j < 4; j++) {
                        y[j+0] = db1 * g1[j] * (signs[l] & kmask_iq2xs[j+0] ? -1.f : 1.f);
                        y[j+4] = db1 * g2[j] * (signs[l] & kmask_iq2xs[j+4] ? -1.f : 1.f);
                    }
                    y += 8;
                }
                qs += 8; signs += 4;
                for (int l = 0; l < 4; l++) {
                    const uint8_t *g1 = (const uint8_t *)(iq3s_grid + (qs[2*l+0] | ((qh[1] << (8-2*l)) & 256)));
                    const uint8_t *g2 = (const uint8_t *)(iq3s_grid + (qs[2*l+1] | ((qh[1] << (7-2*l)) & 256)));
                    for (int j = 0; j < 4; j++) {
                        y[j+0] = db2 * g1[j] * (signs[l] & kmask_iq2xs[j+0] ? -1.f : 1.f);
                        y[j+4] = db2 * g2[j] * (signs[l] & kmask_iq2xs[j+4] ? -1.f : 1.f);
                    }
                    y += 8;
                }
                qh += 2; qs += 8; signs += 4;
            }
        }
        return;
    }
    case MUSE_T_IQ3_XXS: {
        const ggml_block_iq3_xxs *x = (const ggml_block_iq3_xxs *)src;
        int64_t nb = k / 256;
        float *y = dst;
        for (int64_t i = 0; i < nb; i++) {
            float d = muse_fp16_to_f32(x[i].d);
            const uint8_t *qs = x[i].qs;
            const uint8_t *ss = qs + 64;
            for (int ib32 = 0; ib32 < 8; ib32++) {
                uint32_t aux32; memcpy(&aux32, ss + 4*ib32, 4);
                float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
                for (int l = 0; l < 4; l++) {
                    uint8_t signs = ksigns_iq2xs[(aux32 >> (7*l)) & 127];
                    const uint8_t *g1 = (const uint8_t *)(iq3xxs_grid + qs[2*l+0]);
                    const uint8_t *g2 = (const uint8_t *)(iq3xxs_grid + qs[2*l+1]);
                    for (int j = 0; j < 4; j++) {
                        y[j+0] = db * g1[j] * (signs & kmask_iq2xs[j+0] ? -1.f : 1.f);
                        y[j+4] = db * g2[j] * (signs & kmask_iq2xs[j+4] ? -1.f : 1.f);
                    }
                    y += 8;
                }
                qs += 8;
            }
        }
        return;
    }
    case MUSE_T_IQ2_S: {
        const ggml_block_iq2_s *x = (const ggml_block_iq2_s *)src;
        int64_t nb = k / 256; float *y = dst;
        for (int64_t i = 0; i < nb; i++) {
            float d = muse_fp16_to_f32(x[i].d);
            const uint8_t *qs = x[i].qs, *qh = x[i].qh, *signs = qs + 32;
            for (int ib32 = 0; ib32 < 8; ib32++) {
                float db[2] = { d * (0.5f + (x[i].scales[ib32] & 0xf)) * 0.25f,
                                d * (0.5f + (x[i].scales[ib32] >>  4)) * 0.25f };
                for (int l = 0; l < 4; l++) {
                    float dl = db[l/2];
                    const uint8_t *g = (const uint8_t *)(iq2s_grid + (qs[l] | ((qh[ib32] << (8-2*l)) & 0x300)));
                    for (int j = 0; j < 8; j++) y[j] = dl * g[j] * (signs[l] & kmask_iq2xs[j] ? -1.f : 1.f);
                    y += 8;
                }
                qs += 4; signs += 4;
            }
        }
        return;
    }
    case MUSE_T_IQ2_XS: {
        const ggml_block_iq2_xs *x = (const ggml_block_iq2_xs *)src;
        int64_t nb = k / 256; float *y = dst;
        for (int64_t i = 0; i < nb; i++) {
            float d = muse_fp16_to_f32(x[i].d);
            for (int ib32 = 0; ib32 < 8; ib32++) {
                float db[2] = { d * (0.5f + (x[i].scales[ib32] & 0xf)) * 0.25f,
                                d * (0.5f + (x[i].scales[ib32] >>  4)) * 0.25f };
                for (int l = 0; l < 4; l++) {
                    uint16_t q = x[i].qs[4*ib32 + l];
                    const uint8_t *g = (const uint8_t *)(iq2xs_grid + (q & 511));
                    uint8_t signs = ksigns_iq2xs[q >> 9];
                    for (int j = 0; j < 8; j++) y[j] = db[l/2] * g[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                    y += 8;
                }
            }
        }
        return;
    }
    case MUSE_T_IQ2_XXS: {
        const ggml_block_iq2_xxs *x = (const ggml_block_iq2_xxs *)src;
        int64_t nb = k / 256; float *y = dst;
        for (int64_t i = 0; i < nb; i++) {
            float d = muse_fp16_to_f32(x[i].d);
            for (int ib32 = 0; ib32 < 8; ib32++) {
                uint32_t aux32[2]; memcpy(aux32, x[i].qs + 4*ib32, 8);
                const uint8_t *aux8 = (const uint8_t *)aux32;
                float db = d * (0.5f + (aux32[1] >> 28)) * 0.25f;
                for (int l = 0; l < 4; l++) {
                    const uint8_t *g = (const uint8_t *)(iq2xxs_grid + aux8[l]);
                    uint8_t signs = ksigns_iq2xs[(aux32[1] >> (7*l)) & 127];
                    for (int j = 0; j < 8; j++) y[j] = db * g[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                    y += 8;
                }
            }
        }
        return;
    }
    case MUSE_T_Q2_0: {
        const uint8_t *b = (const uint8_t *)src;
        for (int64_t i = 0; i < k / 64; i++, b += 18) {
            uint16_t h; memcpy(&h, b, 2);
            const float d = muse_fp16_to_f32(h);
            for (int j = 0; j < 64; j++) *dst++ = (float)((int)((b[2 + j / 4] >> (2 * (j % 4))) & 3) - 1) * d;
        }
        return;
    }
    case MUSE_T_IQ1_S: {
        const uint8_t *b = (const uint8_t *)src;
        for (int64_t i = 0; i < k / 256; i++, b += 50) {
            uint16_t h; memcpy(&h, b, 2);
            const float d = muse_fp16_to_f32(h);
            for (int ib = 0; ib < 8; ib++) {
                uint16_t qh; memcpy(&qh, b + 34 + 2 * ib, 2);
                const float dl = d * (float)(2 * ((qh >> 12) & 7) + 1);
                const float delta = (qh & 0x8000) ? -0.125f : 0.125f;
                for (int l = 0; l < 4; l++) {
                    const int8_t *g = (const int8_t *)(iq1s_grid + (b[2 + 4 * ib + l] | (((qh >> (3 * l)) & 7) << 8)));
                    for (int j = 0; j < 8; j++) *dst++ = dl * ((float)g[j] + delta);
                }
            }
        }
        return;
    }
    case MUSE_T_IQ1_M: {
        const uint8_t *b = (const uint8_t *)src;
        for (int64_t i = 0; i < k / 256; i++, b += 56) {
            uint16_t sc[4]; memcpy(sc, b + 48, 8);
            const float d = muse_fp16_to_f32((uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0xF0) | ((sc[2] >> 4) & 0xF00) | (sc[3] & 0xF000)));
            for (int l = 0; l < 32; l++) { /* groups of 8 weights */
                const int ib = l / 4, part = (l / 2) & 1;
                const int qh = b[32 + l / 2] >> (4 * (l & 1));
                const float dl = d * (float)(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3 * part)) & 7) + 1);
                const float delta = (qh & 8) ? -0.125f : 0.125f;
                const int8_t *g = (const int8_t *)(iq1s_grid + (b[l] | ((qh & 7) << 8)));
                for (int j = 0; j < 8; j++) *dst++ = dl * ((float)g[j] + delta);
            }
        }
        return;
    }
    default:
        memset(dst, 0, (size_t)k * sizeof(float));
        return;
    }
}

/* ---------------- A copy of output.weight with 1 bit per weight ---------------- */

enum { MAX_EMBD = 8192 };

static void pack_row_q1f(const float *w, uint32_t k, muse_blk_q1f *out) {
    uint32_t nb = k / 256u;
    for (uint32_t b = 0; b < nb; b++) {
        const float *p = w + (size_t)b * 256u;
        muse_blk_q1f *dst = &out[b];
        for (uint32_t g = 0; g < 4u; g++) {
            const float *pg = p + g * 64u;
            float sum_abs = 0.0f;
            uint32_t b0 = 0u, b1 = 0u;
            for (uint32_t j = 0; j < 32u; j++) {
                float v = pg[j];
                sum_abs += fabsf(v);
                if (v >= 0.0f) b0 |= (1u << j);
            }
            for (uint32_t j = 0; j < 32u; j++) {
                float v = pg[j + 32u];
                sum_abs += fabsf(v);
                if (v >= 0.0f) b1 |= (1u << j);
            }
            dst->d[g] = muse_f32_to_fp16(sum_abs * (1.0f / 64.0f));
            dst->bits[g * 2u + 0u] = b0;
            dst->bits[g * 2u + 1u] = b1;
        }
    }
}

/* The matrix must have the size that the header of the model gives. A file can store it with two
 * dimensions or with four, of which the last two are 1. */
static const muse_gguf_tensor *find_output(const muse_gguf *g) {
    const muse_gguf_tensor *t = muse_gguf_find(g, "output.weight");
    if (t && t->dims[0] == g->n_embd && t->dims[1] == g->n_vocab && t->dims[2] == 1 && t->dims[3] == 1 &&
        g->n_embd % 256u == 0 && g->n_embd <= MAX_EMBD) return t;
    fprintf(stderr, "[muse_gguf] no usable output.weight\n");
    return NULL;
}

bool muse_q1f_valid(const muse_gguf *g, const char *q1f_path, uint64_t *out_bytes) {
    const muse_gguf_tensor *tout = find_output(g);
    if (!tout) return false;
    int fd = open(q1f_path, O_RDONLY);
    if (fd < 0) return false;
    muse_q1f_header hdr;
    ssize_t n = read(fd, &hdr, sizeof(hdr));
    struct stat st;
    int sok = fstat(fd, &st);
    close(fd);
    if (n != (ssize_t)sizeof(hdr) || sok != 0) return false;
    uint64_t expect = (uint64_t)g->n_vocab * (g->n_embd / 256u) * sizeof(muse_blk_q1f);
    if (hdr.magic != MUSE_Q1F_MAGIC || hdr.version != 1u) return false;
    if (hdr.n_vocab != g->n_vocab || hdr.n_embd != g->n_embd) return false;
    if (hdr.output_type != tout->type || hdr.output_gguf_off != g->data_offset + tout->offset) return false;
    if (hdr.q1f_bytes != expect || (uint64_t)st.st_size != sizeof(hdr) + expect) return false;
    if (out_bytes) *out_bytes = expect;
    return true;
}

int muse_build_q1f_file(const muse_gguf *g, const char *q1f_path) {
    const muse_gguf_tensor *tout = find_output(g);
    if (!tout) return -1;
    uint32_t nv = g->n_vocab, k = g->n_embd;
    size_t row_in_bytes  = muse_ggml_row_bytes(tout->type, k);
    size_t row_out_bytes = (k / 256u) * sizeof(muse_blk_q1f);
    uint64_t q1f_bytes   = (uint64_t)nv * row_out_bytes;

    char tmp_path[512];
    int len = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%d", q1f_path, (int)getpid());
    if (len < 0 || (size_t)len >= sizeof(tmp_path)) { fprintf(stderr, "[muse_gguf] path too long\n"); return -1; }
    int out_fd = open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (out_fd < 0) { perror("muse_build_q1f_file open"); return -1; }

    muse_q1f_header hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = MUSE_Q1F_MAGIC;
    hdr.version = 1u;
    hdr.n_vocab = nv;
    hdr.n_embd  = k;
    hdr.output_type = tout->type;
    hdr.output_gguf_off = g->data_offset + tout->offset;
    hdr.q1f_bytes = q1f_bytes;
    if (write(out_fd, &hdr, sizeof(hdr)) != (ssize_t)sizeof(hdr)) { close(out_fd); unlink(tmp_path); return -1; }

    /* 1024 rows at a time, to need little memory */
    const uint32_t BATCH = 1024u;
    uint8_t *in_buf  = malloc(BATCH * row_in_bytes);
    uint8_t *out_buf = malloc(BATCH * row_out_bytes);
    if (!in_buf || !out_buf) { free(in_buf); free(out_buf); close(out_fd); unlink(tmp_path); return -1; }

    uint64_t base_off = g->data_offset + tout->offset;
    for (uint32_t r0 = 0; r0 < nv; r0 += BATCH) {
        uint32_t rn = (nv - r0 < BATCH) ? (nv - r0) : BATCH;
        size_t need = (size_t)rn * row_in_bytes;
        uint8_t *p = in_buf;
        uint64_t off = base_off + (uint64_t)r0 * row_in_bytes;
        size_t rem = need;
        while (rem > 0) {
            ssize_t nr = pread(g->fd, p, rem, (off_t)off);
            if (nr <= 0) { free(in_buf); free(out_buf); close(out_fd); unlink(tmp_path); return -1; }
            p += nr; off += (uint64_t)nr; rem -= (size_t)nr;
        }
        #pragma omp parallel for schedule(static) num_threads(4)
        for (uint32_t r = 0; r < rn; r++) {
            float frow[MAX_EMBD];
            muse_dequant_row(tout->type, in_buf + (size_t)r * row_in_bytes, frow, k);
            pack_row_q1f(frow, k, (muse_blk_q1f *)(out_buf + (size_t)r * row_out_bytes));
        }
        size_t wneed = (size_t)rn * row_out_bytes;
        const uint8_t *wp = out_buf;
        while (wneed > 0) {
            ssize_t nw = write(out_fd, wp, wneed);
            if (nw <= 0) { free(in_buf); free(out_buf); close(out_fd); unlink(tmp_path); return -1; }
            wp += nw; wneed -= (size_t)nw;
        }
    }

    free(in_buf);
    free(out_buf);
    close(out_fd);
    if (rename(tmp_path, q1f_path) != 0) { perror("rename q1f"); unlink(tmp_path); return -1; }
    fprintf(stderr, "[muse_gguf] wrote %s (%.1f MiB)\n",
            q1f_path, (double)q1f_bytes / (1024.0 * 1024.0));
    return 0;
}
