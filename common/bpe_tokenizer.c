#define _GNU_SOURCE
#include "bpe_tokenizer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>

/* ---------------- Open-addressing hash tables ---------------- */

static inline uint64_t fnv1a(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    return h ? h : 1ULL;
}

typedef struct {
    uint64_t hash;
    int32_t  id;
} tok_slot;

typedef struct {
    uint64_t key;   /* ((uint64_t)left << 32) | (uint32_t)right, +1 so 0=empty */
    int32_t  rank;  /* lower = higher priority */
    int32_t  merged_id;
} merge_slot;

typedef struct {
    const char *str;
    size_t      len;
    int32_t     id;
} special_entry;

struct bpe_tokenizer {
    uint32_t n_vocab;
    char   **vocab_raw;     /* GPT-2 unicode string per token */
    uint32_t *vocab_raw_len;
    char   **vocab_bytes;   /* Decoded raw bytes per token */
    uint32_t *vocab_bytes_len;
    int32_t *token_types;

    char    *raw_arena;
    char    *bytes_arena;

    /* Token string -> id hash table */
    tok_slot *tok_ht;
    uint32_t  tok_ht_mask;

    /* Merge (id1, id2) -> (rank, merged_id) hash table */
    merge_slot *merge_ht;
    uint32_t    merge_ht_mask;

    /* Byte -> GPT-2 UTF-8 string (1 or 2 bytes) and reverse */
    char     b2u_str[256][4];
    uint8_t  b2u_len[256];
    int16_t  u2b[512]; /* unicode codepoint (0..511) -> byte (0..255) or -1 */
    int32_t  byte_tok_id[256];

    special_entry *specials;
    int            n_specials;
    int32_t        eos_id;

    bpe_options    opts;
};

static void init_gpt2_byte_map(bpe_tokenizer *t) {
    for (int i = 0; i < 512; i++) t->u2b[i] = -1;
    int bs[256], cs[256], n = 0;
    for (int b = 33; b <= 126; b++) { bs[n] = b; cs[n] = b; n++; }
    for (int b = 161; b <= 172; b++) { bs[n] = b; cs[n] = b; n++; }
    for (int b = 174; b <= 255; b++) { bs[n] = b; cs[n] = b; n++; }
    int extra = 0;
    for (int b = 0; b < 256; b++) {
        int found = 0;
        for (int i = 0; i < n; i++) if (bs[i] == b) { found = 1; break; }
        if (!found) { bs[n] = b; cs[n] = 256 + extra++; n++; }
    }
    for (int i = 0; i < 256; i++) {
        int b = bs[i], cp = cs[i];
        t->u2b[cp] = (int16_t)b;
        if (cp < 0x80) {
            t->b2u_str[b][0] = (char)cp;
            t->b2u_str[b][1] = 0;
            t->b2u_len[b] = 1;
        } else {
            t->b2u_str[b][0] = (char)(0xC0 | (cp >> 6));
            t->b2u_str[b][1] = (char)(0x80 | (cp & 0x3F));
            t->b2u_str[b][2] = 0;
            t->b2u_len[b] = 2;
        }
    }
}

static size_t decode_gpt2_str(const bpe_tokenizer *t, const char *s, size_t len, char *out) {
    size_t pos = 0, olen = 0;
    const uint8_t *p = (const uint8_t *)s;
    while (pos < len) {
        uint32_t cp = 0;
        if ((p[pos] & 0x80) == 0) {
            cp = p[pos++];
        } else if ((p[pos] & 0xE0) == 0xC0 && pos + 1 < len) {
            cp = ((uint32_t)(p[pos] & 0x1F) << 6) | (p[pos + 1] & 0x3F);
            pos += 2;
        } else if ((p[pos] & 0xF0) == 0xE0 && pos + 2 < len) {
            cp = ((uint32_t)(p[pos] & 0x0F) << 12) | ((uint32_t)(p[pos + 1] & 0x3F) << 6) | (p[pos + 2] & 0x3F);
            pos += 3;
        } else {
            out[olen++] = (char)p[pos++];
            continue;
        }
        if (cp < 512 && t->u2b[cp] >= 0) {
            out[olen++] = (char)t->u2b[cp];
        } else {
            /* fallback: copy raw UTF-8 */
            if (cp < 0x80) out[olen++] = (char)cp;
            else if (cp < 0x800) { out[olen++] = (char)(0xC0 | (cp >> 6)); out[olen++] = (char)(0x80 | (cp & 0x3F)); }
            else { out[olen++] = (char)(0xE0 | (cp >> 12)); out[olen++] = (char)(0x80 | ((cp >> 6) & 0x3F)); out[olen++] = (char)(0x80 | (cp & 0x3F)); }
        }
    }
    return olen;
}

static int32_t tok_ht_find(const bpe_tokenizer *t, const char *s, size_t len) {
    uint64_t h = fnv1a(s, len);
    uint32_t idx = (uint32_t)h & t->tok_ht_mask;
    for (;;) {
        tok_slot sl = t->tok_ht[idx];
        if (sl.hash == 0) return -1;
        if (sl.hash == h && t->vocab_raw_len[sl.id] == len && memcmp(t->vocab_raw[sl.id], s, len) == 0) {
            return sl.id;
        }
        idx = (idx + 1u) & t->tok_ht_mask;
    }
}

static void tok_ht_insert(bpe_tokenizer *t, int32_t id) {
    uint64_t h = fnv1a(t->vocab_raw[id], t->vocab_raw_len[id]);
    uint32_t idx = (uint32_t)h & t->tok_ht_mask;
    while (t->tok_ht[idx].hash != 0) idx = (idx + 1u) & t->tok_ht_mask;
    t->tok_ht[idx].hash = h;
    t->tok_ht[idx].id = id;
}

static inline uint64_t mix64(uint64_t k) {
    k ^= k >> 33; k *= 0xff51afd7ed558ccdULL; k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL; k ^= k >> 33;
    return k;
}

static void merge_ht_insert(bpe_tokenizer *t, int32_t a, int32_t b, int32_t rank, int32_t merged_id) {
    uint64_t key = (((uint64_t)(uint32_t)a << 32) | (uint32_t)b) + 1ULL;
    uint32_t idx = (uint32_t)mix64(key) & t->merge_ht_mask;
    while (t->merge_ht[idx].key != 0) {
        if (t->merge_ht[idx].key == key) return; /* keep earlier (higher priority) rank */
        idx = (idx + 1u) & t->merge_ht_mask;
    }
    t->merge_ht[idx].key = key;
    t->merge_ht[idx].rank = rank;
    t->merge_ht[idx].merged_id = merged_id;
}

static inline int merge_ht_find(const bpe_tokenizer *t, int32_t a, int32_t b, int32_t *rank, int32_t *merged_id) {
    uint64_t key = (((uint64_t)(uint32_t)a << 32) | (uint32_t)b) + 1ULL;
    uint32_t idx = (uint32_t)mix64(key) & t->merge_ht_mask;
    for (;;) {
        uint64_t k = t->merge_ht[idx].key;
        if (k == 0) return 0;
        if (k == key) {
            *rank = t->merge_ht[idx].rank;
            *merged_id = t->merge_ht[idx].merged_id;
            return 1;
        }
        idx = (idx + 1u) & t->merge_ht_mask;
    }
}

/* GGUF reader helpers */
typedef struct { const uint8_t *p; size_t pos; } gr;
static uint32_t gr_u32(gr *r) { uint32_t v; memcpy(&v, r->p + r->pos, 4); r->pos += 4; return v; }
static uint64_t gr_u64(gr *r) { uint64_t v; memcpy(&v, r->p + r->pos, 8); r->pos += 8; return v; }
static size_t gr_scsz(uint32_t t) {
    switch (t) { case 0: case 1: case 7: return 1; case 2: case 3: return 2; case 4: case 5: case 6: return 4; case 10: case 11: case 12: return 8; default: return 0; }
}
static void gr_skip(gr *r, uint32_t t) {
    if (t == 8) { r->pos += (size_t)gr_u64(r); return; }
    if (t == 9) {
        uint32_t et = gr_u32(r); uint64_t cnt = gr_u64(r);
        if (et == 8) { for (uint64_t i = 0; i < cnt; i++) r->pos += (size_t)gr_u64(r); }
        else r->pos += (size_t)cnt * gr_scsz(et);
        return;
    }
    r->pos += gr_scsz(t);
}

static int cmp_special_desc(const void *a, const void *b) {
    const special_entry *sa = (const special_entry *)a, *sb = (const special_entry *)b;
    if (sb->len != sa->len) return (sb->len > sa->len) ? 1 : -1;
    return strcmp(sa->str, sb->str);
}

bpe_tokenizer *bpe_load_gguf(const char *gguf_path, bpe_options opts) {
    int fd = open(gguf_path, O_RDONLY);
    if (fd < 0) { perror("tokenizer: open gguf"); return NULL; }
    struct stat st; fstat(fd, &st);
    /* Only need first 64 MB for GGUF header + vocab + merges */
    size_t map_sz = (size_t)st.st_size < (64ULL << 20) ? (size_t)st.st_size : (64ULL << 20);
    const uint8_t *mp = mmap(NULL, map_sz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mp == MAP_FAILED) return NULL;

    bpe_tokenizer *t = calloc(1, sizeof(bpe_tokenizer));
    init_gpt2_byte_map(t);
    t->opts = opts;
    t->eos_id = -1;

    gr r = { mp, 4 };
    (void)gr_u32(&r); /* ver */
    (void)gr_u64(&r); /* nt */
    uint64_t nkv = gr_u64(&r);

    size_t merges_pos = 0;
    uint64_t n_merges = 0;

    for (uint64_t i = 0; i < nkv; i++) {
        uint64_t klen = gr_u64(&r);
        const char *kptr = (const char *)(r.p + r.pos);
        r.pos += (size_t)klen;
        uint32_t vt = gr_u32(&r);

        if (klen == 27 && memcmp(kptr, "tokenizer.ggml.eos_token_id", 27) == 0) {
            t->eos_id = (int32_t)gr_u32(&r);
        } else if (klen == 21 && memcmp(kptr, "tokenizer.ggml.tokens", 21) == 0 && vt == 9) {
            uint32_t et = gr_u32(&r); (void)et;
            uint64_t cnt = gr_u64(&r);
            t->n_vocab = (uint32_t)cnt;
            /* Two-pass into single flat arena */
            size_t save = r.pos, total_str = 0;
            for (uint64_t j = 0; j < cnt; j++) { uint64_t l = gr_u64(&r); total_str += (size_t)l + 1; r.pos += (size_t)l; }
            r.pos = save;
            t->raw_arena       = malloc(total_str);
            t->bytes_arena     = malloc(total_str);
            t->vocab_raw       = malloc(cnt * sizeof(char *));
            t->vocab_raw_len   = malloc(cnt * sizeof(uint32_t));
            t->vocab_bytes     = malloc(cnt * sizeof(char *));
            t->vocab_bytes_len = malloc(cnt * sizeof(uint32_t));

            uint32_t ht_sz = 1u;
            while (ht_sz < t->n_vocab * 2u) ht_sz <<= 1;
            t->tok_ht = calloc(ht_sz, sizeof(tok_slot));
            t->tok_ht_mask = ht_sz - 1u;

            char *ra = t->raw_arena, *ba = t->bytes_arena;
            for (uint64_t j = 0; j < cnt; j++) {
                uint64_t l = gr_u64(&r);
                memcpy(ra, r.p + r.pos, (size_t)l);
                ra[l] = 0;
                t->vocab_raw[j] = ra;
                t->vocab_raw_len[j] = (uint32_t)l;
                ra += l + 1;
                r.pos += (size_t)l;

                size_t bl = decode_gpt2_str(t, t->vocab_raw[j], (size_t)l, ba);
                ba[bl] = 0;
                t->vocab_bytes[j] = ba;
                t->vocab_bytes_len[j] = (uint32_t)bl;
                ba += bl + 1;

                tok_ht_insert(t, (int32_t)j);
            }
        } else if (klen == 25 && memcmp(kptr, "tokenizer.ggml.token_type", 25) == 0 && vt == 9) {
            uint32_t et = gr_u32(&r); (void)et;
            uint64_t cnt = gr_u64(&r);
            t->token_types = malloc(cnt * sizeof(int32_t));
            memcpy(t->token_types, r.p + r.pos, cnt * sizeof(int32_t));
            r.pos += cnt * sizeof(int32_t);
        } else if (klen == 21 && memcmp(kptr, "tokenizer.ggml.merges", 21) == 0 && vt == 9) {
            uint32_t et = gr_u32(&r); (void)et;
            n_merges = gr_u64(&r);
            merges_pos = r.pos;
            for (uint64_t j = 0; j < n_merges; j++) r.pos += (size_t)gr_u64(&r);
        } else {
            gr_skip(&r, vt);
        }
    }

    /* Fix decoded bytes for control/special tokens (keep literal string, not GPT-2 decoded) */
    int n_spec = 0;
    for (uint32_t i = 0; i < t->n_vocab; i++) {
        if (t->token_types && t->token_types[i] == 3) n_spec++;
    }
    t->specials = malloc((size_t)(n_spec + 1) * sizeof(special_entry));
    t->n_specials = 0;
    for (uint32_t i = 0; i < t->n_vocab; i++) {
        if (t->token_types && t->token_types[i] == 3 && t->vocab_raw_len[i] > 0) {
            t->vocab_bytes[i]     = t->vocab_raw[i];
            t->vocab_bytes_len[i] = t->vocab_raw_len[i];
            t->specials[t->n_specials].str = t->vocab_raw[i];
            t->specials[t->n_specials].len = t->vocab_raw_len[i];
            t->specials[t->n_specials].id  = (int32_t)i;
            t->n_specials++;
        }
    }
    qsort(t->specials, (size_t)t->n_specials, sizeof(special_entry), cmp_special_desc);

    /* Byte -> single-byte token id */
    for (int b = 0; b < 256; b++) {
        t->byte_tok_id[b] = tok_ht_find(t, t->b2u_str[b], t->b2u_len[b]);
    }

    /* Build merge hash table */
    uint32_t mht_sz = 1u;
    while (mht_sz < (uint32_t)n_merges * 2u) mht_sz <<= 1;
    t->merge_ht = calloc(mht_sz, sizeof(merge_slot));
    t->merge_ht_mask = mht_sz - 1u;

    if (merges_pos > 0) {
        gr mr = { mp, merges_pos };
        char comb[512];
        for (uint64_t j = 0; j < n_merges; j++) {
            uint64_t l = gr_u64(&mr);
            const char *s = (const char *)(mr.p + mr.pos);
            mr.pos += (size_t)l;
            const char *sp = memchr(s, ' ', (size_t)l);
            if (!sp) continue;
            size_t l1 = (size_t)(sp - s);
            size_t l2 = (size_t)l - l1 - 1;
            if (l1 + l2 >= sizeof(comb)) continue;
            int32_t id1 = tok_ht_find(t, s, l1);
            int32_t id2 = tok_ht_find(t, sp + 1, l2);
            if (id1 < 0 || id2 < 0) continue;
            memcpy(comb, s, l1);
            memcpy(comb + l1, sp + 1, l2);
            int32_t mid = tok_ht_find(t, comb, l1 + l2);
            if (mid >= 0) merge_ht_insert(t, id1, id2, (int32_t)j, mid);
        }
    }

    munmap((void *)mp, map_sz);
    return t;
}

void bpe_free(bpe_tokenizer *t) {
    if (!t) return;
    free(t->raw_arena); free(t->bytes_arena);
    free(t->vocab_raw); free(t->vocab_raw_len);
    free(t->vocab_bytes); free(t->vocab_bytes_len);
    free(t->token_types); free(t->tok_ht); free(t->merge_ht); free(t->specials);
    free(t);
}

/* The token that is exactly this piece, or -1. No token is longer than the buffer. */
static int32_t find_whole_piece(const bpe_tokenizer *t, const uint8_t *bytes, size_t len) {
    char raw[512];
    size_t n = 0;
    for (size_t i = 0; i < len; i++) {
        uint8_t l = t->b2u_len[bytes[i]];
        if (n + l > sizeof(raw)) return -1;
        memcpy(raw + n, t->b2u_str[bytes[i]], l);
        n += l;
    }
    return tok_ht_find(t, raw, n);
}

/* Exact BPE merge over a single pre-tokenized chunk */
static int bpe_encode_chunk(const bpe_tokenizer *t, const uint8_t *bytes, size_t len, int32_t *out, int max_out) {
    if (len == 0) return 0;
    if (t->opts.whole_pieces) {
        int32_t id = find_whole_piece(t, bytes, len);
        if (id >= 0) {
            if (out && max_out > 0) out[0] = id;
            return 1;
        }
    }
    /* Small fast stack buffer for typical words (<= 256 bytes) */
    int32_t stack_ids[256];
    int32_t *ids = (len <= 256) ? stack_ids : malloc(len * sizeof(int32_t));
    size_t n = 0;
    for (size_t i = 0; i < len; i++) {
        int32_t id = t->byte_tok_id[bytes[i]];
        if (id >= 0) ids[n++] = id;
    }

    while (n >= 2) {
        int32_t best_rank = INT32_MAX;
        int32_t best_mid  = -1;
        size_t  best_pos  = 0;
        for (size_t i = 0; i + 1 < n; i++) {
            int32_t r, mid;
            if (merge_ht_find(t, ids[i], ids[i + 1], &r, &mid)) {
                if (r < best_rank) { best_rank = r; best_mid = mid; best_pos = i; }
            }
        }
        if (best_mid < 0) break;
        /* Merge ALL adjacent occurrences of the winning pair left-to-right (standard BPE) */
        int32_t a = ids[best_pos], b = ids[best_pos + 1];
        size_t w = 0;
        for (size_t i = 0; i < n; ) {
            if (i + 1 < n && ids[i] == a && ids[i + 1] == b) {
                ids[w++] = best_mid;
                i += 2;
            } else {
                ids[w++] = ids[i++];
            }
        }
        n = w;
    }

    if (out && max_out > 0) {
        size_t cp = n < (size_t)max_out ? n : (size_t)max_out;
        memcpy(out, ids, cp * sizeof(int32_t));
    }
    if (ids != stack_ids) free(ids);
    return (int)n;
}

/* Cut the text into pieces the way the model expects, then merge each piece. */
static int encode_plain(const bpe_tokenizer *t, const uint8_t *s, size_t len, int32_t *out, int max_out) {
    int total = 0;
    for (size_t i = 0; i < len; ) {
        size_t piece = t->opts.split(s + i, len - i);
        total += bpe_encode_chunk(t, s + i, piece,
                                  out ? (out + total) : NULL,
                                  out ? (max_out - total) : 0);
        i += piece;
        if (out && total >= max_out) break;
    }
    return total;
}

int bpe_encode(const bpe_tokenizer *t, const char *text, size_t len,
                  int32_t *out, int max_out, bool allow_special) {
    if (!allow_special) {
        return encode_plain(t, (const uint8_t *)text, len, out, max_out);
    }
    int total = 0;
    size_t pos = 0;
    while (pos < len) {
        /* Scan for earliest matching special token starting with '<' */
        size_t best_off = len;
        int    best_sp  = -1;
        for (size_t p = pos; p < len; p++) {
            if (text[p] != '<') continue;
            for (int s = 0; s < t->n_specials; s++) {
                size_t sl = t->specials[s].len;
                if (p + sl <= len && memcmp(text + p, t->specials[s].str, sl) == 0) {
                    best_off = p; best_sp = s; goto found;
                }
            }
        }
    found:
        if (best_off > pos) {
            total += encode_plain(t, (const uint8_t *)(text + pos), best_off - pos,
                                  out ? (out + total) : NULL, out ? (max_out - total) : 0);
        }
        if (best_sp >= 0) {
            if (out && total < max_out) out[total] = t->specials[best_sp].id;
            total++;
            pos = best_off + t->specials[best_sp].len;
        } else {
            break;
        }
    }
    return total;
}

size_t bpe_decode_id(const bpe_tokenizer *t, int32_t id, char *buf, size_t cap) {
    if (id < 0 || (uint32_t)id >= t->n_vocab) return 0;
    size_t l = t->vocab_bytes_len[id];
    if (l >= cap) l = cap - 1;
    memcpy(buf, t->vocab_bytes[id], l);
    buf[l] = 0;
    return l;
}

int32_t  bpe_eos_id(const bpe_tokenizer *t)      { return t->eos_id; }
uint32_t bpe_vocab_size(const bpe_tokenizer *t)  { return t->n_vocab; }
int32_t  bpe_find_special(const bpe_tokenizer *t, const char *str) {
    size_t l = strlen(str);
    for (int i = 0; i < t->n_specials; i++) {
        if (t->specials[i].len == l && memcmp(t->specials[i].str, str, l) == 0) return t->specials[i].id;
    }
    return -1;
}
