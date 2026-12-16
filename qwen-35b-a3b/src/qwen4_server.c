#define _GNU_SOURCE
#include "qwen4_engine.h"
#include "qwen4_vision.h"

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <ctype.h>
#include <errno.h>
#include <signal.h>
#include <time.h>
#include <unistd.h>
#include <poll.h>
#include <pthread.h>
#include <malloc.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>

/* Special token IDs for Qwen4 */
#define TOK_ENDOFTEXT    248044
#define TOK_IM_START     248045
#define TOK_IM_END       248046
#define TOK_VISION_START 248053
#define TOK_VISION_END   248054
#define TOK_IMAGE_PAD    248056
#define TOK_TOOL_CALL    248058
#define TOK_TOOL_END     248059
#define TOK_THINK        248068
#define TOK_THINK_END    248069

static volatile sig_atomic_t g_stop = 0;
static void on_signal(int sig) { (void)sig; g_stop = 1; }

static double srv_mono_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static double srv_wall_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static const char *g_progress_file = NULL;

static void write_progress_json(const char *phase, uint64_t req_seq,
                                uint32_t done, uint32_t total, uint32_t cached, double tps) {
    if (!g_progress_file || !g_progress_file[0]) return;
    char buf[256];
    int n = snprintf(buf, sizeof(buf),
        "{\"phase\":\"%s\",\"req\":%llu,\"done\":%u,\"total\":%u,\"cached\":%u,\"tps\":%.1f,\"ts\":%.3f}\n",
        phase, (unsigned long long)req_seq, done, total, cached, tps, srv_wall_s());
    if (n <= 0 || n >= (int)sizeof(buf)) return;
    char tmp_path[1040];
    int pl = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", g_progress_file);
    if (pl <= 0 || pl >= (int)sizeof(tmp_path)) return;
    FILE *f = fopen(tmp_path, "wb");
    if (!f) return;
    fwrite(buf, 1, (size_t)n, f);
    fclose(f);
    rename(tmp_path, g_progress_file);
}

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* ---------------- Growable byte buffer ---------------- */

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} sbuf;

static void sb_init(sbuf *b, size_t cap) {
    b->cap = cap ? cap : 256;
    b->data = malloc(b->cap);
    b->len = 0;
    if (b->data) b->data[0] = '\0';
}
static void sb_free(sbuf *b) { free(b->data); b->data = NULL; b->len = b->cap = 0; }
static void sb_clear(sbuf *b) { b->len = 0; if (b->data) b->data[0] = '\0'; }
static void sb_reserve(sbuf *b, size_t extra) {
    if (b->len + extra + 1 <= b->cap) return;
    size_t nc = b->cap ? b->cap : 256;
    while (nc < b->len + extra + 1) nc *= 2;
    b->data = realloc(b->data, nc);
    b->cap = nc;
}
static void sb_append(sbuf *b, const char *s, size_t n) {
    if (!n) return;
    sb_reserve(b, n);
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
}
static void sb_puts(sbuf *b, const char *s) { sb_append(b, s, strlen(s)); }
static void sb_putc(sbuf *b, char c) { sb_reserve(b, 1); b->data[b->len++] = c; b->data[b->len] = '\0'; }

static void sb_append_json_str_body(sbuf *b, const char *s, size_t n) {
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
            case '"':  sb_append(b, "\\\"", 2); break;
            case '\\': sb_append(b, "\\\\", 2); break;
            case '\b': sb_append(b, "\\b", 2); break;
            case '\f': sb_append(b, "\\f", 2); break;
            case '\n': sb_append(b, "\\n", 2); break;
            case '\r': sb_append(b, "\\r", 2); break;
            case '\t': sb_append(b, "\\t", 2); break;
            default:
                if (c < 0x20) {
                    char esc[8];
                    snprintf(esc, sizeof(esc), "\\u%04x", c);
                    sb_append(b, esc, 6);
                } else {
                    sb_putc(b, (char)c);
                }
        }
    }
}

static void sb_append_json_str(sbuf *b, const char *s, size_t n) {
    sb_putc(b, '"');
    sb_append_json_str_body(b, s, n);
    sb_putc(b, '"');
}

/* ---------------- Minimal Recursive-Descent JSON Parser ---------------- */

typedef enum { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } jtype;

typedef struct jval jval;
struct jval {
    jtype       type;
    bool        bval;
    double      nval;
    char       *sval;
    size_t      slen;
    const char *raw;     /* slice into input JSON string */
    size_t      raw_len;
    jval       *items;   /* for ARR / OBJ values */
    char      **keys;    /* for OBJ keys */
    size_t      count;
};

typedef struct {
    const char *s;
    size_t      len;
    size_t      pos;
} jparser;

static void jskip_ws(jparser *p) {
    while (p->pos < p->len) {
        char c = p->s[p->pos];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') p->pos++;
        else break;
    }
}

static void jval_free(jval *v) {
    if (!v) return;
    if (v->type == J_STR) free(v->sval);
    else if (v->type == J_ARR) {
        for (size_t i = 0; i < v->count; i++) jval_free(&v->items[i]);
        free(v->items);
    } else if (v->type == J_OBJ) {
        for (size_t i = 0; i < v->count; i++) {
            free(v->keys[i]);
            jval_free(&v->items[i]);
        }
        free(v->keys);
        free(v->items);
    }
}

static int hex4(const char *p) {
    int v = 0;
    for (int i = 0; i < 4; i++) {
        char c = p[i];
        int d = (c >= '0' && c <= '9') ? (c - '0') :
                (c >= 'a' && c <= 'f') ? (c - 'a' + 10) :
                (c >= 'A' && c <= 'F') ? (c - 'A' + 10) : -1;
        if (d < 0) return -1;
        v = (v << 4) | d;
    }
    return v;
}

static void append_utf8(sbuf *b, uint32_t cp) {
    if (cp <= 0x7F) {
        sb_putc(b, (char)cp);
    } else if (cp <= 0x7FF) {
        sb_putc(b, (char)(0xC0 | (cp >> 6)));
        sb_putc(b, (char)(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        sb_putc(b, (char)(0xE0 | (cp >> 12)));
        sb_putc(b, (char)(0x80 | ((cp >> 6) & 0x3F)));
        sb_putc(b, (char)(0x80 | (cp & 0x3F)));
    } else {
        sb_putc(b, (char)(0xF0 | (cp >> 18)));
        sb_putc(b, (char)(0x80 | ((cp >> 12) & 0x3F)));
        sb_putc(b, (char)(0x80 | ((cp >> 6) & 0x3F)));
        sb_putc(b, (char)(0x80 | (cp & 0x3F)));
    }
}

static bool jparse_string_raw(jparser *p, char **out_s, size_t *out_len) {
    if (p->pos >= p->len || p->s[p->pos] != '"') return false;
    p->pos++;
    sbuf b; sb_init(&b, 64);
    while (p->pos < p->len) {
        char c = p->s[p->pos++];
        if (c == '"') {
            *out_s = b.data;
            if (out_len) *out_len = b.len;
            return true;
        }
        if (c == '\\') {
            if (p->pos >= p->len) { sb_free(&b); return false; }
            char e = p->s[p->pos++];
            switch (e) {
                case '"':  sb_putc(&b, '"'); break;
                case '\\': sb_putc(&b, '\\'); break;
                case '/':  sb_putc(&b, '/'); break;
                case 'b':  sb_putc(&b, '\b'); break;
                case 'f':  sb_putc(&b, '\f'); break;
                case 'n':  sb_putc(&b, '\n'); break;
                case 'r':  sb_putc(&b, '\r'); break;
                case 't':  sb_putc(&b, '\t'); break;
                case 'u': {
                    if (p->pos + 4 > p->len) { sb_free(&b); return false; }
                    int hi = hex4(p->s + p->pos);
                    if (hi < 0) { sb_free(&b); return false; }
                    p->pos += 4;
                    uint32_t cp = (uint32_t)hi;
                    if (cp >= 0xD800 && cp <= 0xDBFF && p->pos + 6 <= p->len &&
                        p->s[p->pos] == '\\' && p->s[p->pos + 1] == 'u') {
                        int lo = hex4(p->s + p->pos + 2);
                        if (lo >= 0xDC00 && lo <= 0xDFFF) {
                            p->pos += 6;
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | ((uint32_t)lo - 0xDC00u));
                        }
                    }
                    append_utf8(&b, cp);
                    break;
                }
                default: sb_putc(&b, e); break;
            }
        } else {
            sb_putc(&b, c);
        }
    }
    sb_free(&b);
    return false;
}

static bool jparse_val(jparser *p, jval *out, int depth);

static bool jparse_val(jparser *p, jval *out, int depth) {
    memset(out, 0, sizeof(*out));
    if (depth > 64) return false;
    jskip_ws(p);
    if (p->pos >= p->len) return false;
    size_t start = p->pos;
    char c = p->s[p->pos];

    if (c == 'n' && p->pos + 4 <= p->len && memcmp(p->s + p->pos, "null", 4) == 0) {
        p->pos += 4;
        out->type = J_NULL;
    } else if (c == 't' && p->pos + 4 <= p->len && memcmp(p->s + p->pos, "true", 4) == 0) {
        p->pos += 4;
        out->type = J_BOOL; out->bval = true;
    } else if (c == 'f' && p->pos + 5 <= p->len && memcmp(p->s + p->pos, "false", 5) == 0) {
        p->pos += 5;
        out->type = J_BOOL; out->bval = false;
    } else if (c == '"') {
        out->type = J_STR;
        if (!jparse_string_raw(p, &out->sval, &out->slen)) return false;
    } else if (c == '[') {
        p->pos++;
        out->type = J_ARR;
        size_t cap = 0;
        jskip_ws(p);
        if (p->pos < p->len && p->s[p->pos] == ']') { p->pos++; }
        else {
            for (;;) {
                if (out->count == cap) {
                    cap = cap ? cap * 2 : 8;
                    out->items = realloc(out->items, cap * sizeof(jval));
                }
                if (!jparse_val(p, &out->items[out->count], depth + 1)) { jval_free(out); return false; }
                out->count++;
                jskip_ws(p);
                if (p->pos < p->len && p->s[p->pos] == ',') { p->pos++; continue; }
                if (p->pos < p->len && p->s[p->pos] == ']') { p->pos++; break; }
                jval_free(out); return false;
            }
        }
    } else if (c == '{') {
        p->pos++;
        out->type = J_OBJ;
        size_t cap = 0;
        jskip_ws(p);
        if (p->pos < p->len && p->s[p->pos] == '}') { p->pos++; }
        else {
            for (;;) {
                jskip_ws(p);
                char *key = NULL;
                if (!jparse_string_raw(p, &key, NULL)) { jval_free(out); return false; }
                jskip_ws(p);
                if (p->pos >= p->len || p->s[p->pos] != ':') { free(key); jval_free(out); return false; }
                p->pos++;
                if (out->count == cap) {
                    cap = cap ? cap * 2 : 8;
                    out->keys  = realloc(out->keys,  cap * sizeof(char *));
                    out->items = realloc(out->items, cap * sizeof(jval));
                }
                out->keys[out->count] = key;
                if (!jparse_val(p, &out->items[out->count], depth + 1)) {
                    free(key); jval_free(out); return false;
                }
                out->count++;
                jskip_ws(p);
                if (p->pos < p->len && p->s[p->pos] == ',') { p->pos++; continue; }
                if (p->pos < p->len && p->s[p->pos] == '}') { p->pos++; break; }
                jval_free(out); return false;
            }
        }
    } else if (c == '-' || (c >= '0' && c <= '9')) {
        char *end = NULL;
        double v = strtod(p->s + p->pos, &end);
        if (end == p->s + p->pos) return false;
        p->pos = (size_t)(end - p->s);
        out->type = J_NUM; out->nval = v;
    } else {
        return false;
    }
    out->raw = p->s + start;
    out->raw_len = p->pos - start;
    return true;
}

static const jval *jobj_get(const jval *obj, const char *key) {
    if (!obj || obj->type != J_OBJ) return NULL;
    for (size_t i = 0; i < obj->count; i++) {
        if (strcmp(obj->keys[i], key) == 0) return &obj->items[i];
    }
    return NULL;
}

static const char *jstr_or(const jval *v, const char *def) {
    return (v && v->type == J_STR && v->sval) ? v->sval : def;
}

/* ---------------- Qwen4 Chat Template & Anti-Injection Tokenization ---------------- */

typedef struct {
    int32_t *ids;
    size_t   len;
    size_t   cap;
} tok_vec;

static void tv_push(tok_vec *v, int32_t id) {
    if (v->len == v->cap) {
        v->cap = v->cap ? v->cap * 2 : 1024;
        v->ids = realloc(v->ids, v->cap * sizeof(int32_t));
    }
    v->ids[v->len++] = id;
}

static void tv_append(tok_vec *v, const int32_t *src, size_t n) {
    if (!src || n == 0) return;
    if (v->len + n > v->cap) {
        size_t ncap = v->cap ? v->cap * 2 : 1024;
        while (ncap < v->len + n) ncap *= 2;
        v->ids = realloc(v->ids, ncap * sizeof(int32_t));
        v->cap = ncap;
    }
    memcpy(v->ids + v->len, src, n * sizeof(int32_t));
    v->len += n;
}

static void tv_encode_text(tok_vec *v, const q4_tokenizer *tok, const char *s, size_t n, bool allow_special) {
    if (!s || n == 0) return;
    /* Encode in reasonable chunks so temporary buffer never overflows */
    size_t max_out = n + 64;
    int32_t *tmp = malloc(max_out * sizeof(int32_t));
    int nt = q4_tok_encode(tok, s, n, tmp, (int)max_out, allow_special);
    for (int i = 0; i < nt; i++) tv_push(v, tmp[i]);
    free(tmp);
}

static void extract_text_content(const jval *content, sbuf *out) {
    if (!content || content->type == J_NULL) return;
    if (content->type == J_STR) {
        sb_append(out, content->sval, content->slen);
    } else if (content->type == J_ARR) {
        for (size_t i = 0; i < content->count; i++) {
            const jval *it = &content->items[i];
            if (it->type == J_STR) {
                sb_append(out, it->sval, it->slen);
            } else if (it->type == J_OBJ) {
                const char *tp = jstr_or(jobj_get(it, "type"), "");
                if (strcmp(tp, "text") == 0) {
                    const jval *tx = jobj_get(it, "text");
                    if (tx && tx->type == J_STR) sb_append(out, tx->sval, tx->slen);
                }
            }
        }
    } else {
        sb_append(out, content->raw, content->raw_len);
    }
}

static void sb_trim_inplace(sbuf *b) {
    size_t st = 0;
    while (st < b->len && isspace((unsigned char)b->data[st])) st++;
    size_t en = b->len;
    while (en > st && isspace((unsigned char)b->data[en - 1])) en--;
    if (st > 0 && en > st) memmove(b->data, b->data + st, en - st);
    b->len = en - st;
    b->data[b->len] = '\0';
}

static void render_tool_calls_xml(const jval *tcs, sbuf *out) {
    if (!tcs || tcs->type != J_ARR) return;
    for (size_t i = 0; i < tcs->count; i++) {
        const jval *tc = &tcs->items[i];
        const jval *fn = jobj_get(tc, "function");
        const char *name = fn ? jstr_or(jobj_get(fn, "name"), "") : jstr_or(jobj_get(tc, "name"), "");
        const jval *args = fn ? jobj_get(fn, "arguments") : jobj_get(tc, "arguments");

        sb_puts(out, "<tool_call>\n<function=");
        sb_puts(out, name);
        sb_puts(out, ">\n");

        /* OpenAI passes arguments as JSON string; parse it if string */
        jval parsed_args;
        bool has_parsed = false;
        const jval *amap = NULL;
        if (args && args->type == J_OBJ) {
            amap = args;
        } else if (args && args->type == J_STR && args->slen > 0) {
            jparser ap = { args->sval, args->slen, 0 };
            if (jparse_val(&ap, &parsed_args, 0) && parsed_args.type == J_OBJ) {
                amap = &parsed_args;
                has_parsed = true;
            } else {
                jval_free(&parsed_args);
            }
        }
        if (amap) {
            for (size_t k = 0; k < amap->count; k++) {
                sb_puts(out, "<parameter=");
                sb_puts(out, amap->keys[k]);
                sb_puts(out, ">\n");
                const jval *av = &amap->items[k];
                if (av->type == J_STR) sb_append(out, av->sval, av->slen);
                else sb_append(out, av->raw, av->raw_len);
                sb_puts(out, "\n</parameter>\n");
            }
        }
        if (has_parsed) jval_free(&parsed_args);
        sb_puts(out, "</function>\n</tool_call>");
    }
}

/* ---------------- Exact Assistant-Turn Token Prefix Cache ----------------
 * Many OpenAI clients strip whitespace-only content (e.g. "\n\n" before <tool_call>)
 * and re-serialize tool_call arguments JSON, which changes token boundaries and
 * forces re-prefilling the entire previous assistant response on every tool call.
 * Caching the exact engine hist_tokens per generated assistant turn keyed by
 * (pos_after_think, hash(trimmed_reasoning, trimmed_content, tc_ids/names)) gives
 * full KV/SSM prefix cache reuse across multi-turn agent tool-call loops
 */
#define RESP_CACHE_MAX 256

typedef struct {
    char *id;
    char *name;
    char *args;
} emitted_tc;

typedef struct {
    size_t   pos_after_think;
    bool     had_think_end;
    uint64_t hash;
    int32_t *toks;
    size_t   n_toks;
} resp_cache_entry;

typedef struct {
    resp_cache_entry entries[RESP_CACHE_MAX];
    size_t           next_slot;
} resp_cache;

static inline uint64_t fnv1a_bytes(uint64_t h, const void *p, size_t n) {
    const unsigned char *s = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static inline uint64_t fnv1a_u32(uint64_t h, uint32_t v) {
    return fnv1a_bytes(h, &v, sizeof(v));
}

static void trim_span(const char *s, size_t n, const char **out_p, size_t *out_n) {
    while (n > 0 && isspace((unsigned char)*s)) { s++; n--; }
    while (n > 0 && isspace((unsigned char)s[n - 1])) { n--; }
    *out_p = s;
    *out_n = n;
}

static uint64_t hash_assistant_base(const char *r, size_t rl, const char *c, size_t cl) {
    const char *rp, *cp;
    size_t rlen, clen;
    trim_span(r ? r : "", rl, &rp, &rlen);
    trim_span(c ? c : "", cl, &cp, &clen);
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_u32(h, (uint32_t)rlen);
    h = fnv1a_bytes(h, rp, rlen);
    h = fnv1a_u32(h, 0x1Fu);
    h = fnv1a_u32(h, (uint32_t)clen);
    h = fnv1a_bytes(h, cp, clen);
    h = fnv1a_u32(h, 0x1Eu);
    return h;
}

static uint64_t hash_assistant_jval(const char *r, size_t rl, const char *c, size_t cl, const jval *tcs) {
    uint64_t h = hash_assistant_base(r, rl, c, cl);
    uint32_t nt = (tcs && tcs->type == J_ARR) ? (uint32_t)tcs->count : 0u;
    h = fnv1a_u32(h, nt);
    for (uint32_t i = 0; i < nt; i++) {
        const jval *tc = &tcs->items[i];
        const char *id = jstr_or(jobj_get(tc, "id"), "");
        const jval *fn = jobj_get(tc, "function");
        const char *nm = fn ? jstr_or(jobj_get(fn, "name"), "") : jstr_or(jobj_get(tc, "name"), "");
        size_t idl = strlen(id), nml = strlen(nm);
        h = fnv1a_u32(h, (uint32_t)idl);
        h = fnv1a_bytes(h, id, idl);
        h = fnv1a_u32(h, (uint32_t)nml);
        h = fnv1a_bytes(h, nm, nml);
    }
    return h;
}

static uint64_t hash_assistant_emitted(const char *r, size_t rl, const char *c, size_t cl,
                                       const emitted_tc *tcs, int n_tcs) {
    uint64_t h = hash_assistant_base(r, rl, c, cl);
    h = fnv1a_u32(h, (uint32_t)(n_tcs > 0 ? n_tcs : 0));
    for (int i = 0; i < n_tcs; i++) {
        const char *id = tcs[i].id ? tcs[i].id : "";
        const char *nm = tcs[i].name ? tcs[i].name : "";
        size_t idl = strlen(id), nml = strlen(nm);
        h = fnv1a_u32(h, (uint32_t)idl);
        h = fnv1a_bytes(h, id, idl);
        h = fnv1a_u32(h, (uint32_t)nml);
        h = fnv1a_bytes(h, nm, nml);
    }
    return h;
}

static const resp_cache_entry *resp_cache_find(const resp_cache *rc, size_t pos_after_think, uint64_t hash) {
    if (!rc) return NULL;
    for (size_t i = 0; i < RESP_CACHE_MAX; i++) {
        const resp_cache_entry *e = &rc->entries[i];
        if (e->toks && e->pos_after_think == pos_after_think && e->hash == hash) {
            return e;
        }
    }
    return NULL;
}

static void resp_cache_store(resp_cache *rc, size_t pos_after_think, bool had_think_end,
                             uint64_t hash, const int32_t *toks, size_t n_toks) {
    if (!rc || !toks || n_toks == 0) return;
    /* Reuse existing slot ONLY if same pos_after_think AND same hash (multi-session safe), else ring-buffer */
    size_t slot = RESP_CACHE_MAX;
    for (size_t i = 0; i < RESP_CACHE_MAX; i++) {
        if (rc->entries[i].toks && rc->entries[i].pos_after_think == pos_after_think &&
            rc->entries[i].hash == hash) {
            slot = i;
            break;
        }
    }
    if (slot == RESP_CACHE_MAX) {
        slot = rc->next_slot;
        rc->next_slot = (rc->next_slot + 1u) % RESP_CACHE_MAX;
    }
    resp_cache_entry *e = &rc->entries[slot];
    free(e->toks);
    e->toks = malloc(n_toks * sizeof(int32_t));
    if (!e->toks) { e->n_toks = 0; return; }
    memcpy(e->toks, toks, n_toks * sizeof(int32_t));
    e->pos_after_think = pos_after_think;
    e->had_think_end   = had_think_end;
    e->hash            = hash;
    e->n_toks          = n_toks;
}

static void resp_cache_free(resp_cache *rc) {
    if (!rc) return;
    for (size_t i = 0; i < RESP_CACHE_MAX; i++) {
        free(rc->entries[i].toks);
        rc->entries[i].toks = NULL;
        rc->entries[i].n_toks = 0;
    }
}

#define VIS_CACHE_MAX 4
typedef struct {
    uint64_t      hash;
    size_t        raw_len;
    q4_vision_out out;
    uint64_t      lru;
} vis_cache_entry;

typedef struct {
    vis_cache_entry entries[VIS_CACHE_MAX];
    uint64_t        clock;
} vis_cache;

static void vis_cache_free(vis_cache *vc) {
    if (!vc) return;
    for (int i = 0; i < VIS_CACHE_MAX; i++) {
        q4_vision_out_free(&vc->entries[i].out);
        vc->entries[i].hash = 0;
        vc->entries[i].raw_len = 0;
        vc->entries[i].lru = 0;
    }
}

static uint8_t *b64_decode(const char *src, size_t src_len, size_t *out_len) {
    static const int8_t T[256] = {
        ['A']=0,['B']=1,['C']=2,['D']=3,['E']=4,['F']=5,['G']=6,['H']=7,
        ['I']=8,['J']=9,['K']=10,['L']=11,['M']=12,['N']=13,['O']=14,['P']=15,
        ['Q']=16,['R']=17,['S']=18,['T']=19,['U']=20,['V']=21,['W']=22,['X']=23,
        ['Y']=24,['Z']=25,['a']=26,['b']=27,['c']=28,['d']=29,['e']=30,['f']=31,
        ['g']=32,['h']=33,['i']=34,['j']=35,['k']=36,['l']=37,['m']=38,['n']=39,
        ['o']=40,['p']=41,['q']=42,['r']=43,['s']=44,['t']=45,['u']=46,['v']=47,
        ['w']=48,['x']=49,['y']=50,['z']=51,['0']=52,['1']=53,['2']=54,['3']=55,
        ['4']=56,['5']=57,['6']=58,['7']=59,['8']=60,['9']=61,['+']=62,['/']=63,
        ['-']=62,['_']=63
    };
    uint8_t *dst = malloc((src_len * 3u) / 4u + 4u);
    if (!dst) return NULL;
    size_t n = 0;
    uint32_t acc = 0;
    int bits = 0;
    for (size_t i = 0; i < src_len; i++) {
        unsigned char c = (unsigned char)src[i];
        if (c == '=') break;
        if (isspace(c)) continue;
        if (c != 'A' && T[c] == 0) continue;
        acc = (acc << 6) | (uint32_t)T[c];
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            dst[n++] = (uint8_t)((acc >> bits) & 0xFFu);
        }
    }
    *out_len = n;
    return dst;
}

static uint8_t *load_image_url_bytes(const char *url, size_t ulen, size_t *out_len) {
    if (!url || ulen == 0) return NULL;
    if (ulen > 5 && strncmp(url, "data:", 5) == 0) {
        const char *comma = memchr(url, ',', ulen);
        if (!comma) return NULL;
        size_t off = (size_t)(comma + 1 - url);
        return b64_decode(url + off, ulen - off, out_len);
    }
    if (ulen > 7 && strncmp(url, "file://", 7) == 0) {
        char path[1024];
        size_t pl = ulen - 7;
        if (pl >= sizeof(path)) return NULL;
        memcpy(path, url + 7, pl);
        path[pl] = '\0';
        FILE *f = fopen(path, "rb");
        if (!f) return NULL;
        fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
        if (sz <= 0 || sz > 32 * 1024 * 1024) { fclose(f); return NULL; }
        uint8_t *buf = malloc((size_t)sz);
        if (!buf) { fclose(f); return NULL; }
        size_t rd = fread(buf, 1, (size_t)sz, f);
        fclose(f);
        *out_len = rd;
        return buf;
    }
    return NULL;
}

static const q4_vision_out *vis_cache_encode(q4_vision_ctx *vis, vis_cache *vc,
                                             const uint8_t *raw, size_t raw_len,
                                             uint64_t req_seq, uint64_t *out_hash) {
    if (!vis || !vc || !raw || raw_len == 0) return NULL;
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_u32(h, (uint32_t)raw_len);
    h = fnv1a_bytes(h, raw, raw_len);
    if (out_hash) *out_hash = h;

    for (int i = 0; i < VIS_CACHE_MAX; i++) {
        if (vc->entries[i].out.embd && vc->entries[i].hash == h && vc->entries[i].raw_len == raw_len) {
            vc->entries[i].lru = ++vc->clock;
            return &vc->entries[i].out;
        }
    }

    int slot = 0;
    for (int i = 0; i < VIS_CACHE_MAX; i++) {
        if (!vc->entries[i].out.embd) { slot = i; break; }
        if (vc->entries[i].lru < vc->entries[slot].lru) slot = i;
    }
    q4_vision_out res;
    write_progress_json("vision", req_seq, 0u, 0u, 0u, 0.0);
    if (!q4_vision_encode_bytes(vis, raw, raw_len, &res)) return NULL;
    q4_vision_out_free(&vc->entries[slot].out);
    vc->entries[slot].hash    = h;
    vc->entries[slot].raw_len = raw_len;
    vc->entries[slot].out     = res;
    vc->entries[slot].lru     = ++vc->clock;
    return &vc->entries[slot].out;
}

static void emit_multimodal_content(const q4_tokenizer *tok,
                                    q4_vision_ctx *vis,
                                    vis_cache *vc,
                                    uint64_t req_seq,
                                    const jval *content,
                                    tok_vec *out_toks,
                                    q4_image_span *out_imgs,
                                    int *out_n_imgs) {
    if (!content || content->type == J_NULL) return;
    if (content->type == J_STR) {
        tv_encode_text(out_toks, tok, content->sval, content->slen, false);
        return;
    }
    if (content->type != J_ARR) {
        tv_encode_text(out_toks, tok, content->raw, content->raw_len, false);
        return;
    }
    for (size_t i = 0; i < content->count; i++) {
        const jval *it = &content->items[i];
        if (it->type == J_STR) {
            tv_encode_text(out_toks, tok, it->sval, it->slen, false);
        } else if (it->type == J_OBJ) {
            const char *tp = jstr_or(jobj_get(it, "type"), "");
            if (strcmp(tp, "text") == 0) {
                const jval *tx = jobj_get(it, "text");
                if (tx && tx->type == J_STR) tv_encode_text(out_toks, tok, tx->sval, tx->slen, false);
            } else if (strcmp(tp, "image_url") == 0 || strcmp(tp, "image") == 0) {
                uint8_t *raw = NULL;
                size_t raw_len = 0;
                const jval *iu = jobj_get(it, "image_url");
                if (iu && iu->type == J_OBJ) {
                    const jval *u = jobj_get(iu, "url");
                    if (u && u->type == J_STR) raw = load_image_url_bytes(u->sval, u->slen, &raw_len);
                } else if (iu && iu->type == J_STR) {
                    raw = load_image_url_bytes(iu->sval, iu->slen, &raw_len);
                } else {
                    const jval *dt = jobj_get(it, "data");
                    if (dt && dt->type == J_STR) raw = b64_decode(dt->sval, dt->slen, &raw_len);
                }
                if (raw && raw_len > 0 && vis && out_imgs && out_n_imgs && *out_n_imgs < Q4_MAX_IMAGES) {
                    uint64_t h = 0;
                    const q4_vision_out *vo = vis_cache_encode(vis, vc, raw, raw_len, req_seq, &h);
                    if (vo && vo->n_tokens > 0) {
                        tv_push(out_toks, TOK_VISION_START);
                        q4_image_span sp = {
                            .start_pos = (uint32_t)out_toks->len,
                            .n_tokens  = vo->n_tokens,
                            .grid_h    = vo->grid_h,
                            .grid_w    = vo->grid_w,
                            .hash      = h,
                            .embd      = vo->embd,
                        };
                        out_imgs[(*out_n_imgs)++] = sp;
                        for (uint32_t k = 0; k < vo->n_tokens; k++) tv_push(out_toks, TOK_IMAGE_PAD);
                        tv_push(out_toks, TOK_VISION_END);
                    }
                }
                free(raw);
            }
        }
    }
}

static void build_qwen4_prompt_tokens(const q4_tokenizer *tok,
                                      q4_vision_ctx *vis,
                                      vis_cache *vcache,
                                      uint64_t req_seq,
                                      const jval *req,
                                      const char *effort,
                                      const resp_cache *rcache,
                                      int *out_rc_hits,
                                      size_t *out_base_len,
                                      q4_tok_span *out_asst_spans,
                                      int *out_n_asst_spans,
                                      bool *out_dup_tool_loop,
                                      q4_image_span *out_imgs,
                                      int *out_n_imgs,
                                      tok_vec *out_toks)
{
    if (out_rc_hits) *out_rc_hits = 0;
    if (out_base_len) *out_base_len = 0;
    if (out_n_asst_spans) *out_n_asst_spans = 0;
    if (out_dup_tool_loop) *out_dup_tool_loop = false;
    if (out_n_imgs) *out_n_imgs = 0;
    const jval *tools = jobj_get(req, "tools");
    const jval *msgs  = jobj_get(req, "messages");
    bool has_tools = (tools && tools->type == J_ARR && tools->count > 0);

    /* 1. Built-in Qwen4 system block (effort + tools XML) */
    tv_push(out_toks, TOK_IM_START);
    sbuf sys0; sb_init(&sys0, 1024);
    sb_puts(&sys0, "system\nReasoning effort is set to ");
    sb_puts(&sys0, effort);
    sb_puts(&sys0, ".");
    if (has_tools) {
        sb_puts(&sys0,
            "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for (size_t i = 0; i < tools->count; i++) {
            const jval *t = &tools->items[i];
            sb_append(&sys0, t->raw, t->raw_len);
            sb_putc(&sys0, '\n');
        }
        sb_puts(&sys0, "</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        tv_encode_text(out_toks, tok, sys0.data, sys0.len, false);
        tv_push(out_toks, TOK_TOOL_CALL);
        const char *ex = "\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n";
        tv_encode_text(out_toks, tok, ex, strlen(ex), false);
        tv_push(out_toks, TOK_TOOL_END);
    } else {
        tv_encode_text(out_toks, tok, sys0.data, sys0.len, false);
    }
    sb_free(&sys0);
    tv_push(out_toks, TOK_IM_END);
    tv_encode_text(out_toks, tok, "\n", 1, false);

    if (!msgs || msgs->type != J_ARR) {
        if (out_base_len) *out_base_len = out_toks->len;
        tv_push(out_toks, TOK_IM_START);
        tv_encode_text(out_toks, tok, "assistant\n", 10, false);
        tv_push(out_toks, TOK_THINK);
        if (strcmp(effort, "off") == 0) tv_push(out_toks, TOK_THINK_END);
        return;
    }

    /* 2. Render each message (preserve reasoning_content across turns so KV prefix cache stays warm) */
    sbuf content, reasoning, tc_xml;
    sb_init(&content, 512);
    sb_init(&reasoning, 256);
    sb_init(&tc_xml, 512);

    for (size_t i = 0; i < msgs->count; i++) {
        const jval *m = &msgs->items[i];
        const char *role = jstr_or(jobj_get(m, "role"), "user");
        if (strcmp(role, "developer") == 0) role = "system";

        const jval *jc = jobj_get(m, "content");
        sb_clear(&content);
        extract_text_content(jc, &content);

        if (strcmp(role, "system") == 0 || strcmp(role, "user") == 0) {
            tv_push(out_toks, TOK_IM_START);
            tv_encode_text(out_toks, tok, role, strlen(role), false);
            tv_encode_text(out_toks, tok, "\n", 1, false);
            if (strcmp(role, "user") == 0) {
                emit_multimodal_content(tok, vis, vcache, req_seq, jc, out_toks, out_imgs, out_n_imgs);
            } else {
                tv_encode_text(out_toks, tok, content.data, content.len, false);
            }
            tv_push(out_toks, TOK_IM_END);
            tv_encode_text(out_toks, tok, "\n", 1, false);
        } else if (strcmp(role, "tool") == 0) {
            /* Break consecutive identical (tool_call, tool_result) loops without distorting
             * normal turns or KV prefix cache: only appends a hint on the final tool message
             * when the last two assistant tool calls AND their tool outputs are byte-identical */
            bool dup_tool_loop = false;
            if (i + 1 == msgs->count && i >= 3) {
                const jval *ma2 = &msgs->items[i - 1];
                const jval *mt1 = &msgs->items[i - 2];
                const jval *ma1 = &msgs->items[i - 3];
                if (strcmp(jstr_or(jobj_get(ma2, "role"), ""), "assistant") == 0 &&
                    strcmp(jstr_or(jobj_get(mt1, "role"), ""), "tool") == 0 &&
                    strcmp(jstr_or(jobj_get(ma1, "role"), ""), "assistant") == 0) {
                    const jval *tcs2 = jobj_get(ma2, "tool_calls");
                    const jval *tcs1 = jobj_get(ma1, "tool_calls");
                    if (tcs1 && tcs2 && tcs1->type == J_ARR && tcs2->type == J_ARR &&
                        tcs1->count > 0 && tcs1->count == tcs2->count) {
                        sbuf x1, x2, prev_tr;
                        sb_init(&x1, 256); sb_init(&x2, 256); sb_init(&prev_tr, 256);
                        render_tool_calls_xml(tcs1, &x1);
                        render_tool_calls_xml(tcs2, &x2);
                        extract_text_content(jobj_get(mt1, "content"), &prev_tr);
                        if (x1.len > 0 && x1.len == x2.len && memcmp(x1.data, x2.data, x1.len) == 0 &&
                            prev_tr.len == content.len &&
                            (prev_tr.len == 0 || memcmp(prev_tr.data, content.data, prev_tr.len) == 0)) {
                            dup_tool_loop = true;
                        }
                        sb_free(&x1); sb_free(&x2); sb_free(&prev_tr);
                    }
                }
            }
            tv_push(out_toks, TOK_IM_START);
            tv_encode_text(out_toks, tok, "tool\n", 5, false);
            emit_multimodal_content(tok, vis, vcache, req_seq, jc, out_toks, out_imgs, out_n_imgs);
            if (dup_tool_loop) {
                if (out_dup_tool_loop) *out_dup_tool_loop = true;
                const char *hint = "\n\n[LOOP DETECTED: You already ran this exact tool call and received the identical output above. STOP repeating this command — run a DIFFERENT command, inspect a different file, or proceed to writing the code now.]";
                tv_encode_text(out_toks, tok, hint, strlen(hint), false);
            }
            tv_encode_text(out_toks, tok, "\n", 1, false);
            tv_push(out_toks, TOK_IM_END);
            tv_encode_text(out_toks, tok, "\n", 1, false);
        } else if (strcmp(role, "assistant") == 0) {
            sb_clear(&reasoning);
            const jval *rc = jobj_get(m, "reasoning_content");
            if (!rc) rc = jobj_get(m, "reasoning");
            extract_text_content(rc, &reasoning);
            sb_trim_inplace(&reasoning);
            sb_trim_inplace(&content);
            const jval *tcs = jobj_get(m, "tool_calls");

            tv_push(out_toks, TOK_IM_START);
            tv_encode_text(out_toks, tok, "assistant\n", 10, false);
            tv_push(out_toks, TOK_THINK);
            size_t pos_after_think = out_toks->len;
            uint64_t mhash = hash_assistant_jval(reasoning.data, reasoning.len, content.data, content.len, tcs);
            const resp_cache_entry *hit = resp_cache_find(rcache, pos_after_think, mhash);
            if (hit) {
                if (hit->had_think_end) tv_push(out_toks, TOK_THINK_END);
                tv_append(out_toks, hit->toks, hit->n_toks);
                if (out_rc_hits) (*out_rc_hits)++;
            } else {
                if (reasoning.len > 0) {
                    tv_encode_text(out_toks, tok, reasoning.data, reasoning.len, false);
                }
                tv_push(out_toks, TOK_THINK_END);
                if (content.len > 0) {
                    tv_encode_text(out_toks, tok, content.data, content.len, false);
                }
                if (tcs && tcs->type == J_ARR && tcs->count > 0) {
                    sb_clear(&tc_xml);
                    render_tool_calls_xml(tcs, &tc_xml);
                    tv_encode_text(out_toks, tok, tc_xml.data, tc_xml.len, true);
                }
            }
            if (out_asst_spans && out_n_asst_spans && out_toks->len > pos_after_think) {
                q4_tok_span sp = { (uint32_t)pos_after_think, (uint32_t)out_toks->len };
                if (*out_n_asst_spans < Q4_MAX_DRY_SPANS) {
                    out_asst_spans[(*out_n_asst_spans)++] = sp;
                } else {
                    memmove(out_asst_spans, out_asst_spans + 1, (Q4_MAX_DRY_SPANS - 1) * sizeof(q4_tok_span));
                    out_asst_spans[Q4_MAX_DRY_SPANS - 1] = sp;
                }
            }
            tv_push(out_toks, TOK_IM_END);
            tv_encode_text(out_toks, tok, "\n", 1, false);
        }
    }

    sb_free(&content);
    sb_free(&reasoning);
    sb_free(&tc_xml);

    /* 3. Generation prompt (record base length right before assistant prefix for abort-safe checkpointing) */
    if (out_base_len) *out_base_len = out_toks->len;
    tv_push(out_toks, TOK_IM_START);
    tv_encode_text(out_toks, tok, "assistant\n", 10, false);
    tv_push(out_toks, TOK_THINK);
    if (strcmp(effort, "off") == 0) {
        tv_push(out_toks, TOK_THINK_END);
    }
}

/* ---------------- Tool-Call XML -> OpenAI JSON Parser ---------------- */

/* Look up parameter JSON schema type ("string", "integer", "number", "boolean", "object", "array") */
static const char *find_tool_param_type(const jval *tools, const char *fn_name, const char *param_name) {
    if (!tools || tools->type != J_ARR) return "string";
    for (size_t i = 0; i < tools->count; i++) {
        const jval *fn = jobj_get(&tools->items[i], "function");
        if (!fn) fn = &tools->items[i];
        const char *nm = jstr_or(jobj_get(fn, "name"), "");
        if (strcmp(nm, fn_name) != 0) continue;
        const jval *params = jobj_get(fn, "parameters");
        const jval *props  = jobj_get(params, "properties");
        const jval *p      = jobj_get(props, param_name);
        const char *tp     = jstr_or(jobj_get(p, "type"), "string");
        return tp;
    }
    return "string";
}

/* Returns byte length of a valid JSON value at s[0..n).
 * Accepts either an exact match (ignoring trailing whitespace), OR a complete JSON
 * array/object followed by stray trailing XML/text (e.g. "[{...}]\n</end>"). */
static size_t json_valid_prefix_len(const char *s, size_t n) {
    jparser p = { s, n, 0 };
    jval v;
    if (!jparse_val(&p, &v, 0)) return 0;
    size_t end_pos = p.pos;
    jtype vt = v.type;
    jval_free(&v);
    jskip_ws(&p);
    if (p.pos == n) return end_pos;
    if (vt == J_ARR || vt == J_OBJ) return end_pos;
    return 0;
}

static const jval *find_tool_schema(const jval *tools, const char *fn_name, size_t fn_len) {
    if (!tools || tools->type != J_ARR || fn_len == 0) return NULL;
    for (size_t i = 0; i < tools->count; i++) {
        const jval *fn = jobj_get(&tools->items[i], "function");
        if (!fn) fn = &tools->items[i];
        const jval *nm = jobj_get(fn, "name");
        if (nm && nm->type == J_STR && nm->slen == fn_len && memcmp(nm->sval, fn_name, fn_len) == 0) {
            return fn;
        }
    }
    return NULL;
}

static bool parse_qwen4_tool_call(const char *xml, size_t len, const jval *tools,
                                  sbuf *out_name, sbuf *out_args_json)
{
    sb_clear(out_name);
    sb_clear(out_args_json);

    /* Primary format: <function=NAME> ... <parameter=KEY>\nVAL\n</parameter> ... </function>
     * Also tolerate occasional omitted "<function=" prefix (e.g. "bash\n<parameter=command>...") */
    const char *fn_tag = strstr(xml, "<function=");
    const char *ns = NULL, *ne = NULL, *cur = NULL;
    if (fn_tag) {
        ns = fn_tag + 10;
        ne = strchr(ns, '>');
        if (!ne) return false;
        cur = ne + 1;
    } else if (strstr(xml, "<parameter=") != NULL) {
        const char *p = xml;
        while (p < xml + len && isspace((unsigned char)*p)) p++;
        if (p < xml + len && *p == '<') p++;
        const char *pe = p;
        while (pe < xml + len && (isalnum((unsigned char)*pe) || *pe == '_' || *pe == '-')) pe++;
        if (pe > p && pe < xml + len && (*pe == '\n' || *pe == '\r' || *pe == '>' || *pe == ' ')) {
            ns = p;
            ne = pe;
            cur = (*pe == '>') ? (pe + 1) : pe;
        }
    }
    if (ns && ne) {
        sb_append(out_name, ns, (size_t)(ne - ns));
        sb_trim_inplace(out_name);

        sb_putc(out_args_json, '{');
        const char *fn_end = strstr(cur, "</function>");
        if (!fn_end) fn_end = xml + len;
        int n_params = 0;

        while (cur < fn_end) {
            const char *pt = strstr(cur, "<parameter=");
            if (!pt || pt >= fn_end) break;
            const char *ks = pt + 11;
            const char *ke = strchr(ks, '>');
            if (!ke || ke >= fn_end) break;

            sbuf key; sb_init(&key, 32);
            sb_append(&key, ks, (size_t)(ke - ks));
            sb_trim_inplace(&key);

            const char *vs = ke + 1;
            if (vs < fn_end && *vs == '\n') vs++;
            const char *ve = strstr(vs, "</parameter>");
            if (!ve || ve > fn_end) ve = fn_end;
            size_t vlen = (size_t)(ve - vs);
            if (vlen > 0 && vs[vlen - 1] == '\n') vlen--;

            if (n_params > 0) sb_putc(out_args_json, ',');
            sb_append_json_str(out_args_json, key.data, key.len);
            sb_putc(out_args_json, ':');

            const char *ptype = find_tool_param_type(tools, out_name->data, key.data);
            bool emit_raw = false;
            if (strcmp(ptype, "string") != 0 && vlen > 0) {
                /* Trim whitespace for numeric/bool/json check (also strips trailing stray tags after JSON arr/obj) */
                const char *ts = vs; size_t tl = vlen;
                while (tl > 0 && isspace((unsigned char)*ts)) { ts++; tl--; }
                while (tl > 0 && isspace((unsigned char)ts[tl - 1])) tl--;
                size_t jl = (tl > 0) ? json_valid_prefix_len(ts, tl) : 0;
                if (jl > 0) {
                    sb_append(out_args_json, ts, jl);
                    emit_raw = true;
                }
            }
            if (!emit_raw) sb_append_json_str(out_args_json, vs, vlen);

            sb_free(&key);
            n_params++;
            cur = (*ve == '<') ? (ve + 12) : fn_end;
        }
        /* Schema-aware fallback for trailing shorthand <prop_name>VALUE</prop_name> tags after <parameter=...> */
        if (cur < fn_end) {
            const jval *fn_schema = find_tool_schema(tools, out_name->data, out_name->len);
            const jval *props = jobj_get(jobj_get(fn_schema, "parameters"), "properties");
            if (props && props->type == J_OBJ) {
                for (size_t pi = 0; pi < props->count; pi++) {
                    const char *pk = props->keys[pi];
                    char otag[96], ctag[96];
                    int ol = snprintf(otag, sizeof(otag), "<%s>", pk);
                    snprintf(ctag, sizeof(ctag), "</%s>", pk);
                    const char *op = strstr(cur, otag);
                    if (op && op < fn_end) {
                        const char *vs = op + ol;
                        if (vs < fn_end && *vs == '\n') vs++;
                        const char *ve = strstr(vs, ctag);
                        const char *pe2 = strstr(vs, "</parameter>");
                        if (pe2 && (!ve || pe2 < ve)) ve = pe2;
                        if (!ve || ve > fn_end) ve = fn_end;
                        size_t vlen = (size_t)(ve - vs);
                        if (vlen > 0 && vs[vlen - 1] == '\n') vlen--;
                        if (n_params > 0) sb_putc(out_args_json, ',');
                        sb_append_json_str(out_args_json, pk, strlen(pk));
                        sb_putc(out_args_json, ':');
                        const char *ptype = find_tool_param_type(tools, out_name->data, pk);
                        bool emit_raw = false;
                        if (strcmp(ptype, "string") != 0 && vlen > 0) {
                            const char *ts = vs; size_t tl = vlen;
                            while (tl > 0 && isspace((unsigned char)*ts)) { ts++; tl--; }
                            while (tl > 0 && isspace((unsigned char)ts[tl - 1])) tl--;
                            size_t jl = (tl > 0) ? json_valid_prefix_len(ts, tl) : 0;
                            if (jl > 0) {
                                sb_append(out_args_json, ts, jl);
                                emit_raw = true;
                            }
                        }
                        if (!emit_raw) sb_append_json_str(out_args_json, vs, vlen);
                        n_params++;
                    }
                }
            }
        }
        sb_putc(out_args_json, '}');
        return out_name->len > 0;
    }

    /* Schema-aware shorthand XML fallback inside <tool_call>...</tool_call>:
     *   e.g. "<bash>\n<command>ls -la</command>\n</bash>"
     *     or "<bash>\nls -la\n</parameter>\n</function>" */
    {
        const char *p = xml;
        while (p < xml + len && isspace((unsigned char)*p)) p++;
        if (p < xml + len && *p == '<') {
            const char *tn = p + 1;
            const char *te = tn;
            while (te < xml + len && (isalnum((unsigned char)*te) || *te == '_' || *te == '-')) te++;
            if (te > tn && te < xml + len && *te == '>') {
                const jval *fn_schema = find_tool_schema(tools, tn, (size_t)(te - tn));
                if (fn_schema) {
                    sb_append(out_name, tn, (size_t)(te - tn));
                    const char *body = te + 1;
                    const char *body_end = xml + len;
                    /* Trim trailing closing tags like </bash>, </shell>, </tool>, </function>, </parameter> */
                    const char *closers[] = { "</function>", "</parameter>", "</tool>", "</shell>", NULL };
                    for (int ci = 0; closers[ci]; ci++) {
                        const char *cl = strstr(body, closers[ci]);
                        if (cl && cl < body_end) body_end = cl;
                    }
                    char self_close[96];
                    snprintf(self_close, sizeof(self_close), "</%s>", out_name->data);
                    const char *sc = strstr(body, self_close);
                    if (sc && sc < body_end) body_end = sc;

                    const jval *params = jobj_get(fn_schema, "parameters");
                    const jval *props  = jobj_get(params, "properties");
                    sb_putc(out_args_json, '{');
                    int n_params = 0;

                    /* Try matching <prop_name>VALUE</prop_name> tags against tool schema properties */
                    if (props && props->type == J_OBJ) {
                        for (size_t pi = 0; pi < props->count; pi++) {
                            const char *pk = props->keys[pi];
                            char otag[96], ctag[96];
                            int ol = snprintf(otag, sizeof(otag), "<%s>", pk);
                            int cl = snprintf(ctag, sizeof(ctag), "</%s>", pk);
                            (void)cl;
                            const char *op = strstr(body, otag);
                            if (op && op < body_end) {
                                const char *vs = op + ol;
                                if (vs < body_end && *vs == '\n') vs++;
                                const char *ve = strstr(vs, ctag);
                                if (!ve || ve > body_end) ve = body_end;
                                size_t vlen = (size_t)(ve - vs);
                                while (vlen > 0 && (vs[vlen - 1] == '\n' || vs[vlen - 1] == '\r')) vlen--;
                                if (n_params > 0) sb_putc(out_args_json, ',');
                                sb_append_json_str(out_args_json, pk, strlen(pk));
                                sb_putc(out_args_json, ':');
                                const char *ptype = find_tool_param_type(tools, out_name->data, pk);
                                bool emit_raw = false;
                                if (strcmp(ptype, "string") != 0 && vlen > 0) {
                                    const char *ts = vs; size_t tl = vlen;
                                    while (tl > 0 && isspace((unsigned char)*ts)) { ts++; tl--; }
                                    while (tl > 0 && isspace((unsigned char)ts[tl - 1])) tl--;
                                    size_t jl = (tl > 0) ? json_valid_prefix_len(ts, tl) : 0;
                                    if (jl > 0) {
                                        sb_append(out_args_json, ts, jl);
                                        emit_raw = true;
                                    }
                                }
                                if (!emit_raw) sb_append_json_str(out_args_json, vs, vlen);
                                n_params++;
                            }
                        }
                    }

                    /* If no named param tags, map raw body to first required (or first declared) param (e.g. bash -> command) */
                    if (n_params == 0) {
                        const char *def_key = NULL;
                        const jval *req_arr = jobj_get(params, "required");
                        if (req_arr && req_arr->type == J_ARR && req_arr->count > 0 && req_arr->items[0].type == J_STR) {
                            def_key = req_arr->items[0].sval;
                        } else if (props && props->type == J_OBJ && props->count > 0) {
                            def_key = props->keys[0];
                        }
                        if (def_key) {
                            const char *vs = body;
                            while (vs < body_end && (*vs == '\n' || *vs == '\r')) vs++;
                            size_t vlen = (size_t)(body_end - vs);
                            while (vlen > 0 && (vs[vlen - 1] == '\n' || vs[vlen - 1] == '\r')) vlen--;
                            if (vlen > 0) {
                                sb_append_json_str(out_args_json, def_key, strlen(def_key));
                                sb_putc(out_args_json, ':');
                                sb_append_json_str(out_args_json, vs, vlen);
                                n_params++;
                            }
                        }
                    }

                    sb_putc(out_args_json, '}');
                    if (n_params > 0) return true;
                    sb_clear(out_name);
                    sb_clear(out_args_json);
                }
            }
        }
    }

    /* Fallback: JSON format {"name": "...", "arguments": {...}} */
    const char *lb = strchr(xml, '{');
    if (lb) {
        jparser p = { lb, len - (size_t)(lb - xml), 0 };
        jval obj;
        if (jparse_val(&p, &obj, 0) && obj.type == J_OBJ) {
            const jval *nm = jobj_get(&obj, "name");
            const jval *ar = jobj_get(&obj, "arguments");
            if (nm && nm->type == J_STR) {
                sb_append(out_name, nm->sval, nm->slen);
                if (ar && ar->type == J_STR) sb_append(out_args_json, ar->sval, ar->slen);
                else if (ar) sb_append(out_args_json, ar->raw, ar->raw_len);
                else sb_puts(out_args_json, "{}");
                jval_free(&obj);
                return true;
            }
            jval_free(&obj);
        }
    }
    return false;
}

/* ---------------- Socket I/O helpers ---------------- */

static bool send_all(int fd, const char *buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, buf + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        sent += (size_t)n;
    }
    return true;
}

static bool send_http_json(int fd, int code, const char *status, const char *body, size_t body_len) {
    char hdr[512];
    int hl = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n\r\n",
        code, status, body_len);
    return send_all(fd, hdr, (size_t)hl) && send_all(fd, body, body_len);
}

/* Read full HTTP request (headers + Content-Length or chunked body) */
static bool read_http_request(int fd, char *method, size_t mcap, char *path, size_t pcap, sbuf *body) {
    sbuf raw; sb_init(&raw, 8192);
    char tmp[8192];
    size_t hdr_end = 0;

    while (hdr_end == 0) {
        ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) { sb_free(&raw); return false; }
        sb_append(&raw, tmp, (size_t)n);
        char *p = strstr(raw.data, "\r\n\r\n");
        if (p) { hdr_end = (size_t)(p - raw.data) + 4; break; }
        if (raw.len > 256 * 1024) { sb_free(&raw); return false; }
    }

    /* Parse request line */
    char *line_end = strstr(raw.data, "\r\n");
    if (!line_end) { sb_free(&raw); return false; }
    char *sp1 = memchr(raw.data, ' ', (size_t)(line_end - raw.data));
    if (!sp1) { sb_free(&raw); return false; }
    char *sp2 = memchr(sp1 + 1, ' ', (size_t)(line_end - (sp1 + 1)));
    if (!sp2) { sb_free(&raw); return false; }

    size_t ml = (size_t)(sp1 - raw.data); if (ml >= mcap) ml = mcap - 1;
    memcpy(method, raw.data, ml); method[ml] = '\0';
    size_t pl = (size_t)(sp2 - (sp1 + 1)); if (pl >= pcap) pl = pcap - 1;
    memcpy(path, sp1 + 1, pl); path[pl] = '\0';
    char *qm = strchr(path, '?'); if (qm) *qm = '\0';

    /* Scan headers for Content-Length, Transfer-Encoding: chunked, Expect: 100-continue */
    size_t content_len = 0;
    bool has_cl = false, is_chunked = false, expect_100 = false;
    char *h = line_end + 2;
    while (h < raw.data + hdr_end - 2) {
        char *he = strstr(h, "\r\n");
        if (!he || he == h) break;
        if (strncasecmp(h, "Content-Length:", 15) == 0) {
            content_len = (size_t)strtoull(h + 15, NULL, 10);
            has_cl = true;
        } else if (strncasecmp(h, "Transfer-Encoding:", 18) == 0) {
            if (strcasestr(h + 18, "chunked") && strcasestr(h + 18, "chunked") < he) is_chunked = true;
        } else if (strncasecmp(h, "Expect:", 7) == 0) {
            if (strcasestr(h + 7, "100-continue") && strcasestr(h + 7, "100-continue") < he) expect_100 = true;
        }
        h = he + 2;
    }

    if (expect_100) {
        send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n", 25);
    }

    sb_clear(body);
    if (is_chunked) {
        sbuf cbuf; sb_init(&cbuf, 8192);
        sb_append(&cbuf, raw.data + hdr_end, raw.len - hdr_end);
        size_t pos = 0;
        for (;;) {
            while (!strstr(cbuf.data + pos, "\r\n")) {
                ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) { sb_free(&cbuf); sb_free(&raw); return false; }
                sb_append(&cbuf, tmp, (size_t)n);
            }
            char *crlf = strstr(cbuf.data + pos, "\r\n");
            size_t csz = (size_t)strtoull(cbuf.data + pos, NULL, 16);
            pos = (size_t)(crlf - cbuf.data) + 2;
            if (csz == 0) break;
            while (cbuf.len < pos + csz + 2) {
                ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) { sb_free(&cbuf); sb_free(&raw); return false; }
                sb_append(&cbuf, tmp, (size_t)n);
            }
            sb_append(body, cbuf.data + pos, csz);
            pos += csz + 2;
        }
        sb_free(&cbuf);
    } else if (has_cl && content_len > 0) {
        if (content_len > 64 * 1024 * 1024) { sb_free(&raw); return false; }
        sb_reserve(body, content_len);
        size_t have = raw.len - hdr_end;
        if (have > content_len) have = content_len;
        sb_append(body, raw.data + hdr_end, have);
        while (body->len < content_len) {
            size_t want = content_len - body->len;
            if (want > sizeof(tmp)) want = sizeof(tmp);
            ssize_t n = recv(fd, tmp, want, 0);
            if (n <= 0) { sb_free(&raw); return false; }
            sb_append(body, tmp, (size_t)n);
        }
    }

    sb_free(&raw);
    return true;
}

/* ---------------- UTF-8 Safe Streaming + Think / Tool-Call Callback ---------------- */

/* Return how many leading bytes of buf[0..len-1] form complete UTF-8 sequences */
static size_t utf8_complete_prefix(const unsigned char *s, size_t len) {
    size_t i = 0;
    while (i < len) {
        unsigned char c = s[i];
        size_t need = 1;
        if ((c & 0x80u) == 0) need = 1;
        else if ((c & 0xE0u) == 0xC0u) need = 2;
        else if ((c & 0xF0u) == 0xE0u) need = 3;
        else if ((c & 0xF8u) == 0xF0u) need = 4;
        else need = 1; /* invalid continuation byte -> pass through */
        if (i + need > len) break;
        i += need;
    }
    return i;
}

typedef struct {
    int                 fd;
    bool                stream;
    const char         *req_id;
    uint64_t            req_seq;
    long                created;
    const char         *model_name;
    const q4_tokenizer *tok;
    const jval         *tools;
    bool                has_tools;

    bool                in_think;
    bool                in_tool_call;
    bool                aborted;

    char                utf8_pend[8];
    size_t              utf8_pend_len;

    sbuf                tc_buf;
    sbuf                acc_content;
    sbuf                acc_reasoning;
    emitted_tc         *tcs;
    int                 n_tcs;

    /* Incremental streaming parser state for <tool_call> XML -> OpenAI JSON args */
    int                 tc_state;       /* 0=wait_fn, 1=wait_param, 2=skip_nl, 3=in_str, 4=in_raw, 5=done_fn */
    bool                tc_streamed;
    int                 tc_cur_idx;
    int                 tc_n_params;
    size_t              tc_scan;
    char                tc_cur_id[48];
    sbuf                tc_cur_name;
    sbuf                tc_cur_key;
    sbuf                tc_acc_args;
    bool                tc_cur_is_str;

    /* Optional user stop strings */
    const char         *stop_strs[8];
    size_t              stop_lens[8];
    int                 n_stop_strs;
    bool                hit_stop_str;

    /* Live progress reporting when --progress-file / Q4_PROGRESS_FILE is set */
    uint32_t            cached_toks;
    uint32_t            max_tokens;
    uint32_t            gen_toks;
    double              gen_t0;

    /* SSE keepalive during long prefills (throttled comment pings) */
    double              last_hb_s;
} gen_stream_ctx;

static void server_prefill_cb(uint32_t done_tok, uint32_t total_tok, double elapsed_ms, void *ud) {
    gen_stream_ctx *ctx = (gen_stream_ctx *)ud;
    double tps = (done_tok > 0 && elapsed_ms > 1.0) ? ((double)done_tok / (elapsed_ms * 1e-3)) : 0.0;
    write_progress_json("reading", ctx->req_seq, done_tok, total_tok, ctx->cached_toks, tps);
    /* SSE keepalive: emit a ':' comment line (ignored by all SSE clients) so the
     * client / intermediate proxies never see an idle gap longer than ~5s during
     * long prefills. Without this, clients with a 300s read timeout drop the
     * connection mid-prefill and the request is marked aborted after prefill. */
    if (ctx->stream && !ctx->aborted) {
        double now = srv_mono_s();
        if (now - ctx->last_hb_s >= 5.0) {
            ctx->last_hb_s = now;
            char hb[160];
            double tps_fmt = (tps > 99999.0) ? 99999.0 : tps; /* clamp so %f can't overflow the buffer */
            int hl = snprintf(hb, sizeof(hb), ": prefill %u/%u tok %.1f t/s\n\n",
                              done_tok, total_tok, tps_fmt);
            if (hl > 0 && !send_all(ctx->fd, hb, (size_t)hl)) ctx->aborted = true;
        }
    }
}

static bool sse_send_delta(gen_stream_ctx *ctx, const char *field, const char *text, size_t n) {
    if (!ctx->stream || n == 0) return true;
    sbuf j; sb_init(&j, n + 256);
    char pfx[256];
    int pl = snprintf(pfx, sizeof(pfx),
        "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,"
        "\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":{\"%s\":",
        ctx->req_id, ctx->created, ctx->model_name, field);
    sb_append(&j, pfx, (size_t)pl);
    sb_append_json_str(&j, text, n);
    sb_puts(&j, "},\"finish_reason\":null}]}\n\n");
    bool ok = send_all(ctx->fd, j.data, j.len);
    sb_free(&j);
    if (!ok) ctx->aborted = true;
    return ok;
}

static bool sse_send_tc_start(gen_stream_ctx *ctx, int idx, const char *call_id, const char *name, size_t name_len) {
    sb_putc(&ctx->tc_acc_args, '{');
    if (!ctx->stream) return true;
    sbuf j; sb_init(&j, name_len + 320);
    char pfx[256];
    int pl = snprintf(pfx, sizeof(pfx),
        "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,"
        "\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":%d,"
        "\"id\":\"%s\",\"type\":\"function\",\"function\":{\"name\":",
        ctx->req_id, ctx->created, ctx->model_name, idx, call_id);
    sb_append(&j, pfx, (size_t)pl);
    sb_append_json_str(&j, name, name_len);
    sb_puts(&j, ",\"arguments\":\"{\"}}]},\"finish_reason\":null}]}\n\n");
    bool ok = send_all(ctx->fd, j.data, j.len);
    sb_free(&j);
    if (!ok) ctx->aborted = true;
    return ok;
}

static bool sse_send_tc_args(gen_stream_ctx *ctx, int idx, const char *frag, size_t frag_len) {
    if (frag_len == 0) return true;
    sb_append(&ctx->tc_acc_args, frag, frag_len);
    if (!ctx->stream) return true;
    sbuf j; sb_init(&j, frag_len * 2 + 256);
    char pfx[256];
    int pl = snprintf(pfx, sizeof(pfx),
        "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,"
        "\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":%d,"
        "\"function\":{\"arguments\":",
        ctx->req_id, ctx->created, ctx->model_name, idx);
    sb_append(&j, pfx, (size_t)pl);
    sb_append_json_str(&j, frag, frag_len);
    sb_puts(&j, "}}]},\"finish_reason\":null}]}\n\n");
    bool ok = send_all(ctx->fd, j.data, j.len);
    sb_free(&j);
    if (!ok) ctx->aborted = true;
    return ok;
}

static void tc_reset_stream_state(gen_stream_ctx *ctx) {
    ctx->tc_state = 0;
    ctx->tc_streamed = false;
    ctx->tc_cur_idx = 0;
    ctx->tc_n_params = 0;
    ctx->tc_scan = 0;
    ctx->tc_cur_is_str = true;
    sb_clear(&ctx->tc_cur_name);
    sb_clear(&ctx->tc_cur_key);
    sb_clear(&ctx->tc_acc_args);
}

static void tc_stream_step(gen_stream_ctx *ctx, bool flush_end) {
    while (!ctx->aborted) {
        if (ctx->tc_state == 0) {
            const char *cur = ctx->tc_buf.data + ctx->tc_scan;
            const char *fn = strstr(cur, "<function=");
            if (!fn) break;
            const char *ne = strchr(fn + 10, '>');
            if (!ne) break;
            sb_clear(&ctx->tc_cur_name);
            sb_append(&ctx->tc_cur_name, fn + 10, (size_t)(ne - (fn + 10)));
            sb_trim_inplace(&ctx->tc_cur_name);
            if (ctx->tc_cur_name.len == 0) break;
            ctx->tc_cur_idx = ctx->n_tcs;
            snprintf(ctx->tc_cur_id, sizeof(ctx->tc_cur_id), "call_%llu_%d",
                     (unsigned long long)ctx->req_seq, ctx->tc_cur_idx + 1);
            sb_clear(&ctx->tc_acc_args);
            sse_send_tc_start(ctx, ctx->tc_cur_idx, ctx->tc_cur_id, ctx->tc_cur_name.data, ctx->tc_cur_name.len);
            ctx->tc_streamed = true;
            ctx->tc_n_params = 0;
            ctx->tc_scan = (size_t)((ne + 1) - ctx->tc_buf.data);
            ctx->tc_state = 1;
        } else if (ctx->tc_state == 1) {
            const char *cur = ctx->tc_buf.data + ctx->tc_scan;
            const char *fn_end = strstr(cur, "</function>");
            const char *pt = strstr(cur, "<parameter=");
            if (pt && (!fn_end || pt < fn_end)) {
                const char *ke = strchr(pt + 11, '>');
                if (!ke) break;
                sb_clear(&ctx->tc_cur_key);
                sb_append(&ctx->tc_cur_key, pt + 11, (size_t)(ke - (pt + 11)));
                sb_trim_inplace(&ctx->tc_cur_key);
                const char *ptype = find_tool_param_type(ctx->tools, ctx->tc_cur_name.data, ctx->tc_cur_key.data);
                ctx->tc_cur_is_str = (strcmp(ptype, "string") == 0);

                sbuf frag; sb_init(&frag, ctx->tc_cur_key.len + 16);
                if (ctx->tc_n_params > 0) sb_putc(&frag, ',');
                sb_append_json_str(&frag, ctx->tc_cur_key.data, ctx->tc_cur_key.len);
                sb_putc(&frag, ':');
                if (ctx->tc_cur_is_str) sb_putc(&frag, '"');
                sse_send_tc_args(ctx, ctx->tc_cur_idx, frag.data, frag.len);
                sb_free(&frag);

                ctx->tc_scan = (size_t)((ke + 1) - ctx->tc_buf.data);
                ctx->tc_state = 2;
            } else if (fn_end || flush_end) {
                /* Before closing </function>, recover any shorthand <prop_name>VAL</prop_name> schema params */
                const char *lim = fn_end ? fn_end : (ctx->tc_buf.data + ctx->tc_buf.len);
                const jval *fn_schema = find_tool_schema(ctx->tools, ctx->tc_cur_name.data, ctx->tc_cur_name.len);
                const jval *props = jobj_get(jobj_get(fn_schema, "parameters"), "properties");
                if (cur < lim && props && props->type == J_OBJ) {
                    for (size_t pi = 0; pi < props->count; pi++) {
                        const char *pk = props->keys[pi];
                        char otag[96], ctag[96];
                        int ol = snprintf(otag, sizeof(otag), "<%s>", pk);
                        snprintf(ctag, sizeof(ctag), "</%s>", pk);
                        const char *op = strstr(cur, otag);
                        if (op && op < lim) {
                            const char *vs = op + ol;
                            if (vs < lim && *vs == '\n') vs++;
                            const char *ve = strstr(vs, ctag);
                            const char *pe2 = strstr(vs, "</parameter>");
                            if (pe2 && (!ve || pe2 < ve)) ve = pe2;
                            if (!ve || ve > lim) ve = lim;
                            size_t vlen = (size_t)(ve - vs);
                            if (vlen > 0 && vs[vlen - 1] == '\n') vlen--;
                            sbuf frag; sb_init(&frag, vlen + strlen(pk) + 32);
                            if (ctx->tc_n_params > 0) sb_putc(&frag, ',');
                            sb_append_json_str(&frag, pk, strlen(pk));
                            sb_putc(&frag, ':');
                            const char *ptype = find_tool_param_type(ctx->tools, ctx->tc_cur_name.data, pk);
                            bool emit_raw = false;
                            if (strcmp(ptype, "string") != 0 && vlen > 0) {
                                const char *ts = vs; size_t tl = vlen;
                                while (tl > 0 && isspace((unsigned char)*ts)) { ts++; tl--; }
                                while (tl > 0 && isspace((unsigned char)ts[tl - 1])) tl--;
                                size_t jl = (tl > 0) ? json_valid_prefix_len(ts, tl) : 0;
                                if (jl > 0) {
                                    sb_append(&frag, ts, jl);
                                    emit_raw = true;
                                }
                            }
                            if (!emit_raw) sb_append_json_str(&frag, vs, vlen);
                            sse_send_tc_args(ctx, ctx->tc_cur_idx, frag.data, frag.len);
                            sb_free(&frag);
                            ctx->tc_n_params++;
                        }
                    }
                }
                ctx->tc_scan = fn_end ? (size_t)((fn_end + 11) - ctx->tc_buf.data) : ctx->tc_buf.len;
                ctx->tc_state = 5;
                break;
            } else {
                break;
            }
        } else if (ctx->tc_state == 2) {
            if (ctx->tc_scan >= ctx->tc_buf.len) {
                if (!flush_end) break;
                ctx->tc_state = ctx->tc_cur_is_str ? 3 : 4;
                continue;
            }
            if (ctx->tc_buf.data[ctx->tc_scan] == '\n') ctx->tc_scan++;
            ctx->tc_state = ctx->tc_cur_is_str ? 3 : 4;
        } else if (ctx->tc_state == 3) {
            const char *cur = ctx->tc_buf.data + ctx->tc_scan;
            size_t rem = ctx->tc_buf.len - ctx->tc_scan;
            const char *pe = strstr(cur, "</parameter>");
            if (pe || flush_end) {
                const char *fe = pe ? NULL : strstr(cur, "</function>");
                const char *endp = pe ? pe : (fe ? fe : (ctx->tc_buf.data + ctx->tc_buf.len));
                size_t vlen = (size_t)(endp - cur);
                if (vlen > 0 && cur[vlen - 1] == '\n') vlen--;
                sbuf frag; sb_init(&frag, vlen + 16);
                sb_append_json_str_body(&frag, cur, vlen);
                sb_putc(&frag, '"');
                sse_send_tc_args(ctx, ctx->tc_cur_idx, frag.data, frag.len);
                sb_free(&frag);
                ctx->tc_n_params++;
                if (pe) {
                    ctx->tc_scan = (size_t)((pe + 12) - ctx->tc_buf.data);
                    ctx->tc_state = 1;
                } else {
                    ctx->tc_scan = ctx->tc_buf.len;
                    ctx->tc_state = 5;
                    break;
                }
            } else {
                /* Keep a 13-byte lookahead tail so "\n</parameter>" is never split/emitted */
                if (rem <= 13) break;
                size_t flen = rem - 13;
                while (flen > 0 && (((unsigned char)cur[flen]) & 0xC0u) == 0x80u) flen--;
                if (flen == 0) break;
                sbuf frag; sb_init(&frag, flen + 16);
                sb_append_json_str_body(&frag, cur, flen);
                sse_send_tc_args(ctx, ctx->tc_cur_idx, frag.data, frag.len);
                sb_free(&frag);
                ctx->tc_scan += flen;
                break;
            }
        } else if (ctx->tc_state == 4) {
            const char *cur = ctx->tc_buf.data + ctx->tc_scan;
            const char *pe = strstr(cur, "</parameter>");
            if (!pe && !flush_end) break;
            const char *fe = pe ? NULL : strstr(cur, "</function>");
            const char *endp = pe ? pe : (fe ? fe : (ctx->tc_buf.data + ctx->tc_buf.len));
            size_t vlen = (size_t)(endp - cur);
            if (vlen > 0 && cur[vlen - 1] == '\n') vlen--;
            const char *ts = cur; size_t tl = vlen;
            while (tl > 0 && isspace((unsigned char)*ts)) { ts++; tl--; }
            while (tl > 0 && isspace((unsigned char)ts[tl - 1])) tl--;
            size_t jl = (tl > 0) ? json_valid_prefix_len(ts, tl) : 0;
            if (jl > 0) {
                sse_send_tc_args(ctx, ctx->tc_cur_idx, ts, jl);
            } else {
                sbuf frag; sb_init(&frag, vlen + 16);
                sb_append_json_str(&frag, cur, vlen);
                sse_send_tc_args(ctx, ctx->tc_cur_idx, frag.data, frag.len);
                sb_free(&frag);
            }
            ctx->tc_n_params++;
            if (pe) {
                ctx->tc_scan = (size_t)((pe + 12) - ctx->tc_buf.data);
                ctx->tc_state = 1;
            } else {
                ctx->tc_scan = ctx->tc_buf.len;
                ctx->tc_state = 5;
                break;
            }
        } else {
            break;
        }
    }
}

static void emit_completed_tool_call(gen_stream_ctx *ctx) {
    if (ctx->tc_streamed) {
        tc_stream_step(ctx, true);
        sse_send_tc_args(ctx, ctx->tc_cur_idx, "}", 1);
        int idx = ctx->n_tcs++;
        ctx->tcs = realloc(ctx->tcs, (size_t)ctx->n_tcs * sizeof(emitted_tc));
        ctx->tcs[idx].id   = strdup(ctx->tc_cur_id);
        ctx->tcs[idx].name = strdup(ctx->tc_cur_name.data);
        ctx->tcs[idx].args = strdup(ctx->tc_acc_args.data);
        tc_reset_stream_state(ctx);
        sb_clear(&ctx->tc_buf);
        return;
    }

    sbuf name, args;
    sb_init(&name, 64);
    sb_init(&args, 256);
    if (parse_qwen4_tool_call(ctx->tc_buf.data, ctx->tc_buf.len, ctx->tools, &name, &args)) {
        int idx = ctx->n_tcs++;
        ctx->tcs = realloc(ctx->tcs, (size_t)ctx->n_tcs * sizeof(emitted_tc));
        char call_id[48];
        snprintf(call_id, sizeof(call_id), "call_%llu_%d", (unsigned long long)ctx->req_seq, idx + 1);
        ctx->tcs[idx].id   = strdup(call_id);
        ctx->tcs[idx].name = strdup(name.data);
        ctx->tcs[idx].args = strdup(args.data);

        if (ctx->stream) {
            sbuf j; sb_init(&j, args.len + 320);
            char pfx[256];
            int pl = snprintf(pfx, sizeof(pfx),
                "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,"
                "\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":%d,"
                "\"id\":\"%s\",\"type\":\"function\",\"function\":{\"name\":",
                ctx->req_id, ctx->created, ctx->model_name, idx, call_id);
            sb_append(&j, pfx, (size_t)pl);
            sb_append_json_str(&j, name.data, name.len);
            sb_puts(&j, ",\"arguments\":");
            sb_append_json_str(&j, args.data, args.len);
            sb_puts(&j, "}}]},\"finish_reason\":null}]}\n\n");
            if (!send_all(ctx->fd, j.data, j.len)) ctx->aborted = true;
            sb_free(&j);
        }
    } else if (ctx->tc_buf.len > 0) {
        /* Failed to parse as tool call -> emit as normal content so nothing is lost */
        sb_append(&ctx->acc_content, ctx->tc_buf.data, ctx->tc_buf.len);
        sse_send_delta(ctx, "content", ctx->tc_buf.data, ctx->tc_buf.len);
    }
    sb_free(&name);
    sb_free(&args);
    tc_reset_stream_state(ctx);
    sb_clear(&ctx->tc_buf);
}

static void emit_text_chunk(gen_stream_ctx *ctx, const char *s, size_t n) {
    if (n == 0 || ctx->aborted) return;
    if (ctx->in_tool_call) {
        sb_append(&ctx->tc_buf, s, n);
        /* Also detect plain-text </tool_call> closing tag if not tokenized as special ID */
        char *end_tag = strstr(ctx->tc_buf.data + ctx->tc_scan, "</tool_call>");
        if (end_tag) {
            ctx->tc_buf.len = (size_t)(end_tag - ctx->tc_buf.data);
            ctx->tc_buf.data[ctx->tc_buf.len] = '\0';
            ctx->in_tool_call = false;
            emit_completed_tool_call(ctx);
        } else if (ctx->stream) {
            tc_stream_step(ctx, false);
        }
        return;
    }
    if (ctx->in_think) {
        sb_append(&ctx->acc_reasoning, s, n);
        sse_send_delta(ctx, "reasoning_content", s, n);
        return;
    }

    sb_append(&ctx->acc_content, s, n);

    /* Check user stop strings */
    for (int i = 0; i < ctx->n_stop_strs; i++) {
        if (ctx->stop_lens[i] > 0 && ctx->acc_content.len >= ctx->stop_lens[i]) {
            char *hit = strstr(ctx->acc_content.data + (ctx->acc_content.len > ctx->stop_lens[i] + n ?
                               ctx->acc_content.len - ctx->stop_lens[i] - n : 0),
                               ctx->stop_strs[i]);
            if (hit) {
                ctx->acc_content.len = (size_t)(hit - ctx->acc_content.data);
                ctx->acc_content.data[ctx->acc_content.len] = '\0';
                ctx->hit_stop_str = true;
                return;
            }
        }
    }

    sse_send_delta(ctx, "content", s, n);
}

static int server_token_cb(int32_t tok_id, void *ud) {
    gen_stream_ctx *ctx = (gen_stream_ctx *)ud;
    if (ctx->aborted || ctx->hit_stop_str || g_stop) return 1;

    ctx->gen_toks++;
    if (ctx->gen_toks == 1u) {
        ctx->gen_t0 = srv_mono_s();
    }
    if (ctx->gen_toks == 1u || (ctx->gen_toks & 15u) == 0u) {
        double dt = srv_mono_s() - ctx->gen_t0;
        double tps = (ctx->gen_toks > 1u && dt > 0.005) ? ((double)(ctx->gen_toks - 1u) / dt) : 0.0;
        const char *ph = ctx->in_tool_call ? "tool_call" : (ctx->in_think ? "thinking" : "writing");
        write_progress_json(ph, ctx->req_seq, ctx->gen_toks, ctx->max_tokens, ctx->cached_toks, tps);
    }

    /* Handle Qwen4 special control tokens cleanly */
    if (tok_id == TOK_THINK) {
        ctx->in_think = true;
        return 0;
    }
    if (tok_id == TOK_THINK_END) {
        ctx->in_think = false;
        return 0;
    }
    if (tok_id == TOK_TOOL_CALL) {
        if (ctx->in_tool_call && (ctx->tc_streamed || ctx->tc_buf.len > 0)) {
            ctx->in_tool_call = false;
            emit_completed_tool_call(ctx);
        }
        ctx->in_think = false;
        ctx->in_tool_call = true;
        tc_reset_stream_state(ctx);
        sb_clear(&ctx->tc_buf);
        return 0;
    }
    if (tok_id == TOK_TOOL_END) {
        if (ctx->in_tool_call) {
            ctx->in_tool_call = false;
            emit_completed_tool_call(ctx);
        }
        return ctx->aborted ? 1 : 0;
    }
    if (tok_id == TOK_IM_END || tok_id == TOK_ENDOFTEXT) {
        return 1;
    }

    char piece[512];
    size_t plen = q4_tok_decode_id(ctx->tok, tok_id, piece, sizeof(piece));
    if (plen == 0) return 0;

    /* Combine with any pending incomplete UTF-8 prefix */
    char comb[528];
    size_t clen = 0;
    if (ctx->utf8_pend_len > 0) {
        memcpy(comb, ctx->utf8_pend, ctx->utf8_pend_len);
        clen = ctx->utf8_pend_len;
        ctx->utf8_pend_len = 0;
    }
    memcpy(comb + clen, piece, plen);
    clen += plen;

    size_t good = utf8_complete_prefix((const unsigned char *)comb, clen);
    if (good < clen) {
        ctx->utf8_pend_len = clen - good;
        if (ctx->utf8_pend_len > sizeof(ctx->utf8_pend)) ctx->utf8_pend_len = sizeof(ctx->utf8_pend);
        memcpy(ctx->utf8_pend, comb + good, ctx->utf8_pend_len);
    }
    if (good > 0) {
        emit_text_chunk(ctx, comb, good);
    }
    return (ctx->aborted || ctx->hit_stop_str) ? 1 : 0;
}

/* ---------------- Chat Completions Handler ---------------- */

typedef struct {
    qwen4_engine  *eng;
    qwen4_cfg      cfg;
    const char    *mmproj_path;
    q4_vision_ctx *vis;
    vis_cache      vcache;
    const char    *alias;
    int            n_draft;
    q4_lm_mode     lm_mode;
    uint64_t       req_seq;
    int            idle_unload_sec;
    double         last_used_s;
    resp_cache     rcache;
} server_state;

typedef struct {
    volatile int stop;
    uint64_t     req_seq;
    double       t0;
} load_hb_ctx;

static void *load_hb_thread(void *arg) {
    load_hb_ctx *hb = (load_hb_ctx *)arg;
    while (!__atomic_load_n(&hb->stop, __ATOMIC_ACQUIRE)) {
        uint32_t ms = (uint32_t)((srv_mono_s() - hb->t0) * 1000.0);
        write_progress_json("loading", hb->req_seq, ms, 0u, 0u, 0.0);
        usleep(200000);
    }
    return NULL;
}

static bool ensure_engine_loaded(server_state *st) {
    if (st->eng) return true;
    fprintf(stderr, "[qwen4-server] Demand-loading Qwen4 engine (ctx=%u, draft=%d, lm_mode=%d)...\n",
            st->cfg.max_ctx, st->n_draft, (int)st->lm_mode);
    load_hb_ctx hb = { .stop = 0, .req_seq = st->req_seq + 1ULL, .t0 = srv_mono_s() };
    write_progress_json("loading", hb.req_seq, 0u, 0u, 0u, 0.0);
    pthread_t th;
    bool has_th = (pthread_create(&th, NULL, load_hb_thread, &hb) == 0);
    st->eng = qwen4_create(&st->cfg);
    __atomic_store_n(&hb.stop, 1, __ATOMIC_RELEASE);
    if (has_th) pthread_join(th, NULL);
    if (!st->eng) {
        write_progress_json("idle", hb.req_seq, 0u, 0u, 0u, 0.0);
        fprintf(stderr, "[qwen4-server] Failed to initialize engine!\n");
        return false;
    }
    if (!st->vis && st->mmproj_path && st->mmproj_path[0]) {
        st->vis = q4_vision_create(st->mmproj_path);
    }
    st->last_used_s = srv_mono_s();
    return true;
}

static void unload_engine(server_state *st) {
    if (!st->eng) return;
    double idle_s = srv_mono_s() - st->last_used_s;
    fprintf(stderr, "[qwen4-server] Idle %.0fs (>= %ds) — unloading model to free VRAM/RAM...\n",
            idle_s, st->idle_unload_sec);
    qwen4_destroy(st->eng);
    st->eng = NULL;
    q4_vision_destroy(st->vis);
    st->vis = NULL;
    vis_cache_free(&st->vcache);
    resp_cache_free(&st->rcache);
    memset(&st->rcache, 0, sizeof(st->rcache));
    malloc_trim(0);
    write_progress_json("idle", st->req_seq, 0u, 0u, 0u, 0.0);
    fprintf(stderr, "[qwen4-server] Model unloaded (standby mode, 0 MiB GPU).\n");
}

static void handle_chat_completions(server_state *st, int cfd, const sbuf *body) {
    jparser p = { body->data, body->len, 0 };
    jval req;
    if (!jparse_val(&p, &req, 0) || req.type != J_OBJ) {
        const char *err = "{\"error\":{\"message\":\"Invalid JSON body\",\"type\":\"invalid_request_error\"}}";
        send_http_json(cfd, 400, "Bad Request", err, strlen(err));
        return;
    }

    bool stream = false;
    const jval *jv_stream = jobj_get(&req, "stream");
    if (jv_stream && jv_stream->type == J_BOOL) stream = jv_stream->bval;

    int max_tokens = 16384;
    const jval *jv_mt = jobj_get(&req, "max_tokens");
    if (!jv_mt) jv_mt = jobj_get(&req, "max_completion_tokens");
    if (jv_mt && jv_mt->type == J_NUM && jv_mt->nval >= 1) max_tokens = (int)jv_mt->nval;

    q4_sampler_cfg scfg = { .temp = 0.7f, .top_k = 20, .top_p = 0.95f,
                            .presence_penalty = 0.0f, .frequency_penalty = 0.0f, .repeat_last_n = 128,
                            .rng_state = (uint64_t)time(NULL) ^ (st->req_seq * 6364136223846793005ULL) };
    const jval *jv_temp = jobj_get(&req, "temperature");
    if (jv_temp && jv_temp->type == J_NUM) scfg.temp = (float)jv_temp->nval;
    const jval *jv_topp = jobj_get(&req, "top_p");
    if (jv_topp && jv_topp->type == J_NUM) scfg.top_p = (float)jv_topp->nval;
    const jval *jv_topk = jobj_get(&req, "top_k");
    if (jv_topk && jv_topk->type == J_NUM) scfg.top_k = (int)jv_topk->nval;
    const jval *jv_seed = jobj_get(&req, "seed");
    if (jv_seed && jv_seed->type == J_NUM) scfg.rng_state = (uint64_t)jv_seed->nval;
    const jval *jv_pp = jobj_get(&req, "presence_penalty");
    bool has_pp = (jv_pp && jv_pp->type == J_NUM);
    if (has_pp) scfg.presence_penalty = (float)jv_pp->nval;
    const jval *jv_fp = jobj_get(&req, "frequency_penalty");
    bool has_fp = (jv_fp && jv_fp->type == J_NUM);
    if (has_fp) scfg.frequency_penalty = (float)jv_fp->nval;
    const jval *jv_rln = jobj_get(&req, "repeat_last_n");
    if (jv_rln && jv_rln->type == J_NUM && jv_rln->nval >= 1) scfg.repeat_last_n = (int)jv_rln->nval;

    /* Determine Qwen4 reasoning effort: default "off" unless requested */
    const char *effort = "off";
    const char *req_effort = "off";
    const jval *jv_re = jobj_get(&req, "reasoning_effort");
    if (jv_re && jv_re->type == J_STR && jv_re->sval) {
        req_effort = jv_re->sval;
        if (strcmp(jv_re->sval, "off") == 0 || strcmp(jv_re->sval, "none") == 0) effort = "off";
        else if (strcmp(jv_re->sval, "low") == 0 || strcmp(jv_re->sval, "minimal") == 0) effort = "low";
        else if (strcmp(jv_re->sval, "xhigh") == 0) effort = "xhigh";
        else effort = "high";
    } else {
        const jval *jv_ctk = jobj_get(&req, "chat_template_kwargs");
        const jval *jv_et  = jobj_get(jv_ctk, "enable_thinking");
        if (!jv_et) jv_et = jobj_get(&req, "enable_thinking");
        if (jv_et && jv_et->type == J_BOOL) {
            effort = jv_et->bval ? "high" : "off";
            req_effort = effort;
        }
    }
    /* Gentle thinking-only anti-loop presence penalty + assistant-only DRY anti-loop sampler.
     * NEVER apply frequency_penalty or post-</think> presence_penalty by default — they corrupt
     * repeated syntax tokens (')', ';', '}', '</parameter>') when writing code/HTML/tool calls
     * Assistant-only DRY scans ONLY current generation + previous assistant turns (NEVER toolResult),
     * so edit.oldText / file quoting stays 100% verbatim exact while breaking cross-turn <think>
     * and identical <tool_call> loops */
    bool auto_think_only_pen = false;
    if (strcmp(effort, "off") != 0 && !has_pp && !has_fp) {
        scfg.presence_penalty  = 0.4f;
        scfg.frequency_penalty = 0.0f;
        auto_think_only_pen    = true;
    }
    /* Long-phrase thinking-only assistant DRY anti-loop (min_len=12):
     * NEVER fires on short domain identifiers/paths (e.g. "pkg/base", file paths) and NEVER
     * touches post-</think> code/tool_calls, while cleanly breaking >=12-token repeating
     * <think> loops both within a turn and across turns Overridable via Q4_DRY_MULT / Q4_DRY_THINK_LEN. */
    scfg.dry_multiplier = 1.2f;
    scfg.dry_base       = 1.75f;
    scfg.dry_think_len  = 12;
    scfg.dry_out_len    = 0;
    scfg.dry_window     = 8192;
    const char *env_dry = getenv("Q4_DRY_MULT");
    if (env_dry) scfg.dry_multiplier = (float)atof(env_dry);
    const char *env_dtl = getenv("Q4_DRY_THINK_LEN");
    if (env_dtl && atoi(env_dtl) > 0) scfg.dry_think_len = atoi(env_dtl);

    const q4_tokenizer *tok = qwen4_get_tokenizer(st->eng);
    tok_vec prompt_toks = {0};
    int rc_hits = 0;
    size_t prompt_base_len = 0;
    q4_tok_span asst_spans[Q4_MAX_DRY_SPANS];
    int n_asst_spans = 0;
    bool dup_tool_loop = false;
    q4_image_span imgs[Q4_MAX_IMAGES];
    int n_imgs = 0;
    uint64_t next_seq = st->req_seq + 1ULL;
    build_qwen4_prompt_tokens(tok, st->vis, &st->vcache, next_seq, &req, effort, &st->rcache,
                              &rc_hits, &prompt_base_len, asst_spans, &n_asst_spans,
                              &dup_tool_loop, imgs, &n_imgs, &prompt_toks);
    scfg.dry_asst_spans   = asst_spans;
    scfg.dry_n_asst_spans = n_asst_spans;
    if (dup_tool_loop && !env_dry) {
        scfg.dry_multiplier = 2.0f;
        scfg.dry_think_len  = 7;
    }

    const q4f_header *hdr = qwen4_get_header(st->eng);
    (void)hdr;
    /* Keep within engine max_ctx. Query the engine's ACTUAL effective limit so the
     * server guard can never admit a prompt the engine would heap-overflow on. */
    uint32_t max_ctx_safe = qwen4_get_max_ctx(st->eng);
    if (max_ctx_safe == 0u) max_ctx_safe = 16384;
    const char *env_ctx = getenv("Q4_SERVER_CTX");
    if (env_ctx && atoi(env_ctx) > 512) {
        uint32_t req = (uint32_t)atoi(env_ctx);
        if (req < max_ctx_safe) max_ctx_safe = req;
    }

    if (prompt_toks.len + 16 >= max_ctx_safe) {
        char err[256];
        snprintf(err, sizeof(err),
                 "{\"error\":{\"message\":\"Prompt (%zu tokens) exceeds server context (%u)\",\"type\":\"invalid_request_error\"}}",
                 prompt_toks.len, max_ctx_safe);
        send_http_json(cfd, 400, "Bad Request", err, strlen(err));
        free(prompt_toks.ids);
        jval_free(&req);
        return;
    }
    if ((uint32_t)max_tokens > max_ctx_safe - (uint32_t)prompt_toks.len - 16u) {
        max_tokens = (int)(max_ctx_safe - (uint32_t)prompt_toks.len - 16u);
    }

    char req_id[48];
    uint64_t this_seq = ++st->req_seq;
    snprintf(req_id, sizeof(req_id), "chatcmpl-q4f-%llu", (unsigned long long)this_seq);
    long created = (long)time(NULL);
    const char *model_name = jstr_or(jobj_get(&req, "model"), st->alias);

    gen_stream_ctx gctx;
    memset(&gctx, 0, sizeof(gctx));
    gctx.fd = cfd;
    gctx.stream = stream;
    gctx.req_id = req_id;
    gctx.req_seq = this_seq;
    gctx.created = created;
    gctx.model_name = model_name;
    gctx.tok = tok;
    gctx.tools = jobj_get(&req, "tools");
    gctx.has_tools = (gctx.tools && gctx.tools->type == J_ARR && gctx.tools->count > 0);
    gctx.in_think = (strcmp(effort, "off") != 0);
    gctx.last_hb_s = srv_mono_s();
    sb_init(&gctx.tc_buf, 256);
    sb_init(&gctx.tc_cur_name, 64);
    sb_init(&gctx.tc_cur_key, 64);
    sb_init(&gctx.tc_acc_args, 256);
    sb_init(&gctx.acc_content, 1024);
    sb_init(&gctx.acc_reasoning, 512);

    const jval *jv_stop = jobj_get(&req, "stop");
    if (jv_stop && jv_stop->type == J_STR && jv_stop->slen > 0) {
        gctx.stop_strs[0] = jv_stop->sval; gctx.stop_lens[0] = jv_stop->slen; gctx.n_stop_strs = 1;
    } else if (jv_stop && jv_stop->type == J_ARR) {
        for (size_t i = 0; i < jv_stop->count && gctx.n_stop_strs < 8; i++) {
            if (jv_stop->items[i].type == J_STR && jv_stop->items[i].slen > 0) {
                gctx.stop_strs[gctx.n_stop_strs] = jv_stop->items[i].sval;
                gctx.stop_lens[gctx.n_stop_strs] = jv_stop->items[i].slen;
                gctx.n_stop_strs++;
            }
        }
    }

    /* Set active image embeddings + 3D IMROPE before multi-turn prefix matching */
    qwen4_set_images(st->eng, imgs, n_imgs);
    uint32_t cached = qwen4_prepare_prefix(st->eng, prompt_toks.ids, (uint32_t)prompt_toks.len);
    gctx.cached_toks = cached;
    gctx.max_tokens  = (uint32_t)max_tokens;

    int32_t *seq = malloc((size_t)(max_ctx_safe + 32u) * sizeof(int32_t));
    memcpy(seq, prompt_toks.ids, prompt_toks.len * sizeof(int32_t));

    if (stream) {
        const char *sse_hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Headers: *\r\n"
            "Connection: close\r\n\r\n";
        if (!send_all(cfd, sse_hdr, strlen(sse_hdr))) gctx.aborted = true;
        else {
            char first_chunk[384];
            int fl = snprintf(first_chunk, sizeof(first_chunk),
                "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,"
                "\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n",
                req_id, created, model_name);
            if (!send_all(cfd, first_chunk, (size_t)fl)) gctx.aborted = true;
        }
    }

    q4_gen_stats stats;
    memset(&stats, 0, sizeof(stats));
    stats.n_draft = st->n_draft;
    stats.lm_mode = (int)st->lm_mode;
    stats.use_ple_prefetch = 1;

    int n_gen = 0;
    if (!gctx.aborted) {
        /* Save prefix checkpoint right BEFORE the 3-4 token generation prompt so abort+new-message reuses cached prefix */
        qwen4_set_ckpt_pos(st->eng, (prompt_base_len >= 64) ? (uint32_t)prompt_base_len : 0u);
        qwen4_set_prefill_cb(st->eng, server_prefill_cb, &gctx);
        int32_t first_tok = qwen4_prefill_and_sample_first(
            st->eng, seq, cached, (uint32_t)prompt_toks.len, &scfg, &stats);
        qwen4_set_prefill_cb(st->eng, NULL, NULL);

        /* Enforce a graceful thinking-token budget so reasoning loops cleanly close </think>
         * and emit the final answer/tool call instead of burning all max_tokens and truncating */
        int think_budget = 0;
        if (strcmp(effort, "off") != 0) {
            if (strcmp(req_effort, "minimal") == 0)      think_budget = 512;
            else if (strcmp(effort, "low") == 0)         think_budget = 1024;
            else if (strcmp(req_effort, "medium") == 0)  think_budget = 3072;
            else if (strcmp(effort, "xhigh") == 0)       think_budget = 12288;
            else                                         think_budget = 6144;
            const char *env_tb = getenv("Q4_THINK_BUDGET");
            if (env_tb && atoi(env_tb) >= 0) think_budget = atoi(env_tb);
            if (think_budget > 0) {
                int max_pct = (strcmp(effort, "low") == 0) ? 55 :
                              (strcmp(effort, "xhigh") == 0) ? 75 : 65;
                int cap_by_mt = (max_tokens * max_pct) / 100;
                if (cap_by_mt < 64) cap_by_mt = 64;
                if (think_budget > cap_by_mt) think_budget = cap_by_mt;
                if (max_tokens > 1536 && think_budget > max_tokens - 1024) {
                    think_budget = max_tokens - 1024;
                }
            }
        }
        qwen4_set_think_budget(st->eng, think_budget, TOK_THINK_END);
        qwen4_set_think_only_penalty(st->eng, auto_think_only_pen);

        int32_t stop_ids[2] = { TOK_IM_END, TOK_ENDOFTEXT };
        n_gen = qwen4_generate(
            st->eng, seq, (uint32_t)prompt_toks.len, first_tok,
            max_tokens, st->n_draft, st->lm_mode,
            stop_ids, 2, &scfg, server_token_cb, &gctx, &stats);
    }
    write_progress_json("idle", this_seq, 0u, 0u, cached, 0.0);

    /* Flush any dangling incomplete tool call */
    if (gctx.in_tool_call && gctx.tc_buf.len > 0 && !gctx.aborted) {
        gctx.in_tool_call = false;
        emit_completed_tool_call(&gctx);
    }

    const char *finish_reason = (gctx.n_tcs > 0) ? "tool_calls" :
                                (n_gen >= max_tokens && !gctx.hit_stop_str) ? "length" : "stop";

    /* Store exact generated tokens into assistant-turn prefix cache when generation completed naturally */
    if (!gctx.aborted && !gctx.hit_stop_str && strcmp(finish_reason, "length") != 0 && n_gen > 0) {
        uint32_t hist_len = 0;
        const int32_t *hist = qwen4_get_hist_tokens(st->eng, &hist_len);
        if (hist && hist_len > (uint32_t)prompt_toks.len &&
            (hist_len - (uint32_t)prompt_toks.len) == (uint32_t)n_gen) {
            bool had_think_end = (strcmp(effort, "off") == 0);
            size_t pos_after_think = (had_think_end && prompt_toks.len > 0)
                                     ? (prompt_toks.len - 1u) : prompt_toks.len;
            uint64_t rhash = hash_assistant_emitted(
                gctx.acc_reasoning.data, gctx.acc_reasoning.len,
                gctx.acc_content.data, gctx.acc_content.len,
                gctx.tcs, gctx.n_tcs);
            resp_cache_store(&st->rcache, pos_after_think, had_think_end,
                             rhash, hist + prompt_toks.len, (size_t)n_gen);
        }
    }

    if (stream) {
        if (!gctx.aborted) {
            char fin[512];
            int fl = snprintf(fin, sizeof(fin),
                "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,"
                "\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],"
                "\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,\"total_tokens\":%zu}}\n\n"
                "data: [DONE]\n\n",
                req_id, created, model_name, finish_reason,
                prompt_toks.len, n_gen, prompt_toks.len + (size_t)n_gen);
            send_all(cfd, fin, (size_t)fl);
        }
    } else {
        sbuf resp; sb_init(&resp, gctx.acc_content.len + gctx.acc_reasoning.len + 1024);
        char pfx[384];
        int pl = snprintf(pfx, sizeof(pfx),
            "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%ld,\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":",
            req_id, created, model_name);
        sb_append(&resp, pfx, (size_t)pl);
        if (gctx.acc_content.len > 0 || gctx.n_tcs == 0) {
            sb_append_json_str(&resp, gctx.acc_content.data, gctx.acc_content.len);
        } else {
            sb_puts(&resp, "null");
        }
        if (gctx.acc_reasoning.len > 0) {
            sb_puts(&resp, ",\"reasoning_content\":");
            sb_append_json_str(&resp, gctx.acc_reasoning.data, gctx.acc_reasoning.len);
        }
        if (gctx.n_tcs > 0) {
            sb_puts(&resp, ",\"tool_calls\":[");
            for (int i = 0; i < gctx.n_tcs; i++) {
                if (i > 0) sb_putc(&resp, ',');
                sb_puts(&resp, "{\"id\":");
                sb_append_json_str(&resp, gctx.tcs[i].id, strlen(gctx.tcs[i].id));
                sb_puts(&resp, ",\"type\":\"function\",\"function\":{\"name\":");
                sb_append_json_str(&resp, gctx.tcs[i].name, strlen(gctx.tcs[i].name));
                sb_puts(&resp, ",\"arguments\":");
                sb_append_json_str(&resp, gctx.tcs[i].args, strlen(gctx.tcs[i].args));
                sb_puts(&resp, "}}");
            }
            sb_putc(&resp, ']');
        }
        char tail[256];
        int tl = snprintf(tail, sizeof(tail),
            "},\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,\"total_tokens\":%zu}}",
            finish_reason, prompt_toks.len, n_gen, prompt_toks.len + (size_t)n_gen);
        sb_append(&resp, tail, (size_t)tl);
        send_http_json(cfd, 200, "OK", resp.data, resp.len);
        sb_free(&resp);
    }

    double pf_tps  = (stats.t_prefill_ms > 0.0) ? (stats.n_prefill_tok / (stats.t_prefill_ms * 1e-3)) : 0.0;
    double dec_tps = (stats.t_decode_ms > 0.0 && n_gen > 1) ? ((double)(n_gen - 1) / (stats.t_decode_ms * 1e-3)) : 0.0;
    fprintf(stderr, "[qwen4-server] effort=%s prompt=%zu (cached=%u rhit=%d kvpg=%u) prefill=%d tok @ %.1f t/s | decode=%d tok @ %.2f t/s",
            effort, prompt_toks.len, cached, rc_hits, qwen4_get_kv_pages(st->eng), stats.n_prefill_tok, pf_tps, n_gen, dec_tps);
    if (stats.n_draft_gen > 0) {
        fprintf(stderr, " (MTP %d/%d=%.1f%% mean=%.2f %.1fms/st)",
                stats.n_draft_acc, stats.n_draft_gen,
                100.0 * stats.n_draft_acc / stats.n_draft_gen,
                stats.n_verify_steps ? (double)(n_gen - 1) / (double)stats.n_verify_steps : 0.0,
                stats.n_verify_steps ? (stats.t_decode_ms / (double)stats.n_verify_steps) : 0.0);
    }
    fprintf(stderr, " | finish=%s%s\n", finish_reason, gctx.aborted ? " (aborted)" : "");

    for (int i = 0; i < gctx.n_tcs; i++) {
        free(gctx.tcs[i].id); free(gctx.tcs[i].name); free(gctx.tcs[i].args);
    }
    free(gctx.tcs);
    sb_free(&gctx.tc_buf);
    sb_free(&gctx.tc_cur_name);
    sb_free(&gctx.tc_cur_key);
    sb_free(&gctx.tc_acc_args);
    sb_free(&gctx.acc_content);
    sb_free(&gctx.acc_reasoning);
    free(seq);
    free(prompt_toks.ids);
    jval_free(&req);
}

int main(int argc, char **argv) {
    const char *host   = "127.0.0.1";
    int         port   = 9931;
    const char *q4f    = getenv("Q4_MODEL");
    const char *shard1 = getenv("Q4_SHARD1");
    const char *ngram  = getenv("Q4_NGRAM");
    const char *hsaco  = getenv("Q4_HSACO");
    const char *dflash = getenv("Q4_DFLASH");
    const char *mmproj = getenv("Q4_MMPROJ");
    if (!hsaco || !hsaco[0]) hsaco = "build/qwen4_kernels.hsaco";
    const char *alias  = "qwen4-35b";
    uint32_t    ctx    = 131072;
    int         n_draft = 7;
    int         lm_mode = Q4_LM_2STAGE_Q1F;
    bool        lazy_load = (getenv("Q4_LAZY_LOAD") && atoi(getenv("Q4_LAZY_LOAD")) > 0);
    int         idle_unload = 0;
    const char *env_idle = getenv("Q4_IDLE_UNLOAD");
    if (env_idle && atoi(env_idle) > 0) idle_unload = atoi(env_idle);
    g_progress_file = getenv("Q4_PROGRESS_FILE");

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            fprintf(stderr,
                "Usage: %s --model <model.q4f> --shard1 <shard1.gguf> --ngram <ngram.gguf> [options]\n"
                "Options:\n"
                "  --dflash <dflash2.gguf>  Optional Sagittarius-A DFlash2 parallel drafter\n"
                "  --mmproj <mmproj.gguf>   Optional Qwen4 multimodal vision projector (lazy mmap)\n"
                "  --hsaco  <path.hsaco>    Compiled gfx1150 kernel binary (default: build/qwen4_kernels.hsaco)\n"
                "  --host   <addr>          Bind address (default: 127.0.0.1)\n"
                "  --port   <port>          Listen port (default: 9931)\n"
                "  --alias  <name>          Reported model ID (default: qwen4-35b)\n"
                "  --ctx    <tokens>        Max context length (default: 131072)\n"
                "  --draft  <K>             Speculative draft count, 0 to disable (default: 7)\n"
                "  --lm-mode <0|1|2>        LM head mode: 0=exact, 1=2-stage Q1F (default), 2=Q2F\n"
                "  --lazy                   Delay model load until first /v1/chat/completions request\n"
                "  --idle-unload <sec>      Unload model after N idle seconds (0 = stay loaded)\n"
                "  --progress-file <path>   Optional JSON status file for external UI polling\n",
                argv[0]);
            return 0;
        }
        else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) host = argv[++i];
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) q4f = argv[++i];
        else if (strcmp(argv[i], "--shard1") == 0 && i + 1 < argc) shard1 = argv[++i];
        else if (strcmp(argv[i], "--ngram") == 0 && i + 1 < argc) ngram = argv[++i];
        else if (strcmp(argv[i], "--hsaco") == 0 && i + 1 < argc) hsaco = argv[++i];
        else if (strcmp(argv[i], "--dflash") == 0 && i + 1 < argc) dflash = argv[++i];
        else if (strcmp(argv[i], "--mmproj") == 0 && i + 1 < argc) mmproj = argv[++i];
        else if (strcmp(argv[i], "--alias") == 0 && i + 1 < argc) alias = argv[++i];
        else if ((strcmp(argv[i], "--ctx") == 0 || strcmp(argv[i], "-c") == 0) && i + 1 < argc) ctx = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--draft") == 0 && i + 1 < argc) n_draft = atoi(argv[++i]);
        else if (strcmp(argv[i], "--lm-mode") == 0 && i + 1 < argc) lm_mode = atoi(argv[++i]);
        else if (strcmp(argv[i], "--lazy") == 0) lazy_load = true;
        else if (strcmp(argv[i], "--idle-unload") == 0 && i + 1 < argc) idle_unload = atoi(argv[++i]);
        else if (strcmp(argv[i], "--progress-file") == 0 && i + 1 < argc) g_progress_file = argv[++i];
    }
    if (!q4f || !q4f[0] || !shard1 || !shard1[0] || !ngram || !ngram[0]) {
        fprintf(stderr, "Error: --model, --shard1, and --ngram are required (or set Q4_MODEL, Q4_SHARD1, Q4_NGRAM).\n"
                        "Run '%s --help' for usage.\n", argv[0]);
        return 1;
    }

    char ctx_env[32];
    snprintf(ctx_env, sizeof(ctx_env), "%u", ctx);
    setenv("Q4_SERVER_CTX", ctx_env, 1);

    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT,  on_signal);
    signal(SIGTERM, on_signal);

    server_state st = {
        .eng = NULL,
        .cfg = {
            .q4f_path         = q4f,
            .shard1_gguf_path = shard1,
            .ngram_gguf_path  = ngram,
            .hsaco_path       = hsaco,
            .dflash_gguf_path = dflash,
            .max_ctx          = ctx,
            .lm_mode          = lm_mode,
        },
        .mmproj_path     = mmproj,
        .vis             = NULL,
        .alias           = alias,
        .n_draft         = n_draft,
        .lm_mode         = (q4_lm_mode)lm_mode,
        .req_seq         = 0,
        .idle_unload_sec = idle_unload > 0 ? idle_unload : 0,
        .last_used_s     = srv_mono_s(),
    };

    int sfd = socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) { perror("socket"); return 1; }
    int one = 1;
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((uint16_t)port);
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
        fprintf(stderr, "Invalid host: %s\n", host);
        close(sfd); return 1;
    }
    if (bind(sfd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        perror("bind");
        close(sfd); return 1;
    }
    if (listen(sfd, 16) != 0) {
        perror("listen");
        close(sfd); return 1;
    }

    if (!lazy_load) {
        if (!ensure_engine_loaded(&st)) {
            close(sfd);
            return 1;
        }
    } else {
        write_progress_json("idle", 0ULL, 0u, 0u, 0u, 0.0);
    }

    fprintf(stderr, "[qwen4-server] Listening on http://%s:%d/v1 (model=%s, %s, idle_unload=%ds — NO llama-server)\n",
            host, port, alias, lazy_load ? "lazy standby" : "preloaded", st.idle_unload_sec);

    sbuf body; sb_init(&body, 8192);

    while (!g_stop) {
        struct pollfd pfd = { .fd = sfd, .events = POLLIN, .revents = 0 };
        int pr = poll(&pfd, 1, 1000);
        if (pr < 0) {
            if (errno == EINTR) continue;
            perror("poll");
            break;
        }
        if (pr == 0) {
            if (st.eng && st.idle_unload_sec > 0 &&
                (srv_mono_s() - st.last_used_s) >= (double)st.idle_unload_sec) {
                unload_engine(&st);
            }
            continue;
        }
        struct sockaddr_in caddr;
        socklen_t clen = sizeof(caddr);
        int cfd = accept(sfd, (struct sockaddr *)&caddr, &clen);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            perror("accept");
            break;
        }
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

        char method[16], path[256];
        if (read_http_request(cfd, method, sizeof(method), path, sizeof(path), &body)) {
            if (strcmp(method, "OPTIONS") == 0) {
                const char *opt =
                    "HTTP/1.1 204 No Content\r\n"
                    "Access-Control-Allow-Origin: *\r\n"
                    "Access-Control-Allow-Headers: *\r\n"
                    "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                    "Content-Length: 0\r\nConnection: close\r\n\r\n";
                send_all(cfd, opt, strlen(opt));
            } else if (strcmp(method, "GET") == 0 && strcmp(path, "/health") == 0) {
                char ok[128];
                int ol = snprintf(ok, sizeof(ok), "{\"status\":\"ok\",\"loaded\":%s}", st.eng ? "true" : "false");
                send_http_json(cfd, 200, "OK", ok, (size_t)ol);
            } else if (strcmp(method, "GET") == 0 && (strcmp(path, "/v1/models") == 0 || strcmp(path, "/models") == 0)) {
                char resp[512];
                int rl = snprintf(resp, sizeof(resp),
                    "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\","
                    "\"created\":%ld,\"owned_by\":\"qwen4-fast\"}]}",
                    alias, (long)time(NULL));
                send_http_json(cfd, 200, "OK", resp, (size_t)rl);
            } else if (strcmp(method, "POST") == 0 &&
                       (strcmp(path, "/v1/chat/completions") == 0 || strcmp(path, "/chat/completions") == 0)) {
                if (!ensure_engine_loaded(&st)) {
                    const char *err = "{\"error\":{\"message\":\"Failed to load model\",\"type\":\"server_error\"}}";
                    send_http_json(cfd, 503, "Service Unavailable", err, strlen(err));
                } else {
                    handle_chat_completions(&st, cfd, &body);
                    st.last_used_s = srv_mono_s();
                }
            } else {
                const char *nf = "{\"error\":{\"message\":\"Not found\",\"type\":\"invalid_request_error\"}}";
                send_http_json(cfd, 404, "Not Found", nf, strlen(nf));
            }
        }
        close(cfd);
    }

    fprintf(stderr, "[qwen4-server] Shutting down cleanly...\n");
    vis_cache_free(&st.vcache);
    q4_vision_destroy(st.vis);
    resp_cache_free(&st.rcache);
    sb_free(&body);
    close(sfd);
    if (st.eng) qwen4_destroy(st.eng);
    return 0;
}
