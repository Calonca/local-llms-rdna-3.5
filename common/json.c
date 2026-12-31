#include "json.h"

#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------------- Growable byte buffer ---------------- */

void sb_init(sbuf *b, size_t cap) {
    b->cap = cap ? cap : 256;
    b->data = malloc(b->cap);
    b->len = 0;
    if (b->data) b->data[0] = '\0';
}
void sb_free(sbuf *b) { free(b->data); b->data = NULL; b->len = b->cap = 0; }
void sb_clear(sbuf *b) { b->len = 0; if (b->data) b->data[0] = '\0'; }
void sb_reserve(sbuf *b, size_t extra) {
    if (b->len + extra + 1 <= b->cap) return;
    size_t nc = b->cap ? b->cap : 256;
    if (extra > SIZE_MAX / 4 || b->len > SIZE_MAX / 4) { fprintf(stderr, "text buffer too large\n"); abort(); }
    while (nc < b->len + extra + 1) nc *= 2;
    b->data = realloc(b->data, nc);
    b->cap = nc;
}
void sb_append(sbuf *b, const char *s, size_t n) {
    if (!n) return;
    sb_reserve(b, n);
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
}
void sb_puts(sbuf *b, const char *s) { sb_append(b, s, strlen(s)); }
void sb_putc(sbuf *b, char c) { sb_reserve(b, 1); b->data[b->len++] = c; b->data[b->len] = '\0'; }

void sb_printf(sbuf *b, const char *format, ...) {
    va_list args;
    va_start(args, format);
    int n = vsnprintf(NULL, 0, format, args);
    va_end(args);
    if (n <= 0) return;
    sb_reserve(b, (size_t)n);
    va_start(args, format);
    vsnprintf(b->data + b->len, (size_t)n + 1, format, args);
    va_end(args);
    b->len += (size_t)n;
}

void sb_append_json_str_body(sbuf *b, const char *s, size_t n) {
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

void sb_append_json_str(sbuf *b, const char *s, size_t n) {
    sb_putc(b, '"');
    sb_append_json_str_body(b, s, n);
    sb_putc(b, '"');
}

/* ---------------- Minimal Recursive-Descent JSON Parser ---------------- */

void jskip_ws(jparser *p) {
    while (p->pos < p->len) {
        char c = p->s[p->pos];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') p->pos++;
        else break;
    }
}

void jval_free(jval *v) {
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

bool jparse_val(jparser *p, jval *out, int depth) {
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
        if (end == p->s + p->pos || !isfinite(v)) return false;
        p->pos = (size_t)(end - p->s);
        out->type = J_NUM; out->nval = v;
    } else {
        return false;
    }
    out->raw = p->s + start;
    out->raw_len = p->pos - start;
    return true;
}

const jval *jobj_get(const jval *obj, const char *key) {
    if (!obj || obj->type != J_OBJ) return NULL;
    for (size_t i = 0; i < obj->count; i++) {
        if (strcmp(obj->keys[i], key) == 0) return &obj->items[i];
    }
    return NULL;
}

const char *jstr_or(const jval *v, const char *def) {
    return (v && v->type == J_STR && v->sval) ? v->sval : def;
}

/* A number as Python writes it: 1.50 becomes 1.5, 1e3 becomes 1000.0, 1e-7 becomes 1e-07 */
static void append_number(sbuf *b, const jval *v) {
    if (!memchr(v->raw, '.', v->raw_len) && !memchr(v->raw, 'e', v->raw_len) && !memchr(v->raw, 'E', v->raw_len)) {
        if (v->nval == 0) sb_putc(b, '0');
        else sb_append(b, v->raw, v->raw_len);
        return;
    }
    char s[40];
    for (int digits = 0; digits <= 16; digits++) { /* the shortest text that gives the same number */
        snprintf(s, sizeof(s), "%.*e", digits, v->nval);
        if (strtod(s, NULL) == v->nval) break;
    }
    char *e = strchr(s, 'e');
    int exp10 = atoi(e + 1);
    if (exp10 < -4 || exp10 >= 16) { sb_puts(b, s); return; }
    int digits = 0;
    for (char *p = s; p < e; p++) digits += *p >= '0' && *p <= '9';
    int after = digits - 1 - exp10;
    sb_printf(b, "%.*f", after > 1 ? after : 1, v->nval);
}

void sb_append_json(sbuf *b, const jval *v) {
    switch (v->type) {
        case J_NULL: sb_puts(b, "null"); break;
        case J_BOOL: sb_puts(b, v->bval ? "true" : "false"); break;
        case J_NUM:  append_number(b, v); break;
        case J_STR:  sb_append_json_str(b, v->sval, v->slen); break;
        case J_ARR:
            sb_putc(b, '[');
            for (size_t i = 0; i < v->count; i++) {
                if (i > 0) sb_puts(b, ", ");
                sb_append_json(b, &v->items[i]);
            }
            sb_putc(b, ']');
            break;
        case J_OBJ:
            sb_putc(b, '{');
            for (size_t i = 0; i < v->count; i++) {
                if (i > 0) sb_puts(b, ", ");
                sb_append_json_str(b, v->keys[i], strlen(v->keys[i]));
                sb_puts(b, ": ");
                sb_append_json(b, &v->items[i]);
            }
            sb_putc(b, '}');
            break;
    }
}

/* Return how many leading bytes of buf[0..len-1] form complete UTF-8 sequences */
size_t utf8_complete_prefix(const unsigned char *s, size_t len) {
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
