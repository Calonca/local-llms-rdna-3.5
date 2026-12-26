#include "tokenizer.h"
#include "bpe_tokenizer.h"
#include "unicode.h"

#include <ctype.h>
#include <stdbool.h>
#include <stdlib.h>

struct q4_tokenizer {
    bpe_tokenizer *bpe;
    int32_t        im_start_id;
    int32_t        im_end_id;
};

static inline int is_word(uint32_t cp) { return cp_is_letter(cp) || cp_is_mark(cp); }

/* First piece of the text, as in the official regex of Qwen3.5 and Qwen4:
 * (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+ */
static size_t split_qwen(const uint8_t *s, size_t len) {
    size_t i = 0;
    size_t l0 = 0;
    uint32_t c0 = utf8_decode_one(s + i, len - i, &l0);

    /* Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d) */
    if (c0 == '\'' && i + 1 < len) {
        uint8_t c1 = (uint8_t)tolower(s[i + 1]);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
            return 2;
        }
        if (i + 2 < len) {
            uint8_t c2 = (uint8_t)tolower(s[i + 2]);
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                return 3;
            }
        }
    }

    /* Branch 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ */
    if (is_word(c0)) {
        i += l0;
        while (i < len) {
            size_t cl = 0;
            uint32_t cp = utf8_decode_one(s + i, len - i, &cl);
            if (!is_word(cp)) break;
            i += cl;
        }
        return i;
    }
    if (c0 != '\r' && c0 != '\n' && !cp_is_number(c0) && i + l0 < len) {
        size_t l1 = 0;
        uint32_t c1 = utf8_decode_one(s + i + l0, len - (i + l0), &l1);
        if (is_word(c1)) {
            i += l0 + l1;
            while (i < len) {
                size_t cl = 0;
                uint32_t cp = utf8_decode_one(s + i, len - i, &cl);
                if (!is_word(cp)) break;
                i += cl;
            }
            return i;
        }
    }

    /* Branch 3: \p{N} (one at a time) */
    if (cp_is_number(c0)) {
        return l0;
    }

    /* Branch 4:  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* */
    {
        size_t p = i;
        bool match4 = false;
        if (c0 == ' ' && i + 1 < len) {
            size_t l1 = 0;
            uint32_t c1 = utf8_decode_one(s + i + 1, len - (i + 1), &l1);
            if (!cp_is_ws(c1) && !is_word(c1) && !cp_is_number(c1)) {
                p = i + 1 + l1;
                match4 = true;
            }
        } else if (!cp_is_ws(c0)) {
            /* Already know !is_word(c0) && !cp_is_number(c0) */
            p = i + l0;
            match4 = true;
        }
        if (match4) {
            while (p < len) {
                size_t cl = 0;
                uint32_t cp = utf8_decode_one(s + p, len - p, &cl);
                if (cp_is_ws(cp) || is_word(cp) || cp_is_number(cp)) break;
                p += cl;
            }
            while (p < len && (s[p] == '\r' || s[p] == '\n')) p++;
            return p;
        }
    }

    /* Branch 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+ (here cp_is_ws(c0) is guaranteed) */
    {
        size_t p = i;
        size_t last_nl_end = 0;
        size_t prev_p = i;
        while (p < len) {
            size_t cl = 0;
            uint32_t cp = utf8_decode_one(s + p, len - p, &cl);
            if (!cp_is_ws(cp)) break;
            prev_p = p;
            p += cl;
            if (cp == '\r' || cp == '\n') last_nl_end = p;
        }
        if (last_nl_end > 0) {
            /* Branch 5: \s*[\r\n]+ */
            i = last_nl_end;
        } else if (p < len && prev_p > 0) {
            /* Branch 6: \s+(?!\S) — leave final ws char for next token */
            i = prev_p;
        } else {
            /* Branch 6 (at EOF) or Branch 7: \s+ */
            i = p;
        }
    }
    return i;
}

q4_tokenizer *q4_tok_load_gguf(const char *gguf_path) {
    bpe_tokenizer *bpe = bpe_load_gguf(gguf_path, (bpe_options){ .split = split_qwen });
    if (!bpe) return NULL;
    q4_tokenizer *t = malloc(sizeof(*t));
    t->bpe         = bpe;
    t->im_start_id = bpe_find_special(bpe, "<|im_start|>");
    t->im_end_id   = bpe_find_special(bpe, "<|im_end|>");
    return t;
}

void q4_tok_free(q4_tokenizer *t) {
    if (!t) return;
    bpe_free(t->bpe);
    free(t);
}

int q4_tok_encode(const q4_tokenizer *t, const char *text, size_t len,
                  int32_t *out, int max_out, bool allow_special) {
    return bpe_encode(t->bpe, text, len, out, max_out, allow_special);
}

size_t q4_tok_decode_id(const q4_tokenizer *t, int32_t id, char *buf, size_t cap) {
    return bpe_decode_id(t->bpe, id, buf, cap);
}

int32_t q4_tok_eos_id(const q4_tokenizer *t) {
    int32_t id = bpe_eos_id(t->bpe);
    return id >= 0 ? id : 248046;
}
int32_t  q4_tok_im_start_id(const q4_tokenizer *t) { return t->im_start_id; }
int32_t  q4_tok_im_end_id(const q4_tokenizer *t)   { return t->im_end_id; }
int32_t  q4_tok_find_special(const q4_tokenizer *t, const char *str) { return bpe_find_special(t->bpe, str); }
uint32_t q4_tok_vocab_size(const q4_tokenizer *t)  { return bpe_vocab_size(t->bpe); }
