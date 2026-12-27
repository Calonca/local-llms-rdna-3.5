#include "muse_tok.h"
#include "bpe_tokenizer.h"
#include "unicode.h"

#include <stdlib.h>

struct muse_tokenizer {
    bpe_tokenizer *bpe;
    int32_t bos_id, eot_id, eom_id, start_id, message_id;
};

static inline int is_word(uint32_t cp)  { return cp_is_letter(cp) || cp_is_mark(cp); }
static inline int is_other(uint32_t cp) { return !cp_is_ws(cp) && !cp_is_letter(cp) && !cp_is_number(cp); }

/* Length of 's 't 're 've 'm 'll 'd at the start of the text, in upper or lower case, or 0 */
static size_t contraction_len(const uint8_t *s, size_t len) {
    if (len < 2 || s[0] != '\'') return 0;
    uint8_t a = s[1] | 0x20;
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
    if (len > 2 && s[1] == 0xC5 && s[2] == 0xBF) return 3; /* ſ is an old lower case s */
    uint8_t b = len > 2 ? s[2] | 0x20 : 0;
    return ((a == 'r' || a == 'v') && b == 'e') || (a == 'l' && b == 'l') ? 3 : 0;
}

/* Length of the word at the start of the text, or 0. A word is U*L+, or U+ if that does not fit.
 * U is any letter or mark except lower case, L is any except upper and title case.
 * Marks and letters without case, such as kanji, are both. */
static size_t word_len(const uint8_t *s, size_t len) {
    size_t i = 0, last_both = 0;
    bool lower = false;
    while (i < len) {
        size_t cl;
        uint32_t cp = utf8_decode_one(s + i, len - i, &cl);
        if (!is_word(cp)) break;
        if (cp_is_upper(cp)) {
            if (lower) return i;
        } else if (cp_is_lower(cp)) {
            lower = true;
        } else {
            last_both = i + cl;
        }
        i += cl;
    }
    /* Without lower case, L+ can only match the last character that is both, and the word ends there. */
    return !lower && last_both ? last_both : i;
}

/* First piece of the text, as in the pattern of the model's tokenizer.json (the GPT-4o pattern).
 * U is [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}], L is [\p{Ll}\p{Lm}\p{Lo}\p{M}], C is (?i:'s|'t|'re|'ve|'m|'ll|'d):
 * [^\r\n\p{L}\p{N}]?U*L+C?|[^\r\n\p{L}\p{N}]?U+L*C?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+ */
static size_t split_muse(const uint8_t *s, size_t len) {
    size_t cl;
    uint32_t c0 = utf8_decode_one(s, len, &cl);
    const size_t l0 = cl;

    /* Number, up to three digits */
    if (cp_is_number(c0)) {
        size_t i = l0;
        for (int n = 1; n < 3 && i < len && cp_is_number(utf8_decode_one(s + i, len - i, &cl)); n++) i += cl;
        return i;
    }

    /* Word, with at most one other character before it */
    size_t before = is_word(c0) || c0 == '\r' || c0 == '\n' ? 0 : l0;
    size_t word = word_len(s + before, len - before);
    if (word) {
        size_t i = before + word;
        return i + contraction_len(s + i, len - i);
    }

    /* Punctuation and other signs, with at most one space before them */
    size_t i = c0 == ' ' ? 1 : 0, start = i;
    while (i < len && is_other(utf8_decode_one(s + i, len - i, &cl))) i += cl;
    if (i > start) {
        while (i < len && (s[i] == '\r' || s[i] == '\n' || s[i] == '/')) i++;
        return i;
    }

    /* Spaces: up to the last line break, or else all but the last one if more text follows */
    size_t last = 0, line_end = 0;
    for (i = 0; i < len; i += cl) {
        uint32_t cp = utf8_decode_one(s + i, len - i, &cl);
        if (!cp_is_ws(cp)) break;
        last = i;
        if (cp == '\r' || cp == '\n') line_end = i + cl;
    }
    if (line_end) return line_end;
    return i < len && last ? last : i;
}

muse_tokenizer *muse_tok_load_gguf(const char *gguf_path) {
    bpe_tokenizer *bpe = bpe_load_gguf(gguf_path, (bpe_options){ .split = split_muse, .whole_pieces = true });
    if (!bpe) return NULL;
    muse_tokenizer *t = malloc(sizeof(*t));
    if (!t) { bpe_free(bpe); return NULL; }
    t->bpe        = bpe;
    t->bos_id     = bpe_find_special(bpe, "<|begin_of_text|>");
    t->eot_id     = bpe_find_special(bpe, "<|eot|>");
    t->eom_id     = bpe_find_special(bpe, "<|eom|>");
    t->start_id   = bpe_find_special(bpe, "<|start|>");
    t->message_id = bpe_find_special(bpe, "<|message|>");
    return t;
}

void muse_tok_free(muse_tokenizer *t) {
    if (!t) return;
    bpe_free(t->bpe);
    free(t);
}

int muse_tok_encode(const muse_tokenizer *t, const char *text, size_t len,
                    int32_t *out, int max_out, bool allow_special) {
    return bpe_encode(t->bpe, text, len, out, max_out, allow_special);
}

size_t muse_tok_decode_id(const muse_tokenizer *t, int32_t id, char *buf, size_t cap) {
    return bpe_decode_id(t->bpe, id, buf, cap);
}

int32_t  muse_tok_bos_id(const muse_tokenizer *t)     { return t->bos_id; }
int32_t  muse_tok_eos_id(const muse_tokenizer *t)     { return bpe_eos_id(t->bpe); }
int32_t  muse_tok_eot_id(const muse_tokenizer *t)     { return t->eot_id; }
int32_t  muse_tok_eom_id(const muse_tokenizer *t)     { return t->eom_id; }
int32_t  muse_tok_start_id(const muse_tokenizer *t)   { return t->start_id; }
int32_t  muse_tok_message_id(const muse_tokenizer *t) { return t->message_id; }
int32_t  muse_tok_find_special(const muse_tokenizer *t, const char *str) { return bpe_find_special(t->bpe, str); }
uint32_t muse_tok_vocab_size(const muse_tokenizer *t) { return bpe_vocab_size(t->bpe); }
