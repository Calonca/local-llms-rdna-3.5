#ifndef COMMON_UNICODE_H
#define COMMON_UNICODE_H

/* Reading UTF-8 and telling letters, digits and spaces apart, for cutting text into pieces. */

#include <stdint.h>
#include <stddef.h>

static inline uint32_t utf8_decode_one(const uint8_t *s, size_t len, size_t *out_clen) {
    uint8_t c = s[0];
    if (c < 0x80u) { *out_clen = 1; return c; }
    if ((c & 0xE0u) == 0xC0u && len >= 2 && (s[1] & 0xC0u) == 0x80u) {
        *out_clen = 2;
        return ((uint32_t)(c & 0x1Fu) << 6) | (uint32_t)(s[1] & 0x3Fu);
    }
    if ((c & 0xF0u) == 0xE0u && len >= 3 && (s[1] & 0xC0u) == 0x80u && (s[2] & 0xC0u) == 0x80u) {
        *out_clen = 3;
        return ((uint32_t)(c & 0x0Fu) << 12) | ((uint32_t)(s[1] & 0x3Fu) << 6) | (uint32_t)(s[2] & 0x3Fu);
    }
    if ((c & 0xF8u) == 0xF0u && len >= 4 && (s[1] & 0xC0u) == 0x80u && (s[2] & 0xC0u) == 0x80u && (s[3] & 0xC0u) == 0x80u) {
        *out_clen = 4;
        return ((uint32_t)(c & 0x07u) << 18) | ((uint32_t)(s[1] & 0x3Fu) << 12) |
               ((uint32_t)(s[2] & 0x3Fu) << 6) | (uint32_t)(s[3] & 0x3Fu);
    }
    *out_clen = 1;
    return c;
}

static inline int cp_is_ws(uint32_t cp) {
    if (cp < 0x80u) return (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f');
    return (cp == 0x00A0u || cp == 0x1680u || (cp >= 0x2000u && cp <= 0x200Au) ||
            cp == 0x2028u || cp == 0x2029u || cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u);
}

static inline int cp_is_digit(uint32_t cp) {
    if (cp < 0x80u) return (cp >= '0' && cp <= '9');
    return ((cp >= 0x0660u && cp <= 0x0669u) || (cp >= 0x06F0u && cp <= 0x06F9u) ||
            (cp >= 0x0966u && cp <= 0x096Fu) || (cp >= 0xFF10u && cp <= 0xFF19u));
}

static inline int cp_is_letter(uint32_t cp) {
    if (cp < 0x80u) return ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z'));
    if (cp < 0x0100u) return (cp >= 0x00C0u && cp != 0x00D7u && cp != 0x00F7u) || cp == 0x00AAu || cp == 0x00B5u || cp == 0x00BAu;
    if (cp <= 0x02FFu) return 1; /* Latin Extended */
    if (cp >= 0x0370u && cp <= 0x1FFFu) {
        if (cp == 0x037Eu || cp == 0x0387u || (cp >= 0x0589u && cp <= 0x058Fu)) return 0;
        if (cp == 0x060Cu || cp == 0x061Bu || cp == 0x061Fu || cp == 0x1680u) return 0;
        return !cp_is_digit(cp);
    }
    if (cp >= 0x2000u && cp <= 0x303Fu) return 0; /* General punctuation, arrows, math, symbols, CJK punct */
    if (cp >= 0x3040u && cp <= 0x31FFu) return 1; /* Hiragana, Katakana, Bopomofo, Hangul compat */
    if (cp >= 0x3400u && cp <= 0x9FFFu) return 1; /* CJK Unified Ideographs */
    if (cp >= 0xA000u && cp <= 0xD7AFu) return 1; /* Yi, Hangul */
    if (cp >= 0xF900u && cp <= 0xFAFFu) return 1; /* CJK Compat Ideographs */
    if ((cp >= 0xFF21u && cp <= 0xFF3Au) || (cp >= 0xFF41u && cp <= 0xFF5Au) || (cp >= 0xFF66u && cp <= 0xFFDCu)) return 1;
    if (cp >= 0x20000u && cp <= 0x2FA1Fu) return 1; /* CJK Ext B-F */
    return 0;
}

#endif /* COMMON_UNICODE_H */
