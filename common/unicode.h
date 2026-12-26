#ifndef COMMON_UNICODE_H
#define COMMON_UNICODE_H

/* Reading UTF-8 and telling letters, digits and spaces apart, for cutting text into pieces. */

#include <stdint.h>
#include <stddef.h>
#include "unicode_tables.h"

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
    return (cp == 0x0085u || cp == 0x00A0u || cp == 0x1680u || (cp >= 0x2000u && cp <= 0x200Au) ||
            cp == 0x2028u || cp == 0x2029u || cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u);
}

static inline int cp_in_table(const cp_range *t, int n, uint32_t cp) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        if (cp < t[mid].first) hi = mid - 1;
        else if (cp > t[mid].last) lo = mid + 1;
        else return 1;
    }
    return 0;
}

/* \p{N}: digits, and also signs such as ½ and Ⅳ */
static inline int cp_is_number(uint32_t cp) {
    if (cp < 0x80u) return (cp >= '0' && cp <= '9');
    return cp_in_table(k_numbers, (int)(sizeof(k_numbers) / sizeof(k_numbers[0])), cp);
}

/* \p{L} */
static inline int cp_is_letter(uint32_t cp) {
    if (cp < 0x80u) return ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z'));
    return cp_in_table(k_letters, (int)(sizeof(k_letters) / sizeof(k_letters[0])), cp);
}

/* \p{M}: accents and vowel signs, as in Hindi or Thai */
static inline int cp_is_mark(uint32_t cp) {
    if (cp < 0x0300u) return 0;
    return cp_in_table(k_marks, (int)(sizeof(k_marks) / sizeof(k_marks[0])), cp);
}

/* \p{Lu} and \p{Lt}: upper case, and title case such as ǅ */
static inline int cp_is_upper(uint32_t cp) {
    if (cp < 0x80u) return (cp >= 'A' && cp <= 'Z');
    return cp_in_table(k_upper, (int)(sizeof(k_upper) / sizeof(k_upper[0])), cp);
}

/* \p{Ll} */
static inline int cp_is_lower(uint32_t cp) {
    if (cp < 0x80u) return (cp >= 'a' && cp <= 'z');
    return cp_in_table(k_lower, (int)(sizeof(k_lower) / sizeof(k_lower[0])), cp);
}

#endif /* COMMON_UNICODE_H */
