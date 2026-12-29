/* What the test programs share */
#ifndef TEST_COMMON_H
#define TEST_COMMON_H

#include "muse_gguf.h"

#include <stdint.h>
#include <stdio.h>

static int bad;

/* Same numbers in every run, from -1 to 1 */
static float rnd(void) {
    static uint32_t s = 12345;
    s = s * 1664525u + 1013904223u;
    return (float)((double)s / 2147483648.0 - 1.0);
}

static void report(const char *name, double err, double limit, const char *unit) {
    int ok = err <= limit; /* false for NaN */
    printf("%-41s %-22s %.1e  %s\n", name, unit, err, ok ? "ok" : "WRONG");
    if (!ok) bad++;
}

/* Any bits are valid weights, except in the 16-bit float scales: make those 2^-7 to 2^-5, + or - */
static void random_matrix(uint32_t type, uint8_t *w, size_t bytes) {
    for (size_t i = 0; i < bytes; i++) w[i] = (uint8_t)(int)(rnd() * 128);
    size_t block = muse_ggml_block_bytes(type);
    for (uint8_t *b = w; b < w + bytes; b += block) {
        if (type == MUSE_T_IQ1_M) { /* the scale is split over the top 4 bits of four numbers, lowest first */
            uint16_t *h = (uint16_t *)(b + 48);
            h[2] = (uint16_t)(h[2] & 0x7FFF);
            h[3] = (uint16_t)((h[3] & 0x8FFF) | 0x2000);
            continue;
        }
        uint16_t *h = (uint16_t *)(type == MUSE_T_Q3_K ? b + 108 : type == MUSE_T_Q2_K ? b + 80 : b);
        for (int i = 0; i < (type == MUSE_T_Q4_K || type == MUSE_T_Q5_K || type == MUSE_T_Q2_K ? 2 : 1); i++) h[i] = (uint16_t)((h[i] & 0x87FF) + 0x2000);
    }
}

#endif /* TEST_COMMON_H */
