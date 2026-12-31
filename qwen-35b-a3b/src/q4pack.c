#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>
#include <assert.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <omp.h>

#include "q4f_format.h"
#include "iq_tables.h"

/* ---------------- FP16 / BF16 helpers ---------------- */

static inline float fp16_to_fp32(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {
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

static inline uint16_t fp32_to_fp16(float x) {
    uint32_t f;
    memcpy(&f, &x, 4);
    uint32_t s = (f >> 16) & 0x8000u;
    int32_t  e = (int32_t)((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = f & 0x7FFFFFu;
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;
        m |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - e);
        uint32_t round_bit = 1u << (shift - 1);
        return (uint16_t)(s | ((m + round_bit) >> shift));
    } else if (e >= 31) {
        return (uint16_t)(s | 0x7BFFu); /* clamp to max finite fp16 */
    }
    uint32_t h = s | ((uint32_t)e << 10) | ((m + 0x1000u) >> 13);
    if ((h & 0x7C00u) == 0x7C00u) h = s | 0x7BFFu;
    return (uint16_t)h;
}

static inline float bf16_to_fp32(uint16_t b) {
    uint32_t f = ((uint32_t)b) << 16;
    float out;
    memcpy(&out, &f, 4);
    return out;
}

/* ---------------- GGML block structs & dequantizers ---------------- */

#define QK_K 256
#define K_SCALE_SIZE 12

typedef struct __attribute__((packed)) { uint16_t d; int8_t qs[32]; } ggml_block_q8_0;
typedef struct __attribute__((packed)) { uint16_t d; uint16_t dmin; uint8_t scales[K_SCALE_SIZE]; uint8_t qs[QK_K/2]; } ggml_block_q4_K;
typedef struct __attribute__((packed)) { uint16_t d; uint16_t dmin; uint8_t scales[K_SCALE_SIZE]; uint8_t qh[QK_K/8]; uint8_t qs[QK_K/2]; } ggml_block_q5_K;
typedef struct __attribute__((packed)) { uint8_t ql[QK_K/2]; uint8_t qh[QK_K/4]; int8_t scales[QK_K/16]; uint16_t d; } ggml_block_q6_K;
typedef struct __attribute__((packed)) { uint16_t d; uint8_t qs[16]; } ggml_block_iq4_nl;
typedef struct __attribute__((packed)) { uint16_t d; uint16_t scales_h; uint8_t scales_l[QK_K/64]; uint8_t qs[QK_K/2]; } ggml_block_iq4_xs;
typedef struct __attribute__((packed)) { uint16_t d; uint8_t qs[QK_K/4]; uint8_t qh[QK_K/32]; uint8_t signs[QK_K/8]; uint8_t scales[QK_K/64]; } ggml_block_iq3_s;
typedef struct __attribute__((packed)) { uint16_t d; uint8_t qs[3*QK_K/8]; } ggml_block_iq3_xxs;
typedef struct __attribute__((packed)) { uint16_t d; uint8_t qs[QK_K/4]; uint8_t qh[QK_K/32]; uint8_t scales[QK_K/32]; } ggml_block_iq2_s;
typedef struct __attribute__((packed)) { uint16_t d; uint16_t qs[QK_K/8]; uint8_t scales[QK_K/32]; } ggml_block_iq2_xs;
typedef struct __attribute__((packed)) { uint16_t d; uint16_t qs[QK_K/8]; } ggml_block_iq2_xxs;
typedef struct __attribute__((packed)) { uint16_t d; uint8_t qs[QK_K/8]; uint16_t qh[QK_K/32]; } ggml_block_iq1_s;
typedef struct __attribute__((packed)) { uint8_t qs[QK_K/8]; uint8_t qh[QK_K/16]; uint8_t scales[QK_K/32]; } ggml_block_iq1_m;

static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63; *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4);
    }
}

static void dequant_row(uint32_t ggml_type, const void *src, float *dst, int64_t k) {
    switch (ggml_type) {
    case 0: /* F32 */
        memcpy(dst, src, (size_t)k * 4);
        return;
    case 1: { /* F16 */
        const uint16_t *p = (const uint16_t *)src;
        for (int64_t i = 0; i < k; i++) dst[i] = fp16_to_fp32(p[i]);
        return;
    }
    case 30: { /* BF16 */
        const uint16_t *p = (const uint16_t *)src;
        for (int64_t i = 0; i < k; i++) dst[i] = bf16_to_fp32(p[i]);
        return;
    }
    case 8: { /* Q8_0 */
        const ggml_block_q8_0 *x = (const ggml_block_q8_0 *)src;
        int64_t nb = k / 32;
        for (int64_t i = 0; i < nb; i++) {
            float d = fp16_to_fp32(x[i].d);
            for (int j = 0; j < 32; j++) dst[i*32 + j] = d * x[i].qs[j];
        }
        return;
    }
    case 12: { /* Q4_K */
        const ggml_block_q4_K *x = (const ggml_block_q4_K *)src;
        int64_t nb = k / 256;
        float *y = dst;
        for (int64_t i = 0; i < nb; i++) {
            const uint8_t *q = x[i].qs;
            float d = fp16_to_fp32(x[i].d), min = fp16_to_fp32(x[i].dmin);
            int is = 0; uint8_t sc, m;
            for (int j = 0; j < 256; j += 64) {
                get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
                float d1 = d * sc, m1 = min * m;
                get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
                float d2 = d * sc, m2 = min * m;
                for (int l = 0; l < 32; l++) *y++ = d1 * (q[l] & 0xF) - m1;
                for (int l = 0; l < 32; l++) *y++ = d2 * (q[l] >> 4)  - m2;
                q += 32; is += 2;
            }
        }
        return;
    }
    case 13: { /* Q5_K */
        const ggml_block_q5_K *x = (const ggml_block_q5_K *)src;
        int64_t nb = k / 256;
        float *y = dst;
        for (int64_t i = 0; i < nb; i++) {
            const uint8_t *ql = x[i].qs, *qh = x[i].qh;
            float d = fp16_to_fp32(x[i].d), min = fp16_to_fp32(x[i].dmin);
            int is = 0; uint8_t sc, m, u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64) {
                get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
                float d1 = d * sc, m1 = min * m;
                get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
                float d2 = d * sc, m2 = min * m;
                for (int l = 0; l < 32; l++) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
                for (int l = 0; l < 32; l++) *y++ = d2 * ((ql[l] >> 4)  + (qh[l] & u2 ? 16 : 0)) - m2;
                ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
            }
        }
        return;
    }
    case 14: { /* Q6_K */
        const ggml_block_q6_K *x = (const ggml_block_q6_K *)src;
        int64_t nb = k / 256;
        float *y = dst;
        for (int64_t i = 0; i < nb; i++) {
            float d = fp16_to_fp32(x[i].d);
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
    case 20: { /* IQ4_NL */
        const ggml_block_iq4_nl *x = (const ggml_block_iq4_nl *)src;
        for (int64_t i = 0; i < k / 32; i++) {
            float d = fp16_to_fp32(x[i].d);
            for (int j = 0; j < 16; j++) {
                dst[i*32 + j]      = d * kvalues_iq4nl[x[i].qs[j] & 0xf];
                dst[i*32 + j + 16] = d * kvalues_iq4nl[x[i].qs[j] >>  4];
            }
        }
        return;
    }
    case 23: { /* IQ4_XS */
        const ggml_block_iq4_xs *x = (const ggml_block_iq4_xs *)src;
        int64_t nb = k / 256;
        float *y = dst;
        for (int64_t i = 0; i < nb; i++) {
            const uint8_t *qs = x[i].qs;
            float d = fp16_to_fp32(x[i].d);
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
    case 21: { /* IQ3_S */
        const ggml_block_iq3_s *x = (const ggml_block_iq3_s *)src;
        int64_t nb = k / 256;
        float *y = dst;
        for (int64_t i = 0; i < nb; i++) {
            float d = fp16_to_fp32(x[i].d);
            const uint8_t *qs = x[i].qs, *qh = x[i].qh, *signs = x[i].signs;
            for (int ib32 = 0; ib32 < 8; ib32 += 2) {
                float db1 = d * (1 + 2*(x[i].scales[ib32/2] & 0xf));
                float db2 = d * (1 + 2*(x[i].scales[ib32/2] >>  4));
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
    case 18: { /* IQ3_XXS */
        const ggml_block_iq3_xxs *x = (const ggml_block_iq3_xxs *)src;
        int64_t nb = k / 256;
        float *y = dst;
        for (int64_t i = 0; i < nb; i++) {
            float d = fp16_to_fp32(x[i].d);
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
    case 22: { /* IQ2_S */
        const ggml_block_iq2_s *x = (const ggml_block_iq2_s *)src;
        int64_t nb = k / 256; float *y = dst;
        for (int64_t i = 0; i < nb; i++) {
            float d = fp16_to_fp32(x[i].d);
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
    case 17: { /* IQ2_XS */
        const ggml_block_iq2_xs *x = (const ggml_block_iq2_xs *)src;
        int64_t nb = k / 256; float *y = dst;
        for (int64_t i = 0; i < nb; i++) {
            float d = fp16_to_fp32(x[i].d);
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
    case 16: { /* IQ2_XXS */
        const ggml_block_iq2_xxs *x = (const ggml_block_iq2_xxs *)src;
        int64_t nb = k / 256; float *y = dst;
        for (int64_t i = 0; i < nb; i++) {
            float d = fp16_to_fp32(x[i].d);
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
    case 19: { /* IQ1_S */
        const ggml_block_iq1_s *x = (const ggml_block_iq1_s *)src;
        int64_t nb = k / 256; float *y = dst;
        for (int64_t i = 0; i < nb; i++) {
            float d = fp16_to_fp32(x[i].d);
            const uint8_t *qs = x[i].qs; const uint16_t *qh = x[i].qh;
            for (int ib = 0; ib < 8; ib++) {
                float dl = d * (2*((qh[ib] >> 12) & 7) + 1);
                float delta = (qh[ib] & 0x8000u) ? -IQ1S_DELTA : IQ1S_DELTA;
                for (int l = 0; l < 4; l++) {
                    const int8_t *g = (const int8_t *)(iq1s_grid + (qs[l] | (((qh[ib] >> (3*l)) & 7) << 8)));
                    for (int j = 0; j < 8; j++) y[j] = dl * (g[j] + delta);
                    y += 8;
                }
                qs += 4;
            }
        }
        return;
    }
    case 29: { /* IQ1_M */
        const ggml_block_iq1_m *x = (const ggml_block_iq1_m *)src;
        int64_t nb = k / 256; float *y = dst;
        for (int64_t i = 0; i < nb; i++) {
            const uint16_t *sc = (const uint16_t *)x[i].scales;
            uint16_t su16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
            float d = fp16_to_fp32(su16);
            const uint8_t *qs = x[i].qs, *qh = x[i].qh;
            for (int ib = 0; ib < 8; ib++) {
                float dl1 = d * (2*((sc[ib/2] >> (6*(ib%2)+0)) & 0x7) + 1);
                float dl2 = d * (2*((sc[ib/2] >> (6*(ib%2)+3)) & 0x7) + 1);
                uint16_t idx[4] = {
                    (uint16_t)(qs[0] | ((qh[0] << 8) & 0x700)),
                    (uint16_t)(qs[1] | ((qh[0] << 4) & 0x700)),
                    (uint16_t)(qs[2] | ((qh[1] << 8) & 0x700)),
                    (uint16_t)(qs[3] | ((qh[1] << 4) & 0x700))
                };
                float delta[4] = {
                    (qh[0] & 0x08) ? -IQ1S_DELTA : IQ1S_DELTA,
                    (qh[0] & 0x80) ? -IQ1S_DELTA : IQ1S_DELTA,
                    (qh[1] & 0x08) ? -IQ1S_DELTA : IQ1S_DELTA,
                    (qh[1] & 0x80) ? -IQ1S_DELTA : IQ1S_DELTA
                };
                for (int l = 0; l < 2; l++) {
                    const int8_t *g = (const int8_t *)(iq1s_grid + idx[l]);
                    for (int j = 0; j < 8; j++) y[j] = dl1 * (g[j] + delta[l]);
                    y += 8;
                }
                for (int l = 2; l < 4; l++) {
                    const int8_t *g = (const int8_t *)(iq1s_grid + idx[l]);
                    for (int j = 0; j < 8; j++) y[j] = dl2 * (g[j] + delta[l]);
                    y += 8;
                }
                qs += 4; qh += 2;
            }
        }
        return;
    }
    default:
        fprintf(stderr, "Unsupported ggml_type %u\n", ggml_type);
        exit(1);
    }
}

/* ---------------- Hardware-native Q4F / Q8F / Q1F / Q2F quantizers ---------------- */

/* One group of 32 weights as offset + scale * q with q in 0..31: the scale (>= 0) is returned and the
 * offset (<= 0) goes to *min_out. A few scales are tried, each refined by least squares. */
static float fit_q5_group(const float *x, float *min_out) {
    float lo = 0.0f, hi = x[0];
    for (int i = 0; i < 32; i++) {
        if (x[i] < lo) lo = x[i];
        if (x[i] > hi) hi = x[i];
    }
    *min_out = lo;
    if (hi <= lo) return 0.0f;
    float best_scale = (hi - lo) / 31.0f, best_min = lo, best_err = INFINITY;
    for (int step = -1; step <= 15; step++) {
        float inv = (step < 0 ? 31.0f : 30.5f + 0.1f * (float)step) / (hi - lo);
        float sq = 0, sqq = 0, sx = 0, sqx = 0;
        for (int i = 0; i < 32; i++) {
            float q = fminf(31.0f, fmaxf(0.0f, rintf(inv * (x[i] - lo))));
            sq += q; sqq += q * q; sx += x[i]; sqx += q * x[i];
        }
        float det = 32.0f * sqq - sq * sq;
        if (det <= 0.0f) continue;
        float scale = (32.0f * sqx - sq * sx) / det, min = (sqq * sx - sq * sqx) / det;
        if (min > 0.0f) { min = 0.0f; scale = sqx / sqq; }
        if (scale <= 0.0f) continue;
        float err = 0;
        for (int i = 0; i < 32; i++) {
            float q = fminf(31.0f, fmaxf(0.0f, rintf((x[i] - min) / scale)));
            float d = min + scale * q - x[i];
            err += d * d;
        }
        if (err < best_err) { best_err = err; best_scale = scale; best_min = min; }
    }
    *min_out = best_min;
    return best_scale;
}

/* The inverse of dequant_row for Q5_K: 256 weights in 8 groups of 32; scales and offsets have 6 bits. */
static void quant_row_q5_K(const float *src, ggml_block_q5_K *dst, int64_t k) {
    for (int64_t b = 0; b < k / 256; b++, src += 256) {
        ggml_block_q5_K *o = &dst[b];
        memset(o, 0, sizeof(*o));
        float scale[8], min[8], max_scale = 0.0f, max_min = 0.0f;
        for (int g = 0; g < 8; g++) {
            float m;
            scale[g] = fit_q5_group(src + g * 32, &m);
            min[g] = -m;
            max_scale = fmaxf(max_scale, scale[g]);
            max_min = fmaxf(max_min, min[g]);
        }
        o->d = fp32_to_fp16(max_scale / 63.0f);
        o->dmin = fp32_to_fp16(max_min / 63.0f);
        float d = fp16_to_fp32(o->d), dmin = fp16_to_fp32(o->dmin);
        for (int g = 0; g < 8; g++) {
            uint8_t ls = d > 0.0f ? (uint8_t)fminf(63.0f, rintf(scale[g] / d)) : 0;
            uint8_t lm = dmin > 0.0f ? (uint8_t)fminf(63.0f, rintf(min[g] / dmin)) : 0;
            if (g < 4) { o->scales[g] |= ls; o->scales[g + 4] |= lm; }
            else {
                o->scales[g + 4] |= (ls & 15) << 0; o->scales[g - 4] |= (ls >> 4) << 6;
                o->scales[g + 4] |= (lm & 15) << 4; o->scales[g] |= (lm >> 4) << 6;
            }
            float dg = d * ls, mg = dmin * lm;
            if (dg == 0.0f) continue;
            for (int i = 0; i < 32; i++) {
                uint8_t q = (uint8_t)fminf(31.0f, fmaxf(0.0f, rintf((src[g * 32 + i] + mg) / dg)));
                o->qs[(g / 2) * 32 + i] |= (q & 15) << (4 * (g & 1));
                o->qh[i] |= (q >> 4) << g;
            }
        }
    }
}

static void quant_row_q8f(const float *src, q4f_block_q8f *dst, int64_t k, double *se_out, double *ss_out) {
    assert(k % 256 == 0);
    int64_t nb = k / 256;
    double se = 0, ss = 0;
    for (int64_t b = 0; b < nb; b++) {
        const float *x = src + b * 256;
        for (int g = 0; g < 8; g++) {
            float amax = 0.0f;
            for (int i = 0; i < 32; i++) {
                float a = fabsf(x[g*32 + i]);
                if (a > amax) amax = a;
            }
            float d = amax / 127.0f;
            float inv = d > 0.0f ? 1.0f / d : 0.0f;
            dst[b].d[g] = fp32_to_fp16(d);
            float d_eff = fp16_to_fp32(dst[b].d[g]);
            for (int i = 0; i < 32; i++) {
                int q = (int)lrintf(x[g*32 + i] * inv);
                if (q < -127) q = -127;
                if (q > 127) q = 127;
                dst[b].qs[g*32 + i] = (int8_t)q;
                double err = (double)x[g*32 + i] - (double)(d_eff * q);
                se += err * err;
                ss += (double)x[g*32 + i] * (double)x[g*32 + i];
            }
        }
    }
    if (se_out) *se_out += se;
    if (ss_out) *ss_out += ss;
}

static void quant_row_q4f(const float *src, q4f_block_q4f *dst, int64_t k, double *se_out, double *ss_out) {
    assert(k % 256 == 0);
    int64_t nb = k / 256;
    double se = 0, ss = 0;
    for (int64_t b = 0; b < nb; b++) {
        const float *x = src + b * 256;
        for (int g = 0; g < 4; g++) {
            const float *xg = x + g * 64;
            float mn = xg[0], mx = xg[0];
            for (int i = 1; i < 64; i++) {
                if (xg[i] < mn) mn = xg[i];
                if (xg[i] > mx) mx = xg[i];
            }
            float d = (mx - mn) / 15.0f;
            dst[b].d[g] = fp32_to_fp16(d);
            dst[b].m[g] = fp32_to_fp16(mn);
            float d_eff = fp16_to_fp32(dst[b].d[g]);
            float m_eff = fp16_to_fp32(dst[b].m[g]);
            float inv = d_eff > 1e-12f ? 1.0f / d_eff : 0.0f;

            /* 8 uint32 words per 64 weights; each word packs 8 weights for v_dot4_i32_i8 */
            for (int w = 0; w < 8; w++) {
                uint32_t word = 0;
                for (int j = 0; j < 4; j++) {
                    int q_lo = (int)lrintf((xg[w*8 + j]     - m_eff) * inv);
                    int q_hi = (int)lrintf((xg[w*8 + j + 4] - m_eff) * inv);
                    if (q_lo < 0) q_lo = 0; else if (q_lo > 15) q_lo = 15;
                    if (q_hi < 0) q_hi = 0; else if (q_hi > 15) q_hi = 15;
                    word |= ((uint32_t)(q_lo | (q_hi << 4))) << (8 * j);
                    double e0 = (double)xg[w*8 + j]     - (double)(d_eff * q_lo + m_eff);
                    double e1 = (double)xg[w*8 + j + 4] - (double)(d_eff * q_hi + m_eff);
                    se += e0*e0 + e1*e1;
                    ss += (double)xg[w*8+j]*xg[w*8+j] + (double)xg[w*8+j+4]*xg[w*8+j+4];
                }
                dst[b].qs[g*8 + w] = word;
            }
        }
    }
    if (se_out) *se_out += se;
    if (ss_out) *ss_out += ss;
}

static void quant_row_q1f(const float *src, q4f_block_q1f *dst, int64_t k) {
    assert(k % 256 == 0);
    int64_t nb = k / 256;
    for (int64_t b = 0; b < nb; b++) {
        const float *x = src + b * 256;
        for (int g = 0; g < 4; g++) {
            const float *xg = x + g * 64;
            float sum_abs = 0.0f;
            for (int i = 0; i < 64; i++) sum_abs += fabsf(xg[i]);
            dst[b].d[g] = fp32_to_fp16(sum_abs / 64.0f);
            /* Interleaved byte-lane bit packing for ZERO-LUT GPU v_dot4:
             * chunk c (0..7) -> bit (8*j + c) for lane j (0..3) -> ((word >> c) & 0x01010101u) */
            uint32_t w0 = 0, w1 = 0;
            for (int c = 0; c < 8; c++) {
                for (int j = 0; j < 4; j++) {
                    if (xg[c * 4 + j]      >= 0.0f) w0 |= (1u << (8 * j + c));
                    if (xg[32 + c * 4 + j] >= 0.0f) w1 |= (1u << (8 * j + c));
                }
            }
            dst[b].bits[g*2 + 0] = w0;
            dst[b].bits[g*2 + 1] = w1;
        }
    }
}

static void quant_row_q2f(const float *src, q4f_block_q2f *dst, int64_t k) {
    assert(k % 256 == 0);
    int64_t nb = k / 256;
    for (int64_t b = 0; b < nb; b++) {
        const float *x = src + b * 256;
        for (int g = 0; g < 4; g++) {
            const float *xg = x + g * 64;
            /* Clip to ~2.5 sigma for much better 2-bit MSE */
            float mean = 0.0f;
            for (int i = 0; i < 64; i++) mean += xg[i];
            mean /= 64.0f;
            float var = 0.0f;
            for (int i = 0; i < 64; i++) { float t = xg[i] - mean; var += t * t; }
            float sd = sqrtf(var / 64.0f);
            float mn = mean - 1.5f * sd;
            float mx = mean + 1.5f * sd;
            float d = (mx - mn) / 3.0f;
            dst[b].d[g] = fp32_to_fp16(d);
            dst[b].m[g] = fp32_to_fp16(mn);
            float d_eff = fp16_to_fp32(dst[b].d[g]);
            float m_eff = fp16_to_fp32(dst[b].m[g]);
            float inv = d_eff > 1e-12f ? 1.0f / d_eff : 0.0f;
            for (int w = 0; w < 4; w++) {
                uint32_t word = 0;
                for (int j = 0; j < 4; j++) {
                    int q0 = (int)lrintf((xg[w*16 + j +  0] - m_eff) * inv);
                    int q1 = (int)lrintf((xg[w*16 + j +  4] - m_eff) * inv);
                    int q2 = (int)lrintf((xg[w*16 + j +  8] - m_eff) * inv);
                    int q3 = (int)lrintf((xg[w*16 + j + 12] - m_eff) * inv);
                    q0 = q0 < 0 ? 0 : (q0 > 3 ? 3 : q0);
                    q1 = q1 < 0 ? 0 : (q1 > 3 ? 3 : q1);
                    q2 = q2 < 0 ? 0 : (q2 > 3 ? 3 : q2);
                    q3 = q3 < 0 ? 0 : (q3 > 3 ? 3 : q3);
                    uint32_t bval = (uint32_t)(q0 | (q1 << 2) | (q2 << 4) | (q3 << 6));
                    word |= bval << (8 * j);
                }
                dst[b].qs[g*4 + w] = word;
            }
        }
    }
}

static void quant_row_q3f(const float *src, q4f_block_q3f *dst, int64_t k, bool byte_interleaved_qh, double *se_out, double *ss_out) {
    assert(k % 256 == 0);
    int64_t nb = k / 256;
    double se = 0, ss = 0;
    for (int64_t b = 0; b < nb; b++) {
        const float *x = src + b * 256;
        for (int g = 0; g < 4; g++) {
            const float *xg = x + g * 64;
            float mn = xg[0], mx = xg[0];
            for (int i = 1; i < 64; i++) {
                if (xg[i] < mn) mn = xg[i];
                if (xg[i] > mx) mx = xg[i];
            }
            float best_e = 1e30f, best_d = (mx - mn) / 7.0f, best_m = mn;
            for (int s = 0; s < 5; s++) {
                float alpha = 1.0f - 0.06f * s;
                float mid = 0.5f * (mn + mx), half = 0.5f * (mx - mn) * alpha;
                float lo = mid - half, hi = mid + half, d = (hi - lo) / 7.0f;
                float inv = d > 1e-12f ? 1.0f / d : 0.0f;
                float e = 0.0f;
                for (int i = 0; i < 64; i++) {
                    int q = (int)lrintf((xg[i] - lo) * inv);
                    if (q < 0) q = 0; else if (q > 7) q = 7;
                    float r = xg[i] - (d * q + lo);
                    e += r * r;
                }
                if (e < best_e) { best_e = e; best_d = d; best_m = lo; }
            }
            dst[b].d[g] = fp32_to_fp16(best_d);
            dst[b].m[g] = fp32_to_fp16(best_m);
            float d_eff = fp16_to_fp32(dst[b].d[g]);
            float m_eff = fp16_to_fp32(dst[b].m[g]);
            float inv = d_eff > 1e-12f ? 1.0f / d_eff : 0.0f;

            uint8_t qv[64];
            for (int i = 0; i < 64; i++) {
                int q = (int)lrintf((xg[i] - m_eff) * inv);
                if (q < 0) q = 0; else if (q > 7) q = 7;
                qv[i] = (uint8_t)q;
                double err = (double)xg[i] - (double)(d_eff * q + m_eff);
                se += err * err;
                ss += (double)xg[i] * (double)xg[i];
            }
            for (int w = 0; w < 4; w++) {
                uint32_t word = 0;
                for (int j = 0; j < 4; j++) {
                    uint32_t bval = (uint32_t)((qv[w*16+j+0]&3) | ((qv[w*16+j+4]&3)<<2) |
                                               ((qv[w*16+j+8]&3)<<4) | ((qv[w*16+j+12]&3)<<6));
                    word |= bval << (8 * j);
                }
                dst[b].ql[g*4 + w] = word;
            }
            uint32_t h0 = 0, h1 = 0;
            if (byte_interleaved_qh) {
                for (int c = 0; c < 8; c++) {
                    for (int j = 0; j < 4; j++) {
                        if (qv[c * 4 + j]      & 4) h0 |= (1u << (8 * j + c));
                        if (qv[32 + c * 4 + j] & 4) h1 |= (1u << (8 * j + c));
                    }
                }
            } else {
                for (int i = 0; i < 32; i++) {
                    if (qv[i]      & 4) h0 |= (1u << i);
                    if (qv[i + 32] & 4) h1 |= (1u << i);
                }
            }
            dst[b].qh[g*2 + 0] = h0;
            dst[b].qh[g*2 + 1] = h1;
        }
    }
    if (se_out) *se_out += se;
    if (ss_out) *ss_out += ss;
}

static void quant_row_q2lm(const float *src, q4f_block_q2lm *dst, int64_t k, double *se_out, double *ss_out) {
    /* ZERO-LUT 2-bit symmetric {-3, -1, +1, +3} = (2*q - 3) per 64 weights (72 B/256 = 2.25 bpw, ~10 dB SNR) */
    static const float lv[4] = { -3.0f, -1.0f, 1.0f, 3.0f };
    assert(k % 256 == 0);
    int64_t nb = k / 256;
    double se = 0, ss = 0;
    for (int64_t b = 0; b < nb; b++) {
        const float *x = src + b * 256;
        for (int g = 0; g < 4; g++) {
            const float *xg = x + g * 64;
            double s2 = 0;
            for (int i = 0; i < 64; i++) s2 += (double)xg[i] * xg[i];
            float d = sqrtf((float)(s2 / 64.0)) / 2.0f;
            for (int it = 0; it < 3; it++) {
                double num = 0, den = 0;
                float th = 2.0f * d;
                for (int i = 0; i < 64; i++) {
                    float v = xg[i];
                    float q = (v < -th) ? -3.0f : (v < 0.0f ? -1.0f : (v < th ? 1.0f : 3.0f));
                    num += (double)v * q;
                    den += (double)q * q;
                }
                if (den > 0.0) d = (float)(num / den);
            }
            dst[b].d[g] = fp32_to_fp16(d);
            float d_eff = fp16_to_fp32(dst[b].d[g]);
            float th = 2.0f * d_eff;
            uint8_t c[64];
            for (int i = 0; i < 64; i++) {
                float v = xg[i];
                uint8_t ci = (v < -th) ? 0u : (v < 0.0f ? 1u : (v < th ? 2u : 3u));
                c[i] = ci;
                double err = (double)v - (double)(d_eff * lv[ci]);
                se += err * err;
                ss += (double)v * v;
            }
            /* Interleaved byte-lane packing for ZERO-LUT GPU v_dot4: (qw >> (2*k)) & 0x03030303u */
            for (int w = 0; w < 4; w++) {
                uint32_t word = 0;
                for (int j = 0; j < 4; j++) {
                    uint32_t bval = (uint32_t)(c[w*16+j+0] | (c[w*16+j+4]<<2) |
                                               (c[w*16+j+8]<<4) | (c[w*16+j+12]<<6));
                    word |= bval << (8 * j);
                }
                dst[b].qs[g*4 + w] = word;
            }
        }
    }
    if (se_out) *se_out += se;
    if (ss_out) *ss_out += ss;
}

/* ---------------- GGUF parser ---------------- */

typedef struct {
    char     name[64];
    uint32_t ndims;
    uint64_t dims[4];
    uint32_t ggml_type;
    uint64_t offset;
    uint64_t nbytes;
} gguf_tensor;

static size_t ggml_type_blk_size(uint32_t t, size_t *bs) {
    switch (t) {
        case 0:  *bs = 1;   return 4;
        case 1:  *bs = 1;   return 2;
        case 30: *bs = 1;   return 2;
        case 8:  *bs = 32;  return 34;
        case 12: *bs = 256; return 144;
        case 13: *bs = 256; return 176;
        case 14: *bs = 256; return 210;
        case 16: *bs = 256; return 66;
        case 17: *bs = 256; return 74;
        case 18: *bs = 256; return 98;
        case 19: *bs = 256; return 50;
        case 20: *bs = 32;  return 18;
        case 21: *bs = 256; return 110;
        case 22: *bs = 256; return 82;
        case 23: *bs = 256; return 136;
        case 29: *bs = 256; return 56;
        default: fprintf(stderr, "Unknown ggml type %u\n", t); exit(1);
    }
}

typedef struct { const uint8_t *p; size_t pos, len; } reader;
static uint32_t r_u32(reader *r) { uint32_t v; memcpy(&v, r->p + r->pos, 4); r->pos += 4; return v; }
static uint64_t r_u64(reader *r) { uint64_t v; memcpy(&v, r->p + r->pos, 8); r->pos += 8; return v; }
static float    r_f32(reader *r) { float v;    memcpy(&v, r->p + r->pos, 4); r->pos += 4; return v; }
static uint8_t  r_u8(reader *r)  { return r->p[r->pos++]; }
static void     r_str(reader *r, char *buf, size_t cap) {
    uint64_t n = r_u64(r);
    size_t cp = n < cap - 1 ? (size_t)n : cap - 1;
    memcpy(buf, r->p + r->pos, cp);
    buf[cp] = 0;
    r->pos += (size_t)n;
}
static size_t gguf_scalar_sz(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}
static void skip_val(reader *r, uint32_t t) {
    if (t == 8) { uint64_t n = r_u64(r); r->pos += (size_t)n; return; }
    if (t == 9) {
        uint32_t et = r_u32(r); uint64_t cnt = r_u64(r);
        if (et == 8) { for (uint64_t i = 0; i < cnt; i++) { uint64_t n = r_u64(r); r->pos += (size_t)n; } }
        else { r->pos += (size_t)cnt * gguf_scalar_sz(et); }
        return;
    }
    r->pos += gguf_scalar_sz(t);
}

static uint32_t pick_target_type(const gguf_tensor *t, int fast_v2) {
    const char *n = t->name;
    /* Keep exact 1D/tiny vectors in F32 */
    if (t->ndims == 1 || strstr(n, "_norm") || strstr(n, "ssm_conv1d") || strstr(n, "ple_conv1d") ||
        strstr(n, "ssm_a") || strstr(n, "ssm_dt") || strstr(n, "ffn_gate_inp_shexp")) {
        return Q4F_T_F32;
    }
    int il = -1;
    if (strncmp(n, "blk.", 4) == 0) il = atoi(n + 4);

    /* MTP blk.40 MoE experts:
     *   v3/v4 (mode>=2): Q3F (15.4 dB SNR, high MTP acceptance + fast)
     *   v2    (mode==1): Q2LM (10.15 dB SNR, smallest)
     *   v1    (mode==0): Q4F  (19.4 dB SNR) */
    if (il == 40 && strstr(n, "_exps.weight")) {
        if (fast_v2 >= 2) return Q4F_T_Q3F;
        return fast_v2 ? Q4F_T_Q2LM : Q4F_T_Q4F;
    }

    /* Trunk MoE experts (blk.0..39) */
    if (strstr(n, "_exps.weight") && il >= 0 && il < 40) {
        if (fast_v2 == 8) {
            /* v5-100x: keep edge layers (0..3, 36..39) and <=66B IQ1/IQ2XXS 100% exact;
             * repack mid-layer (4..35) >72B IQ2XS/IQ2S/IQ3 into zero-LUT 72B Q2LM */
            if (il >= 4 && il <= 35 &&
                t->ggml_type != 19 && t->ggml_type != 29 && t->ggml_type != 16) {
                return Q4F_T_Q2LM;
            }
        }
        if (fast_v2 >= 1 && fast_v2 <= 4) {
            /* Keep final layer blk.39 in Q3F (15.4 dB SNR) for crisp logits */
            if (il == 39) return Q4F_T_Q3F;
            /* Keep IQ1_S / IQ1_M / IQ2_XXS exact (already <= 66 B/256) */
            if (t->ggml_type == 19) return Q4F_T_IQ1_S;
            if (t->ggml_type == 29) return Q4F_T_IQ1_M;
            if (t->ggml_type == 16) return Q4F_T_IQ2_XXS;
            /* Repack IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S into 72 B/256 Q2LM (9.69 dB SNR) */
            return Q4F_T_Q2LM;
        }
        switch (t->ggml_type) {
            case 19: return Q4F_T_IQ1_S;
            case 29: return Q4F_T_IQ1_M;
            case 16: return Q4F_T_IQ2_XXS;
            case 17: return Q4F_T_IQ2_XS;
            case 22: return Q4F_T_IQ2_S;
            case 18: return Q4F_T_IQ3_XXS;
            case 21: return Q4F_T_IQ3_S;
            default: return Q4F_T_Q4F;
        }
    }
    /* Exact Q5_K or Q6_K for output.weight (mmap'd on CPU for zero-RAM Stage 2 exact verification) */
    if (strcmp(n, "output.weight") == 0) {
        return (t->ggml_type == 14u) ? Q4F_T_Q6_K : Q4F_T_Q5_K;
    }
    /* v5 (mode==5, UD-IQ4_XS): 100% lossless Q8F for ALL trunk dense/attn/HC/PLE/shexp weights */
    if (fast_v2 == 5) {
        return Q4F_T_Q8F;
    }
    /* v5-q4 / v5-100 / v5-100x (mode==7|8, ZERO-Q3F fast resident pack): lossless Q8F (41 dB) for routers/ba/idx/KV/output_hc,
     * crisp Q4F (19.4 dB, no Q3F) for all other dense + shexp + PLE + Q5_K output.
     * hc_attn_up and hc_ffn_up are Q8F too: in 4 bits these 84 MB more than triple the KL divergence from llama.cpp
     * on the same GGUF (0.246 instead of 0.067). */
    if (fast_v2 == 7 || fast_v2 == 8 || fast_v2 == 9) {
        /* v5-100-hq (mode==9): Q8F for all dense weights but the largest, attn_qkv_gate */
        if (fast_v2 == 9 && !strstr(n, "attn_qkv_gate")) return Q4F_T_Q8F;
        if (strstr(n, "ffn_gate_inp.weight") || strstr(n, "ssm_beta_alpha") ||
            strstr(n, "indexer.q_proj") || strstr(n, "indexer.k_proj") ||
            strstr(n, "attn_k.weight") || strstr(n, "attn_v.weight") ||
            strstr(n, "hc_attn_up.weight") || strstr(n, "hc_ffn_up.weight") ||
            strcmp(n, "output_hc_down.weight") == 0 || strcmp(n, "output_hc_up.weight") == 0) {
            return Q4F_T_Q8F;
        }
        return Q4F_T_Q4F;
    }
    /* v5-res (mode==6, GSQ-RCO-IQ3_XXS resident): lossless Q8F for sensitive/edge/KV/PLE/shexp,
     * crisp Q4F (no Q3F) for mid large projections -> ~1.35 GiB dense (100% VRAM) + 11.28 GiB exact IQ MoE */
    if (fast_v2 == 6) {
        if (il <= 1 || il >= 38 ||
            strstr(n, "ffn_gate_inp.weight") || strstr(n, "ssm_beta_alpha") ||
            strstr(n, "indexer.q_proj") || strstr(n, "indexer.k_proj") ||
            strstr(n, "attn_k.weight") || strstr(n, "attn_v.weight") ||
            strstr(n, "ple_key.weight") || strstr(n, "ple_value.weight") ||
            strstr(n, "_shexp.weight") ||
            strcmp(n, "output_hc_down.weight") == 0 || strcmp(n, "output_hc_up.weight") == 0) {
            return Q4F_T_Q8F;
        }
        return Q4F_T_Q4F;
    }
    /* High-precision Q8F for small sensitive routing/indexer/beta-alpha/output_hc matrices */
    if (strstr(n, "ffn_gate_inp.weight") || strstr(n, "ssm_beta_alpha") ||
        strstr(n, "indexer.q_proj") || strstr(n, "indexer.k_proj") ||
        strcmp(n, "output_hc_down.weight") == 0 || strcmp(n, "output_hc_up.weight") == 0) {
        return Q4F_T_Q8F;
    }
    /* v4 (mode==3): pack middle-layer (blk.2..37) + blk.40 large dense matrices in byte-interleaved Q3F
     * v4b (mode==4): keep ALL hc_* AND blk.40 dense in crisp Q4F (18.9 dB SNR) + drop unused draft_q2lm */
    if (fast_v2 == 3 && ((il >= 2 && il <= 37) || il == 40)) {
        if (strstr(n, "attn_qkv") || strstr(n, "ssm_out") ||
            strstr(n, "attn_q.weight") || strstr(n, "attn_output.weight") ||
            strstr(n, "_shexp.weight") || strstr(n, "hc_attn_") || strstr(n, "hc_ffn_") ||
            strstr(n, "nextn_eh_proj") || strstr(n, "nextn_hc_head_")) {
            return Q4F_T_Q3F;
        }
    }
    if (fast_v2 == 4 && (il >= 2 && il <= 37)) {
        if (strstr(n, "attn_qkv") || strstr(n, "ssm_out") ||
            strstr(n, "attn_q.weight") || strstr(n, "attn_output.weight") ||
            strstr(n, "_shexp.weight")) {
            return Q4F_T_Q3F;
        }
    }
    /* Keep edge/KV/PLE dense matrices in high-precision Q4F (19.06 dB SNR) for crisp code/reasoning quality */
    return Q4F_T_Q4F;
}

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <shard1.gguf> <ngram.gguf> <output.q4f> [--v2|--v3|--v4|--v4b|--v5|--v5-res|--v5-100|--v5-100-hq]\n", argv[0]);
        return 1;
    }
    const char *p_s1 = argv[1];
    const char *p_s2 = argv[2];
    const char *p_out = argv[3];
    int fast_v2 = 0;
    if (argc >= 5 && strcmp(argv[4], "--v2") == 0) fast_v2 = 1;
    else if (argc >= 5 && strcmp(argv[4], "--v3") == 0) fast_v2 = 2;
    else if (argc >= 5 && strcmp(argv[4], "--v4") == 0) fast_v2 = 3;
    else if (argc >= 5 && strcmp(argv[4], "--v4b") == 0) fast_v2 = 4;
    else if (argc >= 5 && strcmp(argv[4], "--v5") == 0) fast_v2 = 5;
    else if (argc >= 5 && strcmp(argv[4], "--v5-res") == 0) fast_v2 = 6;
    else if (argc >= 5 && strcmp(argv[4], "--v5-100") == 0) fast_v2 = 7;
    else if (argc >= 5 && strcmp(argv[4], "--v5-100x") == 0) fast_v2 = 8;
    else if (argc >= 5 && strcmp(argv[4], "--v5-100-hq") == 0) fast_v2 = 9;
    printf("Packing mode: %s\n",
           fast_v2 == 9 ? "v5-100-hq (Q8F for all dense weights but attn_qkv_gate in Q4F + 100% static exact IQ MoE, no blk40)" :
           fast_v2 == 8 ? "v5-100x (ZERO-Q3F dense + exact edge L0..3/36..39 IQ MoE + zero-LUT Q2LM mid L4..35 MoE, no blk40)" :
           fast_v2 == 7 ? "v5-100 (ZERO-Q3F: Q8F rtr/ba/idx/KV/out_hc/hc_up + Q4F ALL other dense/HC/shexp/PLE + 100% static exact IQ MoE, no blk40)" :
           fast_v2 == 6 ? "v5-res (Q8F sensitive + Q4F mid dense + Q6_K output + Hybrid Static + 12-Layer IQ3_S LRU Slabs, no blk40)" :
           fast_v2 == 5 ? "v5 (UD-IQ4_XS lossless Q8F dense + Q6_K output + expert-major IQ4_XS/Q4_K MoE slabs, no blk40)" :
           fast_v2 == 4 ? "v4b (Q3F_v2 mid dense + Q4F ALL hc_*/edge/KV/blk40 + Q2LM fast MoE + unified Q1F 248K/65K)" :
           fast_v2 == 3 ? "v4 (Q3F_v2 mid/blk40 dense + Q4F edge/KV + Q2LM fast MoE + Q1F 248K + Q2LM 98K draft)" :
           fast_v2 == 2 ? "v3 (Q4F dense + Q2LM fast MoE + blk.40 Q3F + unified 248K/98K output.q2lm)" :
           fast_v2 == 1 ? "v2 (Q4F dense + Q2LM fast MoE/draft)" :
                          "v1 (Q4F dense + exact IQ MoE)");

    double t0 = now_s();

    /* mmap shard 1 */
    int fd1 = open(p_s1, O_RDONLY);
    if (fd1 < 0) { perror("open shard1"); return 1; }
    struct stat st1; fstat(fd1, &st1);
    const uint8_t *m1 = mmap(NULL, (size_t)st1.st_size, PROT_READ, MAP_PRIVATE, fd1, 0);
    if (m1 == MAP_FAILED) { perror("mmap shard1"); return 1; }

    /* parse shard 2 header to get PLE table offset & rows */
    int fd2 = open(p_s2, O_RDONLY);
    if (fd2 < 0) { perror("open shard2"); return 1; }
    uint8_t s2hdr[4096];
    ssize_t nr2 = pread(fd2, s2hdr, sizeof(s2hdr), 0);
    assert(nr2 > 128);
    reader r2 = { s2hdr, 4, (size_t)nr2 };
    uint32_t ver2 = r_u32(&r2); (void)ver2;
    uint64_t nt2 = r_u64(&r2), nkv2 = r_u64(&r2);
    uint64_t align2 = 32;
    for (uint64_t i = 0; i < nkv2; i++) {
        char k[128]; r_str(&r2, k, sizeof(k));
        uint32_t vt = r_u32(&r2);
        if (strcmp(k, "general.alignment") == 0) align2 = r_u32(&r2);
        else skip_val(&r2, vt);
    }
    uint64_t ple_rows = 0, ple_rel_off = 0;
    uint32_t ple_type = 0;
    for (uint64_t i = 0; i < nt2; i++) {
        char nm[128]; r_str(&r2, nm, sizeof(nm));
        uint32_t nd = r_u32(&r2);
        uint64_t d0 = r_u64(&r2), d1 = (nd > 1 ? r_u64(&r2) : 1);
        for (uint32_t j = 2; j < nd; j++) (void)r_u64(&r2);
        uint32_t type = r_u32(&r2); uint64_t off = r_u64(&r2);
        if (strcmp(nm, "per_layer_token_embd.weight") != 0) continue;
        ple_type = type; ple_rel_off = off;
        ple_rows = d1; (void)d0;
    }
    if (ple_rows == 0) { fprintf(stderr, "q4pack: %s has no n-gram table (per_layer_token_embd.weight)\n", p_s2); return 1; }
    if (ple_type != 8u) {
        fprintf(stderr, "q4pack: the n-gram table in %s is %s (ggml type %u), but the engine reads only Q8_0 (type 8)\n",
                p_s2, ggml_type_name(ple_type), ple_type);
        return 1;
    }
    uint64_t s2_data_off = ((r2.pos + align2 - 1) / align2) * align2 + ple_rel_off;
    close(fd2);
    printf("Shard 2 PLE table: rows=%lu, file_off=%lu\n", (unsigned long)ple_rows, (unsigned long)s2_data_off);

    /* parse shard 1 header */
    q4f_header hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = Q4F_MAGIC;
    hdr.version = (fast_v2 >= 5) ? 5u : ((fast_v2 >= 3) ? 2u : Q4F_VERSION); /* v5 = DFlash2/Q6_K/Q8F-aware */
    hdr.draft_vocab_size = 32768;
    hdr.ple_table_gguf_off = s2_data_off;
    hdr.ple_table_rows = ple_rows;

    reader r1 = { m1, 4, (size_t)st1.st_size };
    uint32_t ver1 = r_u32(&r1); (void)ver1;
    uint64_t nt1 = r_u64(&r1), nkv1 = r_u64(&r1);
    uint64_t align1 = 32;

    for (uint64_t i = 0; i < nkv1; i++) {
        char k[256]; r_str(&r1, k, sizeof(k));
        uint32_t vt = r_u32(&r1);
        if (strcmp(k, "general.alignment") == 0) { align1 = r_u32(&r1); }
        else if (strcmp(k, "qwen4exp.block_count") == 0) { hdr.n_layer_all = r_u32(&r1); }
        else if (strcmp(k, "qwen4exp.nextn_predict_layers") == 0) { uint32_t nn = r_u32(&r1); hdr.n_layer = hdr.n_layer_all - nn; }
        else if (strcmp(k, "qwen4exp.embedding_length") == 0) { hdr.n_embd = r_u32(&r1); }
        else if (strcmp(k, "qwen4exp.attention.head_count") == 0) { hdr.n_head = r_u32(&r1); }
        else if (strcmp(k, "qwen4exp.attention.head_count_kv") == 0) { hdr.n_head_kv = r_u32(&r1); }
        else if (strcmp(k, "qwen4exp.attention.key_length") == 0) { hdr.head_dim = r_u32(&r1); }
        else if (strcmp(k, "qwen4exp.rope.dimension_count") == 0) { hdr.rope_dim = r_u32(&r1); }
        else if (strcmp(k, "qwen4exp.rope.freq_base") == 0) { hdr.rope_freq_base = r_f32(&r1); }
        else if (strcmp(k, "qwen4exp.attention.layer_norm_rms_epsilon") == 0) { hdr.rms_eps = r_f32(&r1); }
        else if (strcmp(k, "qwen4exp.expert_count") == 0) { hdr.n_expert = r_u32(&r1); }
        else if (strcmp(k, "qwen4exp.expert_used_count") == 0) { hdr.n_expert_used = r_u32(&r1); }
        else if (strcmp(k, "qwen4exp.expert_feed_forward_length") == 0) { hdr.n_ff_exp = r_u32(&r1); }
        else if (strcmp(k, "qwen4exp.expert_shared_feed_forward_length") == 0) { hdr.n_ff_shexp = r_u32(&r1); }
        else if (strcmp(k, "qwen4exp.ssm.conv_kernel") == 0) { hdr.ssm_conv_kernel = r_u32(&r1); }
        else if (strcmp(k, "qwen4exp.ssm.state_size") == 0) { hdr.ssm_state_size = r_u32(&r1); }
        else if (strcmp(k, "qwen4exp.ssm.group_count") == 0) { hdr.ssm_group_count = r_u32(&r1); }
        else if (strcmp(k, "qwen4exp.ssm.time_step_rank") == 0) { hdr.ssm_dt_rank = r_u32(&r1); }
        else if (strcmp(k, "qwen4exp.ssm.inner_size") == 0) { hdr.ssm_inner_size = r_u32(&r1); }
        else if (strcmp(k, "qwen4exp.hyper_connection.count") == 0) { hdr.hc_count = r_u32(&r1); }
        else if (strcmp(k, "qwen4exp.hyper_connection.low_rank") == 0) { hdr.hc_low_rank = r_u32(&r1); }
        else if (strcmp(k, "qwen4exp.attention.indexer.head_count") == 0) { hdr.idx_n_head = r_u32(&r1); }
        else if (strcmp(k, "qwen4exp.attention.indexer.key_length") == 0) { hdr.idx_head_dim = r_u32(&r1); }
        else if (strcmp(k, "qwen4exp.attention.indexer.top_k") == 0) { hdr.idx_top_k = r_u32(&r1); }
        else if (strcmp(k, "qwen4exp.ple.ngram_size") == 0) { hdr.ple_ngram_size = r_u32(&r1); }
        else if (strcmp(k, "qwen4exp.ple.heads_per_ngram") == 0) { hdr.ple_heads_per_ngram = r_u32(&r1); }
        else if (strcmp(k, "qwen4exp.ple.conv_kernel") == 0) { hdr.ple_conv_kernel = r_u32(&r1); }
        else if (strcmp(k, "qwen4exp.ple.eos_token_id") == 0) { hdr.ple_eos_token_id = r_u32(&r1); }
        else if (strcmp(k, "qwen4exp.embedding_length_per_layer_input") == 0) { hdr.ple_head_dim = r_u32(&r1); }
        else if (strcmp(k, "tokenizer.ggml.eos_token_id") == 0) { hdr.eos_token_id = r_u32(&r1); }
        else if (strcmp(k, "qwen4exp.ple.layers") == 0) {
            uint32_t et = r_u32(&r1); uint64_t cnt = r_u64(&r1); (void)et;
            for (uint64_t j = 0; j < cnt; j++) { uint32_t v = r_u32(&r1); if (j == 0) hdr.ple_layer = v; }
        }
        else if (strcmp(k, "qwen4exp.ple.layer_multipliers") == 0) {
            uint32_t et = r_u32(&r1); uint64_t cnt = r_u64(&r1); (void)et;
            for (uint64_t j = 0; j < cnt; j++) { uint64_t v = r_u64(&r1); if (j < 4) hdr.ple_multipliers[j] = v; }
        }
        else if (strcmp(k, "qwen4exp.ple.head_offsets") == 0) {
            uint32_t et = r_u32(&r1); uint64_t cnt = r_u64(&r1); (void)et;
            for (uint64_t j = 0; j < cnt; j++) { uint64_t v = r_u64(&r1); if (j < 16) hdr.ple_head_offsets[j] = (uint32_t)v; }
        }
        else if (strcmp(k, "qwen4exp.ple.head_vocab_sizes") == 0) {
            uint32_t et = r_u32(&r1); uint64_t cnt = r_u64(&r1); (void)et;
            for (uint64_t j = 0; j < cnt; j++) { uint64_t v = r_u64(&r1); if (j < 16) hdr.ple_head_vocab_sizes[j] = (uint32_t)v; }
        }
        else if (strcmp(k, "qwen4exp.attention.recurrent_layers") == 0) {
            uint32_t et = r_u32(&r1); uint64_t cnt = r_u64(&r1); (void)et;
            for (uint64_t j = 0; j < cnt; j++) { uint8_t v = r_u8(&r1); if (j < 64) hdr.is_recurrent[j] = v; }
        }
        else if (strcmp(k, "qwen4exp.attention.compress_ratios") == 0) {
            uint32_t et = r_u32(&r1); uint64_t cnt = r_u64(&r1); (void)et;
            for (uint64_t j = 0; j < cnt; j++) { uint32_t v = r_u32(&r1); if (j < 64) { hdr.compress_ratios[j] = (uint8_t)v; if (v > 0) hdr.idx_kpool = v; } }
        }
        else { skip_val(&r1, vt); }
    }
    if (hdr.n_layer == 0) hdr.n_layer = hdr.n_layer_all - 1;
    hdr.ple_n_heads = (hdr.ple_ngram_size - 1) * hdr.ple_heads_per_ngram;

    gguf_tensor *gt = calloc((size_t)nt1, sizeof(gguf_tensor));
    for (uint64_t i = 0; i < nt1; i++) {
        r_str(&r1, gt[i].name, sizeof(gt[i].name));
        gt[i].ndims = r_u32(&r1);
        uint64_t ne = 1;
        for (uint32_t j = 0; j < gt[i].ndims; j++) {
            gt[i].dims[j] = r_u64(&r1);
            ne *= gt[i].dims[j];
        }
        for (uint32_t j = gt[i].ndims; j < 4; j++) gt[i].dims[j] = 1;
        gt[i].ggml_type = r_u32(&r1);
        gt[i].offset = r_u64(&r1);
        size_t bs = 1, ts = ggml_type_blk_size(gt[i].ggml_type, &bs);
        gt[i].nbytes = (ne / bs) * ts;
        if (strcmp(gt[i].name, "output.weight") == 0) hdr.n_vocab = (uint32_t)gt[i].dims[1];
    }
    uint64_t s1_data_off = ((r1.pos + align1 - 1) / align1) * align1;
    for (uint64_t i = 0; i < nt1; i++) {
        if (strcmp(gt[i].name, "token_embd.weight") == 0) {
            hdr.token_embd_gguf_off = s1_data_off + gt[i].offset;
        }
    }

    printf("Parsed GGUF: layers=%u(+1 MTP), embd=%u, vocab=%u, heads=%u/%u, exp=%u/%u\n",
           hdr.n_layer, hdr.n_embd, hdr.n_vocab, hdr.n_head, hdr.n_head_kv, hdr.n_expert_used, hdr.n_expert);

    /* Plan output tensors: all shard 1 tensors EXCEPT token_embd.weight, PLUS 3 derived LM head screeners:
     *   - output.q1f       (2048 x 248320, Q1F, 79.5 MB)
     *   - output.q2f       (2048 x 248320, Q2F, 158.9 MB)
     *   - output.draft_q4f (2048 x 32768,  Q4F, 37.7 MB)
     */
    size_t max_out = (size_t)nt1 + 48;
    q4f_tensor_desc *odesc = calloc(max_out, sizeof(q4f_tensor_desc));
    int *src_idx = calloc(max_out, sizeof(int)); /* >=0: gt[idx], -1..-4: derived output, -100-il: v5 MoE slab */
    int moe_g_idx[40], moe_u_idx[40], moe_d_idx[40];
    uint8_t is_iq3s_slab[40];
    for (int il = 0; il < 40; il++) { moe_g_idx[il] = moe_u_idx[il] = moe_d_idx[il] = -1; is_iq3s_slab[il] = 0; }
    if (fast_v2 == 6) {
        for (uint64_t i = 0; i < nt1; i++) {
            if (strncmp(gt[i].name, "blk.", 4) == 0 && strstr(gt[i].name, "_exps.weight")) {
                int il = atoi(gt[i].name + 4);
                if (il >= 0 && il < 40) {
                    if (strstr(gt[i].name, "ffn_gate_exps.weight")) moe_g_idx[il] = (int)i;
                    else if (strstr(gt[i].name, "ffn_up_exps.weight")) moe_u_idx[il] = (int)i;
                    else if (strstr(gt[i].name, "ffn_down_exps.weight")) moe_d_idx[il] = (int)i;
                }
            }
        }
        int target_iq3s_slabs = 12;
        const char *ev_ns = getenv("Q4PACK_IQ3S_SLABS");
        if (ev_ns && ev_ns[0]) target_iq3s_slabs = atoi(ev_ns);
        int picked = 0;
        printf("  Selecting up to %d all-IQ3_S layers for 4KiB-aligned GPU LRU slabs:", target_iq3s_slabs);
        for (int il = 0; il < 40 && picked < target_iq3s_slabs; il++) {
            if (moe_g_idx[il] >= 0 && moe_u_idx[il] >= 0 && moe_d_idx[il] >= 0 &&
                gt[moe_g_idx[il]].ggml_type == 21u &&
                gt[moe_u_idx[il]].ggml_type == 21u &&
                gt[moe_d_idx[il]].ggml_type == 21u) {
                is_iq3s_slab[il] = 1;
                picked++;
                printf(" %d", il);
            }
        }
        printf(" (total=%d layers = %.2f GiB cached, %d layers 100%% static)\n",
               picked, (double)picked * 256.0 * Q4F_IQ3S_EXP_BYTES / (1024.0 * 1024.0 * 1024.0), 40 - picked);
    }
    uint32_t n_out = 0;
    uint64_t cur_off = 0;
    int output_gt_idx = -1;

    for (uint64_t i = 0; i < nt1; i++) {
        if (strcmp(gt[i].name, "token_embd.weight") == 0) continue;
        if (strcmp(gt[i].name, "output.weight") == 0) output_gt_idx = (int)i;
        if (fast_v2 >= 7) {
            if (strncmp(gt[i].name, "blk.40.", 7) == 0) continue;
        }
        if (fast_v2 == 6) {
            if (strncmp(gt[i].name, "blk.40.", 7) == 0) continue;
            if (strncmp(gt[i].name, "blk.", 4) == 0 && strstr(gt[i].name, "_exps.weight")) {
                int il = atoi(gt[i].name + 4);
                if (il >= 0 && il < 40 && is_iq3s_slab[il]) continue;
            }
        }
        if (fast_v2 == 5) {
            /* v5 skips blk.40 (MTP, replaced by DFlash2) and packs routed MoE into expert-major slabs */
            if (strncmp(gt[i].name, "blk.40.", 7) == 0) continue;
            if (strncmp(gt[i].name, "blk.", 4) == 0 && strstr(gt[i].name, "_exps.weight")) {
                int il = atoi(gt[i].name + 4);
                if (il >= 0 && il < 40) {
                    if (strstr(gt[i].name, "ffn_gate_exps.weight")) moe_g_idx[il] = (int)i;
                    else if (strstr(gt[i].name, "ffn_up_exps.weight")) moe_u_idx[il] = (int)i;
                    else if (strstr(gt[i].name, "ffn_down_exps.weight")) moe_d_idx[il] = (int)i;
                }
                continue;
            }
        }
        uint32_t dt = pick_target_type(&gt[i], fast_v2);
        uint64_t ne = gt[i].dims[0] * gt[i].dims[1] * gt[i].dims[2] * gt[i].dims[3];
        uint64_t nb;
        if (dt == Q4F_T_F32) nb = ne * 4;
        else if (dt == Q4F_T_BF16) nb = ne * 2;
        else {
            assert(gt[i].dims[0] % 256 == 0);
            nb = (ne / 256) * q4f_type_block_bytes(dt);
        }
        strncpy(odesc[n_out].name, gt[i].name, 63);
        odesc[n_out].type = dt;
        odesc[n_out].ndims = gt[i].ndims;
        memcpy(odesc[n_out].dims, gt[i].dims, 32);
        odesc[n_out].offset = cur_off;
        odesc[n_out].nbytes = nb;
        src_idx[n_out] = (int)i;
        cur_off = (cur_off + nb + 255) & ~255ULL;
        n_out++;
    }
    assert(output_gt_idx >= 0);

    if (fast_v2 >= 6) {
        /* v5-res / v5-100: derived output.q1f (79.5 MB Stage-1 screener) + optional IQ3_S LRU slabs */
        hdr.draft_vocab_size = 65536;
        {
            q4f_tensor_desc *d = &odesc[n_out];
            strncpy(d->name, "output.q1f", 63);
            d->type = Q4F_T_Q1F; d->ndims = 2;
            d->dims[0] = hdr.n_embd; d->dims[1] = hdr.n_vocab; d->dims[2] = 1; d->dims[3] = 1;
            d->offset = cur_off;
            d->nbytes = ((uint64_t)hdr.n_embd * hdr.n_vocab / 256) * sizeof(q4f_block_q1f);
            src_idx[n_out] = -1;
            cur_off = (cur_off + d->nbytes + 4095ULL) & ~4095ULL;
            n_out++;
        }
        for (int il = 0; il < 40; il++) {
            if (!is_iq3s_slab[il]) continue;
            assert(moe_g_idx[il] >= 0 && moe_u_idx[il] >= 0 && moe_d_idx[il] >= 0);
            assert(gt[moe_g_idx[il]].nbytes == (uint64_t)hdr.n_expert * Q4F_IQ3S_GATE_BYTES);
            assert(gt[moe_u_idx[il]].nbytes == (uint64_t)hdr.n_expert * Q4F_IQ3S_UP_BYTES);
            assert(gt[moe_d_idx[il]].nbytes == (uint64_t)hdr.n_expert * Q4F_IQ3S_DOWN_BYTES);
            q4f_tensor_desc *d = &odesc[n_out];
            snprintf(d->name, sizeof(d->name), "blk.%d.moe_exps.slab", il);
            d->type = Q4F_T_MOE_SLAB_IQ3S; d->ndims = 2;
            d->dims[0] = Q4F_IQ3S_EXP_BYTES; d->dims[1] = hdr.n_expert; d->dims[2] = 1; d->dims[3] = 1;
            cur_off = (cur_off + 4095ULL) & ~4095ULL;
            d->offset = cur_off;
            d->nbytes = (uint64_t)hdr.n_expert * Q4F_IQ3S_EXP_BYTES;
            src_idx[n_out] = -200 - il;
            cur_off += d->nbytes;
            n_out++;
        }
    } else if (fast_v2 == 5) {
        /* v5: output.q1f (79.5 MB Stage-1 screener) + 40 expert-major 4KiB-aligned MoE slabs (16.25 GiB) */
        hdr.draft_vocab_size = 65536;
        {
            q4f_tensor_desc *d = &odesc[n_out];
            strncpy(d->name, "output.q1f", 63);
            d->type = Q4F_T_Q1F; d->ndims = 2;
            d->dims[0] = hdr.n_embd; d->dims[1] = hdr.n_vocab; d->dims[2] = 1; d->dims[3] = 1;
            d->offset = cur_off;
            d->nbytes = ((uint64_t)hdr.n_embd * hdr.n_vocab / 256) * sizeof(q4f_block_q1f);
            src_idx[n_out] = -1;
            cur_off = (cur_off + d->nbytes + 4095ULL) & ~4095ULL;
            n_out++;
        }
        for (int il = 0; il < 40; il++) {
            assert(moe_g_idx[il] >= 0 && moe_u_idx[il] >= 0 && moe_d_idx[il] >= 0);
            assert(gt[moe_g_idx[il]].ggml_type == 23u); /* IQ4_XS */
            assert(gt[moe_u_idx[il]].ggml_type == 23u); /* IQ4_XS */
            assert(gt[moe_d_idx[il]].ggml_type == 12u); /* Q4_K */
            q4f_tensor_desc *d = &odesc[n_out];
            snprintf(d->name, sizeof(d->name), "blk.%d.moe_exps.slab", il);
            d->type = Q4F_T_MOE_SLAB; d->ndims = 2;
            d->dims[0] = Q4F_SLAB_EXP_BYTES; d->dims[1] = hdr.n_expert; d->dims[2] = 1; d->dims[3] = 1;
            cur_off = (cur_off + 4095ULL) & ~4095ULL;
            d->offset = cur_off;
            d->nbytes = (uint64_t)hdr.n_expert * Q4F_SLAB_EXP_BYTES;
            src_idx[n_out] = -100 - il;
            cur_off += d->nbytes;
            n_out++;
        }
    } else if (fast_v2 == 4) {
        /* v4b: unified output.q1f (248K, 79.5 MB) for BOTH Trunk 248K + Draft 65K (saves 56.6 MB RAM) */
        hdr.draft_vocab_size = 65536;
        q4f_tensor_desc *d = &odesc[n_out];
        strncpy(d->name, "output.q1f", 63);
        d->type = Q4F_T_Q1F; d->ndims = 2;
        d->dims[0] = hdr.n_embd; d->dims[1] = hdr.n_vocab; d->dims[2] = 1; d->dims[3] = 1;
        d->offset = cur_off;
        d->nbytes = ((uint64_t)hdr.n_embd * hdr.n_vocab / 256) * sizeof(q4f_block_q1f);
        src_idx[n_out] = -1;
        cur_off = (cur_off + d->nbytes + 255) & ~255ULL;
        n_out++;
    } else if (fast_v2 == 3) {
        /* v4: output.q1f (248K, 79.5 MB) for 248K trunk Stage-1 + output.draft_q2lm (98K, 56.6 MB) */
        hdr.draft_vocab_size = 98304;
        {
            q4f_tensor_desc *d = &odesc[n_out];
            strncpy(d->name, "output.q1f", 63);
            d->type = Q4F_T_Q1F; d->ndims = 2;
            d->dims[0] = hdr.n_embd; d->dims[1] = hdr.n_vocab; d->dims[2] = 1; d->dims[3] = 1;
            d->offset = cur_off;
            d->nbytes = ((uint64_t)hdr.n_embd * hdr.n_vocab / 256) * sizeof(q4f_block_q1f);
            src_idx[n_out] = -1;
            cur_off = (cur_off + d->nbytes + 255) & ~255ULL;
            n_out++;
        }
        {
            q4f_tensor_desc *d = &odesc[n_out];
            strncpy(d->name, "output.draft_q2lm", 63);
            d->type = Q4F_T_Q2LM; d->ndims = 2;
            d->dims[0] = hdr.n_embd; d->dims[1] = hdr.draft_vocab_size; d->dims[2] = 1; d->dims[3] = 1;
            d->offset = cur_off;
            d->nbytes = ((uint64_t)hdr.n_embd * hdr.draft_vocab_size / 256) * sizeof(q4f_block_q2lm);
            src_idx[n_out] = -3;
            cur_off = (cur_off + d->nbytes + 255) & ~255ULL;
            n_out++;
        }
    } else if (fast_v2 == 2) {
        /* v3: ONE unified ZERO-LUT output.q2lm (248320 x 2048, 143 MB, 10.15 dB SNR)
         * Serves BOTH 248K Trunk Stage-1 LM head (top-24 -> 0.04ms exact Q5_K) AND 98K blk.40 Draft LM head */
        hdr.draft_vocab_size = 98304;
        q4f_tensor_desc *d = &odesc[n_out];
        strncpy(d->name, "output.q2lm", 63);
        d->type = Q4F_T_Q2LM; d->ndims = 2;
        d->dims[0] = hdr.n_embd; d->dims[1] = hdr.n_vocab; d->dims[2] = 1; d->dims[3] = 1;
        d->offset = cur_off;
        d->nbytes = ((uint64_t)hdr.n_embd * hdr.n_vocab / 256) * sizeof(q4f_block_q2lm);
        src_idx[n_out] = -4;
        cur_off = (cur_off + d->nbytes + 255) & ~255ULL;
        n_out++;
    } else {
        /* Derived output.q1f */
        {
            q4f_tensor_desc *d = &odesc[n_out];
            strncpy(d->name, "output.q1f", 63);
            d->type = Q4F_T_Q1F; d->ndims = 2;
            d->dims[0] = hdr.n_embd; d->dims[1] = hdr.n_vocab; d->dims[2] = 1; d->dims[3] = 1;
            d->offset = cur_off;
            d->nbytes = ((uint64_t)hdr.n_embd * hdr.n_vocab / 256) * sizeof(q4f_block_q1f);
            src_idx[n_out] = -1;
            cur_off = (cur_off + d->nbytes + 255) & ~255ULL;
            n_out++;
        }
        /* Derived output.q2f */
        {
            q4f_tensor_desc *d = &odesc[n_out];
            strncpy(d->name, "output.q2f", 63);
            d->type = Q4F_T_Q2F; d->ndims = 2;
            d->dims[0] = hdr.n_embd; d->dims[1] = hdr.n_vocab; d->dims[2] = 1; d->dims[3] = 1;
            d->offset = cur_off;
            d->nbytes = ((uint64_t)hdr.n_embd * hdr.n_vocab / 256) * sizeof(q4f_block_q2f);
            src_idx[n_out] = -2;
            cur_off = (cur_off + d->nbytes + 255) & ~255ULL;
            n_out++;
        }
        /* Derived output.draft_q4f or output.draft_q2lm (first 32768 vocab rows) */
        {
            q4f_tensor_desc *d = &odesc[n_out];
            if (fast_v2) {
                strncpy(d->name, "output.draft_q2lm", 63);
                d->type = Q4F_T_Q2LM; d->ndims = 2;
                d->dims[0] = hdr.n_embd; d->dims[1] = hdr.draft_vocab_size; d->dims[2] = 1; d->dims[3] = 1;
                d->offset = cur_off;
                d->nbytes = ((uint64_t)hdr.n_embd * hdr.draft_vocab_size / 256) * sizeof(q4f_block_q2lm);
            } else {
                strncpy(d->name, "output.draft_q4f", 63);
                d->type = Q4F_T_Q4F; d->ndims = 2;
                d->dims[0] = hdr.n_embd; d->dims[1] = hdr.draft_vocab_size; d->dims[2] = 1; d->dims[3] = 1;
                d->offset = cur_off;
                d->nbytes = ((uint64_t)hdr.n_embd * hdr.draft_vocab_size / 256) * sizeof(q4f_block_q4f);
            }
            src_idx[n_out] = -3;
            cur_off = (cur_off + d->nbytes + 255) & ~255ULL;
            n_out++;
        }
    }

    hdr.n_tensors = n_out;
    uint64_t meta_sz = sizeof(q4f_header) + (uint64_t)n_out * sizeof(q4f_tensor_desc);
    hdr.data_offset = (fast_v2 >= 5) ? ((meta_sz + 4095ULL) & ~4095ULL) : ((meta_sz + 255ULL) & ~255ULL);
    uint64_t total_file_sz = hdr.data_offset + cur_off;
    printf("Output .q4f: %u tensors, total size = %.3f GB\n", n_out, (double)total_file_sz / 1e9);

    int fdo = open(p_out, O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fdo < 0) { perror("open out"); return 1; }
    if (ftruncate(fdo, (off_t)total_file_sz) != 0) { perror("ftruncate"); return 1; }
    uint8_t *mo = mmap(NULL, (size_t)total_file_sz, PROT_READ | PROT_WRITE, MAP_SHARED, fdo, 0);
    if (mo == MAP_FAILED) { perror("mmap out"); return 1; }

    memcpy(mo, &hdr, sizeof(hdr));
    memcpy(mo + sizeof(hdr), odesc, (size_t)n_out * sizeof(q4f_tensor_desc));

    double q4_se = 0, q4_ss = 0, q8_se = 0, q8_ss = 0, q3_se = 0, q3_ss = 0, q2_se = 0, q2_ss = 0;

    for (uint32_t ti = 0; ti < n_out; ti++) {
        q4f_tensor_desc *od = &odesc[ti];
        uint8_t *dst_ptr = mo + hdr.data_offset + od->offset;
        int si = src_idx[ti];

        if (si <= -200) {
            /* v5-res expert-major contiguous IQ3_S slab: [gate IQ3_S | up IQ3_S | down IQ3_S] x 256 experts */
            int il = -200 - si;
            const uint8_t *sg = m1 + s1_data_off + gt[moe_g_idx[il]].offset;
            const uint8_t *su = m1 + s1_data_off + gt[moe_u_idx[il]].offset;
            const uint8_t *sd = m1 + s1_data_off + gt[moe_d_idx[il]].offset;
            #pragma omp parallel for schedule(static)
            for (uint32_t e = 0; e < hdr.n_expert; e++) {
                uint8_t *ep = dst_ptr + (size_t)e * Q4F_IQ3S_EXP_BYTES;
                memcpy(ep + Q4F_IQ3S_GATE_OFF, sg + (size_t)e * Q4F_IQ3S_GATE_BYTES, Q4F_IQ3S_GATE_BYTES);
                memcpy(ep + Q4F_IQ3S_UP_OFF,   su + (size_t)e * Q4F_IQ3S_UP_BYTES,   Q4F_IQ3S_UP_BYTES);
                memcpy(ep + Q4F_IQ3S_DOWN_OFF, sd + (size_t)e * Q4F_IQ3S_DOWN_BYTES, Q4F_IQ3S_DOWN_BYTES);
            }
            printf("  Packed v5-res MoE slab blk.%d (330.0 MiB, expert-major IQ3_S)\n", il);
            continue;
        }

        if (si <= -100) {
            /* v5 expert-major contiguous slab: [gate IQ4_XS | up IQ4_XS | down Q4_K] x 256 experts */
            int il = -100 - si;
            const uint8_t *sg = m1 + s1_data_off + gt[moe_g_idx[il]].offset;
            const uint8_t *su = m1 + s1_data_off + gt[moe_u_idx[il]].offset;
            const uint8_t *sd = m1 + s1_data_off + gt[moe_d_idx[il]].offset;
            #pragma omp parallel for schedule(static)
            for (uint32_t e = 0; e < hdr.n_expert; e++) {
                uint8_t *ep = dst_ptr + (size_t)e * Q4F_SLAB_EXP_BYTES;
                memcpy(ep + Q4F_SLAB_GATE_OFF, sg + (size_t)e * Q4F_SLAB_GATE_BYTES, Q4F_SLAB_GATE_BYTES);
                memcpy(ep + Q4F_SLAB_UP_OFF,   su + (size_t)e * Q4F_SLAB_UP_BYTES,   Q4F_SLAB_UP_BYTES);
                memcpy(ep + Q4F_SLAB_DOWN_OFF, sd + (size_t)e * Q4F_SLAB_DOWN_BYTES, Q4F_SLAB_DOWN_BYTES);
            }
            if ((il & 7) == 0 || il == 39) {
                printf("  Packed v5 MoE slab blk.%d (416.0 MB, expert-major IQ4_XS+Q4_K)\n", il);
            }
            continue;
        }

        if (si < 0) {
            /* Derived LM head tensor from output.weight (Q5_K or Q6_K) */
            const gguf_tensor *og = &gt[output_gt_idx];
            const uint8_t *osrc = m1 + s1_data_off + og->offset;
            size_t obs = 1, ots = ggml_type_blk_size(og->ggml_type, &obs);
            size_t row_src_bytes = (size_t)(og->dims[0] / obs) * ots;
            int64_t n_rows = (int64_t)od->dims[1];
            int64_t k = (int64_t)od->dims[0];

            #pragma omp parallel
            {
                float row_f[2048];
                #pragma omp for schedule(static)
                for (int64_t r = 0; r < n_rows; r++) {
                    dequant_row(og->ggml_type, osrc + (size_t)r * row_src_bytes, row_f, k);
                    if (si == -1) {
                        quant_row_q1f(row_f, (q4f_block_q1f *)(dst_ptr + (size_t)r * (k/256) * sizeof(q4f_block_q1f)), k);
                    } else if (si == -2) {
                        quant_row_q2f(row_f, (q4f_block_q2f *)(dst_ptr + (size_t)r * (k/256) * sizeof(q4f_block_q2f)), k);
                    } else if (si == -3) {
                        if (od->type == Q4F_T_Q2LM) {
                            quant_row_q2lm(row_f, (q4f_block_q2lm *)(dst_ptr + (size_t)r * (k/256) * sizeof(q4f_block_q2lm)), k, NULL, NULL);
                        } else {
                            quant_row_q4f(row_f, (q4f_block_q4f *)(dst_ptr + (size_t)r * (k/256) * sizeof(q4f_block_q4f)), k, NULL, NULL);
                        }
                    } else if (si == -4) {
                        quant_row_q2lm(row_f, (q4f_block_q2lm *)(dst_ptr + (size_t)r * (k/256) * sizeof(q4f_block_q2lm)), k, NULL, NULL);
                    }
                }
            }
            printf("  Packed derived %-22s (%.1f MB)\n", od->name, (double)od->nbytes / 1e6);
            continue;
        }

        const gguf_tensor *g = &gt[si];
        const uint8_t *src_ptr = m1 + s1_data_off + g->offset;

        /* Direct byte copy for preserved exact IQ / Q5_K / Q6_K / Q4_K / IQ4_XS / F32 tensors.
         * Only when the SOURCE ggml_type actually matches the target q4f format's native GGML
         * counterpart; otherwise fall through to dequant+requant (e.g. output.weight Q8_0 -> Q5_K). */
        static const uint32_t q4f_to_ggml[] = {
            [Q4F_T_Q5_K] = 13, [Q4F_T_IQ1_S] = 19, [Q4F_T_IQ1_M] = 29,
            [Q4F_T_IQ2_XXS] = 16, [Q4F_T_IQ2_XS] = 17, [Q4F_T_IQ2_S] = 22,
            [Q4F_T_IQ3_XXS] = 18, [Q4F_T_IQ3_S] = 21,
            [Q4F_T_Q6_K] = 14, [Q4F_T_Q4_K] = 12, [Q4F_T_IQ4_XS] = 23,
        };
        bool exact_copy = (od->type == Q4F_T_F32 && g->ggml_type == 0);
        if (!exact_copy && od->type <= Q4F_T_IQ4_XS && q4f_to_ggml[od->type] != 0)
            exact_copy = (g->ggml_type == q4f_to_ggml[od->type]);
        if (exact_copy) {
            assert(od->nbytes == g->nbytes);
            memcpy(dst_ptr, src_ptr, (size_t)od->nbytes);
            continue;
        }

        int64_t k = (int64_t)g->dims[0];
        int64_t n_rows = (int64_t)(g->dims[1] * g->dims[2] * g->dims[3]);
        size_t bs = 1, ts = ggml_type_blk_size(g->ggml_type, &bs);
        size_t row_src_bytes = (size_t)(k / (int64_t)bs) * ts;

        if (od->type == Q4F_T_F32) {
            for (int64_t r = 0; r < n_rows; r++) {
                dequant_row(g->ggml_type, src_ptr + (size_t)r * row_src_bytes, (float *)dst_ptr + r * k, k);
            }
        } else if (od->type == Q4F_T_Q8F) {
            size_t row_dst_bytes = (size_t)(k / 256) * sizeof(q4f_block_q8f);
            #pragma omp parallel reduction(+:q8_se,q8_ss)
            {
                float *row_f = malloc((size_t)k * 4);
                #pragma omp for schedule(static)
                for (int64_t r = 0; r < n_rows; r++) {
                    dequant_row(g->ggml_type, src_ptr + (size_t)r * row_src_bytes, row_f, k);
                    quant_row_q8f(row_f, (q4f_block_q8f *)(dst_ptr + (size_t)r * row_dst_bytes), k, &q8_se, &q8_ss);
                }
                free(row_f);
            }
        } else if (od->type == Q4F_T_Q4F) {
            size_t row_dst_bytes = (size_t)(k / 256) * sizeof(q4f_block_q4f);
            #pragma omp parallel reduction(+:q4_se,q4_ss)
            {
                float *row_f = malloc((size_t)k * 4);
                #pragma omp for schedule(static)
                for (int64_t r = 0; r < n_rows; r++) {
                    dequant_row(g->ggml_type, src_ptr + (size_t)r * row_src_bytes, row_f, k);
                    quant_row_q4f(row_f, (q4f_block_q4f *)(dst_ptr + (size_t)r * row_dst_bytes), k, &q4_se, &q4_ss);
                }
                free(row_f);
            }
        } else if (od->type == Q4F_T_Q3F) {
            size_t row_dst_bytes = (size_t)(k / 256) * sizeof(q4f_block_q3f);
            #pragma omp parallel reduction(+:q3_se,q3_ss)
            {
                float *row_f = malloc((size_t)k * 4);
                #pragma omp for schedule(static)
                for (int64_t r = 0; r < n_rows; r++) {
                    dequant_row(g->ggml_type, src_ptr + (size_t)r * row_src_bytes, row_f, k);
                    quant_row_q3f(row_f, (q4f_block_q3f *)(dst_ptr + (size_t)r * row_dst_bytes), k, (fast_v2 >= 3), &q3_se, &q3_ss);
                }
                free(row_f);
            }
        } else if (od->type == Q4F_T_Q2LM) {
            size_t row_dst_bytes = (size_t)(k / 256) * sizeof(q4f_block_q2lm);
            #pragma omp parallel reduction(+:q2_se,q2_ss)
            {
                float *row_f = malloc((size_t)k * 4);
                #pragma omp for schedule(static)
                for (int64_t r = 0; r < n_rows; r++) {
                    dequant_row(g->ggml_type, src_ptr + (size_t)r * row_src_bytes, row_f, k);
                    quant_row_q2lm(row_f, (q4f_block_q2lm *)(dst_ptr + (size_t)r * row_dst_bytes), k, &q2_se, &q2_ss);
                }
                free(row_f);
            }
        } else if (od->type == Q4F_T_Q5_K) {
            size_t row_dst_bytes = (size_t)(k / 256) * sizeof(ggml_block_q5_K);
            #pragma omp parallel
            {
                float *row_f = malloc((size_t)k * 4);
                #pragma omp for schedule(static)
                for (int64_t r = 0; r < n_rows; r++) {
                    dequant_row(g->ggml_type, src_ptr + (size_t)r * row_src_bytes, row_f, k);
                    quant_row_q5_K(row_f, (ggml_block_q5_K *)(dst_ptr + (size_t)r * row_dst_bytes), k);
                }
                free(row_f);
            }
        } else {
            /* Never leave a tensor as zeros without a word. */
            fprintf(stderr, "q4pack: %s: cannot convert ggml type %u to .q4f type %u\n", od->name, g->ggml_type, od->type);
            unlink(p_out);
            return 1;
        }
    }

    printf("Done in %.2f s!\n", now_s() - t0);
    if (q8_ss > 0) printf("  Q8F  SNR (routers/idx/ba/hc_out): %.2f dB\n", 10.0 * log10(q8_ss / q8_se));
    if (q4_ss > 0) printf("  Q4F  SNR (edge dense/KV/ple):     %.2f dB\n", 10.0 * log10(q4_ss / q4_se));
    if (q3_ss > 0) printf("  Q3F  SNR (mid dense/blk39 MoE):   %.2f dB\n", 10.0 * log10(q3_ss / q3_se));
    if (q2_ss > 0) printf("  Q2LM SNR (fast MoE/blk40):        %.2f dB\n", 10.0 * log10(q2_ss / q2_se));

    /* Print active bytes breakdown for bs=1 */
    double act_dense = 0, act_exps = 0, act_mtp = 0, act_out_q1 = 0, act_out_q2 = 0, act_draft_head = 0;
    for (uint32_t i = 0; i < n_out; i++) {
        const char *n = odesc[i].name;
        double nb = (double)odesc[i].nbytes;
        if (strcmp(n, "output.weight") == 0) continue;
        else if (strcmp(n, "output.q1f") == 0) act_out_q1 = nb;
        else if (strcmp(n, "output.q2f") == 0) act_out_q2 = nb;
        else if (strcmp(n, "output.draft_q4f") == 0) act_draft_head = nb;
        else if (strncmp(n, "blk.40.", 7) == 0) {
            act_mtp += strstr(n, "_exps.") ? nb * (8.0 / 256.0) : nb;
        } else if (strstr(n, "_exps.")) {
            act_exps += nb * (8.0 / 256.0);
        } else {
            act_dense += nb;
        }
    }
    printf("\n=== PACKED .q4f ACTIVE BYTES SUMMARY ===\n");
    printf("  Trunk 40L dense weights (read ONCE for all B tokens): %7.2f MB  (was 1442.8 MB!)\n", act_dense / 1e6);
    printf("  Trunk 40L MoE experts (8/256, EXACT original IQ):     %7.2f MB\n", act_exps / 1e6);
    printf("  LM head Stage-1 Q1F (248K vocab) + Stage-2 top-512:   %7.2f MB  (was 349.6 MB!)\n", (act_out_q1 + 0.72e6) / 1e6);
    printf("  LM head Stage-1 Q2F (248K vocab) + Stage-2 top-512:   %7.2f MB\n", (act_out_q2 + 0.72e6) / 1e6);
    printf("  MTP blk.40 (active) + 32K Q4F draft head:             %7.2f MB  (was 397.6 MB!)\n", (act_mtp + act_draft_head) / 1e6);
    printf("  TOTAL bs=1 (with Q1F exact 2-stage LM head):          %7.2f MB  (was 2107.5 MB!)\n", (act_dense + act_exps + act_out_q1 + 0.72e6) / 1e6);

    munmap(mo, (size_t)total_file_sz);
    close(fdo);
    munmap((void *)m1, (size_t)st1.st_size);
    close(fd1);
    free(gt); free(odesc); free(src_idx);
    return 0;
}
