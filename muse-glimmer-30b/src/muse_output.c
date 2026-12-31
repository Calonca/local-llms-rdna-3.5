/* The next token: finds the most likely ones on the graphics card and picks one of them */
#include "muse_engine_int.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { BEST = 2048, MAX_BEST = BEST + 64 }; /* the kernel gives at least BEST, and stops at MAX_BEST */
enum { CONTROL = 200000, N_CONTROL = 32 }; /* the control tokens are always in the list */

static void run(muse_engine *e, int k, uint32_t groups, uint32_t texts, const void *args, size_t bytes) {
    drm_rt_dispatch(&e->rt, k, groups * 256, texts, 1, 256, 1, 1, 0, args, bytes, true);
}

/* The model limits its output to -cap..cap */
float muse_to_logit(const muse_engine *e, float raw) {
    float v = raw * e->gguf.logit_scale, cap = e->gguf.final_logit_softcap;
    return cap > 0 ? cap * tanhf(v / cap) : v;
}

static bool has(const muse_candidate *c, int n, int32_t id) {
    for (int i = 0; i < n; i++) if (c[i].id == id) return true;
    return false;
}

/* The most likely first */
static int by_logit(const void *a, const void *b) {
    const muse_candidate *x = a, *y = b;
    if (x->logit != y->logit) return x->logit < y->logit ? 1 : -1;
    return x->id < y->id ? -1 : x->id > y->id;
}

void muse_sort_candidates(muse_candidate *c, int n) { qsort(c, (size_t)n, sizeof(*c), by_logit); }

void muse_find_candidates(muse_engine *e, uint32_t n_texts) {
    const uint32_t N = e->gguf.n_vocab, D = e->D;
    /* k_rough_many takes 16 outputs at once */
    for (uint32_t t = 0; t < n_texts; t += 16) {
        const uint32_t n = n_texts - t < 16 ? n_texts - t : 16;
        struct { const void *W, *X; void *value, *id; uint32_t N, K, n; }
            rough = { e->output_q1f, e->x + (size_t)t * (D / 64), e->rough + (size_t)t * e->n_rough, e->rough_id + (size_t)t * e->n_rough, N, D, n };
        run(e, n > 1 ? e->k_rough_many : e->k_rough, (N + 255) / 256, 1, &rough, sizeof(rough));
    }
    struct { const void *value, *id; void *best, *count; uint32_t M, n, best_n; } select = { e->rough, e->rough_id, e->best, e->n_best, e->n_rough, n_texts, BEST };
    run(e, e->k_select, 1, n_texts, &select, sizeof(select));
    if (e->output) {
        struct { const void *W, *H, *best, *count, *more; void *id, *value, *n; uint32_t N, K, n_texts, max; }
            exact = { e->output, e->out, e->best, e->n_best, e->more, e->exact_id, e->exact, e->n_exact, N, D, n_texts, MAX_BEST };
        run(e, e->k_exact[e->t_output->type], (MAX_BEST + N_CONTROL + 1 + 7) / 8, n_texts, &exact, sizeof(exact));
    }
    drm_rt_sync(&e->rt);
}

int muse_list_candidates(const muse_engine *e, uint32_t text, muse_candidate *c, bool raw) {
    const uint32_t N = e->gguf.n_vocab, D = e->D;
    const size_t first = (size_t)text * MUSE_MAX_CANDIDATES;
    int n = 0;
    if (e->output) {
        /* The control tokens are the last ones, and can also be among the best */
        uint32_t count = e->n_exact[text] < MUSE_MAX_CANDIDATES ? e->n_exact[text] : MUSE_MAX_CANDIDATES;
        for (uint32_t i = 0; i < count; i++) {
            int32_t id = (int32_t)e->exact_id[first + i];
            if (id >= CONTROL && has(c, n, id)) continue;
            c[n++] = (muse_candidate){ .id = id, .logit = e->exact[first + i] };
        }
    } else {
        /* The kernel for the exact values does not know this format, so the CPU does it */
        for (uint32_t i = 0; i < e->n_best[text] && i < MAX_BEST; i++) c[n++].id = (int32_t)e->best[first + i];
        for (int32_t id = CONTROL; id < CONTROL + N_CONTROL && (uint32_t)id < N; id++) if (!has(c, n, id)) c[n++].id = id;
        const uint8_t *w = e->map + e->gguf.data_offset + e->t_output->offset;
        const size_t row = muse_ggml_row_bytes(e->t_output->type, D);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; i++) {
            float weights[8192], sum = 0;
            muse_dequant_row(e->t_output->type, w + (size_t)c[i].id * row, weights, D);
            for (uint32_t k = 0; k < D; k++) sum += weights[k] * e->out[text * D + k];
            c[i].logit = sum;
        }
    }
    if (raw) return n;
    for (int i = 0; i < n; i++) c[i].logit = muse_to_logit(e, c[i].logit);
    muse_sort_candidates(c, n);
    return n;
}

int muse_candidates(muse_engine *e, muse_candidate *c) {
    const uint32_t text = e->pos - 1 - e->out_pos;
    if (e->pos == 0 || text >= e->n_out) { fprintf(stderr, "[muse] no text to go on from\n"); return 0; }
    if (!e->found) muse_find_candidates(e, e->n_out);
    e->found = true;
    return muse_list_candidates(e, text, c, false);
}

void muse_repeat_penalty(muse_candidate *c, int n, const int32_t *text, uint32_t len, float penalty) {
    for (int i = 0; i < n; i++)
        for (uint32_t p = 0; p < len; p++)
            if (text[p] == c[i].id) {
                if (c[i].logit > 0) c[i].logit /= penalty;
                else c[i].logit *= penalty;
                break;
            }
    muse_sort_candidates(c, n);
}

/* Makes the chances of the first n candidates add up to 1 */
static void scale_chances(muse_candidate *c, int n) {
    float sum = 0;
    for (int i = 0; i < n; i++) sum += c[i].chance;
    for (int i = 0; i < n; i++) c[i].chance /= sum;
}

int muse_chances(muse_candidate *c, int n, const muse_sampling *s) {
    if (s->temperature <= 0) { c[0].chance = 1; return 1; }
    if (s->top_k > 0 && s->top_k < n) n = s->top_k;
    for (int i = 0; i < n; i++) c[i].chance = expf((c[i].logit - c[0].logit) / s->temperature);
    scale_chances(c, n);
    if (s->min_p > 0) {
        int keep = 1;
        while (keep < n && c[keep].chance >= c[0].chance * s->min_p) keep++;
        n = keep;
    }
    if (s->top_p > 0 && s->top_p < 1) {
        float sum = 0;
        int keep = 0;
        while (keep < n && sum < s->top_p) sum += c[keep++].chance;
        n = keep;
    }
    scale_chances(c, n);
    return n;
}

/* xorshift64*: the state must not be 0 */
float muse_random(uint64_t *state) {
    uint64_t x = *state ? *state : 0x9E3779B97F4A7C15u;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *state = x;
    return (float)((x * 0x2545F4914F6CDD1Du) >> 40) / 16777216.0f;
}

int32_t muse_pick(const muse_candidate *c, int n, uint64_t *random) {
    if (n == 1) return c[0].id;
    float r = muse_random(random), sum = 0;
    for (int i = 0; i < n; i++) {
        sum += c[i].chance;
        if (r < sum) return c[i].id;
    }
    return c[n - 1].id;
}

int muse_apply_sampling(const muse_engine *e, muse_candidate *c, int n, uint32_t len, const muse_sampling *s) {
    if (s->repeat_penalty > 1 && s->repeat_last > 0) {
        uint32_t last = len < (uint32_t)s->repeat_last ? len : (uint32_t)s->repeat_last;
        muse_repeat_penalty(c, n, e->tokens + len - last, last, s->repeat_penalty);
    }
    return muse_chances(c, n, s);
}

int32_t muse_engine_next(muse_engine *e, const muse_sampling *s, uint64_t *random) {
    muse_candidate c[MUSE_MAX_CANDIDATES];
    int n = muse_candidates(e, c);
    if (n == 0) return -1;
    e->picked = true;
    e->sampling = *s;
    n = muse_apply_sampling(e, c, n, e->pos, s);
    return e->drafter ? muse_pick_ahead(e, c, n, random) : muse_pick(c, n, random);
}
