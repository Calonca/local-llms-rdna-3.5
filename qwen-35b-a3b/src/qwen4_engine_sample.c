/* Sampling, DRY / presence / frequency penalty hash table, candidate distributions,
 * and lossless speculative residual sampling. */

#include "qwen4_engine_internal.h"

typedef struct { int32_t id; float val; } cand_pair;
static int cmp_cand_desc(const void *a, const void *b) {
    float va = ((const cand_pair *)a)->val, vb = ((const cand_pair *)b)->val;
    return (va < vb) ? 1 : (va > vb ? -1 : 0);
}

static inline void dry_scan_span(penalty_ht *ht, const int32_t *seq, uint32_t cur_total,
                                 uint32_t s0, uint32_t s1, uint32_t stop_at,
                                 int min_len, float mult, float base)
{
    if (s1 <= s0 + 1u || cur_total < (uint32_t)min_len) return;
    int32_t last_tok = seq[cur_total - 1u];
    for (uint32_t j = s0; j + 1u < s1; j++) {
        if (seq[j] != last_tok) continue;
        int32_t nxt = seq[j + 1u];
        if (nxt < 0 || nxt >= 248044) continue; /* never penalize special chat/think/tool tokens */
        int L = 1;
        while (L < 48 && j >= s0 + (uint32_t)L && (cur_total - 1u) >= stop_at + (uint32_t)L) {
            int32_t a = seq[j - (uint32_t)L];
            int32_t b = seq[cur_total - 1u - (uint32_t)L];
            if (a != b || a >= 248044 || a < 0) break;
            L++;
        }
        if (L < min_len) continue;
        float pen = mult * powf(base, (float)(L - min_len));
        if (pen > 40.0f) pen = 40.0f;
        int found = -1;
        for (int k = 0; k < ht->dry_n; k++) {
            if (ht->dry_id[k] == nxt) { found = k; break; }
        }
        if (found >= 0) {
            if (pen > ht->dry_pen[found]) ht->dry_pen[found] = pen;
        } else if (ht->dry_n < 64) {
            ht->dry_id[ht->dry_n]  = nxt;
            ht->dry_pen[ht->dry_n] = pen;
            ht->dry_n++;
        }
        ht->active = true;
    }
}

void q4e_penalty_ht_build(penalty_ht *ht, const q4_sampler_cfg *scfg, const penalty_ctx *pctx) {
    ht->active      = false;
    ht->pres_active = false;
    ht->dry_n       = 0;
    if (!scfg || !pctx || !pctx->seq || pctx->cur_total == 0u) return;

    /* 1. Optional presence/frequency penalty on current turn's generated tokens */
    if ((!pctx->think_only_pres || pctx->in_think) &&
        (scfg->presence_penalty != 0.0f || scfg->frequency_penalty != 0.0f) &&
        pctx->cur_total > pctx->gen_start) {
        ht->active      = true;
        ht->pres_active = true;
        ht->pres        = scfg->presence_penalty;
        ht->freq        = scfg->frequency_penalty;
        memset(ht->id, 0xFF, sizeof(ht->id)); /* -1 = empty */
        uint32_t n_gen = pctx->cur_total - pctx->gen_start;
        uint32_t win   = (scfg->repeat_last_n > 0) ? (uint32_t)scfg->repeat_last_n : 192u;
        if (win > 256u) win = 256u;
        uint32_t start = (n_gen > win) ? (pctx->cur_total - win) : pctx->gen_start;
        for (uint32_t i = start; i < pctx->cur_total; i++) {
            int32_t t = pctx->seq[i];
            if (t < 0 || t >= 248044) continue;
            uint32_t h = ((uint32_t)t * 2654435761u) & 511u;
            while (ht->id[h] != -1 && ht->id[h] != t) h = (h + 1u) & 511u;
            if (ht->id[h] == -1) { ht->id[h] = t; ht->cnt[h] = 1u; }
            else if (ht->cnt[h] < 65535u) ht->cnt[h]++;
        }
    }

    /* 2. Thinking-only assistant DRY anti-loop penalty
     * CRITICAL: NEVER apply DRY after </think> (!pctx->in_think) — post-</think> DRY blocks
     * legitimate file rewrites (`write`), `edit`, repeated imports, and file paths */
    if (pctx->in_think && scfg->dry_multiplier > 0.0f && pctx->cur_total > pctx->gen_start) {
        int32_t last_tok = pctx->seq[pctx->cur_total - 1u];
        if (last_tok >= 0 && last_tok < 248044) {
            int   min_len   = (scfg->dry_think_len > 0) ? scfg->dry_think_len : 6;
            float base      = (scfg->dry_base > 1.0f) ? scfg->dry_base : 1.75f;
            uint32_t win    = (scfg->dry_window > 0) ? (uint32_t)scfg->dry_window : 8192u;
            uint32_t wstart = (pctx->cur_total > win) ? (pctx->cur_total - win) : 0u;
            /* Scan recent previous assistant-turn spans (never toolResult/user spans) */
            if (scfg->dry_asst_spans && scfg->dry_n_asst_spans > 0) {
                for (int si = 0; si < scfg->dry_n_asst_spans; si++) {
                    uint32_t s0 = scfg->dry_asst_spans[si].start;
                    uint32_t s1 = scfg->dry_asst_spans[si].end;
                    if (s1 > pctx->gen_start) s1 = pctx->gen_start;
                    if (s1 <= wstart || s1 <= s0 + 1u) continue;
                    if (s0 < wstart) s0 = wstart;
                    dry_scan_span(ht, pctx->seq, pctx->cur_total, s0, s1, pctx->gen_start,
                                  min_len, scfg->dry_multiplier, base);
                }
            }
            /* Scan earlier positions within the current assistant generation */
            if (pctx->cur_total > pctx->gen_start + 1u) {
                uint32_t cs0 = (pctx->gen_start > wstart) ? pctx->gen_start : wstart;
                dry_scan_span(ht, pctx->seq, pctx->cur_total, cs0, pctx->cur_total - 1u, pctx->gen_start,
                              min_len, scfg->dry_multiplier, base);
            }
        }
    }
}

void q4e_build_cand_dist(const uint32_t *cids, const float *cexa, uint32_t n_cands,
                            const q4_sampler_cfg *scfg, const penalty_ctx *pctx,
                            cand_dist *out)
{
    out->n = 0;
    if (n_cands == 0u) return;
    if (n_cands > Q4_MAX_CANDS) n_cands = Q4_MAX_CANDS;

    penalty_ht ht;
    q4e_penalty_ht_build(&ht, scfg, pctx);

    if (!scfg || scfg->temp <= 0.0f) {
        float best = -1e30f; int32_t bi = (int32_t)cids[0];
        for (uint32_t i = 0; i < n_cands; i++) {
            float v = penalty_ht_apply(&ht, (int32_t)cids[i], cexa[i]);
            if (v > best) { best = v; bi = (int32_t)cids[i]; }
        }
        out->id[0] = bi; out->p[0] = 1.0f; out->n = 1;
        return;
    }

    cand_pair cp[512];
    for (uint32_t i = 0; i < n_cands; i++) {
        int32_t id = (int32_t)cids[i];
        cp[i].id  = id;
        cp[i].val = penalty_ht_apply(&ht, id, cexa[i]);
    }
    qsort(cp, n_cands, sizeof(cand_pair), cmp_cand_desc);

    int k = (scfg->top_k > 0) ? scfg->top_k : 20;
    if (k > 64) k = 64;
    if ((uint32_t)k > n_cands) k = (int)n_cands;

    float maxv = cp[0].val, inv_t = 1.0f / scfg->temp, sum = 0.0f;
    float probs[64];
    for (int i = 0; i < k; i++) { probs[i] = expf((cp[i].val - maxv) * inv_t); sum += probs[i]; }
    float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 1.0f;
    float top_p = (scfg->top_p > 0.0f && scfg->top_p < 1.0f) ? scfg->top_p : 1.0f;
    float cum = 0.0f; int cut = k;
    for (int i = 0; i < k; i++) { probs[i] *= inv_sum; cum += probs[i]; if (cum >= top_p) { cut = i + 1; break; } }
    float inv_cum = (cum > 0.0f) ? (1.0f / cum) : 1.0f;
    for (int i = 0; i < cut; i++) { out->id[i] = cp[i].id; out->p[i] = probs[i] * inv_cum; }
    out->n = cut;
}

void q4e_build_token_dist(const qwen4_engine *e, uint32_t t_idx, q4_lm_mode lm_mode,
                             const q4_sampler_cfg *scfg, const penalty_ctx *pctx,
                             cand_dist *out)
{
    uint32_t nv = e->hdr.n_vocab;
    if (lm_mode == Q4_LM_EXACT_FULL) {
        const float *lg = e->buf_logits + (size_t)t_idx * nv;
        penalty_ht ht;
        q4e_penalty_ht_build(&ht, scfg, pctx);
        if (!scfg || scfg->temp <= 0.0f) {
            float best = -1e30f; int32_t bi = 0;
            for (uint32_t i = 0; i < nv; i++) {
                float v = penalty_ht_apply(&ht, (int32_t)i, lg[i]);
                if (v > best) { best = v; bi = (int32_t)i; }
            }
            out->id[0] = bi; out->p[0] = 1.0f; out->n = 1;
            return;
        }
        int k = (scfg->top_k > 0) ? scfg->top_k : 20;
        if (k > 64) k = 64;
        cand_pair top[64];
        for (int i = 0; i < k; i++) { top[i].id = 0; top[i].val = -1e30f; }
        float min_v = -1e30f; int min_i = 0;
        for (uint32_t i = 0; i < nv; i++) {
            float v = penalty_ht_apply(&ht, (int32_t)i, lg[i]);
            if (v > min_v) {
                top[min_i].id = (int32_t)i; top[min_i].val = v;
                min_v = top[0].val; min_i = 0;
                for (int j = 1; j < k; j++) if (top[j].val < min_v) { min_v = top[j].val; min_i = j; }
            }
        }
        qsort(top, (size_t)k, sizeof(cand_pair), cmp_cand_desc);
        float maxv = top[0].val, inv_t = 1.0f / scfg->temp, sum = 0.0f;
        float probs[64];
        for (int i = 0; i < k; i++) { probs[i] = expf((top[i].val - maxv) * inv_t); sum += probs[i]; }
        float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 1.0f;
        float top_p = (scfg->top_p > 0.0f && scfg->top_p < 1.0f) ? scfg->top_p : 1.0f;
        float cum = 0.0f; int cut = k;
        for (int i = 0; i < k; i++) { probs[i] *= inv_sum; cum += probs[i]; if (cum >= top_p) { cut = i + 1; break; } }
        float inv_cum = (cum > 0.0f) ? (1.0f / cum) : 1.0f;
        for (int i = 0; i < cut; i++) { out->id[i] = top[i].id; out->p[i] = probs[i] * inv_cum; }
        out->n = cut;
        return;
    }

    uint32_t n_cands = e->buf_hist_cnt[(size_t)t_idx * 66u + 64u];
    if (n_cands > Q4_MAX_CANDS) n_cands = Q4_MAX_CANDS;
    const uint32_t *cids = e->buf_cand_ids   + (size_t)t_idx * Q4_MAX_CANDS;
    const float    *cexa = e->buf_cand_exact + (size_t)t_idx * Q4_MAX_CANDS;
    q4e_build_cand_dist(cids, cexa, n_cands, scfg, pctx, out);
}

int32_t q4e_sample_from_dist(const cand_dist *d, uint64_t *rng) {
    if (d->n <= 1) return (d->n == 1) ? d->id[0] : 0;
    float r = rand_u01(rng);
    float acc = 0.0f;
    for (int i = 0; i < d->n; i++) {
        acc += d->p[i];
        if (acc >= r) return d->id[i];
    }
    return d->id[d->n - 1];
}

int32_t q4e_sample_residual_dist(const cand_dist *p_tgt, const cand_dist *p_dft, uint64_t *rng) {
    float rem[64], rsum = 0.0f;
    for (int i = 0; i < p_tgt->n; i++) {
        float diff = p_tgt->p[i] - dist_prob(p_dft, p_tgt->id[i]);
        rem[i] = (diff > 0.0f) ? diff : 0.0f;
        rsum += rem[i];
    }
    if (rsum <= 1e-7f) return q4e_sample_from_dist(p_tgt, rng);
    float r = rand_u01(rng) * rsum;
    float acc = 0.0f;
    for (int i = 0; i < p_tgt->n; i++) {
        acc += rem[i];
        if (acc >= r) return p_tgt->id[i];
    }
    return p_tgt->id[0];
}

int32_t q4e_sample_from_token_output(const qwen4_engine *e, uint32_t t_idx, q4_lm_mode lm_mode,
                                        q4_sampler_cfg *scfg, const penalty_ctx *pctx)
{
    cand_dist dist;
    q4e_build_token_dist(e, t_idx, lm_mode, scfg, pctx, &dist);
    if (dist.n == 0) return 0;
    if (!scfg || scfg->temp <= 0.0f) return dist.id[0];
    return q4e_sample_from_dist(&dist, &scfg->rng_state);
}
