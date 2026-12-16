/* Public prefill and speculative generation loops (MTP blk.40 and DFlash2 2-branch tree). */

#include "qwen4_engine_internal.h"

/* ---------------- Public Prefill & Speculative Generate APIs ---------------- */

int32_t qwen4_prefill_and_sample_first(qwen4_engine *e,
                                       const int32_t *seq_tokens, uint32_t start_pos, uint32_t n_tokens,
                                       q4_sampler_cfg *scfg, q4_gen_stats *stats)
{
    double t0 = q4e_now_s();
    q4_lm_mode lm_mode = stats ? (q4_lm_mode)stats->lm_mode : Q4_LM_2STAGE_Q1F;

    /* Defense-in-depth: refuse out-of-range positions instead of heap overflow.
     * The server guard should have caught this, but never trust callers. */
    if (start_pos >= n_tokens || n_tokens > e->max_ctx) {
        fprintf(stderr, "[qwen4] FATAL: prefill range invalid (start_pos=%u n_tokens=%u max_ctx=%u)\n",
                start_pos, n_tokens, e->max_ctx);
        return -1;
    }

    memcpy(e->hist_tokens + start_pos, seq_tokens + start_pos, (size_t)(n_tokens - start_pos) * sizeof(int32_t));

    /* Bridge blk.40 MTP KV slot (start_pos - 1) when reusing cached multi-turn prefix (skip if DFlash2) */
    if (!e->dflash && start_pos > 0 && start_pos < n_tokens) {
        q4e_forward_mtp_kv_fill(e, seq_tokens + start_pos, e->buf_mtp_h, start_pos - 1u, 1u);
    }

    uint32_t ckpt_at = (e->ckpt_target_pos > start_pos && e->ckpt_target_pos < n_tokens)
                       ? e->ckpt_target_pos : 0u;
    e->ckpt_target_pos = 0u;

    /* DFlash2 only needs target hidden states injected for the final <= 2048 tokens (SWA window) */
    uint32_t df_inj_from = (n_tokens > DF2_SWA_WIN) ? (n_tokens - DF2_SWA_WIN) : 0u;
    if (ckpt_at > 0u) {
        uint32_t ck_from = (ckpt_at > DF2_SWA_WIN) ? (ckpt_at - DF2_SWA_WIN) : 0u;
        if (ck_from < df_inj_from) df_inj_from = ck_from;
    }

    uint32_t pf_batch = Q4_PREFILL_BATCH;
    const char *env_pfb = getenv("Q4_PREFILL_BATCH");
    if (env_pfb) {
        int v = atoi(env_pfb);
        if (v >= 1 && v <= Q4_PREFILL_BATCH) pf_batch = (uint32_t)v;
    }

    uint32_t pos = start_pos;
    uint32_t pf_total = (n_tokens > start_pos) ? (n_tokens - start_pos) : 0u;
    uint32_t last_chunk = 0;
    if (e->prefill_cb && pf_total > 0u) e->prefill_cb(0u, pf_total, 0.0, e->prefill_cb_ud);
    /* Async PLE NVMe lookahead prefetch: kick off background 8-thread reads for first 2 chunks immediately */
    if (pf_total > 8u) {
        uint32_t init_pf = (pf_total < 2u * pf_batch) ? pf_total : (2u * pf_batch);
        ple_cache_prefetch_range(e->ple, seq_tokens, start_pos, init_pf);
    }
    uint32_t ple_pf_cursor = start_pos + ((pf_total > 8u) ? ((pf_total < 2u * pf_batch) ? pf_total : (2u * pf_batch)) : 0u);
    while (pos < n_tokens) {
        uint32_t chunk = n_tokens - pos;
        if (chunk > pf_batch) chunk = pf_batch;
        if (ckpt_at > pos && pos + chunk > ckpt_at) chunk = ckpt_at - pos;
        bool is_last = (pos + chunk == n_tokens);
        bool hit_ckpt = (ckpt_at > 0u && pos + chunk == ckpt_at);

        /* Keep async PLE prefetcher 1-2 chunks ahead while GPU crunches 40 layers */
        if (ple_pf_cursor < n_tokens && ple_pf_cursor < pos + 2u * pf_batch) {
            uint32_t ahead_n = n_tokens - ple_pf_cursor;
            if (ahead_n > pf_batch) ahead_n = pf_batch;
            ple_cache_prefetch_range(e->ple, seq_tokens, ple_pf_cursor, ahead_n);
            ple_pf_cursor += ahead_n;
        }

        if (e->dflash && pos + chunk > df_inj_from) {
            uint32_t dt0 = (pos < df_inj_from) ? (df_inj_from - pos) : 0u;
            e->df_tap_t0 = dt0;
            e->df_tap_n  = chunk - dt0;
        } else {
            e->df_tap_t0 = 0u;
            e->df_tap_n  = 0u;
        }

        e->pf_cb_base  = pos - start_pos;
        e->pf_cb_total = pf_total;
        e->pf_cb_t0    = t0;
        q4e_forward_trunk_batch(e, seq_tokens, pos, chunk, e->pending_rep, 1u,
                            e->pending_rep_idx, 0u, 0u,
                            is_last, true, lm_mode, stats ? &stats->t_ple_ms : NULL);
        e->pf_cb_total = 0u;
        e->pending_rep = 0;
        e->pending_rep_idx = 0;
        if (e->dflash && e->df_tap_n > 0u) {
            dflash2_inject(e->dflash, pos + e->df_tap_t0, e->df_tap_n);
            e->df_tap_n = 0u;
            if (hit_ckpt || is_last) hsa_rt_sync(&e->hsa);
        }
        if (hit_ckpt) {
            /* Save trunk hidden state of (ckpt_at - 1) BEFORE q4e_forward_mtp_kv_fill reuses buf_res_hc */
            memcpy(e->buf_mtp_h, e->buf_res_hc + (size_t)(chunk - 1u) * 8192u, 8192u * sizeof(float));
            if (!e->dflash && chunk > 1u) {
                q4e_forward_mtp_kv_fill(e, seq_tokens + pos + 1u, e->buf_res_hc, pos, chunk - 1u);
            }
            e->cur_pos = ckpt_at;
            e->mtp_pos = ckpt_at - 1u;
            qwen4_save_checkpoint(e);
            /* Bridge blk.40 slot (ckpt_at - 1) for the trailing generation-prompt tokens */
            if (!e->dflash) q4e_forward_mtp_kv_fill(e, seq_tokens + ckpt_at, e->buf_mtp_h, ckpt_at - 1u, 1u);
        } else if (!e->dflash) {
            /* Keep blk.40 MTP KV cache 100% populated over the prompt (~0.1 ms/chunk) */
            uint32_t n_fill = is_last ? (chunk > 0 ? chunk - 1u : 0u) : chunk;
            if (n_fill > 0) {
                q4e_forward_mtp_kv_fill(e, seq_tokens + pos + 1u, e->buf_res_hc, pos, n_fill);
            }
        }
        (void)last_chunk;
        last_chunk = chunk;
        pos += chunk;
        uint32_t pf_done = pos - start_pos;
        if (e->prefill_cb) {
            e->prefill_cb(pf_done, pf_total, (q4e_now_s() - t0) * 1e3, e->prefill_cb_ud);
        }
    }
    e->cur_pos = n_tokens;
    e->mtp_pos = (n_tokens > 0) ? (n_tokens - 1u) : 0u;
    e->n_hist_imgs = e->n_cur_imgs;
    for (int k = 0; k < e->n_cur_imgs; k++) {
        e->hist_imgs[k] = e->cur_imgs[k];
        e->hist_imgs[k].embd = NULL;
    }

    int32_t first_tok = q4e_sample_from_token_output(e, 0u, lm_mode, scfg, NULL);
    /* Save last token's trunk hidden state into buf_mtp_h for immediate MTP drafting */
    memcpy(e->buf_mtp_h, e->buf_h_nextn, 8192u * sizeof(float));

    if (stats) {
        stats->t_prefill_ms  = (q4e_now_s() - t0) * 1e3;
        stats->n_prefill_tok = (int)(n_tokens - start_pos);
    }
    return first_tok;
}

static bool is_stop_tok(int32_t tok, const int32_t *stops, int n_stops) {
    for (int i = 0; i < n_stops; i++) if (tok == stops[i]) return true;
    return false;
}

int qwen4_generate(qwen4_engine *e,
                   int32_t *seq_tokens, uint32_t cur_len, int32_t first_tok,
                   int max_tokens, int n_draft, q4_lm_mode lm_mode,
                   const int32_t *stop_ids, int n_stop_ids,
                   q4_sampler_cfg *scfg, q4_token_cb cb, void *cb_ud,
                   q4_gen_stats *stats)
{
    double t0 = q4e_now_s();
    if (n_draft > Q4_MAX_DRAFT) n_draft = Q4_MAX_DRAFT;
    if (n_draft < 0) n_draft = 0;
    if (!e->dflash && !e->layers[40].nextn_eh_proj) n_draft = 0;
    /* Defense-in-depth: cur_len must be within the engine's allocated history */
    if (cur_len >= e->max_ctx) {
        fprintf(stderr, "[qwen4] FATAL: generate cur_len=%u >= max_ctx=%u\n", cur_len, e->max_ctx);
        return 0;
    }

    uint32_t gen_start = cur_len;
    int emitted = 0;
    int32_t cur_tok = first_tok;

    int     think_budget  = e->think_budget;
    int32_t think_end_tok = e->think_end_tok;
    bool    think_only_pen = e->think_only_penalty;
    e->think_budget = 0; /* single-request latch */
    e->think_only_penalty = false;
    bool    in_think      = (think_budget > 0 && think_end_tok > 0);
    int     think_toks    = 0;

    /* Emit first_tok (already sampled from prefill) */
    if (is_stop_tok(cur_tok, stop_ids, n_stop_ids)) return 0;
    if (in_think) {
        if (cur_tok == think_end_tok) in_think = false;
        else think_toks++;
    }
    if (cb && cb(cur_tok, cb_ud)) return 0;
    emitted++;

    bool use_spec_sample = (scfg && scfg->temp > 0.0f);

    /* Maintain last committed trunk h_nextn in e->buf_mtp_h */
    float *save_mtp_h = (n_draft >= 2) ? malloc((size_t)Q4_MAX_DRAFT * 8192u * sizeof(float)) : NULL;
    float *win_h_buf  = (n_draft >= 2) ? malloc((size_t)Q4_MAX_BATCH * 8192u * sizeof(float)) : NULL;
    int tree_k2_cfg = 0;
    const char *env_k2 = getenv("Q4_TREE_K2");
    if (env_k2) tree_k2_cfg = atoi(env_k2);
    if (getenv("Q4_NO_TREE") != NULL || use_spec_sample || e->dflash != NULL) tree_k2_cfg = 0;
    float tree_pmin = 0.08f; /* fork only when survival-weighted alt-hit prob >= tree_pmin */
    const char *env_pm = getenv("Q4_TREE_PMIN");
    if (env_pm) tree_pmin = (float)atof(env_pm);
    float tree_early = 0.0f; /* optional: early-stop linear K1 when cumulative reach < tree_early */
    const char *env_early = getenv("Q4_TREE_EARLY");
    if (env_early) tree_early = (float)atof(env_early);
    int   df_adapt = 0;
    const char *env_dfa = getenv("Q4_DF_ADAPT");
    if (env_dfa) df_adapt = atoi(env_dfa);
    int   df_k_cur = (n_draft > 7) ? 7 : n_draft;
    int   df_low_streak = 0;
    int   df_multiling = 0;

    while (emitted < max_tokens && cur_len + 1u + (uint32_t)n_draft < e->max_ctx) {
        if (n_draft == 0) {
            /* Single-token decode (no MTP) */
            seq_tokens[cur_len] = cur_tok;
            e->hist_tokens[cur_len] = cur_tok;
            double tv0 = q4e_now_s();
            q4e_forward_trunk_batch(e, seq_tokens, cur_len, 1u, e->pending_rep, 1u,
                                e->pending_rep_idx, 0u, 0u,
                                true, false, lm_mode, stats ? &stats->t_ple_ms : NULL);
            if (stats) { stats->t_verify_ms += (q4e_now_s() - tv0) * 1e3; stats->n_verify_steps++; }
            e->pending_rep = 0;
            e->pending_rep_idx = 0;
            cur_len++;
            e->cur_pos = cur_len;

            penalty_ctx pctx = { seq_tokens, gen_start, cur_len, in_think, think_only_pen };
            int32_t nxt = (in_think && think_toks >= think_budget)
                          ? think_end_tok
                          : q4e_sample_from_token_output(e, 0u, lm_mode, scfg, &pctx);
            if (in_think) {
                if (nxt == think_end_tok) in_think = false;
                else think_toks++;
            }
            if (is_stop_tok(nxt, stop_ids, n_stop_ids)) break;
            if (cb && cb(nxt, cb_ud)) break;
            seq_tokens[cur_len] = nxt;
            emitted++;
            cur_tok = nxt;
            continue;
        }

        /* ---------------- CONFIDENCE-ADAPTIVE 2-BRANCH MTP TREE / LOSSLESS SPEC CYCLE ---------------- */
        int K1 = n_draft;
        if (K1 > 7) K1 = 7;
        if (e->dflash && df_adapt && df_k_cur < K1) K1 = df_k_cur;
        if (emitted + K1 + 1 > max_tokens) K1 = max_tokens - emitted - 1;
        if (K1 < 1) K1 = 1;

        int32_t   draft_toks[Q4_MAX_DRAFT];
        int32_t   alt_top2[Q4_MAX_DRAFT];
        float     margins[Q4_MAX_DRAFT];
        cand_dist draft_dists[Q4_MAX_DRAFT];
        seq_tokens[cur_len] = cur_tok;

        /* Async prefetch PLE for anchor token immediately */
        if (!stats || stats->use_ple_prefetch) {
            ple_cache_prefetch_async(e->ple, cur_tok,
                cur_len >= 1 ? seq_tokens[cur_len - 1] : -1,
                cur_len >= 2 ? seq_tokens[cur_len - 2] : -1);
        }

        /* 1. Generate up to K1 main draft tokens + draft distributions + confidence margins */
        double td0 = q4e_now_s();
        uint32_t mtp_p = e->mtp_pos;
        int32_t prev_d = cur_tok;
        float reach = 1.0f;
        int actual_K1 = 0;
        bool d_in_think = in_think;
        int  df_n_pos = K1;
        float df_p1[8] = {0}, df_p2[8] = {0};
        bool df_think_at[8] = {false};
        cand_dist alt_dists[4];
        memset(alt_dists, 0, sizeof(alt_dists));
        if (e->dflash) {
            /* ---- SAGITTARIUS-A DFLASH2 PARALLEL BLOCK DRAFTING (7 tokens in ONE ~2.3ms pass) ---- */
            float anchor_embd[2048];
            q4e_load_single_tok_embd(e, cur_tok, anchor_embd);
            dflash2_forward_block(e->dflash, anchor_embd, e->df_mask_embd, cur_len, (uint32_t)K1,
                                  e->buf_cur, e->buf_xq8_8k);

            /* Run target 2-stage LM head on all K1 draft positions in one batched GPU pass */
            uint32_t nv = e->hdr.n_vocab;
            uint32_t B_lm = (uint32_t)K1;
            uint32_t n_wg = (nv + 255u) >> 8;
            uint32_t M    = 4096u + (n_wg - 16u) * 8u;
            float    *pv  = e->buf_logits;
            uint32_t *pid = (uint32_t *)(e->buf_logits + 16u * 16384u);
            if (e->output_q2lm) {
                struct __attribute__((packed)) { void *W; void *X; void *v; void *id; uint32_t N; uint32_t B; } at = {
                    e->output_q2lm, e->buf_xq8_8k, pv, pid, nv, B_lm
                };
                hsa_rt_dispatch(&e->hsa, e->K.lm_head_q2lm_top, n_wg * 256u, 1, 1, 256, 1, 1, 0, &at, sizeof(at), true);
                struct __attribute__((packed)) { void *v; void *id; void *ci; void *hc; uint32_t M; uint32_t B; uint32_t tc; } as = {
                    pv, pid, e->buf_cand_ids, e->buf_hist_cnt, M, B_lm, 24u
                };
                hsa_rt_dispatch(&e->hsa, e->K.lm_select_top_pairs, 256u, B_lm, 1, 256, 1, 1, 0, &as, sizeof(as), true);
            } else {
                /* Multilingual-safe 98K+512 draft Q1F screener (31.6 MB -> 0.35 ms, 100% lossless via 248K trunk verify) */
                uint32_t df_nwg = n_wg, df_sr0 = 0u;
                if (df_multiling == 0 && nv >= 248320u && !getenv("Q4_DF_FULL_VOCAB")) {
                    df_nwg = 384u + 2u; /* 98,304 English/code/symbols + 512 specials [247808..248319] */
                    df_sr0 = 247808u;
                }
                uint32_t df_M = 4096u + (df_nwg - 16u) * 8u;
                struct __attribute__((packed)) { void *W; void *X; void *v; void *id; uint32_t N; uint32_t B; uint32_t nwg; uint32_t sr0; } at = {
                    e->output_q1f, e->buf_xq8_8k, pv, pid, nv, B_lm, df_nwg, df_sr0
                };
                hsa_rt_dispatch(&e->hsa, e->K.lm_head_q1f_top, df_nwg * 256u, 1, 1, 256, 1, 1, 0, &at, sizeof(at), true);
                struct __attribute__((packed)) { void *v; void *id; void *ci; void *hc; uint32_t M; uint32_t B; uint32_t tc; } as = {
                    pv, pid, e->buf_cand_ids, e->buf_hist_cnt, df_M, B_lm, 32u
                };
                hsa_rt_dispatch(&e->hsa, e->K.lm_select_top_pairs, 256u, B_lm, 1, 256, 1, 1, 0, &as, sizeof(as), true);
            }
            hsa_rt_sync(&e->hsa);
            q4e_cpu_score_lm_cands(e, e->buf_cur, B_lm);

            /* 5-microsecond CPU Bigram Selector Walk over top-16 candidates +
             * target-matched top_k/top_p nucleus truncation + cumulative survival cutoff
             * Records top-2 backup candidate + prob at every position for zero-GPU-cost tree forking */
            float df_pmin = 0.30f;
            const char *env_dfp = getenv("Q4_DF_PMIN");
            if (env_dfp) df_pmin = (float)atof(env_dfp);
            float df_reach_min = 0.32f;
            const char *env_dfr = getenv("Q4_DF_REACH");
            if (env_dfr) df_reach_min = (float)atof(env_dfr);
            float df_reach = 1.0f;
            int32_t pred = cur_tok;
            actual_K1 = 0;
            for (int k = 0; k < K1; k++) {
                uint32_t nc = e->buf_hist_cnt[(size_t)k * 66u + 64u];
                if (nc > Q4_MAX_CANDS) nc = Q4_MAX_CANDS;
                int32_t top_ids[DF2_TOP_K];
                float   top_sc[DF2_TOP_K];
                uint32_t nk = 0u;
                dflash2_selector_step(e->dflash, (uint32_t)k, pred,
                                      e->buf_cand_ids + (size_t)k * Q4_MAX_CANDS,
                                      e->buf_cand_exact + (size_t)k * Q4_MAX_CANDS,
                                      nc, top_ids, top_sc, &nk);
                penalty_ctx dpctx = { seq_tokens, gen_start, cur_len + 1u + (uint32_t)k, d_in_think, think_only_pen };
                penalty_ht dht;
                q4e_penalty_ht_build(&dht, scfg, &dpctx);
                if (dht.active) {
                    for (uint32_t j = 0; j < nk; j++) top_sc[j] = penalty_ht_apply(&dht, top_ids[j], top_sc[j]);
                }

                /* Sort top-nk candidates descending so top_k/top_p truncation matches target q4e_build_cand_dist */
                for (uint32_t i = 1u; i < nk; i++) {
                    int32_t tid = top_ids[i];
                    float   tsc = top_sc[i];
                    uint32_t j = i;
                    while (j > 0u && top_sc[j - 1u] < tsc) {
                        top_ids[j] = top_ids[j - 1u];
                        top_sc[j]  = top_sc[j - 1u];
                        j--;
                    }
                    top_ids[j] = tid;
                    top_sc[j]  = tsc;
                }

                float max_sc = (nk > 0u) ? top_sc[0] : 0.0f;
                int32_t best_id = (nk > 0u) ? top_ids[0] : 0;

                /* Calibrated softmax confidence at argmax + #2 runner-up prob + cumulative survival check */
                float p_top = 1.0f, p_sec = 0.0f;
                if (nk > 1u) {
                    float csum = 0.0f;
                    for (uint32_t j = 0; j < nk; j++) csum += expf(top_sc[j] - max_sc);
                    float inv_c = (csum > 0.0f) ? (1.0f / csum) : 1.0f;
                    p_top = inv_c;
                    p_sec = expf(top_sc[1] - max_sc) * inv_c;
                }
                if (k >= 1) {
                    if ((df_pmin > 0.0f && p_top < df_pmin) ||
                        (df_reach_min > 0.0f && df_reach * p_top < df_reach_min)) {
                        break;
                    }
                }

                int32_t d = best_id;
                int32_t d2 = (nk > 1u) ? top_ids[1] : best_id;
                float p_step = p_top;
                float p2_val = p_sec;
                if (use_spec_sample && nk > 0u) {
                    uint32_t kn = nk;
                    if (scfg->top_k > 0 && (uint32_t)scfg->top_k < kn) kn = (uint32_t)scfg->top_k;
                    float inv_t = 1.0f / scfg->temp, sum = 0.0f;
                    float probs[DF2_TOP_K];
                    for (uint32_t j = 0; j < kn; j++) {
                        probs[j] = expf((top_sc[j] - max_sc) * inv_t);
                        sum += probs[j];
                    }
                    float inv_s = (sum > 0.0f) ? (1.0f / sum) : 1.0f;
                    float top_p = (scfg->top_p > 0.0f && scfg->top_p < 1.0f) ? scfg->top_p : 1.0f;
                    float cum = 0.0f;
                    uint32_t cut = kn;
                    for (uint32_t j = 0; j < kn; j++) {
                        probs[j] *= inv_s;
                        cum += probs[j];
                        if (cum >= top_p) { cut = j + 1u; break; }
                    }
                    float inv_c = (cum > 0.0f) ? (1.0f / cum) : 1.0f;
                    cand_dist dd;
                    dd.n = (int)cut;
                    for (uint32_t j = 0; j < cut; j++) {
                        dd.id[j] = top_ids[j];
                        dd.p[j]  = probs[j] * inv_c;
                    }
                    d = q4e_sample_from_dist(&dd, &scfg->rng_state);
                    draft_dists[k] = dd;
                    d2 = d; p2_val = 0.0f;
                    for (uint32_t j = 0; j < cut; j++) {
                        if (dd.id[j] == d) {
                            if (dd.p[j] < p_step) p_step = dd.p[j];
                        } else if (dd.p[j] > p2_val) {
                            d2 = dd.id[j];
                            p2_val = dd.p[j];
                        }
                    }
                } else if (nk > 0u) {
                    draft_dists[k].id[0] = d; draft_dists[k].p[0] = 1.0f; draft_dists[k].n = 1;
                }
                df_think_at[k] = d_in_think;
                df_p1[k]       = p_step;
                df_p2[k]       = p2_val;
                df_reach      *= p_step;
                if (d_in_think && d == think_end_tok) d_in_think = false;
                draft_toks[k] = d;
                alt_top2[k]   = d2;
                margins[k]    = 10.0f;
                seq_tokens[cur_len + 1u + (uint32_t)k] = d;
                if (!stats || stats->use_ple_prefetch) {
                    uint32_t dp = cur_len + 1u + (uint32_t)k;
                    ple_cache_prefetch_async(e->ple, d, seq_tokens[dp - 1], dp >= 2 ? seq_tokens[dp - 2] : -1);
                }
                pred = d;
                actual_K1 = k + 1;
            }
            if (actual_K1 < 1) actual_K1 = 1;
        } else {
            for (int k = 0; k < K1; k++) {
                int32_t t2 = 0; float mg = 100.0f;
                bool keep_h = (k + 1 < K1) || (tree_k2_cfg > 0 && save_mtp_h != NULL);
                penalty_ctx dpctx = { seq_tokens, gen_start, cur_len + 1u + (uint32_t)k, d_in_think, think_only_pen };
                int32_t d = q4e_forward_mtp_draft_step(e, prev_d, e->buf_mtp_h, mtp_p + (uint32_t)k, keep_h,
                                                   scfg, &dpctx, &draft_dists[k], &t2, &mg);
                if (d_in_think && d == think_end_tok) d_in_think = false;
                draft_toks[k] = d;
                alt_top2[k]   = t2;
                margins[k]    = mg;
                if (save_mtp_h && keep_h) memcpy(save_mtp_h + (size_t)k * 8192u, e->buf_mtp_h, 8192u * sizeof(float));
                seq_tokens[cur_len + 1u + (uint32_t)k] = d;
                if (!stats || stats->use_ple_prefetch) {
                    uint32_t dp = cur_len + 1u + (uint32_t)k;
                    ple_cache_prefetch_async(e->ple, d, seq_tokens[dp - 1], dp >= 2 ? seq_tokens[dp - 2] : -1);
                }
                prev_d = d;
                actual_K1 = k + 1;
                float p1 = 1.0f / (1.0f + expf(-mg));
                reach *= p1;
                if (tree_early > 0.0f && actual_K1 >= 2 && reach < tree_early) break;
            }
        }
        K1 = actual_K1;
        if (stats) stats->n_draft_gen += K1;

        /* 1b. Zero-Extra-GPU-Pass DFlash2 Speculative Tree Fork (BOTH greedy T=0 AND lossless T>0)
         *     Uses the ALREADY-COMPUTED DFlash2 LM-head candidates + 5us CPU bigram selector walk */
        uint32_t k_split = 0u, branch_split = 0u;
        int K2 = 0;
        int32_t alt_toks[4] = {0};
        if (e->dflash && K1 >= 1 && cur_len + 1u + (uint32_t)K1 + 1u < e->max_ctx) {
            int df_tree_cfg = 2;
            const char *env_dft = getenv("Q4_DF_TREE");
            if (env_dft) df_tree_cfg = atoi(env_dft);
            /* Smart B<=4-respecting tree gating: never spill 10K GQA8 B=4->5 on low-EV T>0 steps */
            float df_tree_pmin = use_spec_sample ? ((K1 <= 2) ? 0.14f : 0.34f) : 0.14f;
            const char *env_dfp2 = getenv("Q4_DF_TREE_PMIN");
            if (env_dfp2) df_tree_pmin = (float)atof(env_dfp2);
            int max_b = (use_spec_sample && K1 <= 2) ? 4 : 8;
            int max_k2 = max_b - (1 + K1);
            if (use_spec_sample && K1 >= 3 && max_k2 < 1) max_k2 = (1 + K1 < 8) ? 1 : 0;
            if (max_k2 > df_tree_cfg) max_k2 = df_tree_cfg;
            if (max_k2 > 3) max_k2 = 3;
            if ((uint32_t)(cur_len + 1u + (uint32_t)K1 + (uint32_t)max_k2) >= e->max_ctx) {
                max_k2 = (int)(e->max_ctx - cur_len - 2u - (uint32_t)K1);
            }
            if (df_tree_cfg > 0 && max_k2 >= 1) {
                int best_k = -1;
                float best_ev = df_tree_pmin;
                float r_cur = 1.0f;
                for (int k = 0; k < K1; k++) {
                    float ev = r_cur * df_p2[k];
                    if (alt_top2[k] != draft_toks[k] && ev >= best_ev) {
                        best_ev = ev;
                        best_k  = k;
                    }
                    r_cur *= df_p1[k];
                }
                if (best_k >= 0) {
                    int lim_k2 = max_tokens - emitted - (best_k + 1);
                    if (lim_k2 > max_k2) lim_k2 = max_k2;
                    if (lim_k2 > df_n_pos - best_k) lim_k2 = df_n_pos - best_k;
                    if (lim_k2 >= 1) {
                        k_split = (uint32_t)best_k;
                        branch_split = (uint32_t)(K1 + 1);
                        alt_toks[0] = alt_top2[best_k];
                        seq_tokens[cur_len + branch_split] = alt_toks[0];
                        if (!stats || stats->use_ple_prefetch) {
                            int32_t p1 = seq_tokens[cur_len + k_split];
                            int32_t p2 = (cur_len + k_split >= 1u) ? seq_tokens[cur_len + k_split - 1u] : -1;
                            ple_cache_prefetch_async(e->ple, alt_toks[0], p1, p2);
                        }
                        K2 = 1;
                        bool a_in_think = df_think_at[best_k];
                        if (a_in_think && alt_toks[0] == think_end_tok) a_in_think = false;
                        int32_t apred = alt_toks[0];
                        for (int a = 1; a < lim_k2; a++) {
                            int pos_k = best_k + a;
                            uint32_t nc = e->buf_hist_cnt[(size_t)pos_k * 66u + 64u];
                            if (nc > Q4_MAX_CANDS) nc = Q4_MAX_CANDS;
                            int32_t top_ids[DF2_TOP_K];
                            float   top_sc[DF2_TOP_K];
                            uint32_t nk = 0u;
                            dflash2_selector_step(e->dflash, (uint32_t)pos_k, apred,
                                                  e->buf_cand_ids + (size_t)pos_k * Q4_MAX_CANDS,
                                                  e->buf_cand_exact + (size_t)pos_k * Q4_MAX_CANDS,
                                                  nc, top_ids, top_sc, &nk);
                            penalty_ctx apctx = { seq_tokens, gen_start, cur_len + 1u + (uint32_t)best_k, a_in_think, think_only_pen };
                            penalty_ht aht;
                            q4e_penalty_ht_build(&aht, scfg, &apctx);
                            if (aht.active) {
                                for (uint32_t j = 0; j < nk; j++) top_sc[j] = penalty_ht_apply(&aht, top_ids[j], top_sc[j]);
                            }
                            for (uint32_t i = 1u; i < nk; i++) {
                                int32_t tid = top_ids[i]; float tsc = top_sc[i]; uint32_t j = i;
                                while (j > 0u && top_sc[j - 1u] < tsc) { top_ids[j] = top_ids[j - 1u]; top_sc[j] = top_sc[j - 1u]; j--; }
                                top_ids[j] = tid; top_sc[j] = tsc;
                            }
                            float max_sc = (nk > 0u) ? top_sc[0] : 0.0f;
                            float p_top = 1.0f;
                            if (nk > 1u) {
                                float csum = 0.0f;
                                for (uint32_t j = 0; j < nk; j++) csum += expf(top_sc[j] - max_sc);
                                p_top = (csum > 0.0f) ? (1.0f / csum) : 1.0f;
                            }
                            if (p_top < 0.28f) break;
                            int32_t da = (nk > 0u) ? top_ids[0] : 0;
                            if (use_spec_sample && nk > 0u) {
                                uint32_t kn = nk;
                                if (scfg->top_k > 0 && (uint32_t)scfg->top_k < kn) kn = (uint32_t)scfg->top_k;
                                float inv_t = 1.0f / scfg->temp, sum = 0.0f, probs[DF2_TOP_K];
                                for (uint32_t j = 0; j < kn; j++) { probs[j] = expf((top_sc[j] - max_sc) * inv_t); sum += probs[j]; }
                                float inv_s = (sum > 0.0f) ? (1.0f / sum) : 1.0f;
                                float top_p = (scfg->top_p > 0.0f && scfg->top_p < 1.0f) ? scfg->top_p : 1.0f;
                                float cum = 0.0f; uint32_t cut = kn;
                                for (uint32_t j = 0; j < kn; j++) { probs[j] *= inv_s; cum += probs[j]; if (cum >= top_p) { cut = j + 1u; break; } }
                                float inv_c = (cum > 0.0f) ? (1.0f / cum) : 1.0f;
                                cand_dist dd; dd.n = (int)cut;
                                for (uint32_t j = 0; j < cut; j++) { dd.id[j] = top_ids[j]; dd.p[j] = probs[j] * inv_c; }
                                da = q4e_sample_from_dist(&dd, &scfg->rng_state);
                                alt_dists[a] = dd;
                            } else if (nk > 0u) {
                                alt_dists[a].id[0] = da; alt_dists[a].p[0] = 1.0f; alt_dists[a].n = 1;
                            }
                            if (a_in_think && da == think_end_tok) a_in_think = false;
                            alt_toks[a] = da;
                            seq_tokens[cur_len + branch_split + (uint32_t)a] = da;
                            if (!stats || stats->use_ple_prefetch) {
                                int32_t p1 = alt_toks[a - 1];
                                int32_t p2 = (a == 1) ? seq_tokens[cur_len + k_split] : alt_toks[a - 2];
                                ple_cache_prefetch_async(e->ple, da, p1, p2);
                            }
                            apred = da;
                            K2 = a + 1;
                        }
                        if (stats) stats->n_draft_gen += K2;
                    }
                }
            }
        } else if (tree_k2_cfg > 0 && save_mtp_h && K1 >= 1 && cur_len + 1u + (uint32_t)K1 + 1u < e->max_ctx) {
            int max_k2 = 8 - (1 + K1);
            if (max_k2 > tree_k2_cfg) max_k2 = tree_k2_cfg;
            if (max_k2 > 3) max_k2 = 3;
            if ((uint32_t)(cur_len + 1u + (uint32_t)K1 + (uint32_t)max_k2) >= e->max_ctx) {
                max_k2 = (int)(e->max_ctx - cur_len - 2u - (uint32_t)K1);
            }
            if (max_k2 >= 1) {
                int best_k = -1;
                float best_ev = tree_pmin;
                float r_cur = 1.0f;
                for (int k = 0; k < K1; k++) {
                    float p1 = 1.0f / (1.0f + expf(-margins[k]));
                    float ev = r_cur * (1.0f - p1);
                    if (alt_top2[k] != draft_toks[k] && ev > best_ev) {
                        best_ev = ev;
                        best_k  = k;
                    }
                    r_cur *= p1;
                }
                if (best_k >= 0) {
                    int lim_k2 = max_tokens - emitted - (best_k + 1);
                    if (lim_k2 > max_k2) lim_k2 = max_k2;
                    if (lim_k2 >= 1) {
                        k_split = (uint32_t)best_k;
                        branch_split = (uint32_t)(K1 + 1);
                        K2 = lim_k2;
                        alt_toks[0] = alt_top2[best_k];
                        seq_tokens[cur_len + branch_split] = alt_toks[0];
                        if (!stats || stats->use_ple_prefetch) {
                            int32_t p1 = seq_tokens[cur_len + k_split];
                            int32_t p2 = (cur_len + k_split >= 1u) ? seq_tokens[cur_len + k_split - 1u] : -1;
                            ple_cache_prefetch_async(e->ple, alt_toks[0], p1, p2);
                        }
                        /* Generate alt continuation tokens (a = 1..K2-1) from save_mtp_h[k_split] */
                        for (int a = 1; a < K2; a++) {
                            const float *hin = (a == 1) ? (save_mtp_h + (size_t)k_split * 8192u) : e->buf_mtp_h;
                            alt_toks[a] = q4e_forward_mtp_draft_step(
                                e, alt_toks[a - 1], hin,
                                mtp_p + k_split + (uint32_t)a, (a + 1 < K2), scfg, NULL, NULL, NULL, NULL);
                            seq_tokens[cur_len + branch_split + (uint32_t)a] = alt_toks[a];
                            if (!stats || stats->use_ple_prefetch) {
                                int32_t p1 = alt_toks[a - 1];
                                int32_t p2 = (a == 1) ? seq_tokens[cur_len + k_split] : alt_toks[a - 2];
                                ple_cache_prefetch_async(e->ple, alt_toks[a], p1, p2);
                            }
                            if (stats) stats->n_draft_gen += 1;
                        }
                    }
                }
            }
        }
        if (stats) stats->t_draft_ms += (q4e_now_s() - td0) * 1e3;

        /* 2. Single batched target verification of B = 1 + K1 + K2 tokens (<= 8 -> 1 LDS tile) */
        uint32_t B = (uint32_t)(1 + K1 + K2);
        if (e->dflash) { e->df_tap_t0 = 0u; e->df_tap_n = B; }
        double tv0 = q4e_now_s();
        q4e_forward_trunk_batch(e, seq_tokens, cur_len, B, e->pending_rep, 0u,
                            e->pending_rep_idx, k_split, branch_split,
                            true, false, lm_mode, stats ? &stats->t_ple_ms : NULL);
        e->df_tap_n = 0u;
        if (stats) { stats->t_verify_ms += (q4e_now_s() - tv0) * 1e3; stats->n_verify_steps++; }

        /* 3. Exact Verification (Leviathan/Chen Lossless Spec Sampling for temp>0; Exact Greedy/Tree for temp==0) */
        uint32_t acc_slots[16];
        uint32_t n_path = 0u;
        uint32_t alt_used = 0u;
        int32_t next_anchor = -1;
        bool stopped = false;

        int mtp_dbg = getenv("Q4_MTP_DBG") != NULL;
        for (int k = 0; k < K1; k++) {
            e->hist_tokens[cur_len + (uint32_t)k] = seq_tokens[cur_len + (uint32_t)k];
            acc_slots[k] = (uint32_t)k;
            n_path = (uint32_t)(k + 1);

            penalty_ctx vpctx = { seq_tokens, gen_start, cur_len + 1u + (uint32_t)k, in_think, think_only_pen };

            if (use_spec_sample) {
                cand_dist p_tgt;
                q4e_build_token_dist(e, (uint32_t)k, lm_mode, scfg, &vpctx, &p_tgt);
                int32_t d = draft_toks[k];
                float pt = dist_prob(&p_tgt, d);
                float pq = dist_prob(&draft_dists[k], d);
                float u  = rand_u01(&scfg->rng_state);
                bool accepted = (pt > 0.0f && (pt >= pq || u * pq <= pt));
                if (mtp_dbg) {
                    fprintf(stderr, "  [SPEC pos=%u k=%d] draft=%d pt=%.3f pq=%.3f %s\n",
                            cur_len + (uint32_t)k, k, d, pt, pq, accepted ? "ACC" : "REJ");
                }
                if (accepted) {
                    if (is_stop_tok(d, stop_ids, n_stop_ids)) { stopped = true; break; }
                    if (in_think) {
                        if (d == think_end_tok) in_think = false;
                        else think_toks++;
                    }
                    if (cb && cb(d, cb_ud)) { stopped = true; break; }
                    emitted++;
                    if (emitted >= max_tokens) { stopped = true; break; }
                    if (k + 1 == K1) {
                        e->hist_tokens[cur_len + (uint32_t)K1] = seq_tokens[cur_len + (uint32_t)K1];
                        acc_slots[K1] = (uint32_t)K1;
                        n_path = (uint32_t)(K1 + 1);
                        int32_t bonus_tok;
                        if (in_think && think_toks >= think_budget) {
                            bonus_tok = think_end_tok;
                            in_think = false;
                        } else {
                            penalty_ctx bpctx = { seq_tokens, gen_start, cur_len + 1u + (uint32_t)K1, in_think, think_only_pen };
                            cand_dist p_bonus;
                            q4e_build_token_dist(e, (uint32_t)K1, lm_mode, scfg, &bpctx, &p_bonus);
                            bonus_tok = q4e_sample_from_dist(&p_bonus, &scfg->rng_state);
                            if (in_think) {
                                if (bonus_tok == think_end_tok) in_think = false;
                                else think_toks++;
                            }
                        }
                        next_anchor = bonus_tok;
                        if (is_stop_tok(bonus_tok, stop_ids, n_stop_ids)) { stopped = true; }
                        else if (cb && cb(bonus_tok, cb_ud)) { stopped = true; }
                        else { emitted++; }
                    } else if (in_think && think_toks >= think_budget) {
                        /* Budget reached mid-spec batch: commit accepted token d at slot (k+1) and force </think> */
                        e->hist_tokens[cur_len + (uint32_t)(k + 1)] = seq_tokens[cur_len + (uint32_t)(k + 1)];
                        acc_slots[k + 1] = (uint32_t)(k + 1);
                        n_path = (uint32_t)(k + 2);
                        next_anchor = think_end_tok;
                        in_think = false;
                        if (cb && cb(think_end_tok, cb_ud)) { stopped = true; }
                        else { emitted++; }
                        break;
                    }
                } else {
                    int32_t corr_tok;
                    bool hit_budget = (in_think && think_toks >= think_budget);
                    if (hit_budget) {
                        corr_tok = think_end_tok;
                        in_think = false;
                    } else {
                        corr_tok = q4e_sample_residual_dist(&p_tgt, &draft_dists[k], &scfg->rng_state);
                        if (in_think) {
                            if (corr_tok == think_end_tok) in_think = false;
                            else think_toks++;
                        }
                    }
                    if (!hit_budget && branch_split > 0u && (uint32_t)k == k_split && corr_tok == alt_toks[0]) {
                        /* Stochastic alt-branch hit: corr_tok ~ exact residual r(x) landed on alt_toks[0] */
                        if (is_stop_tok(corr_tok, stop_ids, n_stop_ids)) { stopped = true; break; }
                        if (cb && cb(corr_tok, cb_ud)) { stopped = true; break; }
                        emitted++;
                        if (emitted >= max_tokens) { stopped = true; break; }

                        for (int a = 0; a < K2; a++) {
                            uint32_t t_alt = branch_split + (uint32_t)a;
                            uint32_t loff  = k_split + 1u + (uint32_t)a;
                            e->hist_tokens[cur_len + loff] = alt_toks[a];
                            seq_tokens[cur_len + loff]     = alt_toks[a];
                            acc_slots[loff] = t_alt;
                            n_path = loff + 1u;
                            alt_used = (uint32_t)(a + 1);

                            if (a + 1 < K2 && !(in_think && think_toks >= think_budget)) {
                                penalty_ctx apctx = { seq_tokens, gen_start, cur_len + loff + 1u, in_think, think_only_pen };
                                cand_dist p_alt;
                                q4e_build_token_dist(e, t_alt, lm_mode, scfg, &apctx, &p_alt);
                                int32_t da = alt_toks[a + 1];
                                float pta = dist_prob(&p_alt, da);
                                float pqa = dist_prob(&alt_dists[a + 1], da);
                                float ua  = rand_u01(&scfg->rng_state);
                                if (pta > 0.0f && (pta >= pqa || ua * pqa <= pta)) {
                                    if (is_stop_tok(da, stop_ids, n_stop_ids)) { stopped = true; break; }
                                    if (in_think) {
                                        if (da == think_end_tok) in_think = false;
                                        else think_toks++;
                                    }
                                    if (cb && cb(da, cb_ud)) { stopped = true; break; }
                                    emitted++;
                                    if (emitted >= max_tokens) { stopped = true; break; }
                                    continue;
                                } else {
                                    int32_t ca = q4e_sample_residual_dist(&p_alt, &alt_dists[a + 1], &scfg->rng_state);
                                    if (in_think) {
                                        if (ca == think_end_tok) in_think = false;
                                        else think_toks++;
                                    }
                                    next_anchor = ca;
                                    if (is_stop_tok(ca, stop_ids, n_stop_ids)) { stopped = true; }
                                    else if (cb && cb(ca, cb_ud)) { stopped = true; }
                                    else { emitted++; }
                                    break;
                                }
                            } else {
                                int32_t bonus_a;
                                if (in_think && think_toks >= think_budget) {
                                    bonus_a = think_end_tok;
                                    in_think = false;
                                } else {
                                    penalty_ctx apctx = { seq_tokens, gen_start, cur_len + loff + 1u, in_think, think_only_pen };
                                    cand_dist p_alt;
                                    q4e_build_token_dist(e, t_alt, lm_mode, scfg, &apctx, &p_alt);
                                    bonus_a = q4e_sample_from_dist(&p_alt, &scfg->rng_state);
                                    if (in_think) {
                                        if (bonus_a == think_end_tok) in_think = false;
                                        else think_toks++;
                                    }
                                }
                                next_anchor = bonus_a;
                                if (is_stop_tok(bonus_a, stop_ids, n_stop_ids)) { stopped = true; }
                                else if (cb && cb(bonus_a, cb_ud)) { stopped = true; }
                                else { emitted++; }
                                break;
                            }
                        }
                        break;
                    }
                    next_anchor = corr_tok;
                    if (is_stop_tok(corr_tok, stop_ids, n_stop_ids)) { stopped = true; }
                    else if (cb && cb(corr_tok, cb_ud)) { stopped = true; }
                    else { emitted++; }
                    break;
                }
                continue;
            }

            int32_t target_tok = (in_think && think_toks >= think_budget)
                                 ? think_end_tok
                                 : q4e_sample_from_token_output(e, (uint32_t)k, lm_mode, scfg, &vpctx);
            if (mtp_dbg) {
                fprintf(stderr, "  [MTP pos=%u k=%d mg=%.2f] draft=%d target=%d %s%s\n",
                        cur_len + (uint32_t)k, k, margins[k], draft_toks[k], target_tok,
                        (target_tok == draft_toks[k]) ? "ACC" :
                        (branch_split > 0u && (uint32_t)k == k_split && target_tok == alt_toks[0]) ? "ALT_ACC!" : "REJ",
                        (branch_split > 0u && (uint32_t)k == k_split) ? " [FORK]" : "");
            }

            if (target_tok == draft_toks[k]) {
                if (is_stop_tok(target_tok, stop_ids, n_stop_ids)) { stopped = true; break; }
                if (in_think) {
                    if (target_tok == think_end_tok) in_think = false;
                    else think_toks++;
                }
                if (cb && cb(target_tok, cb_ud)) { stopped = true; break; }
                emitted++;
                if (emitted >= max_tokens) { stopped = true; break; }
                if (k + 1 == K1) {
                    /* ALL K1 main drafts accepted Emit bonus token from position K1 */
                    e->hist_tokens[cur_len + (uint32_t)K1] = seq_tokens[cur_len + (uint32_t)K1];
                    acc_slots[K1] = (uint32_t)K1;
                    n_path = (uint32_t)(K1 + 1);
                    int32_t bonus_tok;
                    if (in_think && think_toks >= think_budget) {
                        bonus_tok = think_end_tok;
                        in_think = false;
                    } else {
                        penalty_ctx bpctx = { seq_tokens, gen_start, cur_len + 1u + (uint32_t)K1, in_think, think_only_pen };
                        bonus_tok = q4e_sample_from_token_output(e, (uint32_t)K1, lm_mode, scfg, &bpctx);
                        if (in_think) {
                            if (bonus_tok == think_end_tok) in_think = false;
                            else think_toks++;
                        }
                    }
                    next_anchor = bonus_tok;
                    if (is_stop_tok(bonus_tok, stop_ids, n_stop_ids)) { stopped = true; }
                    else if (cb && cb(bonus_tok, cb_ud)) { stopped = true; }
                    else { emitted++; }
                } else if (in_think && think_toks >= think_budget) {
                    e->hist_tokens[cur_len + (uint32_t)(k + 1)] = seq_tokens[cur_len + (uint32_t)(k + 1)];
                    acc_slots[k + 1] = (uint32_t)(k + 1);
                    n_path = (uint32_t)(k + 2);
                    next_anchor = think_end_tok;
                    in_think = false;
                    if (cb && cb(think_end_tok, cb_ud)) { stopped = true; }
                    else { emitted++; }
                    break;
                }
            } else if (branch_split > 0u && (uint32_t)k == k_split && target_tok == alt_toks[0]) {
                /* Alt-branch hit: Emit alt_toks[0] and continue verifying along alt branch */
                if (is_stop_tok(target_tok, stop_ids, n_stop_ids)) { stopped = true; break; }
                if (in_think) {
                    if (target_tok == think_end_tok) in_think = false;
                    else think_toks++;
                }
                if (cb && cb(target_tok, cb_ud)) { stopped = true; break; }
                emitted++;
                if (emitted >= max_tokens) { stopped = true; break; }

                for (int a = 0; a < K2; a++) {
                    uint32_t t_alt = branch_split + (uint32_t)a;
                    uint32_t loff  = k_split + 1u + (uint32_t)a;
                    e->hist_tokens[cur_len + loff] = alt_toks[a];
                    seq_tokens[cur_len + loff]     = alt_toks[a];
                    acc_slots[loff] = t_alt;
                    n_path = loff + 1u;
                    alt_used = (uint32_t)(a + 1);

                    penalty_ctx apctx = { seq_tokens, gen_start, cur_len + loff + 1u, in_think, think_only_pen };
                    int32_t t_tok = (in_think && think_toks >= think_budget)
                                    ? think_end_tok
                                    : q4e_sample_from_token_output(e, t_alt, lm_mode, scfg, &apctx);
                    if (mtp_dbg) {
                        fprintf(stderr, "    [ALT pos=%u a=%d] draft=%d target=%d %s\n",
                                cur_len + loff, a, (a + 1 < K2) ? alt_toks[a + 1] : -1, t_tok,
                                (a + 1 < K2 && t_tok == alt_toks[a + 1]) ? "ACC" :
                                (a + 1 == K2 ? "BONUS" : "REJ"));
                    }
                    if (a + 1 < K2 && t_tok == alt_toks[a + 1] && !(in_think && think_toks >= think_budget)) {
                        if (is_stop_tok(t_tok, stop_ids, n_stop_ids)) { stopped = true; break; }
                        if (in_think) {
                            if (t_tok == think_end_tok) in_think = false;
                            else think_toks++;
                        }
                        if (cb && cb(t_tok, cb_ud)) { stopped = true; break; }
                        emitted++;
                        if (emitted >= max_tokens) { stopped = true; break; }
                    } else {
                        if (in_think) {
                            if (t_tok == think_end_tok) in_think = false;
                            else think_toks++;
                        }
                        next_anchor = t_tok;
                        if (is_stop_tok(t_tok, stop_ids, n_stop_ids)) { stopped = true; }
                        else if (cb && cb(t_tok, cb_ud)) { stopped = true; }
                        else { emitted++; }
                        break;
                    }
                }
                break;
            } else {
                /* Rejected -> emit exact target correction token */
                if (in_think) {
                    if (target_tok == think_end_tok) in_think = false;
                    else think_toks++;
                }
                next_anchor = target_tok;
                if (is_stop_tok(target_tok, stop_ids, n_stop_ids)) { stopped = true; }
                else if (cb && cb(target_tok, cb_ud)) { stopped = true; }
                else { emitted++; }
                break;
            }
        }

        uint32_t adv   = n_path;
        uint32_t n_acc = (adv > 0u) ? (adv - 1u) : 0u;
        if (stats) stats->n_draft_acc += (int)n_acc;

        /* Trunk-acceptance-driven adaptive DFlash2 K_df (kmin..7) + multilingual vocab detector */
        if (e->dflash) {
            if (df_adapt) {
                int max_k = (n_draft > 7) ? 7 : n_draft;
                int min_k = (df_adapt >= 2 && df_adapt <= 6) ? df_adapt : 5;
                if (min_k > max_k) min_k = max_k;
                if (df_k_cur < max_k) {
                    if ((int)n_acc >= df_k_cur) { df_k_cur = max_k; df_low_streak = 0; }
                } else {
                    if (K1 <= min_k - 1 || (int)n_acc <= 2) {
                        df_low_streak++;
                        if (df_low_streak >= 2 || (K1 <= 2 && (int)n_acc <= 1)) {
                            df_k_cur = min_k;
                            df_low_streak = 0;
                        }
                    } else {
                        df_low_streak = 0;
                    }
                }
            }
            bool saw_ml = false;
            for (uint32_t i = 0; i < adv; i++) {
                int32_t tk = e->hist_tokens[cur_len + i];
                if (tk >= 98304 && tk < 247808) saw_ml = true;
            }
            if (next_anchor >= 98304 && next_anchor < 247808) saw_ml = true;
            if (saw_ml) df_multiling = 16;
            else if (df_multiling > 0) df_multiling--;
        }

        /* Compact KV caches + seq_tokens + pack rep_indices if alt branch won */
        uint32_t rep_idx = 0u;
        if (alt_used > 0u) {
            for (uint32_t a = 0; a < alt_used; a++) {
                seq_tokens[cur_len + k_split + 1u + a] = alt_toks[a];
            }
            for (uint32_t i = 0; i < adv; i++) {
                rep_idx |= ((acc_slots[i] & 15u) << (4u * i));
            }
            for (int a = 0; a < 10; a++) {
                if (e->kv_paged) {
                    struct __attribute__((packed)) {
                        void *pgs; void *ikr; uint32_t ai; uint32_t dst; uint32_t src; uint32_t nc;
                    } ck = { e->d_kv_pages, e->idx_k_raw[a], (uint32_t)a,
                             cur_len + k_split + 1u, cur_len + branch_split, alt_used };
                    hsa_rt_dispatch(&e->hsa, e->K.kv_compact_alt_paged, alt_used * 256u, 1, 1, 256, 1, 1, 0, &ck, sizeof(ck), false);
                } else {
                    struct __attribute__((packed)) {
                        void *kc; void *vc; void *ikr; uint32_t dst; uint32_t src; uint32_t nc;
                    } ck = { e->k_cache[a], e->v_cache[a], e->idx_k_raw[a],
                             cur_len + k_split + 1u, cur_len + branch_split, alt_used };
                    hsa_rt_dispatch(&e->hsa, e->K.kv_compact_alt, alt_used * 256u, 1, 1, 256, 1, 1, 0, &ck, sizeof(ck), false);
                }
            }
            hsa_rt_sync(&e->hsa);
        }

        /* Refresh DFlash2 SWA-2048 ring KV (or blk.40 MTP KV cache) for committed positions */
        if (e->dflash) {
            if (alt_used > 0u) {
                dflash2_inject_offset(e->dflash, 0u, cur_len, k_split + 1u);
                hsa_rt_sync(&e->hsa);
                dflash2_inject_offset(e->dflash, branch_split, cur_len + k_split + 1u, alt_used);
            } else if (adv > 0u) {
                dflash2_inject(e->dflash, cur_len, adv);
            }
        } else if (n_acc > 0u) {
            if (alt_used > 0u && win_h_buf) {
                for (uint32_t i = 0; i < n_acc; i++) {
                    memcpy(win_h_buf + (size_t)i * 8192u, e->buf_h_nextn + (size_t)acc_slots[i] * 8192u, 8192u * sizeof(float));
                }
                q4e_forward_mtp_kv_fill(e, seq_tokens + cur_len + 1u, win_h_buf, cur_len, n_acc);
            } else {
                q4e_forward_mtp_kv_fill(e, draft_toks, e->buf_h_nextn, cur_len, n_acc);
            }
        }
        cur_len += adv;
        e->cur_pos = cur_len;
        e->pending_rep = adv;
        e->pending_rep_idx = rep_idx;
        e->mtp_pos = cur_len - 1u;
        for (int a = 0; a < 10; a++) {
            uint32_t valid_blks = cur_len >> 2;
            if (e->pooled_blks[a] > valid_blks) e->pooled_blks[a] = valid_blks;
        }
        if (e->pooled_blks[10] > (e->mtp_pos >> 2)) e->pooled_blks[10] = e->mtp_pos >> 2;

        /* Seed next MTP cycle with exact trunk hidden state of the last accepted position */
        if (!e->dflash && e->layers[40].nextn_eh_proj) {
            memcpy(e->buf_mtp_h, e->buf_h_nextn + (size_t)acc_slots[n_acc] * 8192u, 8192u * sizeof(float));
        }

        if (next_anchor >= 0) seq_tokens[cur_len] = next_anchor;
        if (stopped || next_anchor < 0) break;
        cur_tok = next_anchor;
    }

    free(save_mtp_h);
    free(win_h_buf);

    if (stats) {
        stats->t_decode_ms  = (q4e_now_s() - t0) * 1e3;
        stats->n_decode_tok = emitted;
    }
    return emitted;
}
