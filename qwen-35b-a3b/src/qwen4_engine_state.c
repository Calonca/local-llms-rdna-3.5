/* Lazy paged 128K KV cache allocation, prefix checkpoints, multi-session RAM KV swap,
 * multimodal image spans, 1D/3D IMROPE tables, and prefix cache matching. */

#include "qwen4_engine_internal.h"

void q4e_ensure_kv_pages(qwen4_engine *e, uint32_t max_exclusive_pos) {
    if (!e->kv_paged) return;
    uint32_t need = (max_exclusive_pos + Q4_KV_PAGE_TOKENS - 1u) >> Q4_KV_PAGE_SHIFT;
    if (need == 0u) need = 1u;
    if (need > e->max_kv_pages) need = e->max_kv_pages;
    if (need <= e->n_kv_pages) return;

    hsa_rt_sync(&e->hsa);
    bool prefer_vram = (e->hsa.drm != NULL);
    for (uint32_t pg = e->n_kv_pages; pg < need; pg++) {
        void *p = hsa_rt_alloc_device(&e->hsa, Q4_KV_PAGE_BYTES, prefer_vram);
        if (!p) {
            fprintf(stderr, "[qwen4-fast] FATAL: failed allocating KV page %u (%.2f MiB)\n",
                    pg, Q4_KV_PAGE_BYTES / (1024.0 * 1024.0));
            exit(1);
        }
        e->kv_pages[pg] = (uint8_t *)p;
        e->d_kv_pages[pg] = (uint64_t)(uintptr_t)p;
    }
    e->n_kv_pages = need;
    e->hsa.need_sys_acq = true;
}

void qwen4_reset_state(qwen4_engine *e) {
    hsa_rt_sync(&e->hsa);
    size_t ssm_layer_bytes = 32ULL * 128 * 128 * (e->ssm_fp16 ? sizeof(uint16_t) : sizeof(float));
    for (int r = 0; r < 30; r++) {
        memset(e->ssm_state[r], 0, ssm_layer_bytes);
        memset(e->conv_state[r], 0, 3 * 8192 * sizeof(float));
        memset(e->conv_pend[r], 0, 16 * 8192 * sizeof(float));
        memset(e->ssm_pend_k[r], 0, 16 * 32 * 128 * sizeof(float));
        memset(e->ssm_pend_v[r], 0, 16 * 32 * 128 * sizeof(float));
        memset(e->ssm_pend_gb[r], 0, 16 * 32 * 2 * sizeof(float));
    }
    memset(e->ple_conv_st, 0, 9 * 8192 * sizeof(float));
    memset(e->ple_conv_pend, 0, Q4_MIX_TILE * 8192 * sizeof(float));
    memset(e->buf_exp_cnt, 0, 256 * sizeof(uint32_t));
    memset(e->buf_mtp_h, 0, 8192 * sizeof(float));
    memset(e->pooled_blks, 0, sizeof(e->pooled_blks));
    /* Reclaim excess lazy KV pages above warm pool back to OS RAM / VRAM on fresh conversation */
    if (e->kv_paged && e->n_kv_pages > Q4_KV_KEEP_WARM) {
        for (uint32_t pg = Q4_KV_KEEP_WARM; pg < e->n_kv_pages; pg++) {
            hsa_rt_free(&e->hsa, e->kv_pages[pg]);
            e->kv_pages[pg] = NULL;
            e->d_kv_pages[pg] = 0ULL;
        }
        e->n_kv_pages = Q4_KV_KEEP_WARM;
        e->hsa.need_sys_acq = true;
    }
    e->cur_pos = 0;
    e->mtp_pos = 0;
    e->pending_rep = 0;
    e->pending_rep_idx = 0;
    e->n_hist_imgs = 0;
    for (int i = 0; i < Q4_MAX_CKPTS; i++) e->ckpts[i].pos = 0;
    e->ckpt_next = 0;
    e->ckpt_target_pos = 0;
    if (e->dflash) dflash2_reset(e->dflash);
    e->hsa.need_sys_acq = true;
}

void qwen4_set_ckpt_pos(qwen4_engine *e, uint32_t pos) {
    if (e) e->ckpt_target_pos = pos;
}

void qwen4_set_think_budget(qwen4_engine *e, int max_think_tokens, int32_t think_end_tok) {
    if (!e) return;
    e->think_budget  = max_think_tokens;
    e->think_end_tok = think_end_tok;
}

void qwen4_set_think_only_penalty(qwen4_engine *e, bool enable) {
    if (!e) return;
    e->think_only_penalty = enable;
}

void qwen4_save_checkpoint(qwen4_engine *e) {
    /* Only save when there are no uncommitted pending replay tokens */
    if (e->pending_rep > 0 || e->cur_pos == 0) return;
    int slot = -1;
    for (int i = 0; i < Q4_MAX_CKPTS; i++) {
        if (e->ckpts[i].pos == e->cur_pos) { slot = i; break; }
    }
    if (slot < 0) {
        slot = e->ckpt_next;
        e->ckpt_next = (e->ckpt_next + 1) % Q4_MAX_CKPTS;
    }
    size_t ssm_layer_bytes = 32ULL * 128 * 128 * (e->ssm_fp16 ? sizeof(uint16_t) : sizeof(float));
    if (!e->ckpts[slot].ssm_all) {
        e->ckpts[slot].tokens       = malloc((size_t)e->max_ctx * sizeof(int32_t));
        e->ckpts[slot].ssm_all      = malloc(30ULL * ssm_layer_bytes);
        e->ckpts[slot].conv_all     = malloc(30ULL * 3 * 8192 * sizeof(float));
        e->ckpts[slot].ple_conv     = malloc(9ULL * 8192 * sizeof(float));
        e->ckpts[slot].idx_raw_tail = malloc(11ULL * 4u * 128u * sizeof(uint16_t));
        if (!e->ckpts[slot].tokens || !e->ckpts[slot].ssm_all || !e->ckpts[slot].conv_all ||
            !e->ckpts[slot].ple_conv || !e->ckpts[slot].idx_raw_tail) {
            free(e->ckpts[slot].tokens);       e->ckpts[slot].tokens = NULL;
            free(e->ckpts[slot].ssm_all);      e->ckpts[slot].ssm_all = NULL;
            free(e->ckpts[slot].conv_all);     e->ckpts[slot].conv_all = NULL;
            free(e->ckpts[slot].ple_conv);     e->ckpts[slot].ple_conv = NULL;
            free(e->ckpts[slot].idx_raw_tail); e->ckpts[slot].idx_raw_tail = NULL;
            e->ckpts[slot].pos = 0;
            return;
        }
    }
    hsa_rt_sync(&e->hsa);
    e->ckpts[slot].pos = e->cur_pos;
    memcpy(e->ckpts[slot].tokens, e->hist_tokens, e->cur_pos * sizeof(int32_t));
    for (int r = 0; r < 30; r++) {
        memcpy((uint8_t *)e->ckpts[slot].ssm_all + (size_t)r * ssm_layer_bytes, e->ssm_state[r], ssm_layer_bytes);
        memcpy(e->ckpts[slot].conv_all + (size_t)r * 3 * 8192, e->conv_state[r], 3 * 8192 * sizeof(float));
    }
    memcpy(e->ckpts[slot].ple_conv, e->ple_conv_st, 9 * 8192 * sizeof(float));
    memcpy(e->ckpts[slot].mtp_h, e->buf_mtp_h, 8192 * sizeof(float));
    if (e->kv_paged && e->ckpts[slot].idx_raw_tail) {
        for (int a = 0; a < 11; a++) {
            uint32_t p = (a < 10) ? e->ckpts[slot].pos : (e->ckpts[slot].pos > 0 ? e->ckpts[slot].pos - 1u : 0u);
            uint32_t r0 = (p & ~3u) & (Q4_IDX_RAW_RING - 1u);
            memcpy(e->ckpts[slot].idx_raw_tail + (size_t)a * 4u * 128u,
                   e->idx_k_raw[a] + (size_t)r0 * 128u, 4u * 128u * sizeof(uint16_t));
        }
    }
    if (e->dflash) {
        size_t dfb = dflash2_kv_bytes(e->dflash);
        if (!e->ckpts[slot].df_kv && dfb > 0u) e->ckpts[slot].df_kv = malloc(dfb);
        if (e->ckpts[slot].df_kv) dflash2_save_kv(e->dflash, e->ckpts[slot].df_kv, &e->ckpts[slot].df_ctx_len);
    }
}

static void swap_slot_free(struct kv_swap_slot *s) {
    if (!s) return;
    free(s->tokens);
    free(s->kv_data);
    free(s->ssm_all);
    free(s->conv_all);
    free(s->ple_conv);
    free(s->idx_raw_tail);
    free(s->conv_pend_all);
    free(s->ssm_pk_all);
    free(s->ssm_pv_all);
    free(s->ssm_pgb_all);
    free(s->ple_pend);
    free(s->df_kv);
    for (int c = 0; c < Q4_MAX_CKPTS; c++) {
        free(s->ckpts[c].ssm_all);
        free(s->ckpts[c].conv_all);
        free(s->ckpts[c].ple_conv);
        free(s->ckpts[c].idx_tail);
        free(s->ckpts[c].df_kv);
    }
    memset(s, 0, sizeof(*s));
}

static size_t swap_total_bytes(const qwen4_engine *e) {
    size_t tot = 0;
    for (int i = 0; i < Q4_MAX_SWAPS; i++) tot += e->swaps[i].total_bytes;
    return tot;
}

static int swap_find_lru_occupied(const qwen4_engine *e) {
    int best = -1;
    uint64_t best_seq = UINT64_MAX;
    for (int i = 0; i < Q4_MAX_SWAPS; i++) {
        if (e->swaps[i].pos > 0 && e->swaps[i].last_used_seq < best_seq) {
            best_seq = e->swaps[i].last_used_seq;
            best = i;
        }
    }
    return best;
}

static bool swap_save_current(qwen4_engine *e, int preferred_slot) {
    if (!e->kv_paged || e->cur_pos < 256u) return false;

    size_t max_swap_mb = 1536ULL;
    const char *env_sm = getenv("Q4_SWAP_MAX_MB");
    if (env_sm) {
        int v = atoi(env_sm);
        if (v <= 0) return false;
        max_swap_mb = (size_t)v;
    }
    size_t max_swap_bytes = max_swap_mb << 20;

    uint32_t n_pages = (e->cur_pos + Q4_KV_PAGE_TOKENS - 1u) >> Q4_KV_PAGE_SHIFT;
    if (n_pages == 0u || n_pages > e->n_kv_pages) return false;

    size_t ssm_layer_bytes = 32ULL * 128 * 128 * (e->ssm_fp16 ? sizeof(uint16_t) : sizeof(float));
    uint32_t pend_slots = 0u;
    if (e->pending_rep > 0u) {
        uint32_t max_rs = 0u;
        for (uint32_t r = 0; r < e->pending_rep; r++) {
            uint32_t rs = (e->pending_rep_idx != 0u) ? ((e->pending_rep_idx >> (4u * r)) & 15u) : r;
            if (rs > max_rs) max_rs = rs;
        }
        pend_slots = max_rs + 1u;
        if (pend_slots > 16u) pend_slots = 16u;
    }

    /* Collect all valid clean checkpoints inside this session (up to Q4_MAX_CKPTS) */
    int ck_idxs[Q4_MAX_CKPTS];
    int n_cks = 0;
    for (int i = 0; i < Q4_MAX_CKPTS; i++) {
        if (e->ckpts[i].pos > 0u && e->ckpts[i].pos < e->cur_pos && e->ckpts[i].ssm_all &&
            e->ckpts[i].tokens && memcmp(e->ckpts[i].tokens, e->hist_tokens, e->ckpts[i].pos * sizeof(int32_t)) == 0) {
            ck_idxs[n_cks++] = i;
        }
    }

    size_t kv_bytes   = (size_t)n_pages * Q4_KV_PAGE_BYTES;
    size_t base_bytes = (size_t)e->cur_pos * sizeof(int32_t)
                      + 30ULL * ssm_layer_bytes
                      + 30ULL * 3u * 8192u * sizeof(float)
                      + 9ULL * 8192u * sizeof(float)
                      + 11ULL * 4u * 128u * sizeof(uint16_t);
    size_t pend_bytes = pend_slots ? ((30ULL * pend_slots * (8192u + 32u * 128u * 2u + 32u * 2u)
                                     + (size_t)pend_slots * 8192u) * sizeof(float)) : 0ULL;
    size_t one_ckpt_bytes = 30ULL * ssm_layer_bytes
                          + 30ULL * 3u * 8192u * sizeof(float)
                          + 9ULL * 8192u * sizeof(float)
                          + 11ULL * 4u * 128u * sizeof(uint16_t);
    size_t ckpt_bytes = (size_t)n_cks * one_ckpt_bytes;
    size_t need_bytes = kv_bytes + base_bytes + pend_bytes + ckpt_bytes;
    if (need_bytes > max_swap_bytes) {
        fprintf(stderr, "[qwen4-fast] KV swap skip: session %u tok (%.0f MiB) exceeds Q4_SWAP_MAX_MB=%zu\n",
                e->cur_pos, need_bytes / (1024.0 * 1024.0), max_swap_mb);
        return false;
    }

    /* Evict LRU swap slots if needed for swap cap or to preserve >= 768 MiB Linux MemAvailable */
    const size_t min_free_ram = 768ULL << 20;
    while (swap_total_bytes(e) + need_bytes > max_swap_bytes) {
        int ev = swap_find_lru_occupied(e);
        if (ev < 0) break;
        swap_slot_free(&e->swaps[ev]);
    }
    while (q4e_read_mem_available_bytes() < need_bytes + min_free_ram) {
        int ev = swap_find_lru_occupied(e);
        if (ev < 0) {
            fprintf(stderr, "[qwen4-fast] KV swap skip: low MemAvailable (%.0f MiB < %.0f MiB needed)\n",
                    q4e_read_mem_available_bytes() / (1024.0 * 1024.0),
                    (need_bytes + min_free_ram) / (1024.0 * 1024.0));
            return false;
        }
        swap_slot_free(&e->swaps[ev]);
    }

    int slot = -1;
    if (preferred_slot >= 0 && preferred_slot < Q4_MAX_SWAPS && e->swaps[preferred_slot].pos == 0) {
        slot = preferred_slot;
    }
    if (slot < 0) {
        for (int i = 0; i < Q4_MAX_SWAPS; i++) {
            if (e->swaps[i].pos == 0) { slot = i; break; }
        }
    }
    if (slot < 0) {
        slot = swap_find_lru_occupied(e);
        if (slot < 0) slot = 0;
        swap_slot_free(&e->swaps[slot]);
    }

    double t0 = q4e_now_s();
    hsa_rt_sync(&e->hsa);

    struct kv_swap_slot *s = &e->swaps[slot];
    memset(s, 0, sizeof(*s));
    s->tokens       = malloc((size_t)e->cur_pos * sizeof(int32_t));
    s->kv_data      = malloc(kv_bytes);
    s->ssm_all      = malloc(30ULL * ssm_layer_bytes);
    s->conv_all     = malloc(30ULL * 3u * 8192u * sizeof(float));
    s->ple_conv     = malloc(9ULL * 8192u * sizeof(float));
    s->idx_raw_tail = malloc(11ULL * 4u * 128u * sizeof(uint16_t));
    bool ok = (s->tokens && s->kv_data && s->ssm_all && s->conv_all && s->ple_conv && s->idx_raw_tail);
    if (ok && pend_slots > 0u) {
        s->conv_pend_all = malloc(30ULL * pend_slots * 8192u * sizeof(float));
        s->ssm_pk_all    = malloc(30ULL * pend_slots * 32u * 128u * sizeof(float));
        s->ssm_pv_all    = malloc(30ULL * pend_slots * 32u * 128u * sizeof(float));
        s->ssm_pgb_all   = malloc(30ULL * pend_slots * 32u * 2u * sizeof(float));
        s->ple_pend      = malloc((size_t)pend_slots * 8192u * sizeof(float));
        ok = (s->conv_pend_all && s->ssm_pk_all && s->ssm_pv_all && s->ssm_pgb_all && s->ple_pend);
    }
    for (int c = 0; ok && c < n_cks; c++) {
        s->ckpts[c].ssm_all  = malloc(30ULL * ssm_layer_bytes);
        s->ckpts[c].conv_all = malloc(30ULL * 3u * 8192u * sizeof(float));
        s->ckpts[c].ple_conv = malloc(9ULL * 8192u * sizeof(float));
        s->ckpts[c].idx_tail = malloc(11ULL * 4u * 128u * sizeof(uint16_t));
        ok = (s->ckpts[c].ssm_all && s->ckpts[c].conv_all && s->ckpts[c].ple_conv && s->ckpts[c].idx_tail);
    }
    if (!ok) {
        swap_slot_free(s);
        return false;
    }

    memcpy(s->tokens, e->hist_tokens, (size_t)e->cur_pos * sizeof(int32_t));
    #pragma omp parallel for schedule(static) num_threads(4) if (n_pages >= 2u)
    for (uint32_t pg = 0; pg < n_pages; pg++) {
        q4e_fast_copy_from_gpu(s->kv_data + (size_t)pg * Q4_KV_PAGE_BYTES, e->kv_pages[pg], Q4_KV_PAGE_BYTES);
    }
    for (int r = 0; r < 30; r++) {
        q4e_fast_copy_from_gpu((uint8_t *)s->ssm_all + (size_t)r * ssm_layer_bytes, e->ssm_state[r], ssm_layer_bytes);
        q4e_fast_copy_from_gpu(s->conv_all + (size_t)r * 3u * 8192u, e->conv_state[r], 3u * 8192u * sizeof(float));
    }
    q4e_fast_copy_from_gpu(s->ple_conv, e->ple_conv_st, 9u * 8192u * sizeof(float));
    q4e_fast_copy_from_gpu(s->mtp_h, e->buf_mtp_h, 8192u * sizeof(float));
    for (int a = 0; a < 11; a++) {
        uint32_t p = (a < 10) ? e->cur_pos : e->mtp_pos;
        uint32_t r0 = (p & ~3u) & (Q4_IDX_RAW_RING - 1u);
        q4e_fast_copy_from_gpu(s->idx_raw_tail + (size_t)a * 4u * 128u,
                           e->idx_k_raw[a] + (size_t)r0 * 128u, 4u * 128u * sizeof(uint16_t));
    }
    if (pend_slots > 0u) {
        for (int r = 0; r < 30; r++) {
            q4e_fast_copy_from_gpu(s->conv_pend_all + (size_t)r * pend_slots * 8192u,
                               e->conv_pend[r], (size_t)pend_slots * 8192u * sizeof(float));
            q4e_fast_copy_from_gpu(s->ssm_pk_all + (size_t)r * pend_slots * 32u * 128u,
                               e->ssm_pend_k[r], (size_t)pend_slots * 32u * 128u * sizeof(float));
            q4e_fast_copy_from_gpu(s->ssm_pv_all + (size_t)r * pend_slots * 32u * 128u,
                               e->ssm_pend_v[r], (size_t)pend_slots * 32u * 128u * sizeof(float));
            q4e_fast_copy_from_gpu(s->ssm_pgb_all + (size_t)r * pend_slots * 32u * 2u,
                               e->ssm_pend_gb[r], (size_t)pend_slots * 32u * 2u * sizeof(float));
        }
        q4e_fast_copy_from_gpu(s->ple_pend, e->ple_conv_pend, (size_t)pend_slots * 8192u * sizeof(float));
    }
    if (e->dflash) {
        size_t dfb = dflash2_kv_bytes(e->dflash);
        s->df_kv = malloc(dfb);
        if (s->df_kv) dflash2_save_kv(e->dflash, s->df_kv, &s->df_ctx_len);
    }
    s->n_ckpts = n_cks;
    for (int c = 0; c < n_cks; c++) {
        int ci = ck_idxs[c];
        s->ckpts[c].pos = e->ckpts[ci].pos;
        memcpy(s->ckpts[c].ssm_all,  e->ckpts[ci].ssm_all,      30ULL * ssm_layer_bytes);
        memcpy(s->ckpts[c].conv_all, e->ckpts[ci].conv_all,     30ULL * 3u * 8192u * sizeof(float));
        memcpy(s->ckpts[c].ple_conv, e->ckpts[ci].ple_conv,     9ULL * 8192u * sizeof(float));
        memcpy(s->ckpts[c].idx_tail, e->ckpts[ci].idx_raw_tail, 11ULL * 4u * 128u * sizeof(uint16_t));
        memcpy(s->ckpts[c].mtp_h,    e->ckpts[ci].mtp_h,        8192u * sizeof(float));
        if (e->dflash && e->ckpts[ci].df_kv) {
            size_t dfb = dflash2_kv_bytes(e->dflash);
            s->ckpts[c].df_kv = malloc(dfb);
            if (s->ckpts[c].df_kv) {
                memcpy(s->ckpts[c].df_kv, e->ckpts[ci].df_kv, dfb);
                s->ckpts[c].df_ctx_len = e->ckpts[ci].df_ctx_len;
            }
        }
    }

    s->pos             = e->cur_pos;
    s->mtp_pos         = e->mtp_pos;
    s->n_pages         = n_pages;
    memcpy(s->pooled_blks, e->pooled_blks, sizeof(s->pooled_blks));
    s->pending_rep     = e->pending_rep;
    s->pending_rep_idx = e->pending_rep_idx;
    s->pend_slots      = pend_slots;
    s->last_used_seq   = ++e->swap_lru_seq;
    s->total_bytes     = need_bytes;
    s->n_imgs          = e->n_hist_imgs;
    if (s->n_imgs > 0) memcpy(s->imgs, e->hist_imgs, (size_t)s->n_imgs * sizeof(q4_image_span));

    fprintf(stderr, "[qwen4-fast] KV swap OUT slot=%d: %u tok (%u pages, %.0f MiB) -> RAM in %.1f ms\n",
            slot, s->pos, n_pages, need_bytes / (1024.0 * 1024.0), (q4e_now_s() - t0) * 1e3);
    return true;
}

static void swap_restore_slot(qwen4_engine *e, const struct kv_swap_slot *s, int ckpt_idx) {
    double t0 = q4e_now_s();
    bool use_ckpt = (ckpt_idx >= 0 && ckpt_idx < s->n_ckpts);
    size_t ssm_layer_bytes = 32ULL * 128 * 128 * (e->ssm_fp16 ? sizeof(uint16_t) : sizeof(float));
    uint32_t target_pos = use_ckpt ? s->ckpts[ckpt_idx].pos : s->pos;
    uint32_t need_pages = (target_pos + Q4_KV_PAGE_TOKENS - 1u) >> Q4_KV_PAGE_SHIFT;
    if (need_pages == 0u) need_pages = 1u;
    if (need_pages > s->n_pages) need_pages = s->n_pages;

    hsa_rt_sync(&e->hsa);
    q4e_ensure_kv_pages(e, target_pos + 16u);
    #pragma omp parallel for schedule(static) num_threads(4) if (need_pages >= 2u)
    for (uint32_t pg = 0; pg < need_pages; pg++) {
        memcpy(e->kv_pages[pg], s->kv_data + (size_t)pg * Q4_KV_PAGE_BYTES, Q4_KV_PAGE_BYTES);
    }
    /* Reclaim any excess GPU KV pages above max(Q4_KV_KEEP_WARM, need_pages) */
    uint32_t keep_pg = (need_pages > Q4_KV_KEEP_WARM) ? need_pages : Q4_KV_KEEP_WARM;
    if (e->n_kv_pages > keep_pg) {
        for (uint32_t pg = keep_pg; pg < e->n_kv_pages; pg++) {
            hsa_rt_free(&e->hsa, e->kv_pages[pg]);
            e->kv_pages[pg] = NULL;
            e->d_kv_pages[pg] = 0ULL;
        }
        e->n_kv_pages = keep_pg;
    }

    const uint8_t  *src_ssm  = (const uint8_t *)(use_ckpt ? s->ckpts[ckpt_idx].ssm_all  : s->ssm_all);
    const float    *src_conv = use_ckpt ? s->ckpts[ckpt_idx].conv_all : s->conv_all;
    const float    *src_ple  = use_ckpt ? s->ckpts[ckpt_idx].ple_conv : s->ple_conv;
    const uint16_t *src_idx  = use_ckpt ? s->ckpts[ckpt_idx].idx_tail : s->idx_raw_tail;
    const float    *src_mtp  = use_ckpt ? s->ckpts[ckpt_idx].mtp_h    : s->mtp_h;

    for (int r = 0; r < 30; r++) {
        memcpy(e->ssm_state[r],  src_ssm  + (size_t)r * ssm_layer_bytes, ssm_layer_bytes);
        memcpy(e->conv_state[r], src_conv + (size_t)r * 3u * 8192u, 3u * 8192u * sizeof(float));
    }
    memcpy(e->ple_conv_st, src_ple, 9u * 8192u * sizeof(float));
    memcpy(e->buf_mtp_h,   src_mtp, 8192u * sizeof(float));
    memcpy(e->hist_tokens, s->tokens, (size_t)target_pos * sizeof(int32_t));

    if (!use_ckpt) {
        e->cur_pos         = s->pos;
        e->mtp_pos         = s->mtp_pos;
        memcpy(e->pooled_blks, s->pooled_blks, sizeof(e->pooled_blks));
        e->pending_rep     = s->pending_rep;
        e->pending_rep_idx = s->pending_rep_idx;
        if (s->pend_slots > 0u) {
            for (int r = 0; r < 30; r++) {
                memcpy(e->conv_pend[r],   s->conv_pend_all + (size_t)r * s->pend_slots * 8192u,
                       (size_t)s->pend_slots * 8192u * sizeof(float));
                memcpy(e->ssm_pend_k[r],  s->ssm_pk_all    + (size_t)r * s->pend_slots * 32u * 128u,
                       (size_t)s->pend_slots * 32u * 128u * sizeof(float));
                memcpy(e->ssm_pend_v[r],  s->ssm_pv_all    + (size_t)r * s->pend_slots * 32u * 128u,
                       (size_t)s->pend_slots * 32u * 128u * sizeof(float));
                memcpy(e->ssm_pend_gb[r], s->ssm_pgb_all   + (size_t)r * s->pend_slots * 32u * 2u,
                       (size_t)s->pend_slots * 32u * 2u * sizeof(float));
            }
            memcpy(e->ple_conv_pend, s->ple_pend, (size_t)s->pend_slots * 8192u * sizeof(float));
        }
    } else {
        e->cur_pos = target_pos;
        e->mtp_pos = (target_pos > 0u) ? (target_pos - 1u) : 0u;
        for (int a = 0; a < 10; a++) e->pooled_blks[a] = target_pos >> 2;
        e->pooled_blks[10] = e->mtp_pos >> 2;
        e->pending_rep     = 0u;
        e->pending_rep_idx = 0u;
    }

    for (int a = 0; a < 11; a++) {
        uint32_t p = (a < 10) ? e->cur_pos : e->mtp_pos;
        uint32_t r0 = (p & ~3u) & (Q4_IDX_RAW_RING - 1u);
        memcpy(e->idx_k_raw[a] + (size_t)r0 * 128u,
               src_idx + (size_t)a * 4u * 128u, 4u * 128u * sizeof(uint16_t));
    }

    if (e->dflash) {
        const uint8_t *src_df = use_ckpt ? s->ckpts[ckpt_idx].df_kv : s->df_kv;
        uint32_t src_cl = use_ckpt ? s->ckpts[ckpt_idx].df_ctx_len : s->df_ctx_len;
        if (src_df) dflash2_restore_kv(e->dflash, src_df, src_cl);
        else dflash2_reset(e->dflash);
    }

    /* Restore valid clean checkpoints <= target_pos back into live ckpts[] ring */
    for (int i = 0; i < Q4_MAX_CKPTS; i++) e->ckpts[i].pos = 0;
    int dst_c = 0;
    for (int c = 0; c < s->n_ckpts && dst_c < Q4_MAX_CKPTS; c++) {
        uint32_t cp = s->ckpts[c].pos;
        if (cp > 0u && cp <= target_pos && s->ckpts[c].ssm_all) {
            if (!e->ckpts[dst_c].ssm_all) {
                e->ckpts[dst_c].tokens       = malloc((size_t)e->max_ctx * sizeof(int32_t));
                e->ckpts[dst_c].ssm_all      = malloc(30ULL * ssm_layer_bytes);
                e->ckpts[dst_c].conv_all     = malloc(30ULL * 3u * 8192u * sizeof(float));
                e->ckpts[dst_c].ple_conv     = malloc(9ULL * 8192u * sizeof(float));
                e->ckpts[dst_c].idx_raw_tail = malloc(11ULL * 4u * 128u * sizeof(uint16_t));
            }
            if (e->ckpts[dst_c].ssm_all && e->ckpts[dst_c].tokens && e->ckpts[dst_c].conv_all &&
                e->ckpts[dst_c].ple_conv && e->ckpts[dst_c].idx_raw_tail) {
                e->ckpts[dst_c].pos = cp;
                memcpy(e->ckpts[dst_c].tokens,       s->tokens,          (size_t)cp * sizeof(int32_t));
                memcpy(e->ckpts[dst_c].ssm_all,      s->ckpts[c].ssm_all,  30ULL * ssm_layer_bytes);
                memcpy(e->ckpts[dst_c].conv_all,     s->ckpts[c].conv_all, 30ULL * 3u * 8192u * sizeof(float));
                memcpy(e->ckpts[dst_c].ple_conv,     s->ckpts[c].ple_conv, 9ULL * 8192u * sizeof(float));
                memcpy(e->ckpts[dst_c].idx_raw_tail, s->ckpts[c].idx_tail, 11ULL * 4u * 128u * sizeof(uint16_t));
                memcpy(e->ckpts[dst_c].mtp_h,        s->ckpts[c].mtp_h,    8192u * sizeof(float));
                if (e->dflash && s->ckpts[c].df_kv) {
                    size_t dfb = dflash2_kv_bytes(e->dflash);
                    if (!e->ckpts[dst_c].df_kv) e->ckpts[dst_c].df_kv = malloc(dfb);
                    if (e->ckpts[dst_c].df_kv) {
                        memcpy(e->ckpts[dst_c].df_kv, s->ckpts[c].df_kv, dfb);
                        e->ckpts[dst_c].df_ctx_len = s->ckpts[c].df_ctx_len;
                    }
                }
                dst_c++;
            }
        }
    }
    e->ckpt_next = dst_c % Q4_MAX_CKPTS;
    e->n_hist_imgs = 0;
    for (int k = 0; k < s->n_imgs && e->n_hist_imgs < Q4_MAX_IMAGES; k++) {
        if (s->imgs[k].start_pos < target_pos) {
            e->hist_imgs[e->n_hist_imgs] = s->imgs[k];
            e->hist_imgs[e->n_hist_imgs].embd = NULL;
            e->n_hist_imgs++;
        }
    }

    e->hsa.need_sys_acq = true;
    fprintf(stderr, "[qwen4-fast] KV swap IN%s: %u tok (%u pages, %.0f MiB) <- RAM in %.1f ms\n",
            use_ckpt ? " (ckpt)" : "", e->cur_pos, need_pages,
            ((size_t)need_pages * Q4_KV_PAGE_BYTES) / (1024.0 * 1024.0), (q4e_now_s() - t0) * 1e3);
}

static bool imgs_match_prefix(const q4_image_span *a, int na,
                              const q4_image_span *b, int nb, uint32_t prefix_len) {
    int ia = 0, ib = 0;
    while (true) {
        while (ia < na && a[ia].start_pos >= prefix_len) ia++;
        while (ib < nb && b[ib].start_pos >= prefix_len) ib++;
        bool ha = (ia < na), hb = (ib < nb);
        if (!ha && !hb) return true;
        if (ha != hb) return false;
        if (a[ia].start_pos != b[ib].start_pos || a[ia].n_tokens != b[ib].n_tokens ||
            a[ia].grid_h != b[ib].grid_h || a[ia].grid_w != b[ib].grid_w ||
            a[ia].hash != b[ib].hash) return false;
        ia++; ib++;
    }
}

static bool imgs_match_all(const q4_image_span *a, int na, const q4_image_span *b, int nb) {
    if (na != nb) return false;
    for (int i = 0; i < na; i++) {
        if (a[i].start_pos != b[i].start_pos || a[i].n_tokens != b[i].n_tokens ||
            a[i].grid_h != b[i].grid_h || a[i].grid_w != b[i].grid_w ||
            a[i].hash != b[i].hash) return false;
    }
    return true;
}

void q4e_fill_rope_1d(qwen4_engine *e, uint32_t p0, uint32_t count, int32_t delta) {
    if (p0 >= e->max_ctx || count == 0u) return;
    if (p0 + count > e->max_ctx) count = e->max_ctx - p0;
    double inv_f[32];
    for (uint32_t i = 0; i < 32u; i++) {
        inv_f[i] = pow((double)e->hdr.rope_freq_base, -2.0 * (double)i / (double)e->hdr.rope_dim);
    }
    for (uint32_t k = 0; k < count; k++) {
        uint32_t pos = p0 + k;
        double lp = (double)((int64_t)pos + (int64_t)delta);
        float *dst = e->rope_cs + (size_t)pos * 64u;
        for (uint32_t i = 0; i < 32u; i++) {
            double th = lp * inv_f[i];
            dst[i * 2u + 0u] = (float)cos(th);
            dst[i * 2u + 1u] = (float)sin(th);
        }
    }
}

/* Exact Qwen4 IMROPE ([11, 11, 10, 0] interleaved T, H, W sections over 32 RoPE pairs = 64 dims) */
static void fill_rope_imrope_3d(qwen4_engine *e, uint32_t seq_pos, double pt, double ph, double pw, const double inv_f[32]) {
    if (seq_pos >= e->max_ctx) return;
    float *dst = e->rope_cs + (size_t)seq_pos * 64u;
    for (uint32_t i = 0; i < 32u; i++) {
        double p = ((i % 3u) == 1u && i < 33u) ? ph : (((i % 3u) == 2u && i < 30u) ? pw : pt);
        double th = p * inv_f[i];
        dst[i * 2u + 0u] = (float)cos(th);
        dst[i * 2u + 1u] = (float)sin(th);
    }
}

void qwen4_set_images(qwen4_engine *e, const q4_image_span *imgs, int n_images) {
    if (!e) return;
    if (n_images < 0 || !imgs) n_images = 0;
    if (n_images > Q4_MAX_IMAGES) n_images = Q4_MAX_IMAGES;
    e->n_cur_imgs = n_images;
    if (n_images > 0 && imgs) {
        memcpy(e->cur_imgs, imgs, (size_t)n_images * sizeof(q4_image_span));
    }

    if (n_images == 0) {
        if (e->mrope_dirty) {
            hsa_rt_sync(&e->hsa);
            q4e_fill_rope_1d(e, 0u, e->mrope_dirty_end, 0);
            e->mrope_dirty      = false;
            e->mrope_dirty_end  = 0u;
            e->mrope_tail_delta = 0;
            e->n_rope_imgs      = 0;
            e->hsa.need_sys_acq = true;
        }
        return;
    }

    uint32_t last_end = e->cur_imgs[n_images - 1].start_pos + e->cur_imgs[n_images - 1].n_tokens;
    uint32_t fill_end = last_end + 32768u;
    if (fill_end > e->max_ctx) fill_end = e->max_ctx;

    if (e->mrope_dirty && imgs_match_all(e->rope_imgs, e->n_rope_imgs, e->cur_imgs, n_images) &&
        e->mrope_dirty_end >= fill_end) {
        return;
    }

    hsa_rt_sync(&e->hsa);
    double inv_f[32];
    for (uint32_t i = 0; i < 32u; i++) {
        inv_f[i] = pow((double)e->hdr.rope_freq_base, -2.0 * (double)i / (double)e->hdr.rope_dim);
    }

    uint32_t seq_cur = 0u;
    int64_t  log_cur = 0;
    for (int k = 0; k < n_images; k++) {
        uint32_t sp = e->cur_imgs[k].start_pos;
        uint32_t gh = e->cur_imgs[k].grid_h;
        uint32_t gw = e->cur_imgs[k].grid_w;
        uint32_t nt = e->cur_imgs[k].n_tokens;
        if (sp > seq_cur) {
            q4e_fill_rope_1d(e, seq_cur, sp - seq_cur, (int32_t)(log_cur - (int64_t)seq_cur));
            log_cur += (int64_t)(sp - seq_cur);
            seq_cur  = sp;
        }
        double p0 = (double)log_cur;
        for (uint32_t r = 0; r < gh; r++) {
            for (uint32_t c = 0; c < gw; c++) {
                uint32_t idx = r * gw + c;
                if (idx < nt) {
                    fill_rope_imrope_3d(e, sp + idx, p0, p0 + (double)r, p0 + (double)c, inv_f);
                }
            }
        }
        seq_cur = sp + nt;
        log_cur += (int64_t)((gh > gw) ? gh : gw);
    }
    int32_t tail_delta = (int32_t)(log_cur - (int64_t)seq_cur);
    if (fill_end > seq_cur) {
        q4e_fill_rope_1d(e, seq_cur, fill_end - seq_cur, tail_delta);
    }
    if (e->mrope_dirty_end > fill_end) {
        q4e_fill_rope_1d(e, fill_end, e->mrope_dirty_end - fill_end, 0);
    }

    e->mrope_dirty      = true;
    e->mrope_dirty_end  = fill_end;
    e->mrope_tail_delta = tail_delta;
    e->n_rope_imgs      = n_images;
    memcpy(e->rope_imgs, e->cur_imgs, (size_t)n_images * sizeof(q4_image_span));
    for (int k = 0; k < n_images; k++) e->rope_imgs[k].embd = NULL;
    e->hsa.need_sys_acq = true;
}

uint32_t qwen4_prepare_prefix(qwen4_engine *e, const int32_t *tokens, uint32_t n_tokens) {
    /* 1. Find longest exact prefix match in current live GPU state (cur_pos or ckpts[]) */
    uint32_t best_live_pos = 0u;
    int      best_ckpt_idx = -1; /* -2 = exact cur_pos match, >=0 = ckpts[idx] */
    if (e->cur_pos > 0u && n_tokens > e->cur_pos &&
        memcmp(e->hist_tokens, tokens, e->cur_pos * sizeof(int32_t)) == 0 &&
        imgs_match_prefix(e->hist_imgs, e->n_hist_imgs, e->cur_imgs, e->n_cur_imgs, e->cur_pos)) {
        best_live_pos = e->cur_pos;
        best_ckpt_idx = -2;
    } else {
        for (int i = 0; i < Q4_MAX_CKPTS; i++) {
            uint32_t cp = e->ckpts[i].pos;
            if (cp > best_live_pos && e->ckpts[i].ssm_all && e->ckpts[i].tokens &&
                n_tokens > cp && memcmp(e->ckpts[i].tokens, tokens, cp * sizeof(int32_t)) == 0 &&
                imgs_match_prefix(e->hist_imgs, e->n_hist_imgs, e->cur_imgs, e->n_cur_imgs, cp)) {
                best_live_pos = cp;
                best_ckpt_idx = i;
            }
        }
    }

    /* 2. Find longest exact prefix match across swapped RAM sessions */
    uint32_t best_swap_pos  = 0u;
    int      best_swap_idx  = -1;
    int      best_swap_ckpt = -1; /* -1 = full slot pos, >=0 = swaps[i].ckpts[c] */
    for (int i = 0; i < Q4_MAX_SWAPS; i++) {
        uint32_t sp = e->swaps[i].pos;
        if (sp > best_swap_pos && e->swaps[i].tokens && n_tokens > sp &&
            memcmp(e->swaps[i].tokens, tokens, sp * sizeof(int32_t)) == 0 &&
            imgs_match_prefix(e->swaps[i].imgs, e->swaps[i].n_imgs, e->cur_imgs, e->n_cur_imgs, sp)) {
            best_swap_pos  = sp;
            best_swap_idx  = i;
            best_swap_ckpt = -1;
        }
        for (int c = 0; c < e->swaps[i].n_ckpts; c++) {
            uint32_t cp = e->swaps[i].ckpts[c].pos;
            if (cp > best_swap_pos && e->swaps[i].tokens && e->swaps[i].ckpts[c].ssm_all &&
                n_tokens > cp && memcmp(e->swaps[i].tokens, tokens, cp * sizeof(int32_t)) == 0 &&
                imgs_match_prefix(e->swaps[i].imgs, e->swaps[i].n_imgs, e->cur_imgs, e->n_cur_imgs, cp)) {
                best_swap_pos  = cp;
                best_swap_idx  = i;
                best_swap_ckpt = c;
            }
        }
    }

    /* 3. Fast path: live GPU state wins (0 ms) */
    if (best_live_pos > 0u && best_live_pos >= best_swap_pos) {
        if (best_ckpt_idx == -2) return e->cur_pos;
        size_t ssm_layer_bytes = 32ULL * 128 * 128 * (e->ssm_fp16 ? sizeof(uint16_t) : sizeof(float));
        hsa_rt_sync(&e->hsa);
        for (int r = 0; r < 30; r++) {
            memcpy(e->ssm_state[r], (uint8_t *)e->ckpts[best_ckpt_idx].ssm_all + (size_t)r * ssm_layer_bytes, ssm_layer_bytes);
            memcpy(e->conv_state[r], e->ckpts[best_ckpt_idx].conv_all + (size_t)r * 3 * 8192, 3 * 8192 * sizeof(float));
        }
        memcpy(e->ple_conv_st, e->ckpts[best_ckpt_idx].ple_conv, 9 * 8192 * sizeof(float));
        memcpy(e->buf_mtp_h, e->ckpts[best_ckpt_idx].mtp_h, 8192 * sizeof(float));
        memcpy(e->hist_tokens, e->ckpts[best_ckpt_idx].tokens, best_live_pos * sizeof(int32_t));
        if (e->kv_paged && e->ckpts[best_ckpt_idx].idx_raw_tail) {
            q4e_ensure_kv_pages(e, best_live_pos + 16u);
            for (int a = 0; a < 11; a++) {
                uint32_t p = (a < 10) ? best_live_pos : (best_live_pos > 0 ? best_live_pos - 1u : 0u);
                uint32_t r0 = (p & ~3u) & (Q4_IDX_RAW_RING - 1u);
                memcpy(e->idx_k_raw[a] + (size_t)r0 * 128u,
                       e->ckpts[best_ckpt_idx].idx_raw_tail + (size_t)a * 4u * 128u, 4u * 128u * sizeof(uint16_t));
            }
        }
        for (int a = 0; a < 10; a++) e->pooled_blks[a] = best_live_pos >> 2;
        e->cur_pos = best_live_pos;
        e->mtp_pos = (best_live_pos > 0) ? (best_live_pos - 1u) : 0u;
        e->pooled_blks[10] = e->mtp_pos >> 2;
        e->pending_rep = 0;
        e->pending_rep_idx = 0;
        int keep_imgs = 0;
        for (int k = 0; k < e->n_hist_imgs; k++) {
            if (e->hist_imgs[k].start_pos < best_live_pos) {
                e->hist_imgs[keep_imgs++] = e->hist_imgs[k];
            }
        }
        e->n_hist_imgs = keep_imgs;
        for (int i = 0; i < Q4_MAX_CKPTS; i++) {
            if (e->ckpts[i].pos > best_live_pos) e->ckpts[i].pos = 0;
        }
        e->ckpt_next = (best_ckpt_idx + 1) % Q4_MAX_CKPTS;
        if (e->dflash) {
            if (e->ckpts[best_ckpt_idx].df_kv) {
                dflash2_restore_kv(e->dflash, e->ckpts[best_ckpt_idx].df_kv, e->ckpts[best_ckpt_idx].df_ctx_len);
            } else {
                dflash2_reset(e->dflash);
            }
        }
        e->hsa.need_sys_acq = true;
        return e->cur_pos;
    }

    /* 4. Swap Hit: detach matched RAM slot -> save outgoing GPU session -> restore matched session */
    if (best_swap_idx >= 0) {
        struct kv_swap_slot chosen = e->swaps[best_swap_idx];
        memset(&e->swaps[best_swap_idx], 0, sizeof(chosen));
        swap_save_current(e, best_swap_idx);
        swap_restore_slot(e, &chosen, best_swap_ckpt);
        swap_slot_free(&chosen);
        return e->cur_pos;
    }

    /* 5. Brand-new session: save outgoing GPU session to RAM before resetting */
    swap_save_current(e, -1);
    qwen4_reset_state(e);
    return 0;
}

const int32_t *qwen4_get_hist_tokens(const qwen4_engine *e, uint32_t *out_len) {
    if (out_len) *out_len = e ? e->cur_pos : 0u;
    return e ? e->hist_tokens : NULL;
}

uint32_t qwen4_get_kv_pages(const qwen4_engine *e) {
    return e ? e->n_kv_pages : 0u;
}

uint32_t qwen4_get_max_ctx(const qwen4_engine *e) {
    return e ? e->max_ctx : 0u;
}

void qwen4_set_prefill_cb(qwen4_engine *e, q4_prefill_cb cb, void *ud) {
    if (!e) return;
    e->prefill_cb = cb;
    e->prefill_cb_ud = ud;
}
