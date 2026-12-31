/* Model loading, tensor binding, bounded GPU LRU MoE expert cache, and lifecycle APIs. */

#include "qwen4_engine_internal.h"

/* ---------------- Weight loading ---------------- */

static void bind_tensor(qwen4_engine *e, const q4f_tensor_desc *d, void *ptr) {
    const char *n = d->name;
    if (strcmp(n, "output_hc_norm.weight") == 0) { e->output_hc_norm = ptr; return; }
    if (strcmp(n, "output_hc_down.weight") == 0) { e->output_hc_down = ptr; return; }
    if (strcmp(n, "output_hc_up.weight") == 0)   { e->output_hc_up = ptr; return; }
    if (strcmp(n, "output.weight") == 0)         { e->output_q5k = ptr; return; }
    if (strcmp(n, "output.q1f") == 0)            { e->output_q1f = ptr; return; }
    if (strcmp(n, "output.q2f") == 0)            { e->output_q2f = ptr; return; }
    if (strcmp(n, "output.q2lm") == 0)           { e->output_q2lm = ptr; if (!e->output_draft) { e->output_draft = ptr; e->draft_is_q2lm = 1; } return; }
    if (strcmp(n, "output.draft_q4f") == 0)      { e->output_draft = ptr; e->draft_is_q2lm = 0; return; }
    if (strcmp(n, "output.draft_q2lm") == 0)     { e->output_draft = ptr; e->draft_is_q2lm = 1; return; }

    if (strncmp(n, "blk.", 4) != 0) return;
    int il = atoi(n + 4);
    if (il < 0 || il >= 41) return;
    const char *sub = strchr(n + 4, '.');
    if (!sub) return;
    sub++;
    layer_weights *L = &e->layers[il];
    uint8_t fmt = (d->type == Q4F_T_Q8F) ? 2u : ((d->type == Q4F_T_Q3F) ? 1u : 0u);

    if      (strcmp(sub, "hc_attn_norm.weight") == 0)        L->hc_attn_norm = ptr;
    else if (strcmp(sub, "hc_attn_down_inject.weight") == 0) { L->hc_attn_down_inject = ptr; L->fmt_hc_attn_dn = fmt; }
    else if (strcmp(sub, "hc_attn_up.weight") == 0)          { L->hc_attn_up = ptr;          L->fmt_hc_attn_up = fmt; }
    else if (strcmp(sub, "hc_ffn_norm.weight") == 0)         L->hc_ffn_norm = ptr;
    else if (strcmp(sub, "hc_ffn_down_inject.weight") == 0)  { L->hc_ffn_down_inject = ptr;  L->fmt_hc_ffn_dn  = fmt; }
    else if (strcmp(sub, "hc_ffn_up.weight") == 0)           { L->hc_ffn_up = ptr;           L->fmt_hc_ffn_up  = fmt; }
    else if (strcmp(sub, "attn_qkv_gate.weight") == 0)       { L->attn_qkv_gate = ptr;       L->fmt_qkv_gate   = fmt; }
    else if (strcmp(sub, "ssm_beta_alpha.weight") == 0)      L->ssm_beta_alpha = ptr;
    else if (strcmp(sub, "ssm_conv1d.weight") == 0)          L->ssm_conv1d = ptr;
    else if (strcmp(sub, "ssm_dt.bias") == 0)                L->ssm_dt = ptr;
    else if (strcmp(sub, "ssm_a") == 0)                      L->ssm_a = ptr;
    else if (strcmp(sub, "ssm_norm.weight") == 0)            L->ssm_norm = ptr;
    else if (strcmp(sub, "ssm_out.weight") == 0)             { L->ssm_out = ptr;             L->fmt_ssm_out    = fmt; }
    else if (strcmp(sub, "attn_q.weight") == 0)              { L->attn_q = ptr;              L->fmt_attn_q     = fmt; }
    else if (strcmp(sub, "attn_k.weight") == 0)              { L->attn_k = ptr;              L->fmt_attn_k     = fmt; }
    else if (strcmp(sub, "attn_v.weight") == 0)              { L->attn_v = ptr;              L->fmt_attn_v     = fmt; }
    else if (strcmp(sub, "attn_output.weight") == 0)         { L->attn_output = ptr;         L->fmt_attn_out   = fmt; }
    else if (strcmp(sub, "attn_q_norm.weight") == 0)         L->attn_q_norm = ptr;
    else if (strcmp(sub, "attn_k_norm.weight") == 0)         L->attn_k_norm = ptr;
    else if (strcmp(sub, "indexer.q_proj.weight") == 0)      L->idx_q_proj = ptr;
    else if (strcmp(sub, "indexer.k_proj.weight") == 0)      L->idx_k_proj = ptr;
    else if (strcmp(sub, "indexer.q_norm.weight") == 0)      L->idx_q_norm = ptr;
    else if (strcmp(sub, "indexer.k_norm.weight") == 0)      L->idx_k_norm = ptr;
    else if (strcmp(sub, "ple_key.weight") == 0)             { L->ple_key = ptr;             L->fmt_ple_key    = fmt; }
    else if (strcmp(sub, "ple_value.weight") == 0)           { L->ple_value = ptr;           L->fmt_ple_val    = fmt; }
    else if (strcmp(sub, "ple_norm_key.weight") == 0)        L->ple_norm_key = ptr;
    else if (strcmp(sub, "ple_norm_query.weight") == 0)      L->ple_norm_query = ptr;
    else if (strcmp(sub, "ple_norm_conv.weight") == 0)       L->ple_norm_conv = ptr;
    else if (strcmp(sub, "ple_conv1d.weight") == 0)          L->ple_conv1d = ptr;
    else if (strcmp(sub, "ffn_gate_inp.weight") == 0)        L->ffn_gate_inp = ptr;
    else if (strcmp(sub, "ffn_gate_exps.weight") == 0)       { L->ffn_gate_exps = ptr; L->gate_up_type = d->type; }
    else if (strcmp(sub, "ffn_up_exps.weight") == 0)         { L->ffn_up_exps = ptr; }
    else if (strcmp(sub, "ffn_down_exps.weight") == 0)       { L->ffn_down_exps = ptr; L->down_type = d->type; }
    else if (strcmp(sub, "ffn_gate_inp_shexp.weight") == 0)  L->ffn_gate_inp_shexp = ptr;
    else if (strcmp(sub, "ffn_gate_shexp.weight") == 0)      { L->ffn_gate_shexp = ptr; L->fmt_shexp_gu = fmt; }
    else if (strcmp(sub, "ffn_up_shexp.weight") == 0)        L->ffn_up_shexp = ptr;
    else if (strcmp(sub, "ffn_down_shexp.weight") == 0)      { L->ffn_down_shexp = ptr; L->fmt_shexp_dn = fmt; }
    else if (strcmp(sub, "nextn.eh_proj.weight") == 0)       { L->nextn_eh_proj = ptr;     L->fmt_eh_proj = fmt; }
    else if (strcmp(sub, "nextn.enorm.weight") == 0)         L->nextn_enorm = ptr;
    else if (strcmp(sub, "nextn.hnorm.weight") == 0)         L->nextn_hnorm = ptr;
    else if (strcmp(sub, "nextn.hc_head_norm.weight") == 0)  L->nextn_hc_head_norm = ptr;
    else if (strcmp(sub, "nextn.hc_head_down.weight") == 0)  { L->nextn_hc_head_down = ptr; L->fmt_nextn_hc_dn = fmt; }
    else if (strcmp(sub, "nextn.hc_head_up.weight") == 0)    { L->nextn_hc_head_up = ptr;   L->fmt_nextn_hc_up = fmt; }
}

/* ---------------- Bounded GPU LRU Expert Cache (v5 UD-IQ4_XS) ---------------- */

static inline void lru_move_to_head(qwen4_engine *e, int32_t sl) {
    if (sl == e->lru_head) return;
    int32_t p = e->lru_prev[sl], n = e->lru_next[sl];
    if (p >= 0) e->lru_next[p] = n;
    if (n >= 0) e->lru_prev[n] = p;
    else e->lru_tail = p;
    e->lru_prev[sl] = -1;
    e->lru_next[sl] = e->lru_head;
    if (e->lru_head >= 0) e->lru_prev[e->lru_head] = sl;
    else e->lru_tail = sl;
    e->lru_head = sl;
}

static inline void lru_move_to_tail(qwen4_engine *e, int32_t sl) {
    if (sl == e->lru_tail) return;
    int32_t p = e->lru_prev[sl], n = e->lru_next[sl];
    if (p >= 0) e->lru_next[p] = n;
    else e->lru_head = n;
    if (n >= 0) e->lru_prev[n] = p;
    e->lru_next[sl] = -1;
    e->lru_prev[sl] = e->lru_tail;
    if (e->lru_tail >= 0) e->lru_next[e->lru_tail] = sl;
    else e->lru_head = sl;
    e->lru_tail = sl;
}

static void read_drm_gtt_info(size_t *total_out, size_t *used_out) {
    *total_out = 0;
    *used_out  = 0;
    for (int c = 0; c < 8; c++) {
        char pt[128], pu[128];
        snprintf(pt, sizeof(pt), "/sys/class/drm/card%d/device/mem_info_gtt_total", c);
        snprintf(pu, sizeof(pu), "/sys/class/drm/card%d/device/mem_info_gtt_used", c);
        FILE *ft = fopen(pt, "r");
        if (!ft) continue;
        unsigned long long tot = 0, used = 0;
        if (fscanf(ft, "%llu", &tot) == 1 && tot > 0) {
            fclose(ft);
            FILE *fu = fopen(pu, "r");
            if (fu) { (void)fscanf(fu, "%llu", &used); fclose(fu); }
            *total_out = (size_t)tot;
            *used_out  = (size_t)used;
            return;
        }
        fclose(ft);
    }
}

static int init_moe_expert_cache(qwen4_engine *e) {
    /* Leave >= 128 MiB inside vram_cap (which already reserves >= 512 MiB for Wayland) for KV pages,
     * leave >= 1.56 GiB FREE AMDGPU GTT headroom for lazy 128k KV pages (avoiding TTM ENOMEM),
     * and leave >= 2.5 GiB Linux MemAvailable for OS + desktop + clean Linux page cache (L2 expert store) */
    uint32_t slab_bytes = e->moe_slab_bytes ? e->moe_slab_bytes : Q4F_SLAB_EXP_BYTES;
    uint32_t max_experts = (e->moe_n_cached_layers > 0u) ? (e->moe_n_cached_layers * 256u) : 10240u;

    size_t vram_avail = (e->hsa.vram_cap > e->hsa.vram_used + (128ULL << 20))
                        ? (e->hsa.vram_cap - e->hsa.vram_used - (128ULL << 20)) : 0ULL;
    size_t mem_avail  = q4e_read_mem_available_bytes();
    size_t gtt_by_ram = (mem_avail > (2560ULL << 20)) ? (mem_avail - (2560ULL << 20)) : 0ULL;

    size_t gtt_total = 0, gtt_used = 0;
    read_drm_gtt_info(&gtt_total, &gtt_used);
    size_t gtt_used_eff = e->hsa.sys_used + (96ULL << 20);
    if (gtt_used > gtt_used_eff) gtt_used_eff = gtt_used;
    size_t gtt_res_mb = 960ULL; /* ~39 lazy KV pages (~80K context) + Wayland GTT headroom */
    const char *env_gres = getenv("Q4_GTT_RESERVE_MB");
    if (env_gres && atoi(env_gres) >= 256) gtt_res_mb = (size_t)atoi(env_gres);
    const size_t gtt_kv_reserve = gtt_res_mb << 20;
    size_t gtt_by_ttm = (gtt_total > gtt_used_eff + gtt_kv_reserve)
                        ? (gtt_total - gtt_used_eff - gtt_kv_reserve) : 0ULL;

    size_t gtt_avail = gtt_by_ram;
    if (gtt_total > 0 && gtt_by_ttm < gtt_avail) gtt_avail = gtt_by_ttm;
    if (gtt_avail > (6656ULL << 20)) gtt_avail = (6656ULL << 20);

    size_t target_bytes = vram_avail + gtt_avail;
    const char *env_mb = getenv("Q4_EXPERT_CACHE_MB");
    if (env_mb && atoi(env_mb) > 0) {
        target_bytes = (size_t)atoi(env_mb) << 20;
    }
    uint32_t target_slots = (uint32_t)(target_bytes / slab_bytes);
    if (target_slots < 384u)        target_slots = 384u;
    if (target_slots > max_experts) target_slots = max_experts;

    e->exp_slot_ptrs = calloc(target_slots, sizeof(uint8_t *));
    uint32_t allocated = 0, vram_slots = 0, gtt_slots = 0;
    bool try_vram = (e->hsa.drm != NULL && vram_avail >= (64ULL * slab_bytes));

    while (allocated < target_slots && e->n_exp_pool_allocs < 32) {
        uint32_t rem = target_slots - allocated;
        uint32_t chunk_slots = (rem > 512u) ? 512u : rem; /* <= 832 MiB/BO (< 1 GiB) */
        if (try_vram) {
            size_t vleft = (e->hsa.vram_cap > e->hsa.vram_used + (128ULL << 20))
                           ? (e->hsa.vram_cap - e->hsa.vram_used - (128ULL << 20)) : 0ULL;
            uint32_t vs = (uint32_t)(vleft / slab_bytes);
            if (vs < 32u) {
                try_vram = false;
            } else if (vs < chunk_slots) {
                chunk_slots = vs;
            }
        }
        size_t chunk_bytes = (size_t)chunk_slots * slab_bytes;
        uint64_t vb = e->hsa.vram_used;
        uint8_t *ptr = hsa_rt_alloc_device(&e->hsa, chunk_bytes, try_vram);
        if (!ptr) {
            if (try_vram) { try_vram = false; continue; }
            if (chunk_slots > 128u) { target_slots = allocated + 128u; continue; }
            break;
        }
        bool got_vram = (e->hsa.vram_used > vb);
        if (try_vram && !got_vram) try_vram = false;
        e->exp_pool_allocs[e->n_exp_pool_allocs++] = ptr;
        for (uint32_t i = 0; i < chunk_slots; i++) {
            e->exp_slot_ptrs[allocated + i] = ptr + (size_t)i * slab_bytes;
        }
        allocated += chunk_slots;
        if (got_vram) vram_slots += chunk_slots; else gtt_slots += chunk_slots;
    }
    if (allocated < 256u) {
        fprintf(stderr, "[qwen4-fast] ERROR: could only allocate %u GPU expert cache slots (need >= 256)\n", allocated);
        return -1;
    }

    e->exp_n_slots = allocated;
    e->slot_to_key = malloc(allocated * sizeof(int32_t));
    e->lru_prev    = malloc(allocated * sizeof(int32_t));
    e->lru_next    = malloc(allocated * sizeof(int32_t));
    e->slot_stamp  = calloc(allocated, sizeof(uint32_t));
    e->slot_hot    = calloc(allocated, sizeof(uint8_t));
    for (int il = 0; il < 40; il++) {
        for (int ei = 0; ei < 256; ei++) e->exp_to_slot[il][ei] = -1;
    }
    for (uint32_t s = 0; s < allocated; s++) {
        e->slot_to_key[s] = -1;
        e->lru_prev[s]    = (s > 0u) ? (int32_t)(s - 1u) : -1;
        e->lru_next[s]    = (s + 1u < allocated) ? (int32_t)(s + 1u) : -1;
    }
    e->lru_head  = 0;
    e->lru_tail  = (int32_t)(allocated - 1u);
    e->lru_epoch = 0;

    fprintf(stderr, "[qwen4-fast] GPU LRU Expert Cache (%u layers, %.3f MiB/exp): %u slots = %.2f GiB (%.2f VRAM + %.2f GTT, %.1f%% of %u experts; GTT cap=%.2f GiB, free~%.2f GiB)\n",
            e->moe_n_cached_layers, (double)slab_bytes / (1024.0 * 1024.0),
            allocated,
            (double)allocated * slab_bytes / (1024.0 * 1024.0 * 1024.0),
            (double)vram_slots * slab_bytes / (1024.0 * 1024.0 * 1024.0),
            (double)gtt_slots  * slab_bytes / (1024.0 * 1024.0 * 1024.0),
            100.0 * (double)allocated / (double)max_experts, max_experts,
            (double)gtt_total / (1024.0 * 1024.0 * 1024.0),
            (gtt_total > gtt_used_eff + (size_t)gtt_slots * slab_bytes)
                ? (double)(gtt_total - gtt_used_eff - (size_t)gtt_slots * slab_bytes) / (1024.0 * 1024.0 * 1024.0) : 0.0);
    return 0;
}

uint32_t q4e_resolve_moe_experts(qwen4_engine *e, int il, uint32_t B, bool *has_sc_out, bool *has_wm_out) {
    hsa_rt_sync(&e->hsa);
    uint32_t U = e->buf_n_uniq[0];
    if (U > 256u) U = 256u;
    uint32_t ep = ++e->lru_epoch;
    if (ep == 0u) {
        memset(e->slot_stamp, 0, e->exp_n_slots * sizeof(uint32_t));
        ep = ++e->lru_epoch;
    }

    uint32_t miss_u[256], miss_eid[256], miss_cnt[256], n_miss = 0;
    bool has_sc = false, has_wm = false;
    bool is_dec = (B <= 16u);

    for (uint32_t u = 0; u < U; u++) {
        uint32_t eid = e->buf_u_eid[u] & 255u;
        uint32_t cnt = e->buf_u_cnt[u];
        if (cnt < 16u) has_sc = true; else has_wm = true;
        int32_t sl = e->exp_to_slot[il][eid];
        if (sl >= 0) {
            e->exp_hits++;
            if (is_dec) e->exp_dec_hits++;
            e->slot_stamp[sl] = ep;
            if (e->slot_hot[sl] < 3u) e->slot_hot[sl]++;
            lru_move_to_head(e, sl);
            e->d_exp_ptrs[u] = (uint64_t)(uintptr_t)e->exp_slot_ptrs[sl];
        } else {
            miss_u[n_miss]   = u;
            miss_eid[n_miss] = eid;
            miss_cnt[n_miss] = cnt;
            n_miss++;
        }
    }

    if (n_miss > 0u) {
        double tm0 = q4e_now_s();
        int32_t miss_sl[256];
        /* Scan-resistant Second-Chance LRU eviction: hot experts (slot_hot > 0) get rescued to head
         * so prefill scans & 1-hit tails never thrash hot decode experts */
        for (uint32_t mi = 0; mi < n_miss; mi++) {
            int32_t sl = -1;
            uint32_t steps = 0;
            int32_t cand = e->lru_tail;
            while (cand >= 0 && steps < e->exp_n_slots * 4u) {
                int32_t prev_c = e->lru_prev[cand];
                if (e->slot_stamp[cand] != ep) {
                    if (e->slot_hot[cand] == 0u) {
                        sl = cand;
                        break;
                    }
                    e->slot_hot[cand]--;
                    lru_move_to_head(e, cand);
                }
                cand = (prev_c >= 0) ? prev_c : e->lru_tail;
                steps++;
            }
            if (sl < 0) {
                cand = e->lru_tail;
                while (cand >= 0 && e->slot_stamp[cand] == ep) cand = e->lru_prev[cand];
                sl = cand;
            }
            assert(sl >= 0);
            int32_t old_key = e->slot_to_key[sl];
            if (old_key >= 0) e->exp_to_slot[old_key >> 8][old_key & 255] = -1;
            uint32_t eid = miss_eid[mi];
            e->exp_to_slot[il][eid] = sl;
            e->slot_to_key[sl] = (il << 8) | (int32_t)eid;
            e->slot_stamp[sl]  = ep;
            if (B >= 32u && miss_cnt[mi] < 4u) {
                /* Cold prefill tail expert: park at lru_tail so next layer reuses it instead of thrashing */
                e->slot_hot[sl] = 0u;
                lru_move_to_tail(e, sl);
            } else if (B >= 32u) {
                /* Hot Zipf prefill expert: promote to head */
                e->slot_hot[sl] = 1u;
                lru_move_to_head(e, sl);
            } else {
                e->slot_hot[sl] = (miss_cnt[mi] >= 2u) ? 1u : 0u;
                lru_move_to_head(e, sl);
            }
            e->d_exp_ptrs[miss_u[mi]] = (uint64_t)(uintptr_t)e->exp_slot_ptrs[sl];
            miss_sl[mi] = sl;
        }

        /* Parallel direct pread() into GPU slots: avoids page faults and mmap_lock contention */
        uint64_t layer_foff = e->moe_slab_file_off[il];
        size_t slab_bytes = e->moe_slab_bytes ? (size_t)e->moe_slab_bytes : (size_t)Q4F_SLAB_EXP_BYTES;
        int qfd = e->q4f_fd;
        #pragma omp parallel for schedule(dynamic, 1) num_threads(6) if(n_miss >= 2)
        for (uint32_t mi = 0; mi < n_miss; mi++) {
            off_t off = (off_t)(layer_foff + (uint64_t)miss_eid[mi] * slab_bytes);
            uint8_t *dst = e->exp_slot_ptrs[miss_sl[mi]];
            size_t done = 0;
            while (done < slab_bytes) {
                ssize_t r = pread(qfd, dst + done, slab_bytes - done, off + (off_t)done);
                if (r <= 0) {
                    memcpy(dst + done, e->q4f_map + off + done, slab_bytes - done);
                    break;
                }
                done += (size_t)r;
            }
        }
        double dt_ms = (q4e_now_s() - tm0) * 1e3;
        e->exp_misses  += n_miss;
        e->exp_miss_ms += dt_ms;
        if (is_dec) { e->exp_dec_misses += n_miss; e->exp_dec_miss_ms += dt_ms; }
        e->hsa.need_sys_acq = true;
    }

    *has_sc_out = has_sc;
    *has_wm_out = has_wm;
    return U;
}

static void read_exact(int fd, void *dst, size_t nbytes, off_t off) {
    uint8_t *p = (uint8_t *)dst;
    size_t done = 0;
    while (done < nbytes) {
        size_t chunk = (nbytes - done > (64ULL << 20)) ? (64ULL << 20) : (nbytes - done);
        ssize_t r = pread(fd, p + done, chunk, off + (off_t)done);
        if (r <= 0) { perror("pread q4f"); exit(1); }
        done += (size_t)r;
    }
    /* Drop from OS page cache immediately to avoid double-buffering RAM */
    posix_fadvise(fd, off, (off_t)nbytes, POSIX_FADV_DONTNEED);
}

qwen4_engine *qwen4_create(const qwen4_cfg *cfg) {
    double t0 = q4e_now_s();
    if (cfg->lm_mode < Q4_LM_EXACT_FULL || cfg->lm_mode > Q4_LM_2STAGE_Q2F) {
        fprintf(stderr, "[qwen4] FATAL: lm_mode %d does not exist\n", cfg->lm_mode);
        return NULL;
    }
    qwen4_engine *e = calloc(1, sizeof(qwen4_engine));
    e->lm_mode = (q4_lm_mode)cfg->lm_mode;
    e->max_ctx = cfg->max_ctx ? cfg->max_ctx : 131072;
    const char *ev_kvp = getenv("Q4_KV_PAGED");
    e->kv_paged = (ev_kvp && atoi(ev_kvp) == 0) ? 0u : 1u;
    /* Clamp to model native context_length instead of the legacy 64-page/128K cap.
     * KV pages are lazy-allocated, so a larger cap costs nothing until actually used. */
    if (e->max_ctx > Q4_KV_MAX_CTX_TOKENS) {
        fprintf(stderr, "[qwen4] WARNING: --ctx %u exceeds model context_length %u, clamping\n",
                e->max_ctx, Q4_KV_MAX_CTX_TOKENS);
        e->max_ctx = Q4_KV_MAX_CTX_TOKENS;
    }
    e->max_kv_pages = (e->max_ctx + Q4_KV_PAGE_TOKENS - 1u) >> Q4_KV_PAGE_SHIFT;
    if (e->max_kv_pages == 0u) e->max_kv_pages = 1u;

    if (hsa_rt_init(&e->hsa) != 0) { free(e); return NULL; }
    int nk = hsa_rt_load_hsaco(&e->hsa, cfg->hsaco_path);
    if (nk <= 0) { hsa_rt_shutdown(&e->hsa); free(e); return NULL; }

    #define FK(field, name) e->K.field = hsa_rt_find_kernel(&e->hsa, name); if (e->K.field < 0) exit(1);
    FK(quant_x_q8,            "quant_x_q8");
    FK(gemm_q4f_k2048,        "gemm_q4f_k2048");
    e->K.gemm_q4f_k2048_2r  = hsa_rt_find_kernel(&e->hsa, "gemm_q4f_k2048_2r");
    e->K.gemm_q4f_wmma      = hsa_rt_find_kernel(&e->hsa, "gemm_q4f_wmma");
    FK(gemm_q4f_smallk,       "gemm_q4f_smallk");
    FK(hc_down_k8192_q4f,            "hc_down_k8192_q4f");
    FK(hc_up_gate_mix_q4f,           "hc_up_gate_mix_q4f");
    FK(hc_up_gate_mix_quant_q4f,     "hc_up_gate_mix_quant_q4f");
    FK(hc_up_gate_mix_f32_quant_q4f, "hc_up_gate_mix_f32_quant_q4f");
    e->K.hc_up_gate_mix_f32_quant_q4f_wmma = hsa_rt_find_kernel(&e->hsa, "hc_up_gate_mix_f32_quant_q4f_wmma");
    FK(gemm_q3f_k2048,               "gemm_q3f_k2048");
    FK(gemm_q3f_smallk,              "gemm_q3f_smallk");
    FK(hc_up_gate_mix_q3f,           "hc_up_gate_mix_q3f");
    FK(shexp_gate_up_silu_q3f,       "shexp_gate_up_silu_q3f");
    FK(gemm_q2lm_k2048,              "gemm_q2lm_k2048");
    FK(hc_up_gate_mix_q8f,           "hc_up_gate_mix_q8f");
    FK(hc_up_gate_mix_f32_quant_q8f, "hc_up_gate_mix_f32_quant_q8f");
    e->K.hc_up_gate_mix_f32_quant_q8f_wmma = hsa_rt_find_kernel(&e->hsa, "hc_up_gate_mix_f32_quant_q8f_wmma");
    FK(gemm_q8f_k2048,               "gemm_q8f_k2048");
    e->K.gemm_q8f_wmma             = hsa_rt_find_kernel(&e->hsa, "gemm_q8f_wmma");
    e->K.hc_down_k8192_q8f         = hsa_rt_find_kernel(&e->hsa, "hc_down_k8192_q8f");
    e->K.gemm_q8f_smallk           = hsa_rt_find_kernel(&e->hsa, "gemm_q8f_smallk");
    e->K.shexp_gate_up_silu_q8_q8f = hsa_rt_find_kernel(&e->hsa, "shexp_gate_up_silu_q8_q8f");
    e->K.moe_gu_iq4xs_indirect     = hsa_rt_find_kernel(&e->hsa, "moe_gu_iq4xs_indirect");
    e->K.moe_dn_q4k_indirect       = hsa_rt_find_kernel(&e->hsa, "moe_dn_q4k_indirect");
    e->K.moe_gu_iq4xs_wmma_indirect= hsa_rt_find_kernel(&e->hsa, "moe_gu_iq4xs_wmma_indirect");
    e->K.moe_dn_q4k_wmma_indirect  = hsa_rt_find_kernel(&e->hsa, "moe_dn_q4k_wmma_indirect");
    e->K.moe_gu_iq3s_indirect      = hsa_rt_find_kernel(&e->hsa, "moe_gu_iq3s_indirect");
    e->K.moe_dn_iq3s_indirect      = hsa_rt_find_kernel(&e->hsa, "moe_dn_iq3s_indirect");
    e->K.moe_gu_iq3s_wmma_indirect = hsa_rt_find_kernel(&e->hsa, "moe_gu_iq3s_wmma_indirect");
    e->K.moe_dn_iq3s_wmma_indirect = hsa_rt_find_kernel(&e->hsa, "moe_dn_iq3s_wmma_indirect");
    FK(rms_norm_f32,                 "rms_norm_f32");
    FK(rms_norm_quant_q8,            "rms_norm_quant_q8");
    FK(gdn_conv_silu,                "gdn_conv_silu");
    FK(gdn_recurrent_fused,          "gdn_recurrent_fused");
    FK(gdn_rec_fp16_wg512,           "gdn_rec_fp16_wg512");
    FK(gdn_rec_fp16_v2,              "gdn_rec_fp16_v2");
    FK(attn_qk_norm_rope_kv,         "attn_qk_norm_rope_kv");
    FK(kv_compact_alt,               "kv_compact_alt");
    FK(indexer_update_and_q,         "indexer_update_and_q");
    FK(indexer_pool_blocks,          "indexer_pool_blocks");
    FK(indexer_score_pools,          "indexer_score_pools");
    FK(qsa_select_top_cells,         "qsa_select_top_cells");
    FK(flash_attn_gqa_gated,         "flash_attn_gqa_gated");
    FK(flash_attn_gqa_gated_q8,      "flash_attn_gqa_gated_q8");
    FK(flash_attn_gqa_splitk,        "flash_attn_gqa_splitk");
    FK(flash_attn_splitk_reduce_q8,  "flash_attn_splitk_reduce_q8");
    FK(attn_qk_norm_rope_kv_paged,   "attn_qk_norm_rope_kv_paged");
    FK(kv_compact_alt_paged,         "kv_compact_alt_paged");
    FK(indexer_update_and_q_ring,    "indexer_update_and_q_ring");
    FK(indexer_pool_blocks_paged,    "indexer_pool_blocks_paged");
    FK(indexer_score_pools_paged,    "indexer_score_pools_paged");
    e->K.indexer_score_pools_paged_shared = hsa_rt_find_kernel(&e->hsa, "indexer_score_pools_paged_shared");
    FK(flash_attn_gqa_gated_q8_paged,"flash_attn_gqa_gated_q8_paged");
    FK(moe_sum_prompt,               "moe_sum_prompt");
    FK(hc_up_prompt_q4f,             "hc_up_prompt_q4f");
    FK(hc_up_prompt_q8f,             "hc_up_prompt_q8f");
    FK(gemm_prompt_q4f,              "gemm_prompt_q4f");
    FK(gemm_prompt_q8f,              "gemm_prompt_q8f");
    FK(gdn_prompt_wmma,              "gdn_prompt_wmma");
    FK(attn_prompt_q16,              "attn_prompt_q16");
    FK(attn_prompt_union,            "attn_prompt_union");
    FK(flash_attn_prompt_wmma_q8,    "flash_attn_prompt_wmma_q8");
    FK(flash_attn_gqa_splitk_paged,  "flash_attn_gqa_splitk_paged");
    e->K.flash_attn_gqa8_b4_splitk_paged = hsa_rt_find_kernel(&e->hsa, "flash_attn_gqa8_b4_splitk_paged");
    FK(shexp_gate_up_silu_q8_q4f,    "shexp_gate_up_silu_q8_q4f");
    FK(ple_apply_fused,              "ple_apply_fused");
    FK(moe_router_group,             "moe_router_group");
    FK(moe_router_stage1,            "moe_router_stage1");
    FK(moe_router_stage2,            "moe_router_stage2");
    FK(shexp_gate_up_silu_q4f,       "shexp_gate_up_silu_q4f");
    FK(moe_shexp_hc_combine,         "moe_shexp_hc_combine");
    FK(moe_shexp_hc_combine_rms_q8,  "moe_shexp_hc_combine_rms_q8");
    FK(mtp_prep_eh,                  "mtp_prep_eh");
    FK(mtp_prep_eh_q8,               "mtp_prep_eh_q8");
    FK(lm_head_q1f_screen,    "lm_head_q1f_screen");
    FK(lm_head_q1f_top,       "lm_head_q1f_top");
    FK(lm_head_q1f_top_b1,    "lm_head_q1f_top_b1");
    FK(lm_head_q2f_screen,    "lm_head_q2f_screen");
    FK(lm_head_q2lm_screen,   "lm_head_q2lm_screen");
    FK(lm_head_q2lm_top,      "lm_head_q2lm_top");
    FK(lm_select_top_pairs,   "lm_select_top_pairs");
    FK(lm_head_q5k_exact,     "lm_head_q5k_exact");
    FK(top2_per_chunk1024,    "top2_per_chunk1024");
    FK(lm_hist_max,           "lm_hist_max");
    FK(lm_hist_build,         "lm_hist_build");
    FK(lm_hist_collect,       "lm_hist_collect");

    e->K.moe_gu[Q4F_T_Q4F]     = hsa_rt_find_kernel(&e->hsa, "moe_gu_q4f");
    e->K.moe_gu[Q4F_T_Q3F]     = hsa_rt_find_kernel(&e->hsa, "moe_gu_q3f");
    e->K.moe_gu[Q4F_T_Q2LM]    = hsa_rt_find_kernel(&e->hsa, "moe_gu_q2lm");
    e->K.moe_gu[Q4F_T_IQ1_S]   = hsa_rt_find_kernel(&e->hsa, "moe_gu_iq1s");
    e->K.moe_gu[Q4F_T_IQ1_M]   = hsa_rt_find_kernel(&e->hsa, "moe_gu_iq1m");
    e->K.moe_gu[Q4F_T_IQ2_XXS] = hsa_rt_find_kernel(&e->hsa, "moe_gu_iq2xxs");
    e->K.moe_gu[Q4F_T_IQ2_XS]  = hsa_rt_find_kernel(&e->hsa, "moe_gu_iq2xs");
    e->K.moe_gu[Q4F_T_IQ2_S]   = hsa_rt_find_kernel(&e->hsa, "moe_gu_iq2s");
    e->K.moe_gu[Q4F_T_IQ3_XXS] = hsa_rt_find_kernel(&e->hsa, "moe_gu_iq3xxs");
    e->K.moe_gu[Q4F_T_IQ3_S]   = hsa_rt_find_kernel(&e->hsa, "moe_gu_iq3s");

    e->K.moe_dn[Q4F_T_Q4F]     = hsa_rt_find_kernel(&e->hsa, "moe_dn_q4f");
    e->K.moe_dn[Q4F_T_Q3F]     = hsa_rt_find_kernel(&e->hsa, "moe_dn_q3f");
    e->K.moe_dn[Q4F_T_Q2LM]    = hsa_rt_find_kernel(&e->hsa, "moe_dn_q2lm");
    e->K.moe_dn[Q4F_T_IQ1_S]   = hsa_rt_find_kernel(&e->hsa, "moe_dn_iq1s");
    e->K.moe_dn[Q4F_T_IQ1_M]   = hsa_rt_find_kernel(&e->hsa, "moe_dn_iq1m");
    e->K.moe_dn[Q4F_T_IQ2_XXS] = hsa_rt_find_kernel(&e->hsa, "moe_dn_iq2xxs");
    e->K.moe_dn[Q4F_T_IQ2_XS]  = hsa_rt_find_kernel(&e->hsa, "moe_dn_iq2xs");
    e->K.moe_dn[Q4F_T_IQ2_S]   = hsa_rt_find_kernel(&e->hsa, "moe_dn_iq2s");
    e->K.moe_dn[Q4F_T_IQ3_XXS] = hsa_rt_find_kernel(&e->hsa, "moe_dn_iq3xxs");
    e->K.moe_dn[Q4F_T_IQ3_S]   = hsa_rt_find_kernel(&e->hsa, "moe_dn_iq3s");

    for (int i = 0; i < 16; i++) { e->K.moe_gu_wmma[i] = -1; e->K.moe_dn_wmma[i] = -1; e->K.moe_gu_prompt[i] = -1; e->K.moe_dn_prompt[i] = -1; }
    static const struct { uint32_t type; const char *gu, *dn; } prompt_moe[] = {
        { Q4F_T_IQ2_XXS, "moe_gu_prompt_iq2xxs", "moe_dn_prompt_iq2xxs" }, { Q4F_T_IQ2_XS,  "moe_gu_prompt_iq2xs",  "moe_dn_prompt_iq2xs" },
        { Q4F_T_IQ2_S,   "moe_gu_prompt_iq2s",   "moe_dn_prompt_iq2s" },   { Q4F_T_IQ3_XXS, "moe_gu_prompt_iq3xxs", "moe_dn_prompt_iq3xxs" },
        { Q4F_T_IQ3_S,   "moe_gu_prompt_iq3s",   "moe_dn_prompt_iq3s" },
    };
    for (size_t i = 0; i < sizeof(prompt_moe) / sizeof(prompt_moe[0]); i++) {
        e->K.moe_gu_prompt[prompt_moe[i].type] = hsa_rt_find_kernel(&e->hsa, prompt_moe[i].gu);
        e->K.moe_dn_prompt[prompt_moe[i].type] = hsa_rt_find_kernel(&e->hsa, prompt_moe[i].dn);
    }
    e->K.moe_gu_wmma[Q4F_T_IQ3_S]   = hsa_rt_find_kernel(&e->hsa, "moe_gu_iq3s_wmma");
    e->K.moe_gu_wmma[Q4F_T_IQ3_XXS] = hsa_rt_find_kernel(&e->hsa, "moe_gu_iq3xxs_wmma");
    e->K.moe_gu_wmma[Q4F_T_IQ2_XXS] = hsa_rt_find_kernel(&e->hsa, "moe_gu_iq2xxs_wmma");
    e->K.moe_gu_wmma[Q4F_T_IQ2_S]   = hsa_rt_find_kernel(&e->hsa, "moe_gu_iq2s_wmma");
    e->K.moe_gu_wmma[Q4F_T_IQ2_XS]  = hsa_rt_find_kernel(&e->hsa, "moe_gu_iq2xs_wmma");
    e->K.moe_dn_wmma[Q4F_T_IQ3_S]   = hsa_rt_find_kernel(&e->hsa, "moe_dn_iq3s_wmma");
    e->K.moe_dn_wmma[Q4F_T_IQ3_XXS] = hsa_rt_find_kernel(&e->hsa, "moe_dn_iq3xxs_wmma");
    e->K.moe_dn_wmma[Q4F_T_IQ2_XXS] = hsa_rt_find_kernel(&e->hsa, "moe_dn_iq2xxs_wmma");
    e->K.moe_dn_wmma[Q4F_T_IQ2_S]   = hsa_rt_find_kernel(&e->hsa, "moe_dn_iq2s_wmma");
    e->K.moe_dn_wmma[Q4F_T_IQ2_XS]  = hsa_rt_find_kernel(&e->hsa, "moe_dn_iq2xs_wmma");
    #undef FK

    /* Open .q4f and read header + tensor descriptors */
    int fd = open(cfg->q4f_path, O_RDONLY);
    if (fd < 0) { perror("open q4f"); return NULL; }
    read_exact(fd, &e->hdr, sizeof(q4f_header), 0);
    if (e->hdr.magic != Q4F_MAGIC) { fprintf(stderr, "Bad q4f magic\n"); close(fd); return NULL; }
    if (!q4e_ngram_table_ok(cfg->ngram_gguf_path, &e->hdr)) { close(fd); qwen4_destroy(e); return NULL; }

    /* Version >= 2 (.q4f v4/v4b): switch all Q3F kernels to byte-interleaved Q3F_v2 (no spread4_to_b04) */
    e->K.gemm_q3f_k2048_2r = -1;
    e->K.gemm_q3f_k4096_2r = -1;
    e->K.gemm_q3f_k4096_1r = -1;
    e->K.hc_up_gate_mix_quant_q3f = -1;
    e->K.hc_up_gate_mix_f32_quant_q3f = -1;
    e->K.shexp_gate_up_silu_q8_q3f = -1;
    if (e->hdr.version >= 2u) {
        e->K.gemm_q3f_k2048               = hsa_rt_find_kernel(&e->hsa, "gemm_q3f2_k2048");
        e->K.gemm_q3f_k2048_2r            = hsa_rt_find_kernel(&e->hsa, "gemm_q3f2_k2048_2r");
        e->K.gemm_q3f_k4096_2r            = hsa_rt_find_kernel(&e->hsa, "gemm_q3f2_k4096_2r");
        e->K.gemm_q3f_k4096_1r            = hsa_rt_find_kernel(&e->hsa, "gemm_q3f2_k4096_1r");
        e->K.gemm_q3f_smallk              = hsa_rt_find_kernel(&e->hsa, "gemm_q3f2_smallk");
        e->K.hc_up_gate_mix_quant_q3f     = hsa_rt_find_kernel(&e->hsa, "hc_up_gate_mix_quant_q3f2");
        e->K.hc_up_gate_mix_f32_quant_q3f = hsa_rt_find_kernel(&e->hsa, "hc_up_gate_mix_f32_quant_q3f2");
        e->K.shexp_gate_up_silu_q3f    = hsa_rt_find_kernel(&e->hsa, "shexp_gate_up_silu_q3f2");
        e->K.shexp_gate_up_silu_q8_q3f = hsa_rt_find_kernel(&e->hsa, "shexp_gate_up_silu_q8_q3f2");
        e->K.moe_gu[Q4F_T_Q3F]         = hsa_rt_find_kernel(&e->hsa, "moe_gu_q3f2");
        e->K.moe_dn[Q4F_T_Q3F]         = hsa_rt_find_kernel(&e->hsa, "moe_dn_q3f2");
    }

    q4f_tensor_desc *descs = malloc(e->hdr.n_tensors * sizeof(q4f_tensor_desc));
    read_exact(fd, descs, e->hdr.n_tensors * sizeof(q4f_tensor_desc), (off_t)sizeof(q4f_header));

    /* Map recurrent vs full-attention indices */
    int ri = 0, ai = 0;
    for (uint32_t il = 0; il < e->hdr.n_layer_all; il++) {
        if (e->hdr.is_recurrent[il]) { e->recr_idx[il] = ri++; e->attn_idx[il] = -1; }
        else                         { e->recr_idx[il] = -1;   e->attn_idx[il] = ai++; }
    }
    assert(ri == 30 && ai == 11);

    /* Smart VRAM + GTT/SYS placement on Strix Point APU:
     *   - Under DRM backend (e->hsa.drm != NULL): unlock up to ~4.0+ GiB of unused BIOS UMA VRAM
     *     (keeps system RAM free). Place ALL hot dense weights (~1.3 GiB) +
     *     ALL KV/indexer caches (~0.43+ GiB) + hot MoE slabs into VRAM, and overflow remaining
     *     MoE weights into <= 1 GiB GTT slabs (~5.5 GiB Linux RAM instead of 9.87 GiB).
     *   - Under HSA fallback: place all active weights in a single SYS_RAM_COARSE slab.
     *   - Keep output.weight (350 MB Q5_K) on CPU mmap(MADV_RANDOM) unless cfg->lm_mode == Q4_LM_EXACT_FULL
     *   - Skip output.q2f (159 MB) unless cfg->lm_mode == Q4_LM_2STAGE_Q2F
     */
    bool use_drm_vram = (e->hsa.drm != NULL && e->hsa.vram_cap > (512ULL << 20));
    int *t_slab = malloc(e->hdr.n_tensors * sizeof(int));
    uint64_t *slab_off = calloc(e->hdr.n_tensors, sizeof(uint64_t));
    uint64_t output_q5k_file_off = 0;
    uint64_t first_slab_file_off = 0;

    const char *ev_dq1 = getenv("Q4_DRAFT_Q1F");
    bool skip_draft_q2lm = (ev_dq1 && atoi(ev_dq1) > 0);
    const char *ev_sf16 = getenv("Q4_SSM_FP16");
    e->ssm_fp16 = (ev_sf16 && atoi(ev_sf16) > 0) ? 1u : 0u;

    for (uint32_t i = 0; i < e->hdr.n_tensors; i++) {
        t_slab[i] = -1;
        if ((descs[i].type == Q4F_T_MOE_SLAB || descs[i].type == Q4F_T_MOE_SLAB_IQ3S) &&
            strncmp(descs[i].name, "blk.", 4) == 0) {
            int il = atoi(descs[i].name + 4);
            if (il >= 0 && il < 40) {
                uint64_t foff = e->hdr.data_offset + descs[i].offset;
                e->moe_cached = 1u;
                e->moe_slab_bytes = (descs[i].type == Q4F_T_MOE_SLAB_IQ3S) ? Q4F_IQ3S_EXP_BYTES : Q4F_SLAB_EXP_BYTES;
                e->moe_n_cached_layers++;
                e->moe_slab_file_off[il] = foff;
                e->layers[il].gate_up_type = descs[i].type;
                e->layers[il].down_type    = descs[i].type;
                if (first_slab_file_off == 0u || foff < first_slab_file_off) first_slab_file_off = foff;
            }
            t_slab[i] = -2;
            continue;
        }
        if (strcmp(descs[i].name, "output.weight") == 0) {
            output_q5k_file_off = e->hdr.data_offset + descs[i].offset;
            e->output_is_q6k = (descs[i].type == Q4F_T_Q6_K) ? 1u : 0u;
            if (cfg->lm_mode == Q4_LM_EXACT_FULL && e->output_is_q6k) {
                fprintf(stderr, "[qwen4] FATAL: lm_mode 0 needs an output layer in Q5_K, this file has Q6_K\n");
                qwen4_destroy(e);
                return NULL;
            }
            if (cfg->lm_mode != Q4_LM_EXACT_FULL || e->output_is_q6k) { t_slab[i] = -2; continue; }
        }
        if (strcmp(descs[i].name, "output.q2f") == 0 && cfg->lm_mode != Q4_LM_2STAGE_Q2F) {
            t_slab[i] = -2;
            continue;
        }
        if (skip_draft_q2lm && (strcmp(descs[i].name, "output.draft_q2lm") == 0 ||
                                strcmp(descs[i].name, "output.draft_q4f") == 0)) {
            t_slab[i] = -2;
            continue;
        }
    }

    size_t slab_sz[64] = {0};
    bool   slab_vram[64] = {false};
    int    n_slabs = 0;

    if (use_drm_vram) {
        /* Reserve space in VRAM for rope_cs + initial warm KV pages (or full dense KV if !kv_paged) */
        size_t kv_vram_need;
        if (e->kv_paged) {
            uint32_t warm_pg = (e->max_kv_pages < 2u) ? e->max_kv_pages : 2u;
            kv_vram_need = (size_t)e->max_ctx * 64u * 4u
                         + (size_t)warm_pg * Q4_KV_PAGE_BYTES
                         + (16ULL << 20);
        } else {
            kv_vram_need = (size_t)e->max_ctx * 64u * 4u
                         + 11ULL * ((size_t)e->max_ctx * (512u * 2u + 512u * 2u + 128u * 2u)
                                    + (size_t)(e->max_ctx / 4u) * 128u * 2u)
                         + (64ULL << 20);
        }
        if (cfg->dflash_gguf_path && cfg->dflash_gguf_path[0]) {
            kv_vram_need += (168ULL << 20); /* Keep 154 MiB Sagittarius-A DFlash2 + ring KV 100% in VRAM */
        }
        size_t w_vram_budget = (e->hsa.vram_cap > kv_vram_need) ? (e->hsa.vram_cap - kv_vram_need) : 0ULL;
        const size_t MAX_SLAB = (1024ULL << 20); /* <= 1 GiB slabs for clean 2 MiB huge pages & zero frag */
        size_t vram_planned = 0;
        int cur_vram_slab = -1, cur_gtt_slab = -1;

        /* Pass 0: ALL dense (non-MoE) weights first -> guaranteed 100% in fast BIOS UMA VRAM
         * Pass 1: MoE expert weights -> fill remaining VRAM budget, then spill into <= 1 GiB GTT slabs */
        for (int pass = 0; pass < 2; pass++) {
            for (uint32_t i = 0; i < e->hdr.n_tensors; i++) {
                if (t_slab[i] == -2) continue;
                bool is_moe = (strstr(descs[i].name, "_exps") != NULL);
                if ((pass == 0 && is_moe) || (pass == 1 && !is_moe)) continue;
                size_t nb = (descs[i].nbytes + 255ULL) & ~255ULL;
                bool put_vram = (vram_planned + nb <= w_vram_budget);
                int *cur = put_vram ? &cur_vram_slab : &cur_gtt_slab;
                if (*cur < 0 || slab_sz[*cur] + nb > MAX_SLAB) {
                    if (n_slabs >= 64) { fprintf(stderr, "Too many weight slabs\n"); return NULL; }
                    *cur = n_slabs++;
                    slab_sz[*cur] = 0;
                    slab_vram[*cur] = put_vram;
                }
                t_slab[i]   = *cur;
                slab_off[i] = slab_sz[*cur];
                slab_sz[*cur] += nb;
                if (put_vram) vram_planned += nb;
            }
        }
    } else {
        size_t sys_sz = 0;
        for (uint32_t i = 0; i < e->hdr.n_tensors; i++) {
            if (t_slab[i] == -2) continue;
            size_t nb = (descs[i].nbytes + 255ULL) & ~255ULL;
            t_slab[i] = 0;
            slab_off[i] = sys_sz;
            sys_sz += nb;
        }
        if (sys_sz > 0) { slab_sz[0] = sys_sz; slab_vram[0] = false; n_slabs = 1; }
    }

    e->w_allocs = calloc(64, sizeof(void *));
    uint8_t *slab_ptrs[64] = {NULL};
    for (int s = 0; s < n_slabs; s++) {
        slab_ptrs[s] = hsa_rt_alloc_device(&e->hsa, slab_sz[s], slab_vram[s]);
        if (!slab_ptrs[s]) {
            fprintf(stderr, "Failed allocating weight slab %d (%.2fG, vram=%d)\n", s, slab_sz[s]/1e9, (int)slab_vram[s]);
            return NULL;
        }
        e->w_allocs[e->n_w_allocs++] = slab_ptrs[s];
    }

    /* Use a 4 MiB bounce buffer for VRAM WC mappings so pread never hits VM_PFNMAP EFAULT */
    size_t bounce_sz = 4ULL << 20;
    uint8_t *bounce = use_drm_vram ? malloc(bounce_sz) : NULL;
    for (uint32_t i = 0; i < e->hdr.n_tensors; i++) {
        if (t_slab[i] < 0) continue;
        int s = t_slab[i];
        uint8_t *dst = slab_ptrs[s] + slab_off[i];
        if (bounce && slab_vram[s]) {
            size_t rem = (size_t)descs[i].nbytes;
            off_t  off = (off_t)(e->hdr.data_offset + descs[i].offset);
            size_t pos = 0;
            while (rem > 0) {
                size_t ch = rem > bounce_sz ? bounce_sz : rem;
                read_exact(fd, bounce, ch, off + (off_t)pos);
                memcpy(dst + pos, bounce, ch);
                pos += ch; rem -= ch;
            }
        } else {
            read_exact(fd, dst, (size_t)descs[i].nbytes, (off_t)(e->hdr.data_offset + descs[i].offset));
        }
        bind_tensor(e, &descs[i], dst);
    }
    free(bounce);
    /* Drop copied dense .q4f pages from OS page cache (keep v5 MoE slab range eligible for OS L2 cache) */
    if (e->moe_cached && first_slab_file_off > 0u) {
        posix_fadvise(fd, 0, (off_t)first_slab_file_off, POSIX_FADV_DONTNEED);
    } else {
        posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    }

    /* mmap .q4f for zero-RAM CPU Stage-2 exact Q5_K/Q6_K scoring & v5 MoE slab reads */
    struct stat stq; fstat(fd, &stq);
    e->q4f_fd = fd;
    e->q4f_sz = (size_t)stq.st_size;
    e->q4f_map = mmap(NULL, e->q4f_sz, PROT_READ, MAP_PRIVATE, e->q4f_fd, 0);
    if (e->moe_cached && first_slab_file_off > 0u) {
        madvise((void *)e->q4f_map, (size_t)first_slab_file_off, MADV_RANDOM);
        /* Leave MoE slab range [first_slab_file_off .. end] as MADV_NORMAL for fast 1.625 MiB readahead */
    } else {
        madvise((void *)e->q4f_map, e->q4f_sz, MADV_RANDOM);
    }
    e->output_q5k_mmap = e->q4f_map + output_q5k_file_off;
    free(descs); free(t_slab); free(slab_off);

    /* mmap shard 1 for fast CPU token_embd lookup (BF16 / Q5_K / Q6_K / Q8_0 / IQ4_NL / F32, no GPU RAM) */
    e->s1_fd = open(cfg->shard1_gguf_path, O_RDONLY);
    struct stat st1;
    if (e->s1_fd < 0 || fstat(e->s1_fd, &st1) != 0) { perror(cfg->shard1_gguf_path); qwen4_destroy(e); return NULL; }
    e->s1_sz = (size_t)st1.st_size;
    e->s1_map = mmap(NULL, e->s1_sz, PROT_READ, MAP_PRIVATE, e->s1_fd, 0);
    madvise((void *)e->s1_map, e->s1_sz, MADV_RANDOM);
    if (e->s1_map == MAP_FAILED) { perror("mmap shard 1"); e->s1_map = NULL; qwen4_destroy(e); return NULL; }
    uint64_t embd_off = 0;
    if (!q4e_gguf_find_tensor(e->s1_map, e->s1_sz, "token_embd.weight", &e->tok_embd_ggml_type, &embd_off) ||
        embd_off != e->hdr.token_embd_gguf_off) {
        fprintf(stderr, "[qwen4] FATAL: %s is not the GGUF file that %s was packed from\n", cfg->shard1_gguf_path, cfg->q4f_path);
        qwen4_destroy(e);
        return NULL;
    }
    switch (e->tok_embd_ggml_type) {
    case 0u: case 8u: case 13u: case 14u: case 20u: case 30u: break;
    default:
        fprintf(stderr, "[qwen4] FATAL: token_embd.weight has ggml type %u, which has no decoder\n", e->tok_embd_ggml_type);
        qwen4_destroy(e);
        return NULL;
    }
    e->tok_embd_raw = e->s1_map + embd_off;

    /* Load tokenizer & PLE n-gram cache */
    e->tok = q4_tok_load_gguf(cfg->shard1_gguf_path);
    e->ple = ple_cache_create(cfg->ngram_gguf_path, &e->hdr);

    /* Precompute exact IEEE NEOX RoPE table [max_ctx, 32] (cos, sin) */
    e->rope_cs = hsa_rt_alloc_device(&e->hsa, (size_t)e->max_ctx * 32 * 2 * sizeof(float), use_drm_vram);
    for (uint32_t p = 0; p < e->max_ctx; p++) {
        for (uint32_t i = 0; i < 32; i++) {
            double theta = (double)p * pow((double)e->hdr.rope_freq_base, -2.0 * (double)i / (double)e->hdr.rope_dim);
            e->rope_cs[(size_t)p * 64 + i * 2 + 0] = (float)cos(theta);
            e->rope_cs[(size_t)p * 64 + i * 2 + 1] = (float)sin(theta);
        }
    }

    /* Allocate KV & Indexer caches:
     *   - Paged quantized mode (default): lazy 20 MiB pages (2048 tok/page, Q8_0 K + Q4_1 V + FP16 idx_k_pool)
     *     plus a 64-token ring idx_k_raw (176 KiB total) -> supports 128k context in <= 1.25 GiB (20 MiB startup)
     *   - Legacy FP16 dense mode (Q4_KV_PAGED=0): pre-allocates full dense FP16 caches. */
    if (e->kv_paged) {
        e->kv_pages    = calloc(e->max_kv_pages, sizeof(uint8_t *));
        e->d_kv_pages  = hsa_rt_alloc_device(&e->hsa, (size_t)e->max_kv_pages * sizeof(uint64_t), false);
        if (!e->kv_pages || !e->d_kv_pages) {
            fprintf(stderr, "[qwen4] FATAL: failed allocating KV page table (%u pages)\n", e->max_kv_pages);
            qwen4_destroy(e);
            return NULL;
        }
        memset(e->d_kv_pages, 0, (size_t)e->max_kv_pages * sizeof(uint64_t));
        for (int a = 0; a < 11; a++) {
            e->idx_k_raw[a] = hsa_rt_alloc_device(&e->hsa, Q4_IDX_RAW_RING * 128u * sizeof(uint16_t), false);
            memset(e->idx_k_raw[a], 0, Q4_IDX_RAW_RING * 128u * sizeof(uint16_t));
        }
        q4e_ensure_kv_pages(e, 1u);
    } else {
        for (int a = 0; a < 11; a++) {
            e->k_cache[a]    = hsa_rt_alloc_device(&e->hsa, (size_t)e->max_ctx * 2 * 256 * sizeof(uint16_t), use_drm_vram);
            e->v_cache[a]    = hsa_rt_alloc_device(&e->hsa, (size_t)e->max_ctx * 2 * 256 * sizeof(uint16_t), use_drm_vram);
            e->idx_k_raw[a]  = hsa_rt_alloc_device(&e->hsa, (size_t)e->max_ctx * 128 * sizeof(uint16_t), use_drm_vram);
            e->idx_k_pool[a] = hsa_rt_alloc_device(&e->hsa, (size_t)(e->max_ctx / 4) * 128 * sizeof(uint16_t), use_drm_vram);
        }
    }
    size_t ssm_elem_sz = e->ssm_fp16 ? sizeof(uint16_t) : sizeof(float);
    for (int r = 0; r < 30; r++) {
        e->ssm_state[r]   = hsa_rt_alloc_device(&e->hsa, 32 * 128 * 128 * ssm_elem_sz, false);
        e->conv_state[r]  = hsa_rt_alloc_device(&e->hsa, 3 * 8192 * sizeof(float), false);
        e->conv_pend[r]   = hsa_rt_alloc_device(&e->hsa, 16 * 8192 * sizeof(float), false);
        e->ssm_pend_k[r]  = hsa_rt_alloc_device(&e->hsa, 16 * 32 * 128 * sizeof(float), false);
        e->ssm_pend_v[r]  = hsa_rt_alloc_device(&e->hsa, 16 * 32 * 128 * sizeof(float), false);
        e->ssm_pend_gb[r] = hsa_rt_alloc_device(&e->hsa, 16 * 32 * 2 * sizeof(float), false);
    }
    e->ple_conv_st   = hsa_rt_alloc_device(&e->hsa, 9 * 8192 * sizeof(float), false);
    e->ple_conv_pend = hsa_rt_alloc_device(&e->hsa, Q4_MIX_TILE * 8192 * sizeof(float), false);

    /* Scratch buffers in L1/L2-cached COARSE device memory:
     *   - Dense HC + Router + MoE FFN sized for Q4_PREFILL_BATCH = 1024 (4x MoE reuse)
     *   - Token mixers (PLE / GDN / Full-Attn + QSA) sub-tiled at Q4_MIX_TILE = 256 */
    #define AD(sz) hsa_rt_alloc_device(&e->hsa, (sz), false)
    e->buf_ssm_fork   = AD(32 * 128 * 128 * ssm_elem_sz);
    e->buf_res_hc     = AD(Q4_PREFILL_BATCH * 8192 * 4);
    e->buf_h_nextn    = AD(Q4_MAX_BATCH * 8192 * 4);
    e->buf_mtp_h      = AD(8192 * 4);
    e->buf_mtp_tok_e  = AD(2048 * 4);
    e->buf_mtp_eh     = AD(4 * 4096 * 4);
    e->buf_xn         = AD(Q4_PREFILL_BATCH * 8192 * 4);
    e->buf_lo         = AD(Q4_PREFILL_BATCH * 256 * 4);
    e->buf_inject     = AD(Q4_PREFILL_BATCH * 4 * 4);
    e->buf_cur        = AD(Q4_PREFILL_BATCH * 2048 * 4);
    e->buf_ple_emb    = AD(Q4_PREFILL_BATCH * 2048 * 4);
    e->buf_ple_key    = AD(Q4_MIX_TILE * 8192 * 4);
    e->buf_ple_val    = AD(Q4_MIX_TILE * 2048 * 4);
    e->buf_xq8_8k     = AD(Q4_PREFILL_BATCH * 128 * 72);
    e->buf_xq8_mix    = AD(Q4_MIX_TILE * 64 * 72);
    e->buf_xq8_lo     = AD(Q4_PREFILL_BATCH * 4 * 72);
    e->buf_xq8_shexp  = AD(Q4_PREFILL_BATCH * 8 * 72);
    e->buf_xq8_moe    = AD(Q4_PREFILL_BATCH * 8 * 8 * 72);
    e->buf_qkvz       = AD(Q4_MIX_TILE * 12288 * 4);
    e->buf_ba         = AD(Q4_MIX_TILE * 64 * 4);
    e->buf_qkv_conv   = AD(Q4_MIX_TILE * 8192 * 4);
    e->buf_attn_out   = AD(Q4_MIX_TILE * 4096 * 4);
    e->buf_attn_po    = AD(8ULL * 16 * 16 * 256 * 4);
    e->buf_attn_pml   = AD(16ULL * 16 * 16 * 2 * 4);
    e->buf_q_full     = AD(Q4_MIX_TILE * 8192 * 4);
    e->buf_k_in       = AD(Q4_MIX_TILE * 512 * 4);
    e->buf_v_in       = AD(Q4_MIX_TILE * 512 * 4);
    e->buf_q_rope     = AD(Q4_MIX_TILE * 16 * 256 * 4);
    e->buf_gate_sig   = AD(Q4_MIX_TILE * 4096 * 4);
    e->buf_idx_k      = AD(Q4_MIX_TILE * 128 * 4);
    e->buf_idx_q      = AD(Q4_MIX_TILE * 512 * 4);
    e->buf_idx_q_r    = AD(Q4_MIX_TILE * 512 * 4);
    e->buf_idx_scores = AD((size_t)Q4_MIX_TILE * (e->max_ctx / 4) * 4);
    e->buf_sel_cells  = AD(Q4_MIX_TILE * 2064 * 4);
    e->buf_q16        = AD(Q4_MIX_TILE * 4096 * 2);
    e->buf_pool_list  = AD(Q4_MIX_TILE / 16 * (size_t)Q4_POOL_LIST * 16);
    e->buf_pool_cnt   = AD(Q4_MIX_TILE / 16 * 4);
    e->buf_router     = AD(Q4_PREFILL_BATCH * 256 * 4);
    e->buf_exp_cnt    = AD(256 * 4);
    memset(e->buf_exp_cnt, 0, 256 * 4);
    e->buf_router_ep  = AD(Q4_PREFILL_BATCH * 8 * 4);
    e->buf_router_w   = AD(Q4_PREFILL_BATCH * 8 * 4);
    e->buf_n_uniq     = hsa_rt_alloc_fine(&e->hsa, 256);
    e->buf_u_eid      = hsa_rt_alloc_fine(&e->hsa, 256 * 4);
    e->buf_u_cnt      = hsa_rt_alloc_fine(&e->hsa, 256 * 4);
    e->d_exp_ptrs     = hsa_rt_alloc_fine(&e->hsa, 256 * 8);
    e->buf_u_off      = AD(256 * 4);
    e->buf_u_tidx     = AD(Q4_PREFILL_BATCH * 8 * 4);
    e->buf_u_slot     = AD(Q4_PREFILL_BATCH * 8 * 4);
    e->buf_u_w        = AD(Q4_PREFILL_BATCH * 8 * 4);
    e->buf_shexp_gate = AD(Q4_PREFILL_BATCH * 4);
    e->buf_shexp_hid  = AD(Q4_PREFILL_BATCH * 512 * 4);
    e->buf_shexp_out  = AD(Q4_PREFILL_BATCH * 2048 * 4);
    e->buf_moe_hid    = AD(Q4_MAX_BATCH * 8 * 512 * 4);
    e->buf_moe_part   = AD(Q4_PREFILL_BATCH * 8 * 2048 * 4);
    bool compact_logits = (cfg->lm_mode == Q4_LM_2STAGE_Q1F && (e->output_q1f || e->output_q2lm));
    e->buf_logits     = AD(compact_logits ? (Q4_MAX_BATCH * 32768 * 4) : (Q4_MAX_BATCH * e->hdr.n_vocab * 4));
    e->buf_chunk_max  = AD(Q4_MAX_BATCH * 256 * 4);
    e->buf_hist_cnt   = hsa_rt_alloc_fine(&e->hsa, Q4_MAX_BATCH * 66 * 4);
    e->buf_cand_ids   = hsa_rt_alloc_fine(&e->hsa, Q4_MAX_BATCH * Q4_MAX_CANDS * 4);
    e->buf_cand_vals  = hsa_rt_alloc_fine(&e->hsa, Q4_MAX_BATCH * Q4_MAX_CANDS * 4);
    e->buf_cand_exact = hsa_rt_alloc_fine(&e->hsa, Q4_MAX_BATCH * Q4_MAX_CANDS * 4);
    #undef AD

    e->hist_tokens   = calloc(e->max_ctx, sizeof(int32_t));
    /* Checkpoint ring slots are lazy-allocated on first qwen4_save_checkpoint */

    if (cfg->lm_mode != Q4_LM_EXACT_FULL) {
        e->out_rows = output_rows_create(e->output_q5k_mmap, 8u * (e->output_is_q6k ? 210u : 176u), e->hdr.n_vocab, cfg->output_rows_mb);
        if (!e->out_rows) { fprintf(stderr, "[qwen4] FATAL: no memory for the output rows\n"); qwen4_destroy(e); return NULL; }
    }

    /* Load optional Sagittarius-A DFlash2 parallel block drafter (~154 MiB VRAM) */
    if (cfg->dflash_gguf_path && cfg->dflash_gguf_path[0]) {
        e->dflash = dflash2_create(&e->hsa, cfg->dflash_gguf_path);
        if (e->dflash) {
            int32_t mid = dflash2_mask_token_id(e->dflash);
            if (mid < 0 || (uint32_t)mid >= e->hdr.n_vocab) mid = 0;
            q4e_dequant_tok_embd_row(e, mid, e->df_mask_embd);
        }
    }

    /* Allocate Bounded GPU LRU Expert Cache AFTER all dense/KV/scratch/DFlash2 allocations */
    if (e->moe_cached) {
        if (init_moe_expert_cache(e) != 0) { qwen4_destroy(e); return NULL; }
    }

    qwen4_reset_state(e);
    fprintf(stderr, "[qwen4-fast] Loaded v%u in %.2fs (backend=%s, VRAM=%.2f GiB, SYS=%.2f GiB, ctx=%u, kv=%s, embd_t=%u, out=%s)\n",
            e->hdr.version, q4e_now_s() - t0, e->hsa.drm ? "DRM-PM4" : "HSA-KFD",
            e->hsa.vram_used / (1024.0*1024*1024), e->hsa.sys_used / (1024.0*1024*1024),
            e->max_ctx, e->kv_paged ? "paged-Q8K/Q8V" : "dense-FP16",
            e->tok_embd_ggml_type, e->output_is_q6k ? "Q6_K" : "Q5_K");
    return e;
}

void qwen4_destroy(qwen4_engine *e) {
    if (!e) return;
    hsa_rt_sync(&e->hsa);
    if (e->moe_cached && (e->exp_hits + e->exp_misses) > 0) {
        double tot = (double)(e->exp_hits + e->exp_misses);
        double dtot = (double)(e->exp_dec_hits + e->exp_dec_misses);
        fprintf(stderr, "[qwen4-fast] GPU Expert LRU stats: total=%.2f%% (%llu/%llu, copy=%.1fms, %.3fms/miss) | decode=%.2f%% (%llu/%llu, copy=%.1fms, %.3fms/miss)\n",
                100.0 * (double)e->exp_hits / tot, (unsigned long long)e->exp_hits, (unsigned long long)(e->exp_hits + e->exp_misses),
                e->exp_miss_ms, e->exp_misses ? (e->exp_miss_ms / (double)e->exp_misses) : 0.0,
                dtot > 0 ? (100.0 * (double)e->exp_dec_hits / dtot) : 0.0,
                (unsigned long long)e->exp_dec_hits, (unsigned long long)(e->exp_dec_hits + e->exp_dec_misses),
                e->exp_dec_miss_ms, e->exp_dec_misses ? (e->exp_dec_miss_ms / (double)e->exp_dec_misses) : 0.0);
    }
    for (int i = 0; i < e->n_exp_pool_allocs; i++) hsa_rt_free(&e->hsa, e->exp_pool_allocs[i]);
    free(e->exp_slot_ptrs); free(e->slot_to_key);
    free(e->lru_prev); free(e->lru_next); free(e->slot_stamp); free(e->slot_hot);
    hsa_rt_free(&e->hsa, e->d_exp_ptrs);
    for (int i = 0; i < e->n_w_allocs; i++) hsa_rt_free(&e->hsa, e->w_allocs[i]);
    free(e->w_allocs);
    hsa_rt_free(&e->hsa, e->rope_cs);
    for (uint32_t pg = 0; pg < e->n_kv_pages; pg++) hsa_rt_free(&e->hsa, e->kv_pages[pg]);
    free(e->kv_pages);
    hsa_rt_free(&e->hsa, e->d_kv_pages);
    for (int a = 0; a < 11; a++) {
        hsa_rt_free(&e->hsa, e->k_cache[a]); hsa_rt_free(&e->hsa, e->v_cache[a]);
        hsa_rt_free(&e->hsa, e->idx_k_raw[a]); hsa_rt_free(&e->hsa, e->idx_k_pool[a]);
    }
    for (int r = 0; r < 30; r++) {
        hsa_rt_free(&e->hsa, e->ssm_state[r]); hsa_rt_free(&e->hsa, e->conv_state[r]);
        hsa_rt_free(&e->hsa, e->conv_pend[r]); hsa_rt_free(&e->hsa, e->ssm_pend_k[r]);
        hsa_rt_free(&e->hsa, e->ssm_pend_v[r]); hsa_rt_free(&e->hsa, e->ssm_pend_gb[r]);
    }
    hsa_rt_free(&e->hsa, e->ple_conv_st); hsa_rt_free(&e->hsa, e->ple_conv_pend);
    hsa_rt_free(&e->hsa, e->buf_ssm_fork);
    hsa_rt_free(&e->hsa, e->buf_res_hc); hsa_rt_free(&e->hsa, e->buf_h_nextn);
    hsa_rt_free(&e->hsa, e->buf_mtp_h); hsa_rt_free(&e->hsa, e->buf_mtp_tok_e);
    hsa_rt_free(&e->hsa, e->buf_mtp_eh); hsa_rt_free(&e->hsa, e->buf_xn);
    hsa_rt_free(&e->hsa, e->buf_lo); hsa_rt_free(&e->hsa, e->buf_inject);
    hsa_rt_free(&e->hsa, e->buf_cur); hsa_rt_free(&e->hsa, e->buf_ple_emb);
    hsa_rt_free(&e->hsa, e->buf_ple_key); hsa_rt_free(&e->hsa, e->buf_ple_val);
    hsa_rt_free(&e->hsa, e->buf_xq8_8k); hsa_rt_free(&e->hsa, e->buf_xq8_mix);
    hsa_rt_free(&e->hsa, e->buf_xq8_lo);
    hsa_rt_free(&e->hsa, e->buf_xq8_shexp); hsa_rt_free(&e->hsa, e->buf_xq8_moe);
    hsa_rt_free(&e->hsa, e->buf_qkvz); hsa_rt_free(&e->hsa, e->buf_ba);
    hsa_rt_free(&e->hsa, e->buf_qkv_conv); hsa_rt_free(&e->hsa, e->buf_attn_out);
    hsa_rt_free(&e->hsa, e->buf_attn_po);  hsa_rt_free(&e->hsa, e->buf_attn_pml);
    hsa_rt_free(&e->hsa, e->buf_q_full); hsa_rt_free(&e->hsa, e->buf_k_in);
    hsa_rt_free(&e->hsa, e->buf_v_in); hsa_rt_free(&e->hsa, e->buf_q_rope);
    hsa_rt_free(&e->hsa, e->buf_gate_sig); hsa_rt_free(&e->hsa, e->buf_idx_k);
    hsa_rt_free(&e->hsa, e->buf_idx_q); hsa_rt_free(&e->hsa, e->buf_idx_q_r);
    hsa_rt_free(&e->hsa, e->buf_idx_scores); hsa_rt_free(&e->hsa, e->buf_sel_cells);
    hsa_rt_free(&e->hsa, e->buf_router); hsa_rt_free(&e->hsa, e->buf_exp_cnt);
    hsa_rt_free(&e->hsa, e->buf_router_ep); hsa_rt_free(&e->hsa, e->buf_router_w);
    hsa_rt_free(&e->hsa, e->buf_n_uniq);
    hsa_rt_free(&e->hsa, e->buf_u_eid); hsa_rt_free(&e->hsa, e->buf_u_cnt);
    hsa_rt_free(&e->hsa, e->buf_u_off);
    hsa_rt_free(&e->hsa, e->buf_u_tidx); hsa_rt_free(&e->hsa, e->buf_u_slot);
    hsa_rt_free(&e->hsa, e->buf_u_w); hsa_rt_free(&e->hsa, e->buf_shexp_gate);
    hsa_rt_free(&e->hsa, e->buf_shexp_hid); hsa_rt_free(&e->hsa, e->buf_shexp_out);
    hsa_rt_free(&e->hsa, e->buf_moe_hid); hsa_rt_free(&e->hsa, e->buf_moe_part);
    hsa_rt_free(&e->hsa, e->buf_logits); hsa_rt_free(&e->hsa, e->buf_chunk_max);
    hsa_rt_free(&e->hsa, e->buf_hist_cnt); hsa_rt_free(&e->hsa, e->buf_cand_ids);
    hsa_rt_free(&e->hsa, e->buf_cand_vals); hsa_rt_free(&e->hsa, e->buf_cand_exact);
    free(e->hist_tokens);
    for (int i = 0; i < Q4_MAX_CKPTS; i++) {
        free(e->ckpts[i].tokens);
        free(e->ckpts[i].ssm_all);
        free(e->ckpts[i].conv_all);
        free(e->ckpts[i].ple_conv);
        free(e->ckpts[i].idx_raw_tail);
        free(e->ckpts[i].df_kv);
    }
    for (int i = 0; i < Q4_MAX_SWAPS; i++) {
        free(e->swaps[i].tokens);
        free(e->swaps[i].kv_data);
        free(e->swaps[i].ssm_all);
        free(e->swaps[i].conv_all);
        free(e->swaps[i].ple_conv);
        free(e->swaps[i].idx_raw_tail);
        free(e->swaps[i].conv_pend_all);
        free(e->swaps[i].ssm_pk_all);
        free(e->swaps[i].ssm_pv_all);
        free(e->swaps[i].ssm_pgb_all);
        free(e->swaps[i].ple_pend);
        free(e->swaps[i].df_kv);
        for (int c = 0; c < Q4_MAX_CKPTS; c++) {
            free(e->swaps[i].ckpts[c].ssm_all);
            free(e->swaps[i].ckpts[c].conv_all);
            free(e->swaps[i].ckpts[c].ple_conv);
            free(e->swaps[i].ckpts[c].idx_tail);
            free(e->swaps[i].ckpts[c].df_kv);
        }
    }
    dflash2_destroy(e->dflash);
    ple_cache_destroy(e->ple);
    q4_tok_free(e->tok);
    output_rows_destroy(e->out_rows);
    if (e->q4f_map) { munmap((void *)e->q4f_map, e->q4f_sz); close(e->q4f_fd); }
    if (e->s1_map) { munmap((void *)e->s1_map, e->s1_sz); close(e->s1_fd); }
    hsa_rt_shutdown(&e->hsa);
    free(e);
}

const q4_tokenizer *qwen4_get_tokenizer(const qwen4_engine *e) { return e->tok; }
const q4f_header   *qwen4_get_header(const qwen4_engine *e)    { return &e->hdr; }
