/* GPU forward pass: full-attention QSA layers, MoE/shared-expert FFN blocks,
 * 40-layer trunk batch execution, and MTP blk.40 KV fill and single-step drafting. */

#include "qwen4_engine_internal.h"

/* Dispatch one full-attention QSA layer (used by trunk full-attn layers 0..9 AND blk.40 MTP) */
static void dispatch_full_attn_layer(qwen4_engine *e, int il, uint32_t pos0, uint32_t B,
                                     uint32_t k_split, uint32_t branch_split,
                                     void *x_q8_in, void *res_hc_out, void *inj_in) {
    const layer_weights *L = &e->layers[il];
    int ai = e->attn_idx[il];
    uint32_t total_kv = pos0 + B;

    /* Independent Q, K, V, idx_K (and idx_Q if total_kv > 2048) projections */
    disp_dense_k2048(e, L->attn_q, L->fmt_attn_q, x_q8_in, e->buf_q_full, NULL, 8192, 2048, B, 0, true);
    disp_dense_k2048(e, L->attn_k, L->fmt_attn_k, x_q8_in, e->buf_k_in,   NULL,  512, 2048, B, 0, false);
    disp_dense_k2048(e, L->attn_v, L->fmt_attn_v, x_q8_in, e->buf_v_in,   NULL,  512, 2048, B, 0, false);
    disp_q8f_k2048(e, L->idx_k_proj, x_q8_in, e->buf_idx_k, 128, 2048, B, 0, false);
    bool use_qsa = (total_kv > e->hdr.idx_top_k);
    if (use_qsa) {
        disp_q8f_k2048(e, L->idx_q_proj, x_q8_in, e->buf_idx_q, 512, 2048, B, 0, false);
    }

    /* QK norm + RoPE (tree-aware rope_pos) + KV cache store */
    if (e->kv_paged) {
        struct __attribute__((packed)) {
            void *qf; void *ki; void *vi; void *qnw; void *knw; void *rcs;
            void *qo; void *go; void *pgs; uint32_t ai; uint32_t p0; uint32_t B; uint32_t ks; uint32_t bs; float eps;
        } a = { e->buf_q_full, e->buf_k_in, e->buf_v_in, L->attn_q_norm, L->attn_k_norm, e->rope_cs,
                e->buf_q_rope, e->buf_gate_sig, e->d_kv_pages, (uint32_t)ai, pos0, B, k_split, branch_split, e->hdr.rms_eps };
        hsa_rt_dispatch(&e->hsa, e->K.attn_qk_norm_rope_kv_paged, 18 * 256u, B, 1, 256, 1, 1, 0, &a, sizeof(a), true);
    } else {
        struct __attribute__((packed)) {
            void *qf; void *ki; void *vi; void *qnw; void *knw; void *rcs;
            void *qo; void *go; void *kc; void *vc; uint32_t p0; uint32_t B; uint32_t ks; uint32_t bs; float eps;
        } a = { e->buf_q_full, e->buf_k_in, e->buf_v_in, L->attn_q_norm, L->attn_k_norm, e->rope_cs,
                e->buf_q_rope, e->buf_gate_sig, e->k_cache[ai], e->v_cache[ai], pos0, B, k_split, branch_split, e->hdr.rms_eps };
        hsa_rt_dispatch(&e->hsa, e->K.attn_qk_norm_rope_kv, 18 * 256u, B, 1, 256, 1, 1, 0, &a, sizeof(a), true);
    }

    /* Indexer raw K store (+ Q norm/RoPE if QSA active) */
    if (e->kv_paged) {
        struct __attribute__((packed)) {
            void *iki; void *iqi; void *knw; void *qnw; void *rcs;
            void *ikr; void *iqo; uint32_t p0; uint32_t B; uint32_t ks; uint32_t bs; float eps;
        } a = { e->buf_idx_k, e->buf_idx_q, L->idx_k_norm, L->idx_q_norm, e->rope_cs,
                e->idx_k_raw[ai], e->buf_idx_q_r, pos0, B, k_split, branch_split, e->hdr.rms_eps };
        hsa_rt_dispatch(&e->hsa, e->K.indexer_update_and_q_ring, 5u * 128u, B, 1, 128, 1, 1, 0, &a, sizeof(a), false);
    } else {
        struct __attribute__((packed)) {
            void *iki; void *iqi; void *knw; void *qnw; void *rcs;
            void *ikr; void *ikp; void *iqo; uint32_t p0; uint32_t B; uint32_t ks; uint32_t bs; float eps;
        } a = { e->buf_idx_k, e->buf_idx_q, L->idx_k_norm, L->idx_q_norm, e->rope_cs,
                e->idx_k_raw[ai], e->idx_k_pool[ai], e->buf_idx_q_r, pos0, B, k_split, branch_split, e->hdr.rms_eps };
        hsa_rt_dispatch(&e->hsa, e->K.indexer_update_and_q, 5u * 128u, B, 1, 128, 1, 1, 0, &a, sizeof(a), false);
    }

    /* Pool any newly completed 4-token blocks (when tree branching, only pool committed blocks <= pos0) */
    uint32_t pool_lim = (branch_split > 0u) ? (pos0 >> 2) : (total_kv >> 2);
    if (pool_lim > e->pooled_blks[ai]) {
        uint32_t blk0 = e->pooled_blks[ai];
        uint32_t cnt  = pool_lim - blk0;
        if (e->kv_paged) {
            struct __attribute__((packed)) {
                void *ikr; void *knw; void *rcs; void *pgs; uint32_t ai; uint32_t b0; uint32_t nb; float eps;
            } ap = { e->idx_k_raw[ai], L->idx_k_norm, e->rope_cs, e->d_kv_pages, (uint32_t)ai, blk0, cnt, e->hdr.rms_eps };
            hsa_rt_dispatch(&e->hsa, e->K.indexer_pool_blocks_paged, cnt * 128u, 1, 1, 128, 1, 1, 0, &ap, sizeof(ap), true);
        } else {
            struct __attribute__((packed)) {
                void *ikr; void *knw; void *rcs; void *ikp; uint32_t b0; uint32_t nb; float eps;
            } ap = { e->idx_k_raw[ai], L->idx_k_norm, e->rope_cs, e->idx_k_pool[ai], blk0, cnt, e->hdr.rms_eps };
            hsa_rt_dispatch(&e->hsa, e->K.indexer_pool_blocks, cnt * 128u, 1, 1, 128, 1, 1, 0, &ap, sizeof(ap), true);
        }
        e->pooled_blks[ai] = pool_lim;
    }

    bool use_fast_gqa8 = (e->kv_paged && B >= 2u && B <= 8u && (use_qsa || total_kv > 128u) &&
                          e->K.flash_attn_gqa8_b4_splitk_paged >= 0 && !getenv("Q4_NO_FAST_ATTN"));
    bool use_shared_qsa = (use_qsa && use_fast_gqa8 && e->K.indexer_score_pools_paged_shared >= 0);

    void *sel_ptr = NULL;
    uint32_t n_sel = 0;
    uint32_t gqa8_tail_start = pos0;
    if (use_qsa) {
        uint32_t np = e->pooled_blks[ai];
        if (use_shared_qsa) {
            struct __attribute__((packed)) { void *iq; void *pgs; void *sc; uint32_t ai; uint32_t p0; uint32_t np; uint32_t B; } as = {
                e->buf_idx_q_r, e->d_kv_pages, e->buf_idx_scores, (uint32_t)ai, pos0, np, B
            };
            hsa_rt_dispatch(&e->hsa, e->K.indexer_score_pools_paged_shared, ((np + 3u) >> 2) * 128u, 1, 1, 128, 1, 1, 0, &as, sizeof(as), true);
            struct __attribute__((packed)) { void *sc; void *sel; uint32_t p0; uint32_t np; uint32_t B; } at = {
                e->buf_idx_scores, e->buf_sel_cells, pos0, np, 1u
            };
            hsa_rt_dispatch(&e->hsa, e->K.qsa_select_top_cells, 256u, 1, 1, 256, 1, 1, 0, &at, sizeof(at), true);
            uint32_t n_vis = (pos0 + 1u) >> 2;
            if (n_vis > np) n_vis = np;
            gqa8_tail_start = n_vis << 2;
        } else {
            if (e->kv_paged) {
                struct __attribute__((packed)) { void *iq; void *pgs; void *sc; uint32_t ai; uint32_t p0; uint32_t np; uint32_t B; } as = {
                    e->buf_idx_q_r, e->d_kv_pages, e->buf_idx_scores, (uint32_t)ai, pos0, np, B
                };
                hsa_rt_dispatch(&e->hsa, e->K.indexer_score_pools_paged, ((np + 3u) >> 2) * 128u, B, 1, 128, 1, 1, 0, &as, sizeof(as), true);
            } else {
                struct __attribute__((packed)) { void *iq; void *ikp; void *sc; uint32_t p0; uint32_t np; uint32_t B; } as = {
                    e->buf_idx_q_r, e->idx_k_pool[ai], e->buf_idx_scores, pos0, np, B
                };
                hsa_rt_dispatch(&e->hsa, e->K.indexer_score_pools, ((np + 3u) >> 2) * 128u, B, 1, 128, 1, 1, 0, &as, sizeof(as), true);
            }
            struct __attribute__((packed)) { void *sc; void *sel; uint32_t p0; uint32_t np; uint32_t B; } at = {
                e->buf_idx_scores, e->buf_sel_cells, pos0, np, B
            };
            hsa_rt_dispatch(&e->hsa, e->K.qsa_select_top_cells, 256u, B, 1, 256, 1, 1, 0, &at, sizeof(at), true);
        }
        sel_ptr = e->buf_sel_cells;
        n_sel = 2064;
    }

    /* GQA-8 Flash Attention + Sigmoid Gate + Fused DIRECT act_q8_64 Quant
     *   - Short context (<= 128 KV tokens): single-pass ds_load_b128 flash_attn_gqa_gated_q8
     *   - Long context (> 128 KV tokens, B=2..8): 8-wave GQA-8 + B_TILE=4 shared-KV Split-K (8x less KV BW)
     *   - Long context B=1 or B=9..15: 4-wave Split-K saturating all 16 CUs */
    uint32_t eff_lim = use_qsa ? n_sel : total_kv;
    if (e->kv_paged && B >= 16u && branch_split == 0u && (use_qsa || total_kv <= Q4_KV_PAGE_TOKENS) &&
        !getenv("Q4_NO_PROMPT_ATTN")) {
        /* Prompts: 16 tokens share the keys and values that any of them selected */
        uint32_t tiles = (B + 15u) >> 4;
        struct __attribute__((packed)) { void *Q; void *q16; uint32_t B; } aq = { e->buf_q_rope, e->buf_q16, B };
        hsa_rt_dispatch(&e->hsa, e->K.attn_prompt_q16, 4u * 256u, B, 1, 256, 1, 1, 0, &aq, sizeof(aq), true);
        if (use_qsa) {
            struct __attribute__((packed)) {
                void *sel; void *pgs; void *list; void *cnt; uint32_t ai; uint32_t p0; uint32_t B; uint32_t mu;
            } au = { sel_ptr, e->d_kv_pages, e->buf_pool_list, e->buf_pool_cnt, (uint32_t)ai, pos0, B, Q4_POOL_LIST };
            hsa_rt_dispatch(&e->hsa, e->K.attn_prompt_union, tiles * 256u, 1, 1, 256, 1, 1, 0, &au, sizeof(au), false);
        }
        struct __attribute__((packed)) {
            void *q16; void *gs; void *pgs; void *list; void *cnt; void *oq; uint32_t ai; uint32_t p0; uint32_t B; uint32_t mu;
        } af = { e->buf_q16, e->buf_gate_sig, e->d_kv_pages, use_qsa ? e->buf_pool_list : NULL, e->buf_pool_cnt,
                 e->buf_xq8_mix, (uint32_t)ai, pos0, B, Q4_POOL_LIST };
        hsa_rt_dispatch(&e->hsa, e->K.flash_attn_prompt_wmma_q8, tiles * 256u, 2, 1, 256, 1, 1, 0, &af, sizeof(af), true);
    } else if (eff_lim <= 128u || B >= 16u) {
        if (e->kv_paged) {
            struct __attribute__((packed)) {
                void *Q; void *gs; void *pgs; void *sel; void *oq;
                uint32_t ai; uint32_t p0; uint32_t ns; uint32_t B; uint32_t ks; uint32_t bs;
            } af = { e->buf_q_rope, e->buf_gate_sig, e->d_kv_pages, sel_ptr, e->buf_xq8_mix,
                     (uint32_t)ai, pos0, n_sel, B, k_split, branch_split };
            hsa_rt_dispatch(&e->hsa, e->K.flash_attn_gqa_gated_q8_paged, 4 * 128u, B, 1, 128, 1, 1, 0, &af, sizeof(af), true);
        } else {
            struct __attribute__((packed)) {
                void *Q; void *gs; void *kc; void *vc; void *sel; void *oq;
                uint32_t p0; uint32_t ns; uint32_t B; uint32_t ks; uint32_t bs;
            } af = { e->buf_q_rope, e->buf_gate_sig, e->k_cache[ai], e->v_cache[ai], sel_ptr, e->buf_xq8_mix,
                     pos0, n_sel, B, k_split, branch_split };
            hsa_rt_dispatch(&e->hsa, e->K.flash_attn_gqa_gated_q8, 4 * 128u, B, 1, 128, 1, 1, 0, &af, sizeof(af), true);
        }
    } else if (use_fast_gqa8) {
        uint32_t n_main = use_shared_qsa ? 2048u : pos0;
        uint32_t nsp    = (n_main >= 512u) ? 16u : 8u;
        struct __attribute__((packed)) {
            void *Q; void *pgs; void *sel; void *po; void *pml;
            uint32_t ai; uint32_t p0; uint32_t nm; uint32_t ts; uint32_t B; uint32_t nsp; uint32_t ks; uint32_t bs;
        } ask8 = { e->buf_q_rope, e->d_kv_pages, use_shared_qsa ? sel_ptr : NULL, e->buf_attn_po, e->buf_attn_pml,
                   (uint32_t)ai, pos0, n_main, gqa8_tail_start, B, nsp, k_split, branch_split };
        hsa_rt_dispatch(&e->hsa, e->K.flash_attn_gqa8_b4_splitk_paged, 2u * 256u, (B + 3u) >> 2, nsp, 256, 1, 1, 0, &ask8, sizeof(ask8), true);
        struct __attribute__((packed)) {
            void *po; void *pml; void *gs; void *oq; uint32_t B; uint32_t nsp;
        } ar = { e->buf_attn_po, e->buf_attn_pml, e->buf_gate_sig, e->buf_xq8_mix, B, nsp };
        hsa_rt_dispatch(&e->hsa, e->K.flash_attn_splitk_reduce_q8, 16 * 256u, B, 1, 256, 1, 1, 0, &ar, sizeof(ar), true);
    } else {
        uint32_t nsp = (B <= 8u) ? ((eff_lim >= 512u) ? 16u : 8u) : 8u;
        if (e->kv_paged) {
            struct __attribute__((packed)) {
                void *Q; void *pgs; void *sel; void *po; void *pml;
                uint32_t ai; uint32_t p0; uint32_t ns; uint32_t B; uint32_t nsp; uint32_t ks; uint32_t bs;
            } ask = { e->buf_q_rope, e->d_kv_pages, sel_ptr, e->buf_attn_po, e->buf_attn_pml,
                      (uint32_t)ai, pos0, n_sel, B, nsp, k_split, branch_split };
            hsa_rt_dispatch(&e->hsa, e->K.flash_attn_gqa_splitk_paged, 4 * 128u, B, nsp, 128, 1, 1, 0, &ask, sizeof(ask), true);
        } else {
            struct __attribute__((packed)) {
                void *Q; void *kc; void *vc; void *sel; void *po; void *pml;
                uint32_t p0; uint32_t ns; uint32_t B; uint32_t nsp; uint32_t ks; uint32_t bs;
            } ask = { e->buf_q_rope, e->k_cache[ai], e->v_cache[ai], sel_ptr, e->buf_attn_po, e->buf_attn_pml,
                      pos0, n_sel, B, nsp, k_split, branch_split };
            hsa_rt_dispatch(&e->hsa, e->K.flash_attn_gqa_splitk, 4 * 128u, B, nsp, 128, 1, 1, 0, &ask, sizeof(ask), true);
        }
        struct __attribute__((packed)) {
            void *po; void *pml; void *gs; void *oq; uint32_t B; uint32_t nsp;
        } ar = { e->buf_attn_po, e->buf_attn_pml, e->buf_gate_sig, e->buf_xq8_mix, B, nsp };
        hsa_rt_dispatch(&e->hsa, e->K.flash_attn_splitk_reduce_q8, 16 * 256u, B, 1, 256, 1, 1, 0, &ar, sizeof(ar), true);
    }

    /* Wo + fused HC post-combine directly from buf_xq8_mix into res_hc_out */
    disp_dense_k2048(e, L->attn_output, L->fmt_attn_out, e->buf_xq8_mix, res_hc_out, inj_in, 2048, 4096, B, 2, true);
}

/* Dispatch one MoE + Shared Expert + HC Combine FFN block (trunk il=0..39 or MTP il=40).
 * If next_hc_norm_w != NULL: fuses moe_shexp_hc_combine with the NEXT block's rms_norm_quant_q8 */
static void dispatch_ffn_layer(qwen4_engine *e, int il, uint32_t B, void *next_hc_norm_w) {
    const layer_weights *L = &e->layers[il];

    /* 1. HC FFN Pre-Mix (even-grid hc_down + fused quant(buf_lo) hc_up) */
    disp_rms_quant(e, e->buf_res_hc, L->hc_ffn_norm, e->buf_xn, e->buf_xq8_8k, B * 4u, 4u, true);
    disp_hc_down(e, L->hc_ffn_down_inject, L->fmt_hc_ffn_dn, e->buf_xq8_8k, e->buf_lo, e->buf_inject, 260, B, true);
    disp_hc_up_f32_quant(e, L->hc_ffn_up, L->fmt_hc_ffn_up, e->buf_lo, e->buf_xn, e->buf_cur, e->buf_xq8_8k, B, true);

    /* Fast v5 Bounded GPU LRU Expert Cache + Indirect IQ4_XS/Q4_K or IQ3_S (Scalar + RDNA 3.5 WMMA) path */
    if (L->gate_up_type == Q4F_T_MOE_SLAB || L->gate_up_type == Q4F_T_MOE_SLAB_IQ3S) {
        /* Overlap router logits with fused Shared Expert GU->Q8 before router sync */
        disp_q8f_k2048(e, L->ffn_gate_inp, e->buf_xq8_8k, e->buf_router, 256, 2048, B, 0, true);
        {
            int sk = (L->fmt_shexp_gu == 2u) ? e->K.shexp_gate_up_silu_q8_q8f
                   : ((L->fmt_shexp_gu == 1u) ? e->K.shexp_gate_up_silu_q8_q3f : e->K.shexp_gate_up_silu_q8_q4f);
            struct __attribute__((packed)) { void *Wg; void *Wu; void *X; void *Oq8; uint32_t B; } as = {
                L->ffn_gate_shexp, L->ffn_up_shexp, e->buf_xq8_8k, e->buf_xq8_shexp, B
            };
            uint32_t gy = (L->fmt_shexp_gu == 2u) ? ((B + 7u) >> 3) : 1u;
            hsa_rt_dispatch(&e->hsa, sk, 8u * 256u, gy, 1, 256, 1, 1, 0, &as, sizeof(as), false);
        }
        /* Router top-8 softmax + CSR group by unique expert + shared gate */
        if (B <= 256u) {
            struct __attribute__((packed)) {
                void *rl; void *sgw; void *cur; void *nu; void *ue; void *uc; void *uo; void *ut; void *us; void *uw; void *sg; uint32_t B;
            } ar = { e->buf_router, L->ffn_gate_inp_shexp, e->buf_cur, e->buf_n_uniq, e->buf_u_eid, e->buf_u_cnt,
                     e->buf_u_off, e->buf_u_tidx, e->buf_u_slot, e->buf_u_w, e->buf_shexp_gate, B };
            hsa_rt_dispatch(&e->hsa, e->K.moe_router_group, 256u, 1, 1, 256, 1, 1, 0, &ar, sizeof(ar), true);
        } else {
            struct __attribute__((packed)) {
                void *rl; void *sgw; void *cur; void *gec; void *tep; void *tw; void *sg; uint32_t B;
            } a1 = { e->buf_router, L->ffn_gate_inp_shexp, e->buf_cur, e->buf_exp_cnt,
                     e->buf_router_ep, e->buf_router_w, e->buf_shexp_gate, B };
            hsa_rt_dispatch(&e->hsa, e->K.moe_router_stage1, ((B + 7u) >> 3) * 256u, 1, 1, 256, 1, 1, 0, &a1, sizeof(a1), true);
            struct __attribute__((packed)) {
                void *gec; void *tep; void *tw; void *nu; void *ue; void *uc; void *uo; void *ut; void *us; void *uw; uint32_t B;
            } a2 = { e->buf_exp_cnt, e->buf_router_ep, e->buf_router_w, e->buf_n_uniq, e->buf_u_eid, e->buf_u_cnt,
                     e->buf_u_off, e->buf_u_tidx, e->buf_u_slot, e->buf_u_w, B };
            hsa_rt_dispatch(&e->hsa, e->K.moe_router_stage2, 256u, 1, 1, 256, 1, 1, 0, &a2, sizeof(a2), true);
        }

        /* Sync router, resolve all U unique experts in O(1) GPU LRU cache (direct pread on misses) */
        bool has_sc = false, has_wm = false;
        uint32_t U = q4e_resolve_moe_experts(e, il, B, &has_sc, &has_wm);
        if (U > 0u) {
            if (L->gate_up_type == Q4F_T_MOE_SLAB_IQ3S) {
                bool use_wm = (B >= 64u && e->K.moe_gu_iq3s_wmma_indirect >= 0 && !getenv("Q4_NO_MOE_WMMA"));
                struct __attribute__((packed)) {
                    void *ep; void *Xq8; void *nu; void *uc; void *uo; void *ut; void *us; void *mhq8;
                } ag3 = { e->d_exp_ptrs, e->buf_xq8_8k, e->buf_n_uniq, e->buf_u_cnt, e->buf_u_off,
                          e->buf_u_tidx, e->buf_u_slot, e->buf_xq8_moe };
                if (use_wm) {
                    hsa_rt_dispatch(&e->hsa, e->K.moe_gu_iq3s_wmma_indirect, 8u * 128u, U, 1, 128, 1, 1, 0, &ag3, sizeof(ag3), true);
                } else {
                    hsa_rt_dispatch(&e->hsa, e->K.moe_gu_iq3s_indirect, 8u * 256u, U, 1, 256, 1, 1, 0, &ag3, sizeof(ag3), true);
                }
                disp_dense_smallk(e, L->ffn_down_shexp, L->fmt_shexp_dn, e->buf_xq8_shexp, e->buf_shexp_out, 2048, 512, B, false);

                struct __attribute__((packed)) {
                    void *ep; void *mhq8; void *nu; void *uc; void *uo; void *us; void *uw; void *mp;
                } ad3 = { e->d_exp_ptrs, e->buf_xq8_moe, e->buf_n_uniq, e->buf_u_cnt, e->buf_u_off,
                          e->buf_u_slot, e->buf_u_w, e->buf_moe_part };
                if (use_wm) {
                    hsa_rt_dispatch(&e->hsa, e->K.moe_dn_iq3s_wmma_indirect, 32u * 128u, U, 1, 128, 1, 1, 0, &ad3, sizeof(ad3), true);
                } else {
                    hsa_rt_dispatch(&e->hsa, e->K.moe_dn_iq3s_indirect, 8u * 256u, U, 1, 256, 1, 1, 0, &ad3, sizeof(ad3), true);
                }
            } else {
                bool first_gu = true;
                if (has_sc) {
                    struct __attribute__((packed)) {
                        void *ep; void *Xq8; void *nu; void *uc; void *uo; void *ut; void *us; void *mhq8; uint32_t mn; uint32_t mx;
                    } ag = { e->d_exp_ptrs, e->buf_xq8_8k, e->buf_n_uniq, e->buf_u_cnt, e->buf_u_off,
                             e->buf_u_tidx, e->buf_u_slot, e->buf_xq8_moe, 0u, 15u };
                    hsa_rt_dispatch(&e->hsa, e->K.moe_gu_iq4xs_indirect, 8u * 256u, U, 1, 256, 1, 1, 0, &ag, sizeof(ag), true);
                    first_gu = false;
                }
                if (has_wm) {
                    struct __attribute__((packed)) {
                        void *ep; void *Xq8; void *nu; void *uc; void *uo; void *ut; void *us; void *mhq8; uint32_t mn;
                    } agw = { e->d_exp_ptrs, e->buf_xq8_8k, e->buf_n_uniq, e->buf_u_cnt, e->buf_u_off,
                              e->buf_u_tidx, e->buf_u_slot, e->buf_xq8_moe, 16u };
                    hsa_rt_dispatch(&e->hsa, e->K.moe_gu_iq4xs_wmma_indirect, 8u * 128u, U, 1, 128, 1, 1, 0, &agw, sizeof(agw), first_gu);
                    first_gu = false;
                }
                /* Shared Expert Down overlaps cleanly with MoE GU (buf_xq8_shexp already ready before sync) */
                disp_dense_smallk(e, L->ffn_down_shexp, L->fmt_shexp_dn, e->buf_xq8_shexp, e->buf_shexp_out, 2048, 512, B, false);

                bool first_dn = true;
                if (has_sc) {
                    struct __attribute__((packed)) {
                        void *ep; void *mhq8; void *nu; void *uc; void *uo; void *us; void *uw; void *mp; uint32_t mn; uint32_t mx;
                    } ad = { e->d_exp_ptrs, e->buf_xq8_moe, e->buf_n_uniq, e->buf_u_cnt, e->buf_u_off,
                             e->buf_u_slot, e->buf_u_w, e->buf_moe_part, 0u, 15u };
                    hsa_rt_dispatch(&e->hsa, e->K.moe_dn_q4k_indirect, 8u * 256u, U, 1, 256, 1, 1, 0, &ad, sizeof(ad), true);
                    first_dn = false;
                }
                if (has_wm) {
                    struct __attribute__((packed)) {
                        void *ep; void *mhq8; void *nu; void *uc; void *uo; void *us; void *uw; void *mp; uint32_t mn;
                    } adw = { e->d_exp_ptrs, e->buf_xq8_moe, e->buf_n_uniq, e->buf_u_cnt, e->buf_u_off,
                              e->buf_u_slot, e->buf_u_w, e->buf_moe_part, 16u };
                    hsa_rt_dispatch(&e->hsa, e->K.moe_dn_q4k_wmma_indirect, 32u * 128u, U, 1, 128, 1, 1, 0, &adw, sizeof(adw), first_dn);
                }
            }
        } else {
            disp_dense_smallk(e, L->ffn_down_shexp, L->fmt_shexp_dn, e->buf_xq8_shexp, e->buf_shexp_out, 2048, 512, B, true);
        }

        /* Fused MoE 8-slot sum + shared expert gated add + HC post-combine (+ optional next-layer RMSNorm+Q8) */
        if (next_hc_norm_w && e->K.moe_shexp_hc_combine_rms_q8 >= 0) {
            struct __attribute__((packed)) {
                void *mp; void *so; void *sg; void *inj; void *rh; void *nw; void *xn; void *xq8; uint32_t B; float eps;
            } ac = { e->buf_moe_part, e->buf_shexp_out, e->buf_shexp_gate, e->buf_inject, e->buf_res_hc,
                     next_hc_norm_w, e->buf_xn, e->buf_xq8_8k, B, e->hdr.rms_eps };
            hsa_rt_dispatch(&e->hsa, e->K.moe_shexp_hc_combine_rms_q8, (B * 4u) * 256u, 1, 1, 256, 1, 1, 0, &ac, sizeof(ac), true);
        } else {
            struct __attribute__((packed)) { void *mp; void *so; void *sg; void *inj; void *rh; uint32_t B; } ac = {
                e->buf_moe_part, e->buf_shexp_out, e->buf_shexp_gate, e->buf_inject, e->buf_res_hc, B
            };
            hsa_rt_dispatch(&e->hsa, e->K.moe_shexp_hc_combine, 8 * 256u, B, 1, 256, 1, 1, 0, &ac, sizeof(ac), true);
        }
        return;
    }

    /* 2. Router logits + Router top-8 group -> then overlap Fused MoE GU || Fused Shexp GU->Q8 */
    bool gu_fused_q8 = (L->gate_up_type == Q4F_T_Q2LM || L->gate_up_type == Q4F_T_IQ2_XXS ||
                        L->gate_up_type == Q4F_T_IQ2_XS || L->gate_up_type == Q4F_T_IQ2_S ||
                        L->gate_up_type == Q4F_T_IQ3_XXS || L->gate_up_type == Q4F_T_IQ3_S ||
                        L->gate_up_type == Q4F_T_IQ1_S || L->gate_up_type == Q4F_T_IQ1_M ||
                        L->gate_up_type == Q4F_T_Q3F || L->gate_up_type == Q4F_T_Q4F);
    int shexp_q8_kid = (L->fmt_shexp_gu == 2u) ? e->K.shexp_gate_up_silu_q8_q8f
                     : ((L->fmt_shexp_gu == 1u) ? e->K.shexp_gate_up_silu_q8_q3f : e->K.shexp_gate_up_silu_q8_q4f);
    bool use_shexp_q8 = (gu_fused_q8 && shexp_q8_kid >= 0);

    disp_q8f_k2048(e, L->ffn_gate_inp, e->buf_xq8_8k, e->buf_router, 256, 2048, B, 0, true);
    if (!use_shexp_q8) {
        struct __attribute__((packed)) { void *Wg; void *Wu; void *X; void *O; uint32_t B; } as = {
            L->ffn_gate_shexp, L->ffn_up_shexp, e->buf_xq8_8k, e->buf_shexp_hid, B
        };
        int kid = (L->fmt_shexp_gu == 1u) ? e->K.shexp_gate_up_silu_q3f : e->K.shexp_gate_up_silu_q4f;
        hsa_rt_dispatch(&e->hsa, kid, (512u / 8u) * 256u, 1, 1, 256, 1, 1, 0, &as, sizeof(as), false);
    }

    /* 3. Router top-8 softmax + exact CSR group by unique expert + shared gate */
    if (B <= 256u) {
        struct __attribute__((packed)) {
            void *rl; void *sgw; void *cur; void *nu; void *ue; void *uc; void *uo; void *ut; void *us; void *uw; void *sg; uint32_t B;
        } ar = { e->buf_router, L->ffn_gate_inp_shexp, e->buf_cur, e->buf_n_uniq, e->buf_u_eid, e->buf_u_cnt,
                 e->buf_u_off, e->buf_u_tidx, e->buf_u_slot, e->buf_u_w, e->buf_shexp_gate, B };
        hsa_rt_dispatch(&e->hsa, e->K.moe_router_group, 256u, 1, 1, 256, 1, 1, 0, &ar, sizeof(ar), true);
    } else {
        struct __attribute__((packed)) {
            void *rl; void *sgw; void *cur; void *gec; void *tep; void *tw; void *sg; uint32_t B;
        } a1 = { e->buf_router, L->ffn_gate_inp_shexp, e->buf_cur, e->buf_exp_cnt,
                 e->buf_router_ep, e->buf_router_w, e->buf_shexp_gate, B };
        hsa_rt_dispatch(&e->hsa, e->K.moe_router_stage1, ((B + 7u) >> 3) * 256u, 1, 1, 256, 1, 1, 0, &a1, sizeof(a1), true);
        struct __attribute__((packed)) {
            void *gec; void *tep; void *tw; void *nu; void *ue; void *uc; void *uo; void *ut; void *us; void *uw; uint32_t B;
        } a2 = { e->buf_exp_cnt, e->buf_router_ep, e->buf_router_w, e->buf_n_uniq, e->buf_u_eid, e->buf_u_cnt,
                 e->buf_u_off, e->buf_u_tidx, e->buf_u_slot, e->buf_u_w, B };
        hsa_rt_dispatch(&e->hsa, e->K.moe_router_stage2, 256u, 1, 1, 256, 1, 1, 0, &a2, sizeof(a2), true);
    }

    /* 4. Fused 64-row/WG MoE GU->Q8 (RDNA 3.5 WMMA for B >= 64) + Fused Shexp GU->Q8 IN PARALLEL */
    uint32_t max_u = (B * 8u < 256u) ? (B * 8u) : 256u;
    bool prompt_moe  = B >= 64u && !getenv("Q4_NO_PROMPT_MOE");
    int  gu_prompt   = (prompt_moe && L->gate_up_type < 16u) ? e->K.moe_gu_prompt[L->gate_up_type] : -1;
    int  dn_prompt   = (prompt_moe && L->down_type    < 16u) ? e->K.moe_dn_prompt[L->down_type]    : -1;
    bool use_wmma_gu = (B >= 64u && L->gate_up_type < 16u && e->K.moe_gu_wmma[L->gate_up_type] >= 0 && !getenv("Q4_NO_MOE_WMMA"));
    bool use_wmma_dn = (B >= 64u && L->down_type    < 16u && e->K.moe_dn_wmma[L->down_type]    >= 0 && !getenv("Q4_NO_MOE_WMMA"));
    if (use_shexp_q8) {
        struct __attribute__((packed)) {
            void *Wg; void *Wu; void *Xq8; void *nu; void *ue; void *uc; void *uo; void *ut; void *us; void *mhq8;
        } ag = { L->ffn_gate_exps, L->ffn_up_exps, e->buf_xq8_8k, e->buf_n_uniq, e->buf_u_eid,
                 e->buf_u_cnt, e->buf_u_off, e->buf_u_tidx, e->buf_u_slot, e->buf_xq8_moe };
        if (gu_prompt >= 0) {
            hsa_rt_dispatch(&e->hsa, gu_prompt, 4u * 256u, max_u, 1, 256, 1, 1, 0, &ag, sizeof(ag), true);
        } else if (use_wmma_gu) {
            hsa_rt_dispatch(&e->hsa, e->K.moe_gu_wmma[L->gate_up_type], 8u * 128u, max_u, 1, 128, 1, 1, 0, &ag, sizeof(ag), true);
        } else {
            hsa_rt_dispatch(&e->hsa, e->K.moe_gu[L->gate_up_type], 8u * 256u, max_u, 1, 256, 1, 1, 0, &ag, sizeof(ag), true);
        }
        struct __attribute__((packed)) { void *Wg; void *Wu; void *X; void *Oq8; uint32_t B; } as = {
            L->ffn_gate_shexp, L->ffn_up_shexp, e->buf_xq8_8k, e->buf_xq8_shexp, B
        };
        uint32_t gy = (L->fmt_shexp_gu == 2u) ? ((B + 7u) >> 3) : 1u;
        hsa_rt_dispatch(&e->hsa, shexp_q8_kid, 8u * 256u, gy, 1, 256, 1, 1, 0, &as, sizeof(as), false);
    } else if (gu_fused_q8) {
        struct __attribute__((packed)) {
            void *Wg; void *Wu; void *Xq8; void *nu; void *ue; void *uc; void *uo; void *ut; void *us; void *mhq8;
        } ag = { L->ffn_gate_exps, L->ffn_up_exps, e->buf_xq8_8k, e->buf_n_uniq, e->buf_u_eid,
                 e->buf_u_cnt, e->buf_u_off, e->buf_u_tidx, e->buf_u_slot, e->buf_xq8_moe };
        if (gu_prompt >= 0) {
            hsa_rt_dispatch(&e->hsa, gu_prompt, 4u * 256u, max_u, 1, 256, 1, 1, 0, &ag, sizeof(ag), true);
        } else if (use_wmma_gu) {
            hsa_rt_dispatch(&e->hsa, e->K.moe_gu_wmma[L->gate_up_type], 8u * 128u, max_u, 1, 128, 1, 1, 0, &ag, sizeof(ag), true);
        } else {
            hsa_rt_dispatch(&e->hsa, e->K.moe_gu[L->gate_up_type], 8u * 256u, max_u, 1, 256, 1, 1, 0, &ag, sizeof(ag), true);
        }
        disp_quant(e, e->buf_shexp_hid, e->buf_xq8_shexp, 512, B, false);
    } else {
        struct __attribute__((packed)) {
            void *Wg; void *Wu; void *Xq8; void *nu; void *ue; void *uc; void *uo; void *ut; void *us; void *mh;
        } ag = { L->ffn_gate_exps, L->ffn_up_exps, e->buf_xq8_8k, e->buf_n_uniq, e->buf_u_eid,
                 e->buf_u_cnt, e->buf_u_off, e->buf_u_tidx, e->buf_u_slot, e->buf_moe_hid };
        hsa_rt_dispatch(&e->hsa, e->K.moe_gu[L->gate_up_type], 512u * 32u, max_u, 1, 128, 1, 1, 0, &ag, sizeof(ag), true);
        disp_quant(e, e->buf_shexp_hid, e->buf_xq8_shexp, 512, B, true);
        disp_quant(e, e->buf_moe_hid,   e->buf_xq8_moe,   512, B * 8u, false);
    }

    /* 6. Shared expert down + Grouped MoE down in parallel */
    disp_dense_smallk(e, L->ffn_down_shexp, L->fmt_shexp_dn, e->buf_xq8_shexp, e->buf_shexp_out, 2048, 512, B, true);
    {
        struct __attribute__((packed)) {
            void *Wd; void *mhq8; void *nu; void *ue; void *uc; void *uo; void *us; void *uw; void *mp;
        } ad = { L->ffn_down_exps, e->buf_xq8_moe, e->buf_n_uniq, e->buf_u_eid,
                 e->buf_u_cnt, e->buf_u_off, e->buf_u_slot, e->buf_u_w, e->buf_moe_part };
        if (dn_prompt >= 0) {
            hsa_rt_dispatch(&e->hsa, dn_prompt, 16u * 256u, max_u, 1, 256, 1, 1, 0, &ad, sizeof(ad), false);
        } else if (use_wmma_dn) {
            hsa_rt_dispatch(&e->hsa, e->K.moe_dn_wmma[L->down_type], 32u * 128u, max_u, 1, 128, 1, 1, 0, &ad, sizeof(ad), false);
        } else {
            bool dn_w8 = (L->down_type == Q4F_T_Q2LM || L->down_type == Q4F_T_IQ2_XXS ||
                          L->down_type == Q4F_T_IQ2_XS || L->down_type == Q4F_T_IQ2_S ||
                          L->down_type == Q4F_T_IQ3_XXS || L->down_type == Q4F_T_IQ3_S ||
                          L->down_type == Q4F_T_IQ1_S || L->down_type == Q4F_T_IQ1_M ||
                          L->down_type == Q4F_T_Q3F || L->down_type == Q4F_T_Q4F);
            uint32_t dn_grid = dn_w8 ? (8u * 256u) : (2048u * 8u);
            uint32_t dn_wg   = dn_w8 ? 256u : 128u;
            hsa_rt_dispatch(&e->hsa, e->K.moe_dn[L->down_type], dn_grid, max_u, 1, dn_wg, 1, 1, 0, &ad, sizeof(ad), false);
        }
    }

    /* 7. Fused MoE 8-slot sum + shared expert gated add + HC post-combine (+ optional next-layer RMSNorm+Q8) */
    if (dn_prompt >= 0) { /* its parts are 16-bit floats */
        struct __attribute__((packed)) {
            void *mp; void *so; void *sg; void *inj; void *rh; void *nw; void *xn; void *xq8; uint32_t B; float eps;
        } ac = { e->buf_moe_part, e->buf_shexp_out, e->buf_shexp_gate, e->buf_inject, e->buf_res_hc,
                 next_hc_norm_w, e->buf_xn, e->buf_xq8_8k, B, e->hdr.rms_eps };
        hsa_rt_dispatch(&e->hsa, e->K.moe_sum_prompt, B * 256u, 1, 1, 256, 1, 1, 0, &ac, sizeof(ac), true);
    } else if (next_hc_norm_w && e->K.moe_shexp_hc_combine_rms_q8 >= 0) {
        struct __attribute__((packed)) {
            void *mp; void *so; void *sg; void *inj; void *rh; void *nw; void *xn; void *xq8; uint32_t B; float eps;
        } ac = { e->buf_moe_part, e->buf_shexp_out, e->buf_shexp_gate, e->buf_inject, e->buf_res_hc,
                 next_hc_norm_w, e->buf_xn, e->buf_xq8_8k, B, e->hdr.rms_eps };
        hsa_rt_dispatch(&e->hsa, e->K.moe_shexp_hc_combine_rms_q8, (B * 4u) * 256u, 1, 1, 256, 1, 1, 0, &ac, sizeof(ac), true);
    } else {
        struct __attribute__((packed)) { void *mp; void *so; void *sg; void *inj; void *rh; uint32_t B; } ac = {
            e->buf_moe_part, e->buf_shexp_out, e->buf_shexp_gate, e->buf_inject, e->buf_res_hc, B
        };
        hsa_rt_dispatch(&e->hsa, e->K.moe_shexp_hc_combine, 8 * 256u, B, 1, 256, 1, 1, 0, &ac, sizeof(ac), true);
    }
}

/* Fill buf_res_hc[B, 4, 2048] from token_embd (or injected ViT visual embeddings on <|image_pad|>) */
static void load_token_embds_hc(qwen4_engine *e, const int32_t *tokens, uint32_t pos0, uint32_t B) {
    for (uint32_t b = 0; b < B; b++) {
        float *dst0 = e->buf_res_hc + (size_t)b * 8192u;
        const float *vis = NULL;
        if (e->n_cur_imgs > 0) {
            uint32_t gpos = pos0 + b;
            for (int k = 0; k < e->n_cur_imgs; k++) {
                uint32_t sp = e->cur_imgs[k].start_pos;
                if (gpos >= sp && gpos < sp + e->cur_imgs[k].n_tokens && e->cur_imgs[k].embd) {
                    vis = e->cur_imgs[k].embd + (size_t)(gpos - sp) * 2048u;
                    break;
                }
            }
        }
        if (vis) {
            memcpy(dst0, vis, 2048u * sizeof(float));
        } else {
            q4e_dequant_tok_embd_row(e, tokens[b], dst0);
        }
        memcpy(dst0 + 2048u, dst0, 2048u * sizeof(float));
        memcpy(dst0 + 4096u, dst0, 2048u * sizeof(float));
        memcpy(dst0 + 6144u, dst0, 2048u * sizeof(float));
    }
}

void q4e_load_single_tok_embd(qwen4_engine *e, int32_t id, float *dst2048) {
    q4e_dequant_tok_embd_row(e, id, dst2048);
}

const char *q4e_batch_error(const qwen4_engine *e, uint32_t pos0, uint32_t B, uint32_t n_rep, uint32_t commit_all,
                            bool scores_for_all, q4_lm_mode lm_mode)
{
    if (B == 0u || B > Q4_PREFILL_BATCH) return "a batch has 1 to 1024 tokens (Q4_PREFILL_BATCH)";
    if (scores_for_all && B > Q4_MAX_BATCH) return "scores for each token are possible for at most 16 tokens (Q4_MAX_BATCH)";
    if (!commit_all && B > Q4_MAX_BATCH) return "at most 16 tokens can wait for a decision (Q4_MAX_BATCH)";
    if (n_rep > Q4_MAX_BATCH) return "more than 16 waiting tokens (Q4_MAX_BATCH)";
    if (pos0 > e->max_ctx || B > e->max_ctx - pos0) return "the batch ends after the context";
    if (lm_mode != e->lm_mode) return "the engine was created for another lm_mode";
    return NULL;
}

/* Run full 40-layer trunk forward pass for tokens[pos0 .. pos0+B-1]
 * (B <= Q4_PREFILL_BATCH, or Q4_MAX_BATCH with scores for all tokens or without commit_all).
 * If compute_lm_head: computes logits for ALL B tokens (or only last token if last_only).
 * Always saves h_nextn into buf_h_nextn[B, 8192].
 */
bool q4e_forward_trunk_batch(qwen4_engine *e,
                                const int32_t *seq_tokens, uint32_t pos0, uint32_t B,
                                uint32_t n_rep, uint32_t commit_all,
                                uint32_t rep_indices, uint32_t k_split, uint32_t branch_split,
                                bool compute_lm_head, bool last_only, q4_lm_mode lm_mode,
                                double *t_ple_ms_out)
{
    const char *err = q4e_batch_error(e, pos0, B, n_rep, commit_all, compute_lm_head && !last_only, lm_mode);
    if (err) {
        fprintf(stderr, "[qwen4] refused %u tokens at position %u: %s\n", B, pos0, err);
        return false;
    }

    /* 0. Ensure lazy KV pages exist for [pos0 .. pos0 + B - 1] (and extend shifted M-RoPE if needed) */
    q4e_ensure_kv_pages(e, pos0 + B);
    if (e->mrope_dirty && pos0 + B > e->mrope_dirty_end) {
        uint32_t ext_end = pos0 + B + 16384u;
        if (ext_end > e->max_ctx) ext_end = e->max_ctx;
        hsa_rt_sync(&e->hsa);
        q4e_fill_rope_1d(e, e->mrope_dirty_end, ext_end - e->mrope_dirty_end, e->mrope_tail_delta);
        e->mrope_dirty_end  = ext_end;
        e->hsa.need_sys_acq = true;
    }

    /* 1. Prepare token embeddings on CPU; PLE n-gram embeddings are overlapped with Layer 0 on GPU */
    load_token_embds_hc(e, seq_tokens + pos0, pos0, B);
    bool ple_done = false;
    if (e->hdr.ple_layer == 0u) {
        double tp0 = q4e_now_s();
        ple_cache_gather_tree(e->ple, seq_tokens, pos0, B, k_split, branch_split, e->buf_ple_emb);
        if (t_ple_ms_out) *t_ple_ms_out += (q4e_now_s() - tp0) * 1e3;
        ple_done = true;
    }

    /* 2. Queue ALL 40 layers with no CPU-GPU sync */
    int dbg  = getenv("Q4_DEBUG") != NULL;
    int prof = getenv("Q4_PROF") != NULL;
    double t_hc = 0, t_mix = 0, t_ffn = 0;
    double t_gdn_gemm = 0, t_gdn_rec = 0, t_full_attn = 0;
    double t_moe_by_type[24] = {0};
    int    c_moe_by_type[24] = {0};
    if (dbg) {
        hsa_rt_sync(&e->hsa);
        fprintf(stderr, "[DBG] init res_hc[0..3]=%.4f %.4f %.4f %.4f, ple[0..3]=%.4f %.4f %.4f %.4f\n",
                e->buf_res_hc[0], e->buf_res_hc[1], e->buf_res_hc[2], e->buf_res_hc[3],
                e->buf_ple_emb[0], e->buf_ple_emb[1], e->buf_ple_emb[2], e->buf_ple_emb[3]);
    }
    bool rms_fused_prev = false;
    bool allow_fuse_rms = (!dbg && !prof && e->K.moe_shexp_hc_combine_rms_q8 >= 0 && !getenv("Q4_NO_FUSE_RMS"));
    bool pf_prog_on     = (e->prefill_cb != NULL && e->pf_cb_total > 0u && B >= 32u);
    uint32_t pf_stride  = (B >= 256u) ? 3u : ((B >= 128u) ? 5u : 10u);
    uint64_t pf_prev_h  = 0ULL;
    uint32_t pf_prev_il = 0u;
    for (uint32_t il = 0; il < e->hdr.n_layer; il++) {
        const layer_weights *L = &e->layers[il];

        /* Prevent single AMDGPU_CS job from exceeding Linux 2s compute watchdog on large B >= 512 prefill */
        if (!pf_prog_on && B >= 512u && il > 0u && (il & 7u) == 0u) {
            hsa_rt_flush(&e->hsa);
        }

        /* PLE at blk.1: flush Layer 0 to GPU immediately, gather PLE on CPU overlapped with Layer 0,
         * then set need_sys_acq=true so Layer 1's quant_x_q8 acquires fresh CPU writes to buf_ple_emb */
        if (il == e->hdr.ple_layer && !ple_done) {
            hsa_rt_flush(&e->hsa);
            double tp0 = q4e_now_s();
            ple_cache_gather_tree(e->ple, seq_tokens, pos0, B, k_split, branch_split, e->buf_ple_emb);
            if (t_ple_ms_out) *t_ple_ms_out += (q4e_now_s() - tp0) * 1e3;
            e->hsa.need_sys_acq = true;
            ple_done = true;
        }
        double tl0 = (dbg || prof) ? q4e_now_s() : 0.0;
        if (il == e->hdr.ple_layer) {
            for (uint32_t t0 = 0; t0 < B; t0 += Q4_MIX_TILE) {
                uint32_t bt = (B - t0 < Q4_MIX_TILE) ? (B - t0) : Q4_MIX_TILE;
                disp_quant(e, e->buf_ple_emb + (size_t)t0 * 2048u, e->buf_xq8_8k, 2048, bt, true);
                disp_dense_k2048(e, L->ple_key,   L->fmt_ple_key, e->buf_xq8_8k, e->buf_ple_key, NULL, 8192, 2048, bt, 0, true);
                disp_dense_k2048(e, L->ple_value, L->fmt_ple_val, e->buf_xq8_8k, e->buf_ple_val, NULL, 2048, 2048, bt, 0, false);
                struct __attribute__((packed)) {
                    void *pk; void *pv; void *nk; void *nq; void *nc; void *cw;
                    void *st; void *pd; void *rh; uint32_t B; uint32_t nr; uint32_t ca;
                    uint32_t ri; uint32_t ks; uint32_t bs; float eps;
                } ap = { e->buf_ple_key, e->buf_ple_val, L->ple_norm_key, L->ple_norm_query, L->ple_norm_conv,
                         L->ple_conv1d, e->ple_conv_st, e->ple_conv_pend, e->buf_res_hc + (size_t)t0 * 8192u,
                         bt, (t0 == 0u) ? n_rep : 0u, commit_all,
                         (t0 == 0u) ? rep_indices : 0u, k_split, branch_split, e->hdr.rms_eps };
                hsa_rt_dispatch(&e->hsa, e->K.ple_apply_fused, 4 * 256u, 1, 1, 256, 1, 1, 0, &ap, sizeof(ap), true);
            }
            if (dbg) { hsa_rt_sync(&e->hsa); fprintf(stderr, "[DBG] after PLE: res_hc[0..3]=%.4f %.4f %.4f %.4f\n", e->buf_res_hc[0], e->buf_res_hc[1], e->buf_res_hc[2], e->buf_res_hc[3]); }
        }

        /* HC Attn Pre-Mix (B <= 1024; skip rms_quant if already fused in previous layer's combine) */
        if (!rms_fused_prev) {
            disp_rms_quant(e, e->buf_res_hc, L->hc_attn_norm, e->buf_xn, e->buf_xq8_8k, B * 4u, 4u, true);
        }
        disp_hc_down(e, L->hc_attn_down_inject, L->fmt_hc_attn_dn, e->buf_xq8_8k, e->buf_lo, e->buf_inject, 260, B, true);
        disp_hc_up_f32_quant(e, L->hc_attn_up, L->fmt_hc_attn_up, e->buf_lo, e->buf_xn, e->buf_cur, e->buf_xq8_8k, B, true);
        int df_tap_k = (e->dflash && e->df_tap_n > 0u) ? dflash2_tap_index(e->dflash, il) : -1;
        bool df_tap_ovl = (df_tap_k >= 0 && e->hdr.is_recurrent[il] && B <= Q4_MIX_TILE);
        if (df_tap_k >= 0 && !df_tap_ovl) {
            dflash2_tap_layer_q8(e->dflash, df_tap_k, e->buf_xq8_8k, e->df_tap_t0, e->df_tap_n, true);
        }
        if (dbg || prof) {
            hsa_rt_sync(&e->hsa);
            t_hc += (q4e_now_s() - tl0) * 1e3;
            if (dbg && il < 4) fprintf(stderr, "[DBG L%u] HC_pre cur[0..3]=%.4f %.4f %.4f %.4f inj=%.4f %.4f\n",
                il, e->buf_cur[0], e->buf_cur[1], e->buf_cur[2], e->buf_cur[3], e->buf_inject[0], e->buf_inject[1]);
            tl0 = q4e_now_s();
        }

        /* Token Mixer (sub-tiled in Q4_MIX_TILE = 256 chunks so scratch stays compact & GDN/Attn bit-exact) */
        if (e->hdr.is_recurrent[il]) {
            int ri = e->recr_idx[il];
            for (uint32_t t0 = 0; t0 < B; t0 += Q4_MIX_TILE) {
                uint32_t bt = (B - t0 < Q4_MIX_TILE) ? (B - t0) : Q4_MIX_TILE;
                void  *xq_in = (uint8_t *)e->buf_xq8_8k + (size_t)t0 * 32u * 72u;
                float *rh_t  = e->buf_res_hc + (size_t)t0 * 8192u;
                float *inj_t = e->buf_inject + (size_t)t0 * 4u;
                double ttile0 = prof ? q4e_now_s() : 0.0;
                disp_dense_k2048(e, L->attn_qkv_gate, L->fmt_qkv_gate, xq_in, e->buf_qkvz, NULL, 12288, 2048, bt, 0, true);
                disp_q8f_k2048(e, L->ssm_beta_alpha, xq_in, e->buf_ba, 64, 2048, bt, 0, false);
                if (df_tap_ovl) {
                    dflash2_tap_layer_q8(e->dflash, df_tap_k, e->buf_xq8_8k, e->df_tap_t0, e->df_tap_n, false);
                }
                double tm1 = 0;
                if (prof) { hsa_rt_sync(&e->hsa); tm1 = q4e_now_s(); t_gdn_gemm += (tm1 - ttile0) * 1e3; }
                {
                    struct __attribute__((packed)) {
                        void *qz; void *cw; void *cs; void *cp; void *qo;
                        uint32_t B; uint32_t nr; uint32_t ca; uint32_t ri; uint32_t ks; uint32_t bs;
                    } ac = { e->buf_qkvz, L->ssm_conv1d, e->conv_state[ri], e->conv_pend[ri], e->buf_qkv_conv,
                             bt, (t0 == 0u) ? n_rep : 0u, commit_all, (t0 == 0u) ? rep_indices : 0u, k_split, branch_split };
                    hsa_rt_dispatch(&e->hsa, e->K.gdn_conv_silu, (8192u / 256u) * 256u, 1, 1, 256, 1, 1, 0, &ac, sizeof(ac), true);
                }
                bool replay = (t0 == 0u && n_rep > 0u);
                if (commit_all && !replay && branch_split == 0u && !e->ssm_fp16 && bt >= 16u && !getenv("Q4_NO_PROMPT_GDN")) {
                    /* Prompts: 32 tokens at a time */
                    struct __attribute__((packed)) {
                        void *qc; void *qz; void *ba; void *dt; void *sa; void *sn; void *st; void *out_q8; uint32_t B; float eps;
                    } ag = { e->buf_qkv_conv, e->buf_qkvz, e->buf_ba, L->ssm_dt, L->ssm_a, L->ssm_norm,
                             e->ssm_state[ri], e->buf_xq8_mix, bt, e->hdr.rms_eps };
                    hsa_rt_dispatch(&e->hsa, e->K.gdn_prompt_wmma, 32u * 512u, 1, 1, 512, 1, 1, 0, &ag, sizeof(ag), true);
                } else {
                    /* FUSED gdn_recurrent_fused -> directly outputs act_q8_64 into buf_xq8_mix */
                    struct __attribute__((packed)) {
                        void *qc; void *qz; void *ba; void *dt; void *sa; void *sn; void *st; void *fk;
                        void *pk; void *pv; void *pgb; void *out_q8;
                        uint32_t B; uint32_t nr; uint32_t ca; uint32_t ri; uint32_t ks; uint32_t bs; float eps;
                    } ag = { e->buf_qkv_conv, e->buf_qkvz, e->buf_ba, L->ssm_dt, L->ssm_a, L->ssm_norm,
                             e->ssm_state[ri], e->buf_ssm_fork, e->ssm_pend_k[ri], e->ssm_pend_v[ri], e->ssm_pend_gb[ri],
                             e->buf_xq8_mix, bt, (t0 == 0u) ? n_rep : 0u, commit_all, (t0 == 0u) ? rep_indices : 0u, k_split, branch_split, e->hdr.rms_eps };
                    int gk = e->ssm_fp16 ? e->K.gdn_rec_fp16_v2 : e->K.gdn_recurrent_fused;
                    uint32_t gwg = e->ssm_fp16 ? 256u : 512u;
                    hsa_rt_dispatch(&e->hsa, gk, 32u * gwg, 1, 1, gwg, 1, 1, 0, &ag, sizeof(ag), true);
                }
                if (prof) { hsa_rt_sync(&e->hsa); double tm2 = q4e_now_s(); t_gdn_rec += (tm2 - tm1) * 1e3; tm1 = tm2; }
                disp_dense_k2048(e, L->ssm_out, L->fmt_ssm_out, e->buf_xq8_mix, rh_t, inj_t, 2048, 4096, bt, 2, true);
                if (prof) { hsa_rt_sync(&e->hsa); t_gdn_gemm += (q4e_now_s() - tm1) * 1e3; }
            }
        } else {
            for (uint32_t t0 = 0; t0 < B; t0 += Q4_MIX_TILE) {
                uint32_t bt = (B - t0 < Q4_MIX_TILE) ? (B - t0) : Q4_MIX_TILE;
                void *xq_in = (uint8_t *)e->buf_xq8_8k + (size_t)t0 * 32u * 72u;
                dispatch_full_attn_layer(e, (int)il, pos0 + t0, bt, k_split, branch_split,
                                         xq_in, e->buf_res_hc + (size_t)t0 * 8192u, e->buf_inject + (size_t)t0 * 4u);
            }
            if (prof) { hsa_rt_sync(&e->hsa); t_full_attn += (q4e_now_s() - tl0) * 1e3; }
        }
        if (dbg || prof) {
            if (!prof) hsa_rt_sync(&e->hsa);
            t_mix += (q4e_now_s() - tl0) * 1e3;
            tl0 = q4e_now_s();
        }

        /* MoE + Shexp FFN (+ fuse combine with next layer's hc_attn_norm, or output_hc_norm on il==39) */
        void *next_nw = NULL;
        if (allow_fuse_rms) {
            if (il + 1u < e->hdr.n_layer) {
                if (il + 1u != e->hdr.ple_layer) next_nw = e->layers[il + 1u].hc_attn_norm;
            } else if (compute_lm_head && !last_only) {
                next_nw = e->output_hc_norm;
            }
        }
        dispatch_ffn_layer(e, (int)il, B, next_nw);
        rms_fused_prev = (next_nw != NULL);
        if (pf_prog_on && ((il + 1u) % pf_stride == 0u || il + 1u == e->hdr.n_layer)) {
            uint64_t cur_h = (il + 1u < e->hdr.n_layer) ? hsa_rt_flush_handle(&e->hsa) : 0ULL;
            if (pf_prev_h != 0ULL) {
                if (il + 1u == e->hdr.n_layer) hsa_rt_flush(&e->hsa);
                hsa_rt_wait_handle(&e->hsa, pf_prev_h);
                uint32_t est = e->pf_cb_base + (uint32_t)(((uint64_t)B * (pf_prev_il + 1u)) / e->hdr.n_layer);
                if (est > e->pf_cb_total) est = e->pf_cb_total;
                if (e->prefill_cb(est, e->pf_cb_total, (q4e_now_s() - e->pf_cb_t0) * 1e3, e->prefill_cb_ud)) e->pf_stop = true;
            }
            pf_prev_h  = cur_h;
            pf_prev_il = il;
        }
        if (dbg || prof) {
            hsa_rt_sync(&e->hsa);
            double dt_f = (q4e_now_s() - tl0) * 1e3;
            t_ffn += dt_f;
            if (prof) { t_moe_by_type[L->gate_up_type] += dt_f; c_moe_by_type[L->gate_up_type]++; }
        }
    }
    if (dbg || prof) {
        fprintf(stderr, "[DBG TIMING B=%u] hc=%.2fms mix=%.2fms (gdn_mm=%.2f gdn_rec=%.2f full=%.2f) ffn=%.2fms (total40=%.2fms)\n",
                B, t_hc, t_mix, t_gdn_gemm, t_gdn_rec, t_full_attn, t_ffn, t_hc+t_mix+t_ffn);
        if (prof) {
            static const char *tn[21] = {"F32","BF16","Q8F","Q4F","Q1F","Q5K","IQ1S","IQ1M","IQ2XXS","IQ2XS","IQ2S","IQ3XXS","IQ3S","Q3F","Q2F","Q2LM","Q6K","Q4K","IQ4XS","SLAB","SLAB3S"};
            fprintf(stderr, "  [FFN by GU type]:");
            for (int t = 0; t < 21; t++) if (c_moe_by_type[t]) fprintf(stderr, " %s(%dL)=%.2fms(%.2f/L)", tn[t], c_moe_by_type[t], t_moe_by_type[t], t_moe_by_type[t]/c_moe_by_type[t]);
            if (e->moe_cached && (e->exp_hits + e->exp_misses) > 0) {
                fprintf(stderr, " | LRU hits=%llu misses=%llu (%.1f%%, copy=%.1fms)",
                        (unsigned long long)e->exp_hits, (unsigned long long)e->exp_misses,
                        100.0 * (double)e->exp_hits / (double)(e->exp_hits + e->exp_misses), e->exp_miss_ms);
            }
            fprintf(stderr, "\n");
        }
    }

    if (!compute_lm_head) {
        hsa_rt_sync(&e->hsa);
        return true;
    }

    /* 3. Final Output HC Mixer (note: buf_res_hc holds h_nextn BEFORE final mixer) */
    uint32_t B_lm = last_only ? 1u : B;
    float *rh_lm  = last_only ? (e->buf_res_hc + (size_t)(B - 1u) * 8192u) : e->buf_res_hc;

    if (!rms_fused_prev) {
        disp_rms_quant(e, rh_lm, e->output_hc_norm, e->buf_xn, e->buf_xq8_8k, B_lm * 4u, 4u, true);
    }
    disp_hc_down(e, e->output_hc_down, 2u, e->buf_xq8_8k, e->buf_lo, NULL, 256, B_lm, true);
    disp_hc_up_f32_quant(e, e->output_hc_up, 2u, e->buf_lo, e->buf_xn, e->buf_cur, e->buf_xq8_8k, B_lm, true);

    /* 4. LM head: full Q5_K or 2-stage (Q1F/Q2F screen -> top-512 -> exact Q5_K) */
    uint32_t nv = e->hdr.n_vocab;
    if (lm_mode == Q4_LM_EXACT_FULL && e->output_q5k) {
        struct __attribute__((packed)) { void *W; void *X; void *cands; void *Y; uint32_t M; uint32_t B; } a5 = {
            e->output_q5k, e->buf_cur, NULL, e->buf_logits, nv, B_lm
        };
        hsa_rt_dispatch(&e->hsa, e->K.lm_head_q5k_exact, ((nv + 3u) >> 2) * 128u, B_lm, 1, 128, 1, 1, 0, &a5, sizeof(a5), true);
        hsa_rt_sync(&e->hsa);
    } else {
        double tlm0 = dbg ? q4e_now_s() : 0.0;
        if (e->output_q2lm) {
            /* Fused 256-row/WG Q2SYM Screener + 1-WG L2 Top-K Selector */
            uint32_t n_wg = (nv + 255u) >> 8;
            uint32_t M    = 4096u + (n_wg - 16u) * 8u;
            float    *pv  = e->buf_logits;
            uint32_t *pid = (uint32_t *)(e->buf_logits + 16u * 16384u);
            struct __attribute__((packed)) { void *W; void *X; void *v; void *id; uint32_t N; uint32_t B; } at = {
                e->output_q2lm, e->buf_xq8_8k, pv, pid, nv, B_lm
            };
            hsa_rt_dispatch(&e->hsa, e->K.lm_head_q2lm_top, n_wg * 256u, 1, 1, 256, 1, 1, 0, &at, sizeof(at), true);
            struct __attribute__((packed)) { void *v; void *id; void *ci; void *hc; uint32_t M; uint32_t B; uint32_t tc; } as = {
                pv, pid, e->buf_cand_ids, e->buf_hist_cnt, M, B_lm, 24u
            };
            hsa_rt_dispatch(&e->hsa, e->K.lm_select_top_pairs, 256u, B_lm, 1, 256, 1, 1, 0, &as, sizeof(as), true);
        } else if (lm_mode != Q4_LM_2STAGE_Q2F && e->output_q1f) {
            /* 256-row/WG 4-row-blocked 1-bit Q1F screener (79.5 MB) */
            uint32_t n_wg = (nv + 255u) >> 8;
            uint32_t M    = 4096u + (n_wg - 16u) * 8u;
            float    *pv  = e->buf_logits;
            uint32_t *pid = (uint32_t *)(e->buf_logits + 16u * 16384u);
            if (B_lm == 1u) {
                struct __attribute__((packed)) { void *W; void *X; void *v; void *id; uint32_t N; } ab1 = {
                    e->output_q1f, e->buf_xq8_8k, pv, pid, nv
                };
                hsa_rt_dispatch(&e->hsa, e->K.lm_head_q1f_top_b1, n_wg * 256u, 1, 1, 256, 1, 1, 0, &ab1, sizeof(ab1), true);
            } else {
                struct __attribute__((packed)) { void *W; void *X; void *v; void *id; uint32_t N; uint32_t B; uint32_t nwg; uint32_t sr0; } at = {
                    e->output_q1f, e->buf_xq8_8k, pv, pid, nv, B_lm, n_wg, 0u
                };
                hsa_rt_dispatch(&e->hsa, e->K.lm_head_q1f_top, n_wg * 256u, 1, 1, 256, 1, 1, 0, &at, sizeof(at), true);
            }
            struct __attribute__((packed)) { void *v; void *id; void *ci; void *hc; uint32_t M; uint32_t B; uint32_t tc; } as = {
                pv, pid, e->buf_cand_ids, e->buf_hist_cnt, M, B_lm, Q4_SCREEN_CANDS
            };
            hsa_rt_dispatch(&e->hsa, e->K.lm_select_top_pairs, 256u, B_lm, 1, 256, 1, 1, 0, &as, sizeof(as), true);
        } else {
            uint32_t target_cands = 96u;
            if (lm_mode == Q4_LM_2STAGE_Q2F && e->output_q2f) {
                struct __attribute__((packed)) { void *W; void *X; void *Y; uint32_t N; uint32_t B; } a2 = {
                    e->output_q2f, e->buf_xq8_8k, e->buf_logits, nv, B_lm
                };
                hsa_rt_dispatch(&e->hsa, e->K.lm_head_q2f_screen, ((nv + 3u) >> 2) * 128u, 1, 1, 128, 1, 1, 0, &a2, sizeof(a2), true);
                target_cands = 32u;
            } else {
                struct __attribute__((packed)) { void *W; void *X; void *Y; uint32_t N; uint32_t B; } a1 = {
                    e->output_q1f, e->buf_xq8_8k, e->buf_logits, nv, B_lm
                };
                hsa_rt_dispatch(&e->hsa, e->K.lm_head_q1f_screen, ((nv + 7u) >> 3) * 256u, 1, 1, 256, 1, 1, 0, &a1, sizeof(a1), true);
            }
            uint32_t n_chunks = (nv + 1023u) >> 10;
            {
                struct __attribute__((packed)) { void *sc; void *cm; void *hc; uint32_t N; uint32_t B; } am = {
                    e->buf_logits, e->buf_chunk_max, e->buf_hist_cnt, nv, B_lm
                };
                hsa_rt_dispatch(&e->hsa, e->K.lm_hist_max, n_chunks * 256u, B_lm, 1, 256, 1, 1, 0, &am, sizeof(am), true);
            }
            {
                struct __attribute__((packed)) { void *sc; void *cm; void *hc; uint32_t N; uint32_t nc; uint32_t B; } ab = {
                    e->buf_logits, e->buf_chunk_max, e->buf_hist_cnt, nv, n_chunks, B_lm
                };
                hsa_rt_dispatch(&e->hsa, e->K.lm_hist_build, n_chunks * 256u, B_lm, 1, 256, 1, 1, 0, &ab, sizeof(ab), true);
            }
            {
                struct __attribute__((packed)) { void *sc; void *cm; void *hc; void *ci; uint32_t N; uint32_t nc; uint32_t B; uint32_t tc; } ac = {
                    e->buf_logits, e->buf_chunk_max, e->buf_hist_cnt, e->buf_cand_ids, nv, n_chunks, B_lm, target_cands
                };
                hsa_rt_dispatch(&e->hsa, e->K.lm_hist_collect, n_chunks * 256u, B_lm, 1, 256, 1, 1, 0, &ac, sizeof(ac), true);
            }
        }
        hsa_rt_sync(&e->hsa);
        double tlm1 = dbg ? q4e_now_s() : 0.0;
        /* Stage 2: Exact Q5_K/Q6_K scoring of the <= 256 global candidates on CPU mmap (0 MB pinned GPU RAM, ~0.04 ms) */
        q4e_cpu_score_lm_cands(e, e->buf_cur, B_lm);
        if (dbg) {
            double tlm2 = q4e_now_s();
            fprintf(stderr, "[DBG LM B=%u] gpu_screen+hist=%.2fms cpu_q5k=%.2fms (cands0=%u)\n",
                    B_lm, (tlm1 - tlm0) * 1e3, (tlm2 - tlm1) * 1e3, e->buf_hist_cnt[64]);
        }
    }

    /* Save h_nextn for blk.40 MTP drafting (skip uncached WC VRAM copy when DFlash2 is active) */
    if (!e->dflash && e->layers[40].nextn_eh_proj) {
        if (last_only) {
            memcpy(e->buf_h_nextn, e->buf_res_hc + (size_t)(B - 1u) * 8192u, 8192u * sizeof(float));
        } else {
            memcpy(e->buf_h_nextn, e->buf_res_hc, (size_t)B * 8192u * sizeof(float));
        }
    }
    return true;
}

/* Fix indexer_update_and_q WG count bug noted above: let's make sure we always launch 5 WGs */

/* Batched blk.40 KV-cache fill (NO FFN/LM head needed for KV? Wait: attention K/V only depends on
 * eh_proj -> HC_attn_pre -> attn_k/v/indexer We don't even need to run MoE FFN or LM head when
 * filling blk.40's KV cache for past positions — ONLY eh_proj + HC_attn_pre + attn_k/v/idx
 * Runs in ~0.15 ms for a 16-token chunk */
void q4e_forward_mtp_kv_fill(qwen4_engine *e, const int32_t *next_toks, const float *h_trunk_batch, uint32_t mtp_pos0, uint32_t B) {
    if (B == 0 || !e->layers[40].nextn_eh_proj) return;
    const layer_weights *L = &e->layers[40];
    /* Reuse buf_cur[B, 2048] for tok_embds */
    for (uint32_t b = 0; b < B; b++) {
        q4e_load_single_tok_embd(e, next_toks[b], e->buf_cur + (size_t)b * 2048u);
    }
    q4e_ensure_kv_pages(e, mtp_pos0 + B);
    /* Process in Q4_MIX_TILE=256 tiles (copies into buf_ple_key before eh_proj writes buf_res_hc[0..64)) */
    for (uint32_t t0 = 0; t0 < B; t0 += Q4_MIX_TILE) {
        uint32_t bt = (B - t0 < Q4_MIX_TILE) ? (B - t0) : Q4_MIX_TILE;
        if (t0 > 0u) hsa_rt_sync(&e->hsa);
        memcpy(e->buf_ple_key, h_trunk_batch + (size_t)t0 * 8192u, (size_t)bt * 8192u * sizeof(float));
        e->hsa.need_sys_acq = true;
        for (uint32_t off = 0; off < bt; off += 64u) {
            uint32_t bn = (bt - off < 64u) ? (bt - off) : 64u;
            {
                struct __attribute__((packed)) { void *te; void *ht; void *ew; void *hw; void *eq; uint32_t B; float eps; } a = {
                    e->buf_cur + (size_t)(t0 + off) * 2048u, e->buf_ple_key + (size_t)off * 8192u,
                    L->nextn_enorm, L->nextn_hnorm, e->buf_xq8_8k, bn, e->hdr.rms_eps
                };
                hsa_rt_dispatch(&e->hsa, e->K.mtp_prep_eh_q8, bn * 256u, 1, 1, 256, 1, 1, 0, &a, sizeof(a), true);
            }
            disp_dense_k2048(e, L->nextn_eh_proj, L->fmt_eh_proj, e->buf_xq8_8k, e->buf_res_hc, NULL, 2048, 4096, bn * 4u, 0, true);

            /* HC Attn Pre-Mix -> buf_ple_val [bn, 2048] (don't clobber buf_cur which holds remaining tok_embds) */
            disp_rms_quant(e, e->buf_res_hc, L->hc_attn_norm, e->buf_xn, e->buf_xq8_8k, bn * 4u, 4u, true);
            disp_hc_down(e, L->hc_attn_down_inject, L->fmt_hc_attn_dn, e->buf_xq8_8k, e->buf_lo, e->buf_inject, 260, bn, true);
            disp_hc_up_f32_quant(e, L->hc_attn_up, L->fmt_hc_attn_up, e->buf_lo, e->buf_xn, e->buf_ple_val, e->buf_xq8_8k, bn, true);

            /* Compute only K, V, and indexer K and store into blk.40 caches (ai = 10); skip Q/Attn/MoE */
            int ai = 10;
            uint32_t p0 = mtp_pos0 + t0 + off;
            disp_q4f_k2048(e, L->attn_k,     e->buf_xq8_8k, e->buf_k_in,  NULL, 512, 2048, bn, 0, true);
            disp_q4f_k2048(e, L->attn_v,     e->buf_xq8_8k, e->buf_v_in,  NULL, 512, 2048, bn, 0, false);
            disp_q8f_k2048(e, L->idx_k_proj, e->buf_xq8_8k, e->buf_idx_k,       128, 2048, bn, 0, false);
            if (e->kv_paged) {
                struct __attribute__((packed)) {
                    void *qf; void *ki; void *vi; void *qnw; void *knw; void *rcs;
                    void *qo; void *go; void *pgs; uint32_t ai; uint32_t p0; uint32_t B; uint32_t ks; uint32_t bs; float eps;
                } a = { e->buf_q_full, e->buf_k_in, e->buf_v_in, L->attn_q_norm, L->attn_k_norm, e->rope_cs,
                        e->buf_q_rope, e->buf_gate_sig, e->d_kv_pages, (uint32_t)ai, p0, bn, 0u, 0u, e->hdr.rms_eps };
                hsa_rt_dispatch(&e->hsa, e->K.attn_qk_norm_rope_kv_paged, 18 * 256u, bn, 1, 256, 1, 1, 0, &a, sizeof(a), true);
                struct __attribute__((packed)) {
                    void *iki; void *iqi; void *knw; void *qnw; void *rcs;
                    void *ikr; void *iqo; uint32_t p0; uint32_t B; uint32_t ks; uint32_t bs; float eps;
                } aiq = { e->buf_idx_k, e->buf_idx_q, L->idx_k_norm, L->idx_q_norm, e->rope_cs,
                          e->idx_k_raw[ai], e->buf_idx_q_r, p0, bn, 0u, 0u, e->hdr.rms_eps };
                hsa_rt_dispatch(&e->hsa, e->K.indexer_update_and_q_ring, 5u * 128u, bn, 1, 128, 1, 1, 0, &aiq, sizeof(aiq), false);
            } else {
                struct __attribute__((packed)) {
                    void *qf; void *ki; void *vi; void *qnw; void *knw; void *rcs;
                    void *qo; void *go; void *kc; void *vc; uint32_t p0; uint32_t B; uint32_t ks; uint32_t bs; float eps;
                } a = { e->buf_q_full, e->buf_k_in, e->buf_v_in, L->attn_q_norm, L->attn_k_norm, e->rope_cs,
                        e->buf_q_rope, e->buf_gate_sig, e->k_cache[ai], e->v_cache[ai], p0, bn, 0u, 0u, e->hdr.rms_eps };
                hsa_rt_dispatch(&e->hsa, e->K.attn_qk_norm_rope_kv, 18 * 256u, bn, 1, 256, 1, 1, 0, &a, sizeof(a), true);
                struct __attribute__((packed)) {
                    void *iki; void *iqi; void *knw; void *qnw; void *rcs;
                    void *ikr; void *ikp; void *iqo; uint32_t p0; uint32_t B; uint32_t ks; uint32_t bs; float eps;
                } aiq = { e->buf_idx_k, e->buf_idx_q, L->idx_k_norm, L->idx_q_norm, e->rope_cs,
                          e->idx_k_raw[ai], e->idx_k_pool[ai], e->buf_idx_q_r, p0, bn, 0u, 0u, e->hdr.rms_eps };
                hsa_rt_dispatch(&e->hsa, e->K.indexer_update_and_q, 5u * 128u, bn, 1, 128, 1, 1, 0, &aiq, sizeof(aiq), false);
            }
            uint32_t new_n_blks = (p0 + bn) >> 2;
            if (new_n_blks > e->pooled_blks[ai]) {
                uint32_t blk0 = e->pooled_blks[ai], cnt = new_n_blks - blk0;
                if (e->kv_paged) {
                    struct __attribute__((packed)) {
                        void *ikr; void *knw; void *rcs; void *pgs; uint32_t ai; uint32_t b0; uint32_t nb; float eps;
                    } ap = { e->idx_k_raw[ai], L->idx_k_norm, e->rope_cs, e->d_kv_pages, (uint32_t)ai, blk0, cnt, e->hdr.rms_eps };
                    hsa_rt_dispatch(&e->hsa, e->K.indexer_pool_blocks_paged, cnt * 128u, 1, 1, 128, 1, 1, 0, &ap, sizeof(ap), true);
                } else {
                    struct __attribute__((packed)) {
                        void *ikr; void *knw; void *rcs; void *ikp; uint32_t b0; uint32_t nb; float eps;
                    } ap = { e->idx_k_raw[ai], L->idx_k_norm, e->rope_cs, e->idx_k_pool[ai], blk0, cnt, e->hdr.rms_eps };
                    hsa_rt_dispatch(&e->hsa, e->K.indexer_pool_blocks, cnt * 128u, 1, 1, 128, 1, 1, 0, &ap, sizeof(ap), true);
                }
                e->pooled_blks[ai] = new_n_blks;
            }
        }
    }
    hsa_rt_sync(&e->hsa);
}

/* ---------------- MTP blk.40 single draft step (takes ~0.7 ms) ---------------- */

int32_t q4e_forward_mtp_draft_step(qwen4_engine *e, int32_t tok_id, const float *h_in, uint32_t pos,
                                      bool update_h_out, q4_sampler_cfg *scfg, const penalty_ctx *pctx,
                                      cand_dist *out_dist, int32_t *out_top2, float *out_margin) {
    q4e_ensure_kv_pages(e, pos + 1u);
    const layer_weights *L = &e->layers[40];
    q4e_load_single_tok_embd(e, tok_id, e->buf_mtp_tok_e);
    if (h_in != e->buf_mtp_h) memcpy(e->buf_mtp_h, h_in, 8192u * sizeof(float));

    /* 1. Fused enorm(e) + hnorm(h) -> direct act_q8_64 [4, 64] (avoids disp_quant) */
    {
        struct __attribute__((packed)) { void *te; void *ht; void *ew; void *hw; void *eq; uint32_t B; float eps; } a = {
            e->buf_mtp_tok_e, e->buf_mtp_h, L->nextn_enorm, L->nextn_hnorm, e->buf_xq8_8k, 1u, e->hdr.rms_eps
        };
        hsa_rt_dispatch(&e->hsa, e->K.mtp_prep_eh_q8, 256u, 1, 1, 256, 1, 1, 0, &a, sizeof(a), true);
    }
    /* eh_proj: [2048, 4096] @ [4, 4096] -> buf_res_hc[4, 2048] */
    disp_dense_k2048(e, L->nextn_eh_proj, L->fmt_eh_proj, e->buf_xq8_8k, e->buf_res_hc, NULL, 2048, 4096, 4u, 0, true);

    /* 2. blk.40 HC Attn Pre-Mix + Full QSA Attn (ai = 10) */
    disp_rms_quant(e, e->buf_res_hc, L->hc_attn_norm, e->buf_xn, e->buf_xq8_8k, 4u, 4u, true);
    disp_hc_down(e, L->hc_attn_down_inject, L->fmt_hc_attn_dn, e->buf_xq8_8k, e->buf_lo, e->buf_inject, 260, 1u, true);
    disp_hc_up_f32_quant(e, L->hc_attn_up, L->fmt_hc_attn_up, e->buf_lo, e->buf_xn, e->buf_cur, e->buf_xq8_8k, 1u, true);
    dispatch_full_attn_layer(e, 40, pos, 1u, 0u, 0u, e->buf_xq8_8k, e->buf_res_hc, e->buf_inject);

    /* 3. blk.40 MoE + Shexp FFN */
    dispatch_ffn_layer(e, 40, 1u, NULL);

    /* 4. blk.40 nextn HC Head Mixer (even-grid hc_down + fused quant(buf_lo) hc_up -> direct Q8) */
    disp_rms_quant(e, e->buf_res_hc, L->nextn_hc_head_norm, e->buf_xn, e->buf_xq8_8k, 4u, 4u, true);
    disp_hc_down(e, L->nextn_hc_head_down, L->fmt_nextn_hc_dn, e->buf_xq8_8k, e->buf_lo, NULL, 256, 1u, true);
    disp_hc_up_f32_quant(e, L->nextn_hc_head_up, L->fmt_nextn_hc_up, e->buf_lo, e->buf_xn, e->buf_cur, e->buf_xq8_8k, 1u, true);

    /* 5. 256-row/WG draft LM head and 1-WG top-K selector */
    const char *ev_dq1 = getenv("Q4_DRAFT_Q1F");
    int use_draft_q1f = (!e->output_draft && e->output_q1f) ? 1 : (ev_dq1 ? (atoi(ev_dq1) > 0) : 0);
    uint32_t dv = (use_draft_q1f && !e->output_draft) ? 65536u : e->hdr.draft_vocab_size;
    const char *env_dv = getenv("Q4_DRAFT_VOCAB");
    if (env_dv) {
        uint32_t v = (uint32_t)atoi(env_dv);
        uint32_t max_dv = (use_draft_q1f && e->output_q1f) || e->output_q2lm ? e->hdr.n_vocab : e->hdr.draft_vocab_size;
        if (v >= 8192u && v <= max_dv) dv = v;
    }
    if (use_draft_q1f && e->output_q1f) {
        uint32_t n_wg = (dv + 255u) >> 8;
        uint32_t M    = 4096u + (n_wg - 16u) * 8u;
        float    *pv  = e->buf_logits;
        uint32_t *pid = (uint32_t *)(e->buf_logits + 16u * 16384u);
        struct __attribute__((packed)) { void *W; void *X; void *v; void *id; uint32_t N; } ab1 = {
            e->output_q1f, e->buf_xq8_8k, pv, pid, dv
        };
        hsa_rt_dispatch(&e->hsa, e->K.lm_head_q1f_top_b1, n_wg * 256u, 1, 1, 256, 1, 1, 0, &ab1, sizeof(ab1), true);
        struct __attribute__((packed)) { void *v; void *id; void *ci; void *hc; uint32_t M; uint32_t B; uint32_t tc; } as = {
            pv, pid, e->buf_cand_ids, e->buf_hist_cnt, M, 1u, 48u
        };
        hsa_rt_dispatch(&e->hsa, e->K.lm_select_top_pairs, 256u, 1u, 1, 256, 1, 1, 0, &as, sizeof(as), true);
    } else if (e->draft_is_q2lm) {
        uint32_t n_wg = (dv + 255u) >> 8;
        uint32_t M    = 4096u + (n_wg - 16u) * 8u;
        float    *pv  = e->buf_logits;
        uint32_t *pid = (uint32_t *)(e->buf_logits + 16u * 16384u);
        struct __attribute__((packed)) { void *W; void *X; void *v; void *id; uint32_t N; uint32_t B; } at = {
            e->output_draft, e->buf_xq8_8k, pv, pid, dv, 1u
        };
        hsa_rt_dispatch(&e->hsa, e->K.lm_head_q2lm_top, n_wg * 256u, 1, 1, 256, 1, 1, 0, &at, sizeof(at), true);
        struct __attribute__((packed)) { void *v; void *id; void *ci; void *hc; uint32_t M; uint32_t B; uint32_t tc; } as = {
            pv, pid, e->buf_cand_ids, e->buf_hist_cnt, M, 1u, 24u
        };
        hsa_rt_dispatch(&e->hsa, e->K.lm_select_top_pairs, 256u, 1u, 1, 256, 1, 1, 0, &as, sizeof(as), true);
    } else {
        disp_q4f_k2048(e, e->output_draft, e->buf_xq8_8k, e->buf_logits, NULL, dv, 2048, 1u, 0, true);
        uint32_t n_chunks = (dv + 1023u) >> 10;
        {
            struct __attribute__((packed)) { void *sc; void *cm; void *hc; uint32_t N; uint32_t B; } am = {
                e->buf_logits, e->buf_chunk_max, e->buf_hist_cnt, dv, 1u
            };
            hsa_rt_dispatch(&e->hsa, e->K.lm_hist_max, n_chunks * 256u, 1, 1, 256, 1, 1, 0, &am, sizeof(am), true);
        }
        {
            struct __attribute__((packed)) { void *sc; void *cm; void *hc; uint32_t N; uint32_t nc; uint32_t B; } ab = {
                e->buf_logits, e->buf_chunk_max, e->buf_hist_cnt, dv, n_chunks, 1u
            };
            hsa_rt_dispatch(&e->hsa, e->K.lm_hist_build, n_chunks * 256u, 1, 1, 256, 1, 1, 0, &ab, sizeof(ab), true);
        }
        {
            struct __attribute__((packed)) { void *sc; void *cm; void *hc; void *ci; uint32_t N; uint32_t nc; uint32_t B; uint32_t tc; } ac = {
                e->buf_logits, e->buf_chunk_max, e->buf_hist_cnt, e->buf_cand_ids, dv, n_chunks, 1u, 16u
            };
            hsa_rt_dispatch(&e->hsa, e->K.lm_hist_collect, n_chunks * 256u, 1, 1, 256, 1, 1, 0, &ac, sizeof(ac), true);
        }
    }
    hsa_rt_sync(&e->hsa);

    if (update_h_out) memcpy(e->buf_mtp_h, e->buf_res_hc, 8192u * sizeof(float));

    /* Exact Q5_K Stage-2 refinement on global top-<=48 hot RAM draft candidates (~0.015 ms) */
    uint32_t nc = e->buf_hist_cnt[64];
    if (nc > Q4_MAX_CANDS) nc = Q4_MAX_CANDS;
    q4e_cpu_score_lm_cands(e, e->buf_cur, 1u);

    if (scfg && scfg->temp > 0.0f) {
        cand_dist dd;
        q4e_build_cand_dist(e->buf_cand_ids, e->buf_cand_exact, nc, scfg, pctx, &dd);
        int32_t d = q4e_sample_from_dist(&dd, &scfg->rng_state);
        if (out_dist) *out_dist = dd;
        if (out_top2) *out_top2 = (dd.n > 1) ? (dd.id[0] == d ? dd.id[1] : dd.id[0]) : d;
        if (out_margin) {
            float pc = dist_prob(&dd, d);
            if (pc < 0.005f) pc = 0.005f;
            if (pc > 0.999f) pc = 0.999f;
            *out_margin = logf(pc / (1.0f - pc));
        }
        return d;
    }

    penalty_ht ht;
    q4e_penalty_ht_build(&ht, scfg, pctx);

    float best1_v = -1e30f, best2_v = -1e30f;
    int32_t best1_id = 0, best2_id = 0;
    for (uint32_t i = 0; i < nc; i++) {
        int32_t id = (int32_t)e->buf_cand_ids[i];
        float v = penalty_ht_apply(&ht, id, e->buf_cand_exact[i]);
        if (v > best1_v) {
            best2_v = best1_v; best2_id = best1_id;
            best1_v = v;       best1_id = id;
        } else if (v > best2_v && id != best1_id) {
            best2_v = v;       best2_id = id;
        }
    }
    if (out_dist) { out_dist->id[0] = best1_id; out_dist->p[0] = 1.0f; out_dist->n = 1; }
    if (out_top2)   *out_top2   = best2_id;
    if (out_margin) *out_margin = (best2_v > -1e20f) ? (best1_v - best2_v) : 100.0f;
    return best1_id;
}
