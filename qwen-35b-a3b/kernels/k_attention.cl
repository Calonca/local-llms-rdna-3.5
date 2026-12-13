/* Full attention (GQA-8) and QSA sparse indexer: contiguous and 128K lazy paged Q8_0 KV cache kernels. */

/* ============================================================================
 * 6. FULL ATTENTION + QSA SPARSE INDEXER (10 trunk layers + blk.40 MTP)
 *    Step A: Split Q/gate from Qcur_full[B, 8192], Q-norm, K-norm, NEOX partial
 *            RoPE (64/256), store K/V into FP16 KV cache
 *    Qcur_full layout per token: 16 heads x [256 Q | 256 gate] = 8192 floats
 * ============================================================================ */
__kernel void attn_qk_norm_rope_kv(
    __global const float    *q_full,    /* [B, 8192] */
    __global const float    *k_in,      /* [B, 512] */
    __global const float    *v_in,      /* [B, 512] */
    __global const float    *q_norm_w,  /* [256] */
    __global const float    *k_norm_w,  /* [256] */
    __global const float2_t *rope_cs,   /* [max_ctx, 32] (cos, sin) */
    __global float          *q_out,     /* [B, 16, 256] */
    __global float          *gate_out,  /* [B, 4096] (sigmoid applied) */
    __global uint16_t       *k_cache,   /* [max_ctx, 2, 256] fp16 */
    __global uint16_t       *v_cache,   /* [max_ctx, 2, 256] fp16 */
    uint32_t pos0,
    uint32_t B,
    uint32_t k_split,
    uint32_t branch_split,
    float    eps)
{
    /* Grid: (18, B), WG: (256, 1) -> wg_x 0..15 = Q heads, 16..17 = KV heads */
    uint32_t h = wg_x();
    uint32_t t = wg_y();
    uint32_t d = lid_x(); /* 0..255 */
    if (t >= B) return;

    uint32_t kv_pos   = pos0 + t;
    uint32_t rope_pos = (branch_split > 0u && t >= branch_split)
                        ? (pos0 + k_split + 1u + (t - branch_split))
                        : kv_pos;
    __local float l_vec[256];
    __local float l_red[8];

    if (h < 16u) {
        const __global float *qsrc = q_full + (uint64_t)t * 8192u + h * 512u;
        float qv = qsrc[d];
        float gv = qsrc[256u + d];
        gate_out[(uint64_t)t * 4096u + h * 256u + d] = fast_sigmoid(gv);

        float s2 = wave32_sum(qv * qv);
        if ((d & 31u) == 0u) l_red[d >> 5] = s2;
        wg_barrier();
        float ss = l_red[0] + l_red[1] + l_red[2] + l_red[3] + l_red[4] + l_red[5] + l_red[6] + l_red[7];
        l_vec[d] = qv * fast_rsqrtf(ss * (1.0f / 256.0f) + eps) * q_norm_w[d];
        wg_barrier();

        float out_v = l_vec[d];
        if (d < 32u) {
            float2_t cs = rope_cs[(uint64_t)rope_pos * 32u + d];
            float x0 = l_vec[d], x1 = l_vec[d + 32u];
            out_v = x0 * cs.x - x1 * cs.y;
        } else if (d < 64u) {
            float2_t cs = rope_cs[(uint64_t)rope_pos * 32u + (d - 32u)];
            float x0 = l_vec[d - 32u], x1 = l_vec[d];
            out_v = x0 * cs.y + x1 * cs.x;
        }
        q_out[((uint64_t)t * 16u + h) * 256u + d] = out_v;
    } else {
        uint32_t hkv = h - 16u; /* 0..1 */
        float kv = k_in[(uint64_t)t * 512u + hkv * 256u + d];
        float vv = v_in[(uint64_t)t * 512u + hkv * 256u + d];
        v_cache[((uint64_t)kv_pos * 2u + hkv) * 256u + d] = f32_to_f16(vv);

        float s2 = wave32_sum(kv * kv);
        if ((d & 31u) == 0u) l_red[d >> 5] = s2;
        wg_barrier();
        float ss = l_red[0] + l_red[1] + l_red[2] + l_red[3] + l_red[4] + l_red[5] + l_red[6] + l_red[7];
        l_vec[d] = kv * fast_rsqrtf(ss * (1.0f / 256.0f) + eps) * k_norm_w[d];
        wg_barrier();

        float out_k = l_vec[d];
        if (d < 32u) {
            float2_t cs = rope_cs[(uint64_t)rope_pos * 32u + d];
            float x0 = l_vec[d], x1 = l_vec[d + 32u];
            out_k = x0 * cs.x - x1 * cs.y;
        } else if (d < 64u) {
            float2_t cs = rope_cs[(uint64_t)rope_pos * 32u + (d - 32u)];
            float x0 = l_vec[d - 32u], x1 = l_vec[d];
            out_k = x0 * cs.y + x1 * cs.x;
        }
        k_cache[((uint64_t)kv_pos * 2u + hkv) * 256u + d] = f32_to_f16(out_k);
    }
}

/* Tiny 1-us KV/indexer compaction kernel when speculative alt-branch wins
 * Grid: (n_copy, 1), WG: (256, 1) */
__kernel void kv_compact_alt(
    __global uint16_t *k_cache,
    __global uint16_t *v_cache,
    __global uint16_t *idx_k_raw,
    uint32_t dst_pos0,
    uint32_t src_pos0,
    uint32_t n_copy)
{
    uint32_t i = wg_x();
    uint32_t d = lid_x(); /* 0..255 */
    if (i >= n_copy) return;
    uint64_t dst = (uint64_t)(dst_pos0 + i);
    uint64_t src = (uint64_t)(src_pos0 + i);
    k_cache[(dst * 2u + 0u) * 256u + d] = k_cache[(src * 2u + 0u) * 256u + d];
    k_cache[(dst * 2u + 1u) * 256u + d] = k_cache[(src * 2u + 1u) * 256u + d];
    v_cache[(dst * 2u + 0u) * 256u + d] = v_cache[(src * 2u + 0u) * 256u + d];
    v_cache[(dst * 2u + 1u) * 256u + d] = v_cache[(src * 2u + 1u) * 256u + d];
    if (d < 128u) idx_k_raw[dst * 128u + d] = idx_k_raw[src * 128u + d];
}

/* Indexer: store raw k, update newly completed 4-token pooled blocks, norm+RoPE indexer Q */
__kernel void indexer_update_and_q(
    __global const float    *idx_k_in,   /* [B, 128] */
    __global const float    *idx_q_in,   /* [B, 512] (4 heads x 128) */
    __global const float    *k_norm_w,   /* [128] */
    __global const float    *q_norm_w,   /* [128] */
    __global const float2_t *rope_cs,    /* [max_ctx, 32] */
    __global uint16_t       *idx_k_raw,  /* [max_ctx, 128] fp16 */
    __global uint16_t       *idx_k_pool, /* [max_ctx/4, 128] fp16 */
    __global float          *idx_q_out,  /* [B, 4, 128] */
    uint32_t pos0,
    uint32_t B,
    uint32_t k_split,
    uint32_t branch_split,
    float    eps)
{
    /* Grid: (5, B): wg_x 0..3 = indexer Q heads, wg_x 4 = store raw K + pool completed block */
    uint32_t h = wg_x();
    uint32_t t = wg_y();
    uint32_t d = lid_x(); /* 0..127 */
    if (t >= B) return;
    uint32_t kv_pos   = pos0 + t;
    uint32_t rope_pos = (branch_split > 0u && t >= branch_split)
                        ? (pos0 + k_split + 1u + (t - branch_split))
                        : kv_pos;

    __local float l_vec[128];
    __local float l_red[4];

    if (h < 4u) {
        float qv = idx_q_in[((uint64_t)t * 4u + h) * 128u + d];
        float s2 = wave32_sum(qv * qv);
        if ((d & 31u) == 0u) l_red[d >> 5] = s2;
        wg_barrier();
        float ss = l_red[0] + l_red[1] + l_red[2] + l_red[3];
        l_vec[d] = qv * fast_rsqrtf(ss * (1.0f / 128.0f) + eps) * q_norm_w[d];
        wg_barrier();
        float out_q = l_vec[d];
        if (d < 32u) {
            float2_t cs = rope_cs[(uint64_t)rope_pos * 32u + d];
            out_q = l_vec[d] * cs.x - l_vec[d + 32u] * cs.y;
        } else if (d < 64u) {
            float2_t cs = rope_cs[(uint64_t)rope_pos * 32u + (d - 32u)];
            out_q = l_vec[d - 32u] * cs.y + l_vec[d] * cs.x;
        }
        idx_q_out[((uint64_t)t * 4u + h) * 128u + d] = out_q;
    } else {
        idx_k_raw[(uint64_t)kv_pos * 128u + d] = f32_to_f16(idx_k_in[(uint64_t)t * 128u + d]);
    }
}

/* Pool completed 4-token blocks into idx_k_pool[blk] */
__kernel void indexer_pool_blocks(
    __global const uint16_t *idx_k_raw,
    __global const float    *k_norm_w,
    __global const float2_t *rope_cs,
    __global uint16_t       *idx_k_pool,
    uint32_t blk0,
    uint32_t n_blks,
    float    eps)
{
    uint32_t b = wg_x();
    uint32_t d = lid_x(); /* 0..127 */
    if (b >= n_blks) return;
    uint32_t blk = blk0 + b;
    uint32_t p0  = blk * 4u;

    float avg = 0.25f * (
        f16_to_f32(idx_k_raw[(uint64_t)(p0 + 0u) * 128u + d]) +
        f16_to_f32(idx_k_raw[(uint64_t)(p0 + 1u) * 128u + d]) +
        f16_to_f32(idx_k_raw[(uint64_t)(p0 + 2u) * 128u + d]) +
        f16_to_f32(idx_k_raw[(uint64_t)(p0 + 3u) * 128u + d])
    );
    __local float l_vec[128];
    __local float l_red[4];
    float s2 = wave32_sum(avg * avg);
    if ((d & 31u) == 0u) l_red[d >> 5] = s2;
    wg_barrier();
    float ss = l_red[0] + l_red[1] + l_red[2] + l_red[3];
    l_vec[d] = avg * fast_rsqrtf(ss * (1.0f / 128.0f) + eps) * k_norm_w[d];
    wg_barrier();

    float out_k = l_vec[d];
    if (d < 32u) {
        float2_t cs = rope_cs[(uint64_t)p0 * 32u + d];
        out_k = l_vec[d] * cs.x - l_vec[d + 32u] * cs.y;
    } else if (d < 64u) {
        float2_t cs = rope_cs[(uint64_t)p0 * 32u + (d - 32u)];
        out_k = l_vec[d - 32u] * cs.y + l_vec[d] * cs.x;
    }
    idx_k_pool[(uint64_t)blk * 128u + d] = f32_to_f16(out_k);
}

/* Score all pooled blocks for QSA when total_kv > 2048: score[t, p] = sum_{h=0..3} ReLU(q[t,h] @ k_pool[p]) / sqrt(128) */
__kernel void indexer_score_pools(
    __global const float    *idx_q,      /* [B, 4, 128] */
    __global const uint16_t *idx_k_pool, /* [n_pool, 128] fp16 */
    __global float          *scores,     /* [B, n_pool] */
    uint32_t pos0,
    uint32_t n_pool,
    uint32_t B)
{
    uint32_t p = wg_x() * 4u + (lid_x() >> 5);
    uint32_t lane = lid_x() & 31u;
    uint32_t t = wg_y();
    if (p >= n_pool || t >= B) return;

    uint32_t pos = pos0 + t;
    /* Block p covers [4p .. 4p+3]; visible only if 4p+3 <= pos */
    if (p * 4u + 3u > pos) {
        if (lane == 0u) scores[(uint64_t)t * n_pool + p] = -1e30f;
        return;
    }

    const __global uint16_t *kp = idx_k_pool + (uint64_t)p * 128u;
    float k0 = f16_to_f32(kp[lane]);
    float k1 = f16_to_f32(kp[lane + 32u]);
    float k2 = f16_to_f32(kp[lane + 64u]);
    float k3 = f16_to_f32(kp[lane + 96u]);

    float total = 0.0f;
    for (uint32_t h = 0; h < 4u; h++) {
        const __global float *qp = idx_q + ((uint64_t)t * 4u + h) * 128u;
        float dot = qp[lane]*k0 + qp[lane+32u]*k1 + qp[lane+64u]*k2 + qp[lane+96u]*k3;
        dot = wave32_sum(dot);
        if (dot > 0.0f) total += dot;
    }
    if (lane == 0u) {
        scores[(uint64_t)t * n_pool + p] = total * 0.08838834764831845f;
    }
}

/* 256-THREAD PARALLEL QSA Top-512 Pool Selector (~12 us vs ~500 us serial at ctx > 2048)
 *   Outputs [2048 pooled cells | up to 16 unpooled tail cells] = 2064 cells per token
 *   Grid: (1, B), WG: (256, 1) */
__kernel void qsa_select_top_cells(
    __global const float *scores,   /* [B, n_pool] */
    __global int32_t     *sel_cells,/* [B, 2064] */
    uint32_t pos0,
    uint32_t n_pool,                /* # of committed pooled 4-token blocks (<= pos0/4 for tree) */
    uint32_t B)
{
    uint32_t t    = wg_y();
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    if (t >= B) return;

    uint32_t pos = pos0 + t;
    uint32_t n_vis_pools = (pos + 1u) >> 2;
    if (n_vis_pools > n_pool) n_vis_pools = n_pool;
    uint32_t tail_start = n_vis_pools << 2;
    uint32_t tail_len   = (pos + 1u) - tail_start; /* 0..16 */
    if (tail_len > 16u) tail_len = 16u;

    __global int32_t *dst = sel_cells + (uint64_t)t * 2064u;
    if (lid < 16u) {
        dst[2048u + lid] = (lid < tail_len) ? (int32_t)(tail_start + lid) : -1;
    }

    const __global float *sp = scores + (uint64_t)t * n_pool;
    __local float    l_lo, l_hi;
    __local float    l_rmin[8], l_rmax[8];
    __local uint32_t l_wsum[8];
    __local uint32_t l_out_n;

    float my_min = 1e30f, my_max = -1e30f;
    for (uint32_t p = lid; p < n_vis_pools; p += 256u) {
        float v = sp[p];
        if (v < my_min) my_min = v;
        if (v > my_max) my_max = v;
    }
    float wmax = wave32_max(my_max);
    float wmin = -wave32_max(-my_min);
    if (lane == 0u) { l_rmax[wave] = wmax; l_rmin[wave] = wmin; }
    wg_barrier();
    if (lid == 0u) {
        float gmn = l_rmin[0], gmx = l_rmax[0];
        for (int w = 1; w < 8; w++) {
            if (l_rmin[w] < gmn) gmn = l_rmin[w];
            if (l_rmax[w] > gmx) gmx = l_rmax[w];
        }
        l_lo = gmn; l_hi = gmx; l_out_n = 0u;
    }
    wg_barrier();

    /* 14 iterations of wave32-reduced binary search (ONLY 28 barriers total vs 126) */
    for (int it = 0; it < 14; it++) {
        float mid = 0.5f * (l_lo + l_hi);
        uint32_t c = 0u;
        for (uint32_t p = lid; p < n_vis_pools; p += 256u) {
            if (sp[p] >= mid) c++;
        }
        /* Wave32 integer sum via float (exact up to 2^24) */
        uint32_t wc = (uint32_t)wave32_sum((float)c);
        if (lane == 0u) l_wsum[wave] = wc;
        wg_barrier();
        if (lid == 0u) {
            uint32_t tot = l_wsum[0]+l_wsum[1]+l_wsum[2]+l_wsum[3]+l_wsum[4]+l_wsum[5]+l_wsum[6]+l_wsum[7];
            if (tot >= 512u) l_lo = mid; else l_hi = mid;
        }
        wg_barrier();
    }

    float thresh = l_lo;
    /* 256-THREAD PARALLEL EMISSION of > thresh, then == thresh, then -1 pad */
    for (uint32_t p = lid; p < n_vis_pools; p += 256u) {
        if (sp[p] > thresh) {
            uint32_t o = __atomic_fetch_add(&l_out_n, 1u, __ATOMIC_RELAXED);
            if (o < 512u) {
                dst[o * 4u + 0u] = (int32_t)(p * 4u + 0u);
                dst[o * 4u + 1u] = (int32_t)(p * 4u + 1u);
                dst[o * 4u + 2u] = (int32_t)(p * 4u + 2u);
                dst[o * 4u + 3u] = (int32_t)(p * 4u + 3u);
            }
        }
    }
    wg_barrier();
    if (l_out_n < 512u) {
        for (uint32_t p = lid; p < n_vis_pools; p += 256u) {
            if (sp[p] == thresh) {
                uint32_t o = __atomic_fetch_add(&l_out_n, 1u, __ATOMIC_RELAXED);
                if (o < 512u) {
                    dst[o * 4u + 0u] = (int32_t)(p * 4u + 0u);
                    dst[o * 4u + 1u] = (int32_t)(p * 4u + 1u);
                    dst[o * 4u + 2u] = (int32_t)(p * 4u + 2u);
                    dst[o * 4u + 3u] = (int32_t)(p * 4u + 3u);
                }
            }
        }
    }
    wg_barrier();
    uint32_t filled = l_out_n;
    for (uint32_t o = filled + lid; o < 512u; o += 256u) {
        dst[o * 4u + 0u] = -1; dst[o * 4u + 1u] = -1;
        dst[o * 4u + 2u] = -1; dst[o * 4u + 3u] = -1;
    }
}

/* GQA-8 TILED-LDS FLASH ATTENTION + FUSED SIGMOID GATE + SPECULATIVE TREE MASK
 *   Grid: (4, B), WG: (128, 1) -> 4 waves/WG = 4 Q heads sharing 1 KV head in 8 KB LDS
 *   Each lane holds 8 dims of head_dim=256 (ZERO wg_barrier inside dot/softmax).
 *   16x fewer barriers + 4x fewer KV reads than 1-head/WG */
__kernel void flash_attn_gqa_gated(
    __global const float    *Q,         /* [B, 16, 256] */
    __global const float    *gate_sig,  /* [B, 4096] (already sigmoided) */
    __global const uint16_t *K_cache,   /* [max_ctx, 2, 256] fp16 */
    __global const uint16_t *V_cache,   /* [max_ctx, 2, 256] fp16 */
    __global const int32_t  *sel_cells, /* NULL for dense causal, else [B, n_sel] */
    __global float          *out,       /* [B, 4096] */
    uint32_t pos0,
    uint32_t n_sel,                     /* ignored if sel_cells == NULL */
    uint32_t B,
    uint32_t k_split,
    uint32_t branch_split)
{
    uint32_t grp  = wg_x();       /* 0..3 (groups 0,1 -> hkv=0; groups 2,3 -> hkv=1) */
    uint32_t hkv  = grp >> 1;     /* 0..1 */
    uint32_t t    = wg_y();
    uint32_t lid  = lid_x();      /* 0..127 */
    uint32_t wave = lid >> 5;     /* 0..3 -> 4 Q heads per WG */
    uint32_t lane = lid & 31u;    /* 0..31 */
    if (t >= B) return;

    uint32_t h = grp * 4u + wave; /* 0..15 */
    const float scale = 0.0625f;  /* 1 / sqrt(256) */

    float qv[8], ov[8];
    const __global float *qptr = Q + ((uint64_t)t * 16u + h) * 256u;
    #pragma unroll
    for (uint32_t r = 0; r < 8u; r++) {
        qv[r] = qptr[r * 32u + lane] * scale;
        ov[r] = 0.0f;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;

    __local uint16_t l_K[8][256];
    __local uint16_t l_V[8][256];
    __local uint8_t  l_valid[8];

    uint32_t limit = (sel_cells != 0) ? n_sel : (pos0 + t + 1u);
    bool is_alt = (branch_split > 0u && t >= branch_split);
    int32_t skip_lo = (int32_t)(pos0 + k_split + 1u);
    int32_t skip_hi = (int32_t)(pos0 + branch_split);

    for (uint32_t b0 = 0; b0 < limit; b0 += 8u) {
        uint32_t bn = (limit - b0 < 8u) ? (limit - b0) : 8u;

        /* Cooperatively stage bn KV rows (each of 4 waves loads 2 rows x 256 fp16 = 8 fp16/lane coalesced) */
        for (uint32_t pass = 0; pass < 2u; pass++) {
            uint32_t k = pass * 4u + wave;
            if (k < bn) {
                int32_t kv_pos = (sel_cells != 0) ? sel_cells[(uint64_t)t * n_sel + b0 + k] : (int32_t)(b0 + k);
                bool ok = (kv_pos >= 0) && !(is_alt && kv_pos >= skip_lo && kv_pos < skip_hi);
                if (lane == 0u) l_valid[k] = ok ? 1u : 0u;
                if (ok) {
                    uint64_t base = ((uint64_t)kv_pos * 2u + hkv) * 256u;
                    const __global uint4_t *kp = (const __global uint4_t *)(K_cache + base);
                    const __global uint4_t *vp = (const __global uint4_t *)(V_cache + base);
                    *((__local uint4_t *)&l_K[k][lane * 8u]) = kp[lane];
                    *((__local uint4_t *)&l_V[k][lane * 8u]) = vp[lane];
                }
            }
        }
        wg_barrier();

        /* Each wave independently processes all bn tiled KV tokens with ZERO wg_barriers */
        for (uint32_t k = 0; k < bn; k++) {
            if (!l_valid[k]) continue;
            float dot = 0.0f;
            #pragma unroll
            for (uint32_t r = 0; r < 8u; r++) {
                dot += qv[r] * f16_to_f32(l_K[k][r * 32u + lane]);
            }
            float score = wave32_sum(dot);
            float m_new = (score > m_max) ? score : m_max;
            float alpha = fast_expf(m_max - m_new);
            float p     = fast_expf(score - m_new);
            l_sum = l_sum * alpha + p;
            #pragma unroll
            for (uint32_t r = 0; r < 8u; r++) {
                ov[r] = ov[r] * alpha + p * f16_to_f32(l_V[k][r * 32u + lane]);
            }
            m_max = m_new;
        }
        if (b0 + 8u < limit) wg_barrier();
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const __global float *gptr = gate_sig + (uint64_t)t * 4096u + h * 256u;
    __global float       *optr = out      + (uint64_t)t * 4096u + h * 256u;
    #pragma unroll
    for (uint32_t r = 0; r < 8u; r++) {
        uint32_t d = r * 32u + lane;
        optr[d] = (ov[r] * inv_l) * gptr[d];
    }
}

/* SHORT-CONTEXT GQA-8 FLASH ATTENTION + FUSED DIRECT ACT_Q8_64 OUTPUT
 *   Grid: (4, B), WG: (128, 1) -> avoids buf_attn_out writes and quant_x_q8 launch */
__kernel void flash_attn_gqa_gated_q8(
    __global const float    *Q,
    __global const float    *gate_sig,
    __global const uint16_t *K_cache,
    __global const uint16_t *V_cache,
    __global const int32_t  *sel_cells,
    __global act_q8_64      *out_q8,
    uint32_t pos0,
    uint32_t n_sel,
    uint32_t B,
    uint32_t k_split,
    uint32_t branch_split)
{
    uint32_t grp  = wg_x();
    uint32_t hkv  = grp >> 1;
    uint32_t t    = wg_y();
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    if (t >= B) return;

    uint32_t h = grp * 4u + wave;
    const float scale = 0.0625f;

    float qv[8], ov[8];
    const __global float4_t *qptr4 = (const __global float4_t *)(Q + ((uint64_t)t * 16u + h) * 256u + lane * 8u);
    float4_t q0 = qptr4[0], q1 = qptr4[1];
    qv[0] = q0.x * scale; qv[1] = q0.y * scale; qv[2] = q0.z * scale; qv[3] = q0.w * scale;
    qv[4] = q1.x * scale; qv[5] = q1.y * scale; qv[6] = q1.z * scale; qv[7] = q1.w * scale;
    #pragma unroll
    for (uint32_t r = 0; r < 8u; r++) ov[r] = 0.0f;

    float m_max = -1e30f, l_sum = 0.0f;
    __local uint4_t  l_K[8][32];
    __local uint4_t  l_V[8][32];
    __local uint8_t  l_valid[8];
    __local float    l_out[4][256];

    uint32_t limit = (sel_cells != 0) ? n_sel : (pos0 + t + 1u);
    bool is_alt = (branch_split > 0u && t >= branch_split);
    int32_t skip_lo = (int32_t)(pos0 + k_split + 1u);
    int32_t skip_hi = (int32_t)(pos0 + branch_split);

    for (uint32_t b0 = 0; b0 < limit; b0 += 8u) {
        uint32_t bn = (limit - b0 < 8u) ? (limit - b0) : 8u;
        for (uint32_t pass = 0; pass < 2u; pass++) {
            uint32_t k = pass * 4u + wave;
            if (k < bn) {
                int32_t kv_pos = (sel_cells != 0) ? sel_cells[(uint64_t)t * n_sel + b0 + k] : (int32_t)(b0 + k);
                bool ok = (kv_pos >= 0) && !(is_alt && kv_pos >= skip_lo && kv_pos < skip_hi);
                if (lane == 0u) l_valid[k] = ok ? 1u : 0u;
                if (ok) {
                    uint64_t base = ((uint64_t)kv_pos * 2u + hkv) * 256u;
                    const __global uint4_t *kp = (const __global uint4_t *)(K_cache + base);
                    const __global uint4_t *vp = (const __global uint4_t *)(V_cache + base);
                    l_K[k][lane] = kp[lane];
                    l_V[k][lane] = vp[lane];
                }
            }
        }
        wg_barrier();
        for (uint32_t k = 0; k < bn; k++) {
            if (!l_valid[k]) continue;
            uint4_t kw = l_K[k][lane];
            uint4_t vw = l_V[k][lane];
            float dot = qv[0]*f16_to_f32((uint16_t)(kw.x))       + qv[1]*f16_to_f32((uint16_t)(kw.x >> 16))
                      + qv[2]*f16_to_f32((uint16_t)(kw.y))       + qv[3]*f16_to_f32((uint16_t)(kw.y >> 16))
                      + qv[4]*f16_to_f32((uint16_t)(kw.z))       + qv[5]*f16_to_f32((uint16_t)(kw.z >> 16))
                      + qv[6]*f16_to_f32((uint16_t)(kw.w))       + qv[7]*f16_to_f32((uint16_t)(kw.w >> 16));
            float score = wave32_sum(dot);
            float m_new = (score > m_max) ? score : m_max;
            float alpha = fast_expf(m_max - m_new);
            float p     = fast_expf(score - m_new);
            l_sum = l_sum * alpha + p;
            ov[0] = ov[0]*alpha + p*f16_to_f32((uint16_t)(vw.x));       ov[1] = ov[1]*alpha + p*f16_to_f32((uint16_t)(vw.x >> 16));
            ov[2] = ov[2]*alpha + p*f16_to_f32((uint16_t)(vw.y));       ov[3] = ov[3]*alpha + p*f16_to_f32((uint16_t)(vw.y >> 16));
            ov[4] = ov[4]*alpha + p*f16_to_f32((uint16_t)(vw.z));       ov[5] = ov[5]*alpha + p*f16_to_f32((uint16_t)(vw.z >> 16));
            ov[6] = ov[6]*alpha + p*f16_to_f32((uint16_t)(vw.w));       ov[7] = ov[7]*alpha + p*f16_to_f32((uint16_t)(vw.w >> 16));
            m_max = m_new;
        }
        if (b0 + 8u < limit) wg_barrier();
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const __global float4_t *gptr4 = (const __global float4_t *)(gate_sig + (uint64_t)t * 4096u + h * 256u + lane * 8u);
    float4_t g0 = gptr4[0], g1 = gptr4[1];
    l_out[wave][lane * 8u + 0u] = (ov[0] * inv_l) * g0.x; l_out[wave][lane * 8u + 1u] = (ov[1] * inv_l) * g0.y;
    l_out[wave][lane * 8u + 2u] = (ov[2] * inv_l) * g0.z; l_out[wave][lane * 8u + 3u] = (ov[3] * inv_l) * g0.w;
    l_out[wave][lane * 8u + 4u] = (ov[4] * inv_l) * g1.x; l_out[wave][lane * 8u + 5u] = (ov[5] * inv_l) * g1.y;
    l_out[wave][lane * 8u + 6u] = (ov[6] * inv_l) * g1.z; l_out[wave][lane * 8u + 7u] = (ov[7] * inv_l) * g1.w;
    __asm__ __volatile__("s_waitcnt lgkmcnt(0)" ::: "memory");
    __global act_q8_64 *qdst = out_q8 + (uint64_t)t * 64u + h * 4u;
    #pragma unroll
    for (uint32_t sg = 0; sg < 4u; sg++) {
        quant_l64_to_act_q8(l_out[wave] + sg * 64u, qdst + sg, lane);
    }
}

/* LONG-CONTEXT SPLIT-K FLASH ATTENTION (ds_load_b128 vectorized K/V, saturates all 16 CUs)
 *   Grid: (4, B, n_splits), WG: (128, 1, 1) -> 64 WGs at B=1, 256 WGs at B=4 */
__kernel void flash_attn_gqa_splitk(
    __global const float    *Q,
    __global const uint16_t *K_cache,
    __global const uint16_t *V_cache,
    __global const int32_t  *sel_cells,
    __global float          *part_o,   /* [B, 16, n_splits, 256] */
    __global float2_t       *part_ml,  /* [B, 16, n_splits] (m_max, l_sum) */
    uint32_t pos0,
    uint32_t n_sel,
    uint32_t B,
    uint32_t n_splits,
    uint32_t k_split,
    uint32_t branch_split)
{
    uint32_t grp  = wg_x();
    uint32_t hkv  = grp >> 1;
    uint32_t t    = wg_y();
    uint32_t sp   = wg_z();
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    if (t >= B || sp >= n_splits) return;

    uint32_t h = grp * 4u + wave;
    uint32_t limit = (sel_cells != 0) ? n_sel : (pos0 + t + 1u);
    uint32_t chunk = ((limit + n_splits - 1u) / n_splits + 7u) & ~7u;
    uint32_t k_beg = sp * chunk;
    uint32_t k_end = k_beg + chunk;
    if (k_end > limit) k_end = limit;

    uint64_t slot_idx = ((uint64_t)t * 16u + h) * n_splits + sp;
    if (k_beg >= limit) {
        if (lane == 0u) part_ml[slot_idx] = (float2_t)(-1e30f, 0.0f);
        return;
    }

    const float scale = 0.0625f;
    float qv[8], ov[8];
    const __global float4_t *qptr4 = (const __global float4_t *)(Q + ((uint64_t)t * 16u + h) * 256u + lane * 8u);
    float4_t q0 = qptr4[0], q1 = qptr4[1];
    qv[0] = q0.x * scale; qv[1] = q0.y * scale; qv[2] = q0.z * scale; qv[3] = q0.w * scale;
    qv[4] = q1.x * scale; qv[5] = q1.y * scale; qv[6] = q1.z * scale; qv[7] = q1.w * scale;
    #pragma unroll
    for (uint32_t r = 0; r < 8u; r++) ov[r] = 0.0f;

    float m_max = -1e30f, l_sum = 0.0f;
    __local uint4_t  l_K[8][32];
    __local uint4_t  l_V[8][32];
    __local uint8_t  l_valid[8];

    bool is_alt = (branch_split > 0u && t >= branch_split);
    int32_t skip_lo = (int32_t)(pos0 + k_split + 1u);
    int32_t skip_hi = (int32_t)(pos0 + branch_split);

    for (uint32_t b0 = k_beg; b0 < k_end; b0 += 8u) {
        uint32_t bn = (k_end - b0 < 8u) ? (k_end - b0) : 8u;
        for (uint32_t pass = 0; pass < 2u; pass++) {
            uint32_t k = pass * 4u + wave;
            if (k < bn) {
                int32_t kv_pos = (sel_cells != 0) ? sel_cells[(uint64_t)t * n_sel + b0 + k] : (int32_t)(b0 + k);
                bool ok = (kv_pos >= 0) && !(is_alt && kv_pos >= skip_lo && kv_pos < skip_hi);
                if (lane == 0u) l_valid[k] = ok ? 1u : 0u;
                if (ok) {
                    uint64_t base = ((uint64_t)kv_pos * 2u + hkv) * 256u;
                    const __global uint4_t *kp = (const __global uint4_t *)(K_cache + base);
                    const __global uint4_t *vp = (const __global uint4_t *)(V_cache + base);
                    l_K[k][lane] = kp[lane];
                    l_V[k][lane] = vp[lane];
                }
            }
        }
        wg_barrier();
        for (uint32_t k = 0; k < bn; k++) {
            if (!l_valid[k]) continue;
            uint4_t kw = l_K[k][lane];
            uint4_t vw = l_V[k][lane];
            float dot = qv[0]*f16_to_f32((uint16_t)(kw.x))       + qv[1]*f16_to_f32((uint16_t)(kw.x >> 16))
                      + qv[2]*f16_to_f32((uint16_t)(kw.y))       + qv[3]*f16_to_f32((uint16_t)(kw.y >> 16))
                      + qv[4]*f16_to_f32((uint16_t)(kw.z))       + qv[5]*f16_to_f32((uint16_t)(kw.z >> 16))
                      + qv[6]*f16_to_f32((uint16_t)(kw.w))       + qv[7]*f16_to_f32((uint16_t)(kw.w >> 16));
            float score = wave32_sum(dot);
            float m_new = (score > m_max) ? score : m_max;
            float alpha = fast_expf(m_max - m_new);
            float p     = fast_expf(score - m_new);
            l_sum = l_sum * alpha + p;
            ov[0] = ov[0]*alpha + p*f16_to_f32((uint16_t)(vw.x));       ov[1] = ov[1]*alpha + p*f16_to_f32((uint16_t)(vw.x >> 16));
            ov[2] = ov[2]*alpha + p*f16_to_f32((uint16_t)(vw.y));       ov[3] = ov[3]*alpha + p*f16_to_f32((uint16_t)(vw.y >> 16));
            ov[4] = ov[4]*alpha + p*f16_to_f32((uint16_t)(vw.z));       ov[5] = ov[5]*alpha + p*f16_to_f32((uint16_t)(vw.z >> 16));
            ov[6] = ov[6]*alpha + p*f16_to_f32((uint16_t)(vw.w));       ov[7] = ov[7]*alpha + p*f16_to_f32((uint16_t)(vw.w >> 16));
            m_max = m_new;
        }
        if (b0 + 8u < k_end) wg_barrier();
    }

    if (lane == 0u) part_ml[slot_idx] = (float2_t)(m_max, l_sum);
    if (l_sum > 0.0f) {
        __global float4_t *op4 = (__global float4_t *)(part_o + slot_idx * 256u + lane * 8u);
        op4[0] = (float4_t)(ov[0], ov[1], ov[2], ov[3]);
        op4[1] = (float4_t)(ov[4], ov[5], ov[6], ov[7]);
    }
}

/* SPLIT-K REDUCE + SIGMOID GATE + FUSED DIRECT ACT_Q8_64 QUANT
 *   Grid: (16, B), WG: (256, 1) -> 1 WG per (head, token), 256 threads = 256 head dims */
__kernel void flash_attn_splitk_reduce_q8(
    __global const float    *part_o,    /* [B, 16, n_splits, 256] */
    __global const float2_t *part_ml,   /* [B, 16, n_splits] */
    __global const float    *gate_sig,  /* [B, 4096] */
    __global act_q8_64      *out_q8,    /* [B, 64] */
    uint32_t B,
    uint32_t n_splits)
{
    uint32_t h = wg_x();
    uint32_t t = wg_y();
    uint32_t d = lid_x(); /* 0..255 */
    if (t >= B) return;

    uint64_t base_ml = ((uint64_t)t * 16u + h) * n_splits;
    float m_glob = -1e30f;
    for (uint32_t s = 0; s < n_splits; s++) {
        float2_t ml = part_ml[base_ml + s];
        if (ml.y > 0.0f && ml.x > m_glob) m_glob = ml.x;
    }

    float o_acc = 0.0f, l_acc = 0.0f;
    for (uint32_t s = 0; s < n_splits; s++) {
        float2_t ml = part_ml[base_ml + s];
        if (ml.y > 0.0f) {
            float sc = fast_expf(ml.x - m_glob);
            l_acc += ml.y * sc;
            o_acc += part_o[(base_ml + s) * 256u + d] * sc;
        }
    }
    float inv_l = (l_acc > 0.0f) ? (1.0f / l_acc) : 0.0f;
    __local float l_out[256];
    l_out[d] = (o_acc * inv_l) * gate_sig[(uint64_t)t * 4096u + h * 256u + d];
    wg_barrier();
    if (d < 128u) {
        uint32_t sg = d >> 5; /* 0..3 */
        quant_l64_to_act_q8(l_out + sg * 64u, out_q8 + (uint64_t)t * 64u + h * 4u + sg, d & 31u);
    }
}

/* ============================================================================
 * 17. LAZY PAGED QUANTIZED KV CACHE (128k CONTEXT IN <= 1.55 GiB, 24.75 MiB/PAGE)
 *     - 2,048 tokens/page, up to 64 pages = 131,072 tokens
 *     - K: symmetric Q8_0 (group=32, fp16 scale) -> 272 B/head (256 levels)
 *     - V: symmetric Q8_0 (group=32, fp16 scale) -> 272 B/head (256 levels)
 *     - idx_k_pool: exact FP16 (for bit-identical QSA top-2048 selection)
 *     - idx_k_raw: 64-token ring buffer (176 KiB total across all 11 layers)
 * ============================================================================ */

#define Q4_KV_PAGE_SHIFT    11u
#define Q4_KV_PAGE_MASK     2047u
#define Q4_KV_OFF_K_DATA    0u
#define Q4_KV_OFF_K_SCALE   1048576u
#define Q4_KV_OFF_V_DATA    1114112u
#define Q4_KV_OFF_V_SCALE   2162688u
#define Q4_KV_OFF_IDX_POOL  2228224u
#define Q4_KV_LAYER_STRIDE  2359296u
#define Q4_IDX_RAW_MASK     511u

__kernel void attn_qk_norm_rope_kv_paged(
    __global const float    *q_full,    /* [B, 8192] */
    __global const float    *k_in,      /* [B, 512] */
    __global const float    *v_in,      /* [B, 512] */
    __global const float    *q_norm_w,  /* [256] */
    __global const float    *k_norm_w,  /* [256] */
    __global const float2_t *rope_cs,   /* [max_ctx, 32] */
    __global float          *q_out,     /* [B, 16, 256] */
    __global float          *gate_out,  /* [B, 4096] */
    __global const uint64_t *kv_pages,  /* [64] base pointers to 2048-tok pages */
    uint32_t layer_ai,
    uint32_t pos0,
    uint32_t B,
    uint32_t k_split,
    uint32_t branch_split,
    float    eps)
{
    uint32_t h    = wg_x();
    uint32_t t    = wg_y();
    uint32_t d    = lid_x(); /* 0..255 */
    uint32_t wave = d >> 5;  /* 0..7 (exact 32-dim quantization groups) */
    uint32_t lane = d & 31u;
    if (t >= B) return;

    uint32_t kv_pos   = pos0 + t;
    uint32_t rope_pos = (branch_split > 0u && t >= branch_split)
                        ? (pos0 + k_split + 1u + (t - branch_split))
                        : kv_pos;
    __local float l_vec[256];
    __local float l_red[8];

    if (h < 16u) {
        const __global float *qsrc = q_full + (uint64_t)t * 8192u + h * 512u;
        float qv = qsrc[d];
        float gv = qsrc[256u + d];
        gate_out[(uint64_t)t * 4096u + h * 256u + d] = fast_sigmoid(gv);

        float s2 = wave32_sum(qv * qv);
        if (lane == 0u) l_red[wave] = s2;
        wg_barrier();
        float ss = l_red[0] + l_red[1] + l_red[2] + l_red[3] + l_red[4] + l_red[5] + l_red[6] + l_red[7];
        l_vec[d] = qv * fast_rsqrtf(ss * (1.0f / 256.0f) + eps) * q_norm_w[d];
        wg_barrier();

        float out_v = l_vec[d];
        if (d < 32u) {
            float2_t cs = rope_cs[(uint64_t)rope_pos * 32u + d];
            out_v = l_vec[d] * cs.x - l_vec[d + 32u] * cs.y;
        } else if (d < 64u) {
            float2_t cs = rope_cs[(uint64_t)rope_pos * 32u + (d - 32u)];
            out_v = l_vec[d - 32u] * cs.y + l_vec[d] * cs.x;
        }
        q_out[((uint64_t)t * 16u + h) * 256u + d] = out_v;
    } else {
        uint32_t hkv = h - 16u; /* 0..1 */
        uint32_t pg  = kv_pos >> Q4_KV_PAGE_SHIFT;
        uint32_t off = kv_pos & Q4_KV_PAGE_MASK;
        uint64_t lbase = kv_pages[pg] + (uint64_t)layer_ai * Q4_KV_LAYER_STRIDE;
        uint64_t ridx  = (uint64_t)off * 2u + hkv;

        /* 1. Quantize & store V as symmetric Q8_0 (group=32, 256 levels, 0 wg_barriers) */
        float vv = v_in[(uint64_t)t * 512u + hkv * 256u + d];
        float vmax = wave32_max(fast_fabsf(vv));
        uint16_t h_vsc = f32_to_f16((vmax > 1e-12f) ? (vmax * (1.0f / 127.0f)) : 0.0f);
        float vsc_f = f16_to_f32(h_vsc);
        float vinv  = (vsc_f > 0.0f) ? (1.0f / vsc_f) : 0.0f;
        int qv = (int)(vv * vinv + (vv >= 0.0f ? 0.5f : -0.5f));
        if (qv > 127) qv = 127; else if (qv < -127) qv = -127;
        ((__global int8_t *)(lbase + Q4_KV_OFF_V_DATA))[ridx * 256u + d] = (int8_t)qv;
        if (lane == 0u) {
            ((__global uint16_t *)(lbase + Q4_KV_OFF_V_SCALE))[ridx * 8u + wave] = h_vsc;
        }

        /* 2. K RMSNorm + RoPE + symmetric Q8_0 store (group=32) */
        float kv = k_in[(uint64_t)t * 512u + hkv * 256u + d];
        float s2 = wave32_sum(kv * kv);
        if (lane == 0u) l_red[wave] = s2;
        wg_barrier();
        float ss = l_red[0] + l_red[1] + l_red[2] + l_red[3] + l_red[4] + l_red[5] + l_red[6] + l_red[7];
        l_vec[d] = kv * fast_rsqrtf(ss * (1.0f / 256.0f) + eps) * k_norm_w[d];
        wg_barrier();

        float out_k = l_vec[d];
        if (d < 32u) {
            float2_t cs = rope_cs[(uint64_t)rope_pos * 32u + d];
            out_k = l_vec[d] * cs.x - l_vec[d + 32u] * cs.y;
        } else if (d < 64u) {
            float2_t cs = rope_cs[(uint64_t)rope_pos * 32u + (d - 32u)];
            out_k = l_vec[d - 32u] * cs.y + l_vec[d] * cs.x;
        }

        float kmax = wave32_max(fast_fabsf(out_k));
        uint16_t h_ksc = f32_to_f16((kmax > 1e-12f) ? (kmax * (1.0f / 127.0f)) : 0.0f);
        float ksc_f = f16_to_f32(h_ksc);
        float kinv  = (ksc_f > 0.0f) ? (1.0f / ksc_f) : 0.0f;
        int qk = (int)(out_k * kinv + (out_k >= 0.0f ? 0.5f : -0.5f));
        if (qk > 127) qk = 127; else if (qk < -127) qk = -127;
        ((__global int8_t *)(lbase + Q4_KV_OFF_K_DATA))[ridx * 256u + d] = (int8_t)qk;
        if (lane == 0u) {
            ((__global uint16_t *)(lbase + Q4_KV_OFF_K_SCALE))[ridx * 8u + wave] = h_ksc;
        }
    }
}

__kernel void kv_compact_alt_paged(
    __global const uint64_t *kv_pages,
    __global uint16_t       *idx_k_raw,
    uint32_t layer_ai,
    uint32_t dst_pos0,
    uint32_t src_pos0,
    uint32_t n_copy)
{
    uint32_t i = wg_x();
    uint32_t d = lid_x(); /* 0..255 */
    if (i >= n_copy) return;
    uint32_t dst = dst_pos0 + i;
    uint32_t src = src_pos0 + i;
    uint64_t dbase = kv_pages[dst >> Q4_KV_PAGE_SHIFT] + (uint64_t)layer_ai * Q4_KV_LAYER_STRIDE;
    uint64_t sbase = kv_pages[src >> Q4_KV_PAGE_SHIFT] + (uint64_t)layer_ai * Q4_KV_LAYER_STRIDE;
    uint64_t doff = (uint64_t)(dst & Q4_KV_PAGE_MASK) * 2u;
    uint64_t soff = (uint64_t)(src & Q4_KV_PAGE_MASK) * 2u;

    for (uint32_t hkv = 0; hkv < 2u; hkv++) {
        ((__global int8_t *)(dbase + Q4_KV_OFF_K_DATA))[(doff + hkv) * 256u + d] =
            ((const __global int8_t *)(sbase + Q4_KV_OFF_K_DATA))[(soff + hkv) * 256u + d];
        ((__global int8_t *)(dbase + Q4_KV_OFF_V_DATA))[(doff + hkv) * 256u + d] =
            ((const __global int8_t *)(sbase + Q4_KV_OFF_V_DATA))[(soff + hkv) * 256u + d];
        if (d < 8u) {
            ((__global uint16_t *)(dbase + Q4_KV_OFF_K_SCALE))[(doff + hkv) * 8u + d] =
                ((const __global uint16_t *)(sbase + Q4_KV_OFF_K_SCALE))[(soff + hkv) * 8u + d];
            ((__global uint16_t *)(dbase + Q4_KV_OFF_V_SCALE))[(doff + hkv) * 8u + d] =
                ((const __global uint16_t *)(sbase + Q4_KV_OFF_V_SCALE))[(soff + hkv) * 8u + d];
        }
    }
    if (d < 128u) {
        idx_k_raw[(uint64_t)(dst & Q4_IDX_RAW_MASK) * 128u + d] =
            idx_k_raw[(uint64_t)(src & Q4_IDX_RAW_MASK) * 128u + d];
    }
}

__kernel void indexer_update_and_q_ring(
    __global const float    *idx_k_in,
    __global const float    *idx_q_in,
    __global const float    *k_norm_w,
    __global const float    *q_norm_w,
    __global const float2_t *rope_cs,
    __global uint16_t       *idx_k_raw, /* [64, 128] fp16 ring buffer */
    __global float          *idx_q_out,
    uint32_t pos0,
    uint32_t B,
    uint32_t k_split,
    uint32_t branch_split,
    float    eps)
{
    (void)k_norm_w;
    uint32_t h = wg_x();
    uint32_t t = wg_y();
    uint32_t d = lid_x(); /* 0..127 */
    if (t >= B) return;
    uint32_t kv_pos   = pos0 + t;
    uint32_t rope_pos = (branch_split > 0u && t >= branch_split)
                        ? (pos0 + k_split + 1u + (t - branch_split))
                        : kv_pos;

    __local float l_vec[128];
    __local float l_red[4];

    if (h < 4u) {
        float qv = idx_q_in[((uint64_t)t * 4u + h) * 128u + d];
        float s2 = wave32_sum(qv * qv);
        if ((d & 31u) == 0u) l_red[d >> 5] = s2;
        wg_barrier();
        float ss = l_red[0] + l_red[1] + l_red[2] + l_red[3];
        l_vec[d] = qv * fast_rsqrtf(ss * (1.0f / 128.0f) + eps) * q_norm_w[d];
        wg_barrier();
        float out_q = l_vec[d];
        if (d < 32u) {
            float2_t cs = rope_cs[(uint64_t)rope_pos * 32u + d];
            out_q = l_vec[d] * cs.x - l_vec[d + 32u] * cs.y;
        } else if (d < 64u) {
            float2_t cs = rope_cs[(uint64_t)rope_pos * 32u + (d - 32u)];
            out_q = l_vec[d - 32u] * cs.y + l_vec[d] * cs.x;
        }
        idx_q_out[((uint64_t)t * 4u + h) * 128u + d] = out_q;
    } else {
        idx_k_raw[(uint64_t)(kv_pos & Q4_IDX_RAW_MASK) * 128u + d] =
            f32_to_f16(idx_k_in[(uint64_t)t * 128u + d]);
    }
}

__kernel void indexer_pool_blocks_paged(
    __global const uint16_t *idx_k_raw, /* [64, 128] fp16 ring buffer */
    __global const float    *k_norm_w,
    __global const float2_t *rope_cs,
    __global const uint64_t *kv_pages,
    uint32_t layer_ai,
    uint32_t blk0,
    uint32_t n_blks,
    float    eps)
{
    uint32_t b = wg_x();
    uint32_t d = lid_x(); /* 0..127 */
    if (b >= n_blks) return;
    uint32_t blk = blk0 + b;
    uint32_t p0  = blk * 4u;
    uint32_t r0  = p0 & Q4_IDX_RAW_MASK;

    float avg = 0.25f * (
        f16_to_f32(idx_k_raw[(uint64_t)(r0 + 0u) * 128u + d]) +
        f16_to_f32(idx_k_raw[(uint64_t)(r0 + 1u) * 128u + d]) +
        f16_to_f32(idx_k_raw[(uint64_t)(r0 + 2u) * 128u + d]) +
        f16_to_f32(idx_k_raw[(uint64_t)(r0 + 3u) * 128u + d])
    );
    __local float l_vec[128];
    __local float l_red[4];
    float s2 = wave32_sum(avg * avg);
    if ((d & 31u) == 0u) l_red[d >> 5] = s2;
    wg_barrier();
    float ss = l_red[0] + l_red[1] + l_red[2] + l_red[3];
    l_vec[d] = avg * fast_rsqrtf(ss * (1.0f / 128.0f) + eps) * k_norm_w[d];
    wg_barrier();

    float out_k = l_vec[d];
    if (d < 32u) {
        float2_t cs = rope_cs[(uint64_t)p0 * 32u + d];
        out_k = l_vec[d] * cs.x - l_vec[d + 32u] * cs.y;
    } else if (d < 64u) {
        float2_t cs = rope_cs[(uint64_t)p0 * 32u + (d - 32u)];
        out_k = l_vec[d - 32u] * cs.y + l_vec[d] * cs.x;
    }
    uint32_t pg   = blk >> 9u;   /* 512 pooled blocks per 2048-tok page */
    uint32_t boff = blk & 511u;
    uint64_t lbase = kv_pages[pg] + (uint64_t)layer_ai * Q4_KV_LAYER_STRIDE;
    ((__global uint16_t *)(lbase + Q4_KV_OFF_IDX_POOL))[(uint64_t)boff * 128u + d] = f32_to_f16(out_k);
}

__kernel void indexer_score_pools_paged(
    __global const float    *idx_q,
    __global const uint64_t *kv_pages,
    __global float          *scores,
    uint32_t layer_ai,
    uint32_t pos0,
    uint32_t n_pool,
    uint32_t B)
{
    uint32_t p    = wg_x() * 4u + (lid_x() >> 5);
    uint32_t lane = lid_x() & 31u;
    uint32_t t    = wg_y();
    if (p >= n_pool || t >= B) return;

    uint32_t pos = pos0 + t;
    if (p * 4u + 3u > pos) {
        if (lane == 0u) scores[(uint64_t)t * n_pool + p] = -1e30f;
        return;
    }

    uint32_t pg    = p >> 9u;
    uint32_t boff  = p & 511u;
    uint64_t lbase = kv_pages[pg] + (uint64_t)layer_ai * Q4_KV_LAYER_STRIDE;
    const __global uint16_t *kp = (const __global uint16_t *)(lbase + Q4_KV_OFF_IDX_POOL) + (uint64_t)boff * 128u;
    float k0 = f16_to_f32(kp[lane]);
    float k1 = f16_to_f32(kp[lane + 32u]);
    float k2 = f16_to_f32(kp[lane + 64u]);
    float k3 = f16_to_f32(kp[lane + 96u]);

    float total = 0.0f;
    for (uint32_t h = 0; h < 4u; h++) {
        const __global float *qp = idx_q + ((uint64_t)t * 4u + h) * 128u;
        float dot = qp[lane]*k0 + qp[lane+32u]*k1 + qp[lane+64u]*k2 + qp[lane+96u]*k3;
        dot = wave32_sum(dot);
        if (dot > 0.0f) total += dot;
    }
    if (lane == 0u) {
        scores[(uint64_t)t * n_pool + p] = total * 0.08838834764831845f;
    }
}

__kernel void flash_attn_gqa_gated_q8_paged(
    __global const float    *Q,
    __global const float    *gate_sig,
    __global const uint64_t *kv_pages,
    __global const int32_t  *sel_cells,
    __global act_q8_64      *out_q8,
    uint32_t layer_ai,
    uint32_t pos0,
    uint32_t n_sel,
    uint32_t B,
    uint32_t k_split,
    uint32_t branch_split)
{
    uint32_t grp  = wg_x();
    uint32_t hkv  = grp >> 1;
    uint32_t t    = wg_y();
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    uint32_t g    = lane >> 2; /* 0..7 -> exact 32-dim group for dims [lane*8..lane*8+7] */
    if (t >= B) return;

    uint32_t h = grp * 4u + wave;
    const float scale = 0.0625f;

    float qv[8], ov[8];
    const __global float4_t *qptr4 = (const __global float4_t *)(Q + ((uint64_t)t * 16u + h) * 256u + lane * 8u);
    float4_t q0 = qptr4[0], q1 = qptr4[1];
    qv[0] = q0.x * scale; qv[1] = q0.y * scale; qv[2] = q0.z * scale; qv[3] = q0.w * scale;
    qv[4] = q1.x * scale; qv[5] = q1.y * scale; qv[6] = q1.z * scale; qv[7] = q1.w * scale;
    #pragma unroll
    for (uint32_t r = 0; r < 8u; r++) ov[r] = 0.0f;

    float m_max = -1e30f, l_sum = 0.0f;
    __local uint2_t  l_K[8][32];
    __local uint16_t l_Ksc[8][8];
    __local uint2_t  l_V[8][32];
    __local uint16_t l_Vsc[8][8];
    __local uint8_t  l_valid[8];
    __local float    l_out[4][256];

    uint32_t limit = (sel_cells != 0) ? n_sel : (pos0 + t + 1u);
    bool is_alt = (branch_split > 0u && t >= branch_split);
    int32_t skip_lo = (int32_t)(pos0 + k_split + 1u);
    int32_t skip_hi = (int32_t)(pos0 + branch_split);

    for (uint32_t b0 = 0; b0 < limit; b0 += 8u) {
        uint32_t bn = (limit - b0 < 8u) ? (limit - b0) : 8u;
        for (uint32_t pass = 0; pass < 2u; pass++) {
            uint32_t k = pass * 4u + wave;
            if (k < bn) {
                int32_t kv_pos = (sel_cells != 0) ? sel_cells[(uint64_t)t * n_sel + b0 + k] : (int32_t)(b0 + k);
                bool ok = (kv_pos >= 0) && !(is_alt && kv_pos >= skip_lo && kv_pos < skip_hi);
                if (lane == 0u) l_valid[k] = ok ? 1u : 0u;
                if (ok) {
                    uint32_t pg  = (uint32_t)kv_pos >> Q4_KV_PAGE_SHIFT;
                    uint32_t off = (uint32_t)kv_pos & Q4_KV_PAGE_MASK;
                    uint64_t lbase = kv_pages[pg] + (uint64_t)layer_ai * Q4_KV_LAYER_STRIDE;
                    uint64_t ridx  = (uint64_t)off * 2u + hkv;
                    l_K[k][lane] = ((const __global uint2_t *)(lbase + Q4_KV_OFF_K_DATA))[ridx * 32u + lane];
                    l_V[k][lane] = ((const __global uint2_t *)(lbase + Q4_KV_OFF_V_DATA))[ridx * 32u + lane];
                    if (lane < 8u) {
                        l_Ksc[k][lane] = ((const __global uint16_t *)(lbase + Q4_KV_OFF_K_SCALE))[ridx * 8u + lane];
                        l_Vsc[k][lane] = ((const __global uint16_t *)(lbase + Q4_KV_OFF_V_SCALE))[ridx * 8u + lane];
                    }
                }
            }
        }
        wg_barrier();
        for (uint32_t k = 0; k < bn; k++) {
            if (!l_valid[k]) continue;
            uint2_t kw = l_K[k][lane];
            float   sk = f16_to_f32(l_Ksc[k][g]);
            float dot = qv[0]*(float)(int8_t)(kw.x)       + qv[1]*(float)(int8_t)(kw.x >> 8)
                      + qv[2]*(float)(int8_t)(kw.x >> 16) + qv[3]*(float)(int8_t)(kw.x >> 24)
                      + qv[4]*(float)(int8_t)(kw.y)       + qv[5]*(float)(int8_t)(kw.y >> 8)
                      + qv[6]*(float)(int8_t)(kw.y >> 16) + qv[7]*(float)(int8_t)(kw.y >> 24);
            float score = wave32_sum(dot * sk);
            float m_new = (score > m_max) ? score : m_max;
            float alpha = fast_expf(m_max - m_new);
            float p     = fast_expf(score - m_new);
            l_sum = l_sum * alpha + p;
            uint2_t vw = l_V[k][lane];
            float p_sv = p * f16_to_f32(l_Vsc[k][g]);
            ov[0] = ov[0]*alpha + p_sv*(float)(int8_t)(vw.x);
            ov[1] = ov[1]*alpha + p_sv*(float)(int8_t)(vw.x >> 8);
            ov[2] = ov[2]*alpha + p_sv*(float)(int8_t)(vw.x >> 16);
            ov[3] = ov[3]*alpha + p_sv*(float)(int8_t)(vw.x >> 24);
            ov[4] = ov[4]*alpha + p_sv*(float)(int8_t)(vw.y);
            ov[5] = ov[5]*alpha + p_sv*(float)(int8_t)(vw.y >> 8);
            ov[6] = ov[6]*alpha + p_sv*(float)(int8_t)(vw.y >> 16);
            ov[7] = ov[7]*alpha + p_sv*(float)(int8_t)(vw.y >> 24);
            m_max = m_new;
        }
        if (b0 + 8u < limit) wg_barrier();
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const __global float4_t *gptr4 = (const __global float4_t *)(gate_sig + (uint64_t)t * 4096u + h * 256u + lane * 8u);
    float4_t g0 = gptr4[0], g1 = gptr4[1];
    l_out[wave][lane * 8u + 0u] = (ov[0] * inv_l) * g0.x; l_out[wave][lane * 8u + 1u] = (ov[1] * inv_l) * g0.y;
    l_out[wave][lane * 8u + 2u] = (ov[2] * inv_l) * g0.z; l_out[wave][lane * 8u + 3u] = (ov[3] * inv_l) * g0.w;
    l_out[wave][lane * 8u + 4u] = (ov[4] * inv_l) * g1.x; l_out[wave][lane * 8u + 5u] = (ov[5] * inv_l) * g1.y;
    l_out[wave][lane * 8u + 6u] = (ov[6] * inv_l) * g1.z; l_out[wave][lane * 8u + 7u] = (ov[7] * inv_l) * g1.w;
    __asm__ __volatile__("s_waitcnt lgkmcnt(0)" ::: "memory");
    __global act_q8_64 *qdst = out_q8 + (uint64_t)t * 64u + h * 4u;
    #pragma unroll
    for (uint32_t sg = 0; sg < 4u; sg++) {
        quant_l64_to_act_q8(l_out[wave] + sg * 64u, qdst + sg, lane);
    }
}

__kernel void flash_attn_gqa_splitk_paged(
    __global const float    *Q,
    __global const uint64_t *kv_pages,
    __global const int32_t  *sel_cells,
    __global float          *part_o,
    __global float2_t       *part_ml,
    uint32_t layer_ai,
    uint32_t pos0,
    uint32_t n_sel,
    uint32_t B,
    uint32_t n_splits,
    uint32_t k_split,
    uint32_t branch_split)
{
    uint32_t grp  = wg_x();
    uint32_t hkv  = grp >> 1;
    uint32_t t    = wg_y();
    uint32_t sp   = wg_z();
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    uint32_t g    = lane >> 2;
    if (t >= B || sp >= n_splits) return;

    uint32_t h = grp * 4u + wave;
    uint32_t limit = (sel_cells != 0) ? n_sel : (pos0 + t + 1u);
    uint32_t chunk = ((limit + n_splits - 1u) / n_splits + 7u) & ~7u;
    uint32_t k_beg = sp * chunk;
    uint32_t k_end = k_beg + chunk;
    if (k_end > limit) k_end = limit;

    uint64_t slot_idx = ((uint64_t)t * 16u + h) * n_splits + sp;
    if (k_beg >= limit) {
        if (lane == 0u) part_ml[slot_idx] = (float2_t)(-1e30f, 0.0f);
        return;
    }

    const float scale = 0.0625f;
    float qv[8], ov[8];
    const __global float4_t *qptr4 = (const __global float4_t *)(Q + ((uint64_t)t * 16u + h) * 256u + lane * 8u);
    float4_t q0 = qptr4[0], q1 = qptr4[1];
    qv[0] = q0.x * scale; qv[1] = q0.y * scale; qv[2] = q0.z * scale; qv[3] = q0.w * scale;
    qv[4] = q1.x * scale; qv[5] = q1.y * scale; qv[6] = q1.z * scale; qv[7] = q1.w * scale;
    #pragma unroll
    for (uint32_t r = 0; r < 8u; r++) ov[r] = 0.0f;

    float m_max = -1e30f, l_sum = 0.0f;
    __local uint2_t  l_K[8][32];
    __local uint16_t l_Ksc[8][8];
    __local uint2_t  l_V[8][32];
    __local uint16_t l_Vsc[8][8];
    __local uint8_t  l_valid[8];

    bool is_alt = (branch_split > 0u && t >= branch_split);
    int32_t skip_lo = (int32_t)(pos0 + k_split + 1u);
    int32_t skip_hi = (int32_t)(pos0 + branch_split);

    for (uint32_t b0 = k_beg; b0 < k_end; b0 += 8u) {
        uint32_t bn = (k_end - b0 < 8u) ? (k_end - b0) : 8u;
        for (uint32_t pass = 0; pass < 2u; pass++) {
            uint32_t k = pass * 4u + wave;
            if (k < bn) {
                int32_t kv_pos = (sel_cells != 0) ? sel_cells[(uint64_t)t * n_sel + b0 + k] : (int32_t)(b0 + k);
                bool ok = (kv_pos >= 0) && !(is_alt && kv_pos >= skip_lo && kv_pos < skip_hi);
                if (lane == 0u) l_valid[k] = ok ? 1u : 0u;
                if (ok) {
                    uint32_t pg  = (uint32_t)kv_pos >> Q4_KV_PAGE_SHIFT;
                    uint32_t off = (uint32_t)kv_pos & Q4_KV_PAGE_MASK;
                    uint64_t lbase = kv_pages[pg] + (uint64_t)layer_ai * Q4_KV_LAYER_STRIDE;
                    uint64_t ridx  = (uint64_t)off * 2u + hkv;
                    l_K[k][lane] = ((const __global uint2_t *)(lbase + Q4_KV_OFF_K_DATA))[ridx * 32u + lane];
                    l_V[k][lane] = ((const __global uint2_t *)(lbase + Q4_KV_OFF_V_DATA))[ridx * 32u + lane];
                    if (lane < 8u) {
                        l_Ksc[k][lane] = ((const __global uint16_t *)(lbase + Q4_KV_OFF_K_SCALE))[ridx * 8u + lane];
                        l_Vsc[k][lane] = ((const __global uint16_t *)(lbase + Q4_KV_OFF_V_SCALE))[ridx * 8u + lane];
                    }
                }
            }
        }
        wg_barrier();
        for (uint32_t k = 0; k < bn; k++) {
            if (!l_valid[k]) continue;
            uint2_t kw = l_K[k][lane];
            float   sk = f16_to_f32(l_Ksc[k][g]);
            float dot = qv[0]*(float)(int8_t)(kw.x)       + qv[1]*(float)(int8_t)(kw.x >> 8)
                      + qv[2]*(float)(int8_t)(kw.x >> 16) + qv[3]*(float)(int8_t)(kw.x >> 24)
                      + qv[4]*(float)(int8_t)(kw.y)       + qv[5]*(float)(int8_t)(kw.y >> 8)
                      + qv[6]*(float)(int8_t)(kw.y >> 16) + qv[7]*(float)(int8_t)(kw.y >> 24);
            float score = wave32_sum(dot * sk);
            float m_new = (score > m_max) ? score : m_max;
            float alpha = fast_expf(m_max - m_new);
            float p     = fast_expf(score - m_new);
            l_sum = l_sum * alpha + p;
            uint2_t vw = l_V[k][lane];
            float p_sv = p * f16_to_f32(l_Vsc[k][g]);
            ov[0] = ov[0]*alpha + p_sv*(float)(int8_t)(vw.x);
            ov[1] = ov[1]*alpha + p_sv*(float)(int8_t)(vw.x >> 8);
            ov[2] = ov[2]*alpha + p_sv*(float)(int8_t)(vw.x >> 16);
            ov[3] = ov[3]*alpha + p_sv*(float)(int8_t)(vw.x >> 24);
            ov[4] = ov[4]*alpha + p_sv*(float)(int8_t)(vw.y);
            ov[5] = ov[5]*alpha + p_sv*(float)(int8_t)(vw.y >> 8);
            ov[6] = ov[6]*alpha + p_sv*(float)(int8_t)(vw.y >> 16);
            ov[7] = ov[7]*alpha + p_sv*(float)(int8_t)(vw.y >> 24);
            m_max = m_new;
        }
        if (b0 + 8u < k_end) wg_barrier();
    }

    if (lane == 0u) part_ml[slot_idx] = (float2_t)(m_max, l_sum);
    if (l_sum > 0.0f) {
        __global float4_t *op4 = (__global float4_t *)(part_o + slot_idx * 256u + lane * 8u);
        op4[0] = (float4_t)(ov[0], ov[1], ov[2], ov[3]);
        op4[1] = (float4_t)(ov[4], ov[5], ov[6], ov[7]);
    }
}

/* Shared-pool QSA Indexer Scorer for B <= 8 speculative decode:
 *   Loads pool key kp ONCE, scores all B tokens and writes max_t score[t, p] into scores[p]
 *   Grid: (((n_pool + 3) / 4) * 128, 1, 1), WG: (128, 1, 1) */
__kernel void indexer_score_pools_paged_shared(
    __global const float    *idx_q,
    __global const uint64_t *kv_pages,
    __global float          *scores,
    uint32_t layer_ai,
    uint32_t pos0,
    uint32_t n_pool,
    uint32_t B)
{
    uint32_t p    = wg_x() * 4u + (lid_x() >> 5);
    uint32_t lane = lid_x() & 31u;
    if (p >= n_pool) return;

    if (p * 4u + 3u > pos0) {
        if (lane == 0u) scores[p] = -1e30f;
        return;
    }

    uint32_t pg    = p >> 9u;
    uint32_t boff  = p & 511u;
    uint64_t lbase = kv_pages[pg] + (uint64_t)layer_ai * Q4_KV_LAYER_STRIDE;
    const __global uint16_t *kp = (const __global uint16_t *)(lbase + Q4_KV_OFF_IDX_POOL) + (uint64_t)boff * 128u;
    float k0 = f16_to_f32(kp[lane]);
    float k1 = f16_to_f32(kp[lane + 32u]);
    float k2 = f16_to_f32(kp[lane + 64u]);
    float k3 = f16_to_f32(kp[lane + 96u]);

    float best = -1e30f;
    for (uint32_t t = 0; t < B; t++) {
        float total = 0.0f;
        for (uint32_t h = 0; h < 4u; h++) {
            const __global float *qp = idx_q + ((uint64_t)t * 4u + h) * 128u;
            float dot = qp[lane]*k0 + qp[lane+32u]*k1 + qp[lane+64u]*k2 + qp[lane+96u]*k3;
            dot = wave32_sum(dot);
            if (dot > 0.0f) total += dot;
        }
        if (total > best) best = total;
    }
    if (lane == 0u) {
        scores[p] = best * 0.08838834764831845f;
    }
}

/* 8-Wave GQA-8 + B_TILE=4 Shared-KV Paged Split-K FlashAttention (8x less KV BW, tree-aware, prv=0B)
 *   Grid: (2 * 256, (B + 3) / 4, n_splits), WG: (256, 1, 1)
 *   Writes exact part_o/part_ml layout for existing flash_attn_splitk_reduce_q8 */
__kernel void flash_attn_gqa8_b4_splitk_paged(
    __global const float    *Q,          /* [B, 16, 256] FP32 */
    __global const uint64_t *kv_pages,
    __global const int32_t  *sel_cells,  /* NULL or shared [2064] committed cells (<= pos0) */
    __global float          *part_o,     /* [B, 16, n_splits, 256] FP32 */
    __global float2_t       *part_ml,    /* [B, 16, n_splits] (m, l) */
    uint32_t layer_ai,
    uint32_t pos0,
    uint32_t n_main,                     /* 2048 if sel_cells != NULL, else pos0 */
    uint32_t tail_start,                 /* first unpooled token <= pos0 */
    uint32_t B,
    uint32_t n_splits,
    uint32_t k_split,
    uint32_t branch_split)
{
    uint32_t hkv  = wg_x();
    uint32_t tb   = wg_y() * 4u;
    uint32_t sp   = wg_z();
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;   /* 0..7 -> all 8 query heads of hkv */
    uint32_t lane = lid & 31u;  /* 0..31 -> 8 dims [lane*8 .. lane*8+7] */
    uint32_t g    = lane >> 2;  /* 0..7 -> 32-dim Q8 scale group */
    if (hkv >= 2u || tb >= B || sp >= n_splits) return;

    uint32_t h  = hkv * 8u + wave;
    uint32_t t0 = tb, t1 = tb + 1u, t2 = tb + 2u, t3 = tb + 3u;
    bool v0 = (t0 < B), v1 = (t1 < B), v2 = (t2 < B), v3 = (t3 < B);

    uint32_t chunk = (n_main > 0u) ? (((n_main + n_splits - 1u) / n_splits + 7u) & ~7u) : 0u;
    uint32_t k_beg = sp * chunk;
    uint32_t k_end = k_beg + chunk;
    if (k_end > n_main) k_end = n_main;
    bool do_tail = (sp == n_splits - 1u);

    if (k_beg >= n_main && !do_tail) {
        if (lane == 0u) {
            if (v0) part_ml[((uint64_t)t0 * 16u + h) * n_splits + sp] = (float2_t)(-1e30f, 0.0f);
            if (v1) part_ml[((uint64_t)t1 * 16u + h) * n_splits + sp] = (float2_t)(-1e30f, 0.0f);
            if (v2) part_ml[((uint64_t)t2 * 16u + h) * n_splits + sp] = (float2_t)(-1e30f, 0.0f);
            if (v3) part_ml[((uint64_t)t3 * 16u + h) * n_splits + sp] = (float2_t)(-1e30f, 0.0f);
        }
        return;
    }

    /* Per-32-dim symmetric INT8 Q (exact match to Q8K) -> native sdot4_ss Q*K & -20 VGPRs */
    const float scale = 0.0625f; /* 1 / sqrt(256) */
    uint2_t q0i = (uint2_t)(0u, 0u), q1i = (uint2_t)(0u, 0u), q2i = (uint2_t)(0u, 0u), q3i = (uint2_t)(0u, 0u);
    float q0s = 0.0f, q1s = 0.0f, q2s = 0.0f, q3s = 0.0f;
    if (v0) { const __global float4_t *qp = (const __global float4_t *)(Q + ((uint64_t)t0 * 16u + h) * 256u + lane * 8u); quant_q32_lane8(qp[0] * scale, qp[1] * scale, &q0i, &q0s); }
    if (v1) { const __global float4_t *qp = (const __global float4_t *)(Q + ((uint64_t)t1 * 16u + h) * 256u + lane * 8u); quant_q32_lane8(qp[0] * scale, qp[1] * scale, &q1i, &q1s); }
    if (v2) { const __global float4_t *qp = (const __global float4_t *)(Q + ((uint64_t)t2 * 16u + h) * 256u + lane * 8u); quant_q32_lane8(qp[0] * scale, qp[1] * scale, &q2i, &q2s); }
    if (v3) { const __global float4_t *qp = (const __global float4_t *)(Q + ((uint64_t)t3 * 16u + h) * 256u + lane * 8u); quant_q32_lane8(qp[0] * scale, qp[1] * scale, &q3i, &q3s); }

    float4_t o0a = (float4_t)(0.0f), o0b = (float4_t)(0.0f);
    float4_t o1a = (float4_t)(0.0f), o1b = (float4_t)(0.0f);
    float4_t o2a = (float4_t)(0.0f), o2b = (float4_t)(0.0f);
    float4_t o3a = (float4_t)(0.0f), o3b = (float4_t)(0.0f);
    float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f,   l2 = 0.0f,   l3 = 0.0f;

    __local uint2_t  l_K[8][32];
    __local uint16_t l_Ksc[8][8];
    __local uint2_t  l_V[8][32];
    __local uint16_t l_Vsc[8][8];
    __local uint8_t  l_valid[8];

    /* Native sdot4_ss INT8 Q*K + wave-uniform 1-expf online softmax */
    #define GQA8_STEP(VV, QI, QS, OA, OB, MM, LL) do { \
        if (VV) { \
            int32_t d = sdot4_ss((QI).x, kw.x, 0); \
            d = sdot4_ss((QI).y, kw.y, d); \
            float sc = wave32_sum((float)d * ((QS) * sk)); \
            if (sc > (MM)) { \
                float al = ((LL) > 0.0f) ? fast_expf((MM) - sc) : 0.0f; \
                (OA) = (OA) * al + va; \
                (OB) = (OB) * al + vb; \
                (LL) = (LL) * al + 1.0f; \
                (MM) = sc; \
            } else { \
                float pp = fast_expf(sc - (MM)); \
                (OA) += va * pp; \
                (OB) += vb * pp; \
                (LL) += pp; \
            } \
        } \
    } while (0)

    /* 1. Stream committed shared KV cells ONCE for all 8 heads x 4 tokens */
    #pragma clang loop unroll(disable)
    for (uint32_t b0 = k_beg; b0 < k_end; b0 += 8u) {
        uint32_t bn = (k_end - b0 < 8u) ? (k_end - b0) : 8u;
        if (wave < bn) {
            int32_t kv_pos = (sel_cells != 0) ? sel_cells[b0 + wave] : (int32_t)(b0 + wave);
            bool ok = (kv_pos >= 0);
            if (lane == 0u) l_valid[wave] = ok ? 1u : 0u;
            if (ok) {
                uint32_t pg  = (uint32_t)kv_pos >> Q4_KV_PAGE_SHIFT;
                uint32_t off = (uint32_t)kv_pos & Q4_KV_PAGE_MASK;
                uint64_t lbase = kv_pages[pg] + (uint64_t)layer_ai * Q4_KV_LAYER_STRIDE;
                uint64_t ridx  = (uint64_t)off * 2u + hkv;
                l_K[wave][lane] = ((const __global uint2_t *)(lbase + Q4_KV_OFF_K_DATA))[ridx * 32u + lane];
                l_V[wave][lane] = ((const __global uint2_t *)(lbase + Q4_KV_OFF_V_DATA))[ridx * 32u + lane];
                if (lane < 8u) {
                    l_Ksc[wave][lane] = ((const __global uint16_t *)(lbase + Q4_KV_OFF_K_SCALE))[ridx * 8u + lane];
                    l_Vsc[wave][lane] = ((const __global uint16_t *)(lbase + Q4_KV_OFF_V_SCALE))[ridx * 8u + lane];
                }
            }
        }
        wg_barrier();
        #pragma clang loop unroll(disable)
        for (uint32_t k = 0; k < bn; k++) {
            if (!l_valid[k]) continue;
            uint2_t kw = l_K[k][lane];
            float   sk = f16_to_f32(l_Ksc[k][g]);
            uint2_t vw = l_V[k][lane];
            float   sv = f16_to_f32(l_Vsc[k][g]);
            float4_t va = (float4_t)((float)(int8_t)(vw.x), (float)(int8_t)(vw.x >> 8),
                                     (float)(int8_t)(vw.x >> 16), (float)(int8_t)(vw.x >> 24)) * sv;
            float4_t vb = (float4_t)((float)(int8_t)(vw.y), (float)(int8_t)(vw.y >> 8),
                                     (float)(int8_t)(vw.y >> 16), (float)(int8_t)(vw.y >> 24)) * sv;
            GQA8_STEP(v0, q0i, q0s, o0a, o0b, m0, l0);
            GQA8_STEP(v1, q1i, q1s, o1a, o1b, m1, l1);
            GQA8_STEP(v2, q2i, q2s, o2a, o2b, m2, l2);
            GQA8_STEP(v3, q3i, q3s, o3a, o3b, m3, l3);
        }
        if (b0 + 8u < k_end || do_tail) wg_barrier();
    }

    /* 2. Last split appends local unpooled/causal tail [tail_start .. pos0 + B - 1] (tree-aware) */
    if (do_tail) {
        uint32_t tail_end = pos0 + B;
        bool alt0 = (branch_split > 0u && t0 >= branch_split);
        bool alt1 = (branch_split > 0u && t1 >= branch_split);
        bool alt2 = (branch_split > 0u && t2 >= branch_split);
        bool alt3 = (branch_split > 0u && t3 >= branch_split);
        uint32_t skip_lo = pos0 + k_split + 1u;
        uint32_t skip_hi = pos0 + branch_split;

        for (uint32_t tp0 = tail_start; tp0 < tail_end; tp0 += 8u) {
            uint32_t tn = (tail_end - tp0 < 8u) ? (tail_end - tp0) : 8u;
            if (wave < tn) {
                uint32_t kv_pos = tp0 + wave;
                uint32_t pg  = kv_pos >> Q4_KV_PAGE_SHIFT;
                uint32_t off = kv_pos & Q4_KV_PAGE_MASK;
                uint64_t lbase = kv_pages[pg] + (uint64_t)layer_ai * Q4_KV_LAYER_STRIDE;
                uint64_t ridx  = (uint64_t)off * 2u + hkv;
                l_K[wave][lane] = ((const __global uint2_t *)(lbase + Q4_KV_OFF_K_DATA))[ridx * 32u + lane];
                l_V[wave][lane] = ((const __global uint2_t *)(lbase + Q4_KV_OFF_V_DATA))[ridx * 32u + lane];
                if (lane < 8u) {
                    l_Ksc[wave][lane] = ((const __global uint16_t *)(lbase + Q4_KV_OFF_K_SCALE))[ridx * 8u + lane];
                    l_Vsc[wave][lane] = ((const __global uint16_t *)(lbase + Q4_KV_OFF_V_SCALE))[ridx * 8u + lane];
                }
            }
            wg_barrier();
            #pragma clang loop unroll(disable)
            for (uint32_t k = 0; k < tn; k++) {
                uint32_t kv_pos = tp0 + k;
                uint2_t kw = l_K[k][lane];
                float   sk = f16_to_f32(l_Ksc[k][g]);
                uint2_t vw = l_V[k][lane];
                float   sv = f16_to_f32(l_Vsc[k][g]);
                float4_t va = (float4_t)((float)(int8_t)(vw.x), (float)(int8_t)(vw.x >> 8),
                                         (float)(int8_t)(vw.x >> 16), (float)(int8_t)(vw.x >> 24)) * sv;
                float4_t vb = (float4_t)((float)(int8_t)(vw.y), (float)(int8_t)(vw.y >> 8),
                                         (float)(int8_t)(vw.y >> 16), (float)(int8_t)(vw.y >> 24)) * sv;
                bool in_skip = (kv_pos >= skip_lo && kv_pos < skip_hi);
                GQA8_STEP(v0 && kv_pos <= pos0 + t0 && !(alt0 && in_skip), q0i, q0s, o0a, o0b, m0, l0);
                GQA8_STEP(v1 && kv_pos <= pos0 + t1 && !(alt1 && in_skip), q1i, q1s, o1a, o1b, m1, l1);
                GQA8_STEP(v2 && kv_pos <= pos0 + t2 && !(alt2 && in_skip), q2i, q2s, o2a, o2b, m2, l2);
                GQA8_STEP(v3 && kv_pos <= pos0 + t3 && !(alt3 && in_skip), q3i, q3s, o3a, o3b, m3, l3);
            }
            if (tp0 + 8u < tail_end) wg_barrier();
        }
    }
    #undef GQA8_STEP

    #define GQA8_STORE(VV, TT, OA, OB, MM, LL) do { \
        if (VV) { \
            uint64_t sidx = ((uint64_t)(TT) * 16u + h) * n_splits + sp; \
            if (lane == 0u) part_ml[sidx] = (float2_t)((MM), (LL)); \
            if ((LL) > 0.0f) { \
                __global float4_t *op4 = (__global float4_t *)(part_o + sidx * 256u + lane * 8u); \
                op4[0] = (OA); op4[1] = (OB); \
            } \
        } \
    } while (0)
    GQA8_STORE(v0, t0, o0a, o0b, m0, l0);
    GQA8_STORE(v1, t1, o1a, o1b, m1, l1);
    GQA8_STORE(v2, t2, o2a, o2b, m2, l2);
    GQA8_STORE(v3, t3, o3a, o3b, m3, l3);
    #undef GQA8_STORE
}
