/* MoE top-8 softmax router, CSR expert grouping, and FFN / shared-expert HC combine kernels. */

/* ============================================================================
 * 8. MoE ROUTER + EXPERT GROUPING ON GPU (no CPU sync)
 *    Reads router_logits[B, 256], computes softmax over all 256, selects top-8,
 *    normalizes top-8 weights (sum=1), and groups by unique expert ID
 *    Outputs:
 *      n_uniq[0]            : number of unique experts U (<= B*8, capped at 256)
 *      uniq_exp_id[U]       : expert id 0..255
 *      uniq_tok_cnt[U]      : how many tokens (1..B) selected this expert
 *      uniq_tok_idx[U*16]   : token indices t
 *      uniq_tok_slot[U*16]  : slot index (t*8 + k) into moe_hidden[B*8, 512]
 *      uniq_tok_w[U*16]     : normalized routing weight for (t, k)
 *    Also computes shared_gate[B] = sigmoid(dot(shexp_gate_w[2048], cur[b, 2048]))
 *    Grid: (1, 1), WG: (256, 1) -> runs in ~4 microseconds
 * ============================================================================ */
/* 1-WAVE-PER-TOKEN barrier-free SOFTMAX + TOP-8 + EXACT CSR COMPACTION (B = 1..128, no per-expert cap)
 *   Grid: (1, 1), WG: (256, 1) = 8 waves, 9 KB LDS -> packs all B*8 assignments into CSR arrays */
__kernel void moe_router_group(
    __global const float *router_logits, /* [B, 256] */
    __global const float *shexp_gate_w,  /* [2048] */
    __global const float *cur,           /* [B, 2048] */
    __global uint32_t    *n_uniq_out,    /* [1] */
    __global uint32_t    *uniq_exp_id,   /* [256] */
    __global uint32_t    *uniq_tok_cnt,  /* [256] */
    __global uint32_t    *uniq_exp_off,  /* [256] CSR start offset into uniq_tok_* */
    __global uint32_t    *uniq_tok_idx,  /* [B * 8] */
    __global uint32_t    *uniq_tok_slot, /* [B * 8] */
    __global float       *uniq_tok_w,    /* [B * 8] */
    __global float       *shexp_gate,    /* [B] */
    uint32_t B)
{
    uint32_t lid  = lid_x(); /* 0..255 */
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;

    __local uint32_t l_exp_cnt[256];
    __local uint32_t l_exp_off[256];
    __local uint32_t l_wcnt[8];
    __local uint32_t l_wsum[8];
    __local uint8_t  l_top_e[2048];   /* up to B=256 * 8 = 2048 slots */
    __local uint16_t l_top_pos[2048];
    __local float    l_top_w[2048];

    l_exp_cnt[lid] = 0u;
    wg_barrier();

    for (uint32_t t0 = 0; t0 < B; t0 += 8u) {
        uint32_t t = t0 + wave;
        if (t < B) {
            /* A. Shared expert scalar gate (1 wave = 32 lanes x 64 elems, ZERO wg_barrier) */
            const __global float *ct = cur + (uint64_t)t * 2048u;
            float gd = 0.0f;
            for (uint32_t i = lane; i < 2048u; i += 32u) gd += shexp_gate_w[i] * ct[i];
            gd = wave32_sum(gd);
            if (lane == 0u) shexp_gate[t] = fast_sigmoid(gd);

            /* B. Softmax over 256 router logits (8 experts/lane in VGPRs, ZERO wg_barrier) */
            const __global float *rl = router_logits + (uint64_t)t * 256u;
            float p[8];
            float lmax = -1e30f;
            #pragma unroll
            for (uint32_t r = 0; r < 8u; r++) {
                float v = rl[r * 32u + lane];
                p[r] = v;
                if (v > lmax) lmax = v;
            }
            float gmax = wave32_max(lmax);
            float lsum = 0.0f;
            #pragma unroll
            for (uint32_t r = 0; r < 8u; r++) {
                float e = fast_expf(p[r] - gmax);
                p[r] = e;
                lsum += e;
            }
            float inv_s = 1.0f / wave32_sum(lsum);
            #pragma unroll
            for (uint32_t r = 0; r < 8u; r++) p[r] *= inv_s;

            /* C. Exact Top-8 over 256 experts in 8 wave32_argmax calls (ZERO wg_barrier) */
            uint32_t top_id[8];
            float    top_w[8];
            float    wsum = 0.0f;
            for (int k = 0; k < 8; k++) {
                float bv = p[0];
                uint32_t bi = lane;
                uint32_t br = 0u;
                #pragma unroll
                for (uint32_t r = 1u; r < 8u; r++) {
                    if (p[r] > bv) { bv = p[r]; bi = r * 32u + lane; br = r; }
                }
                float gv; uint32_t gi;
                wave32_argmax(bv, bi, &gv, &gi);
                if (bi == gi) p[br] = -2.0f;
                top_id[k] = gi;
                top_w[k]  = gv;
                wsum += gv;
            }
            if (lane == 0u) {
                float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 0.125f;
                for (int k = 0; k < 8; k++) {
                    uint32_t e    = top_id[k];
                    uint32_t slot = t * 8u + (uint32_t)k;
                    uint32_t c    = __atomic_fetch_add(&l_exp_cnt[e], 1u, __ATOMIC_RELAXED);
                    l_top_e[slot]   = (uint8_t)e;
                    l_top_pos[slot] = (uint16_t)c;
                    l_top_w[slot]   = top_w[k] * inv_w;
                }
            }
        }
    }
    wg_barrier();

    /* D. 256-THREAD PARALLEL COMPACTION + CSR EXCLUSIVE PREFIX SUM (8 parallel waves, ~50 ns) */
    uint32_t cnt = l_exp_cnt[lid];
    uint32_t mask = (uint32_t)__builtin_amdgcn_ballot_w32(cnt > 0u);
    uint32_t wave_tot = (uint32_t)__builtin_popcount(mask);
    uint32_t lane_off = (uint32_t)__builtin_popcount(mask & ((1u << lane) - 1u));
    uint32_t w_slots  = (uint32_t)wave32_sum((float)cnt);
    if (lane == 0u) {
        l_wcnt[wave] = wave_tot;
        l_wsum[wave] = w_slots;
    }
    wg_barrier();
    if (lane == 0u) {
        uint32_t w_off = 0u;
        for (uint32_t w = 0; w < wave; w++) w_off += l_wsum[w];
        for (uint32_t i = 0; i < 32u; i++) {
            uint32_t idx = wave * 32u + i;
            uint32_t c = l_exp_cnt[idx];
            l_exp_off[idx] = w_off;
            w_off += c;
        }
    }
    wg_barrier();
    if (cnt > 0u) {
        uint32_t w_base = 0u;
        for (uint32_t w = 0; w < wave; w++) w_base += l_wcnt[w];
        uint32_t u = w_base + lane_off;
        uniq_exp_id[u]  = lid;
        uniq_tok_cnt[u] = cnt;
        uniq_exp_off[u] = l_exp_off[lid];
    }
    if (lid == 0u) {
        n_uniq_out[0] = l_wcnt[0]+l_wcnt[1]+l_wcnt[2]+l_wcnt[3]+l_wcnt[4]+l_wcnt[5]+l_wcnt[6]+l_wcnt[7];
    }

    /* E. 256-THREAD ZERO-CONTENTION CSR SCATTER */
    uint32_t total_slots = B * 8u;
    for (uint32_t slot = lid; slot < total_slots; slot += 256u) {
        uint32_t e   = (uint32_t)l_top_e[slot];
        uint32_t dst = l_exp_off[e] + (uint32_t)l_top_pos[slot];
        uniq_tok_idx[dst]  = slot >> 3;
        uniq_tok_slot[dst] = slot;
        uniq_tok_w[dst]    = l_top_w[slot];
    }
}

/* Multi-WG MoE Router Stage 1 for Large Phase-Batched Prefill (B > 256, e.g. B = 1024):
 *   Grid: (ceil(B / 8) * 256, 1, 1), WG: (256, 1, 1) -> 0 LDS, parallel across all 16 CUs
 *   Writes tmp_ep[slot] = (e << 24) | pos_in_exp, tmp_w[slot] = weight, and increments g_exp_cnt[e]. */
__kernel void moe_router_stage1(
    __global const float *router_logits, /* [B, 256] */
    __global const float *shexp_gate_w,  /* [2048] */
    __global const float *cur,           /* [B, 2048] */
    __global uint32_t    *g_exp_cnt,     /* [256] zeroed before dispatch */
    __global uint32_t    *tmp_ep,        /* [B * 8] */
    __global float       *tmp_w,         /* [B * 8] */
    __global float       *shexp_gate,    /* [B] */
    uint32_t B)
{
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    uint32_t t    = wg_x() * 8u + wave;
    if (t >= B) return;

    const __global float *ct = cur + (uint64_t)t * 2048u;
    float gd = 0.0f;
    for (uint32_t i = lane; i < 2048u; i += 32u) gd += shexp_gate_w[i] * ct[i];
    gd = wave32_sum(gd);
    if (lane == 0u) shexp_gate[t] = fast_sigmoid(gd);

    const __global float *rl = router_logits + (uint64_t)t * 256u;
    float p[8];
    float lmax = -1e30f;
    #pragma unroll
    for (uint32_t r = 0; r < 8u; r++) {
        float v = rl[r * 32u + lane];
        p[r] = v;
        if (v > lmax) lmax = v;
    }
    float gmax = wave32_max(lmax);
    float lsum = 0.0f;
    #pragma unroll
    for (uint32_t r = 0; r < 8u; r++) {
        float e = fast_expf(p[r] - gmax);
        p[r] = e;
        lsum += e;
    }
    float inv_s = 1.0f / wave32_sum(lsum);
    #pragma unroll
    for (uint32_t r = 0; r < 8u; r++) p[r] *= inv_s;

    uint32_t top_id[8];
    float    top_w[8];
    float    wsum = 0.0f;
    for (int k = 0; k < 8; k++) {
        float bv = p[0];
        uint32_t bi = lane;
        uint32_t br = 0u;
        #pragma unroll
        for (uint32_t r = 1u; r < 8u; r++) {
            if (p[r] > bv) { bv = p[r]; bi = r * 32u + lane; br = r; }
        }
        float gv; uint32_t gi;
        wave32_argmax(bv, bi, &gv, &gi);
        if (bi == gi) p[br] = -2.0f;
        top_id[k] = gi;
        top_w[k]  = gv;
        wsum += gv;
    }
    if (lane == 0u) {
        float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 0.125f;
        for (int k = 0; k < 8; k++) {
            uint32_t e    = top_id[k];
            uint32_t slot = t * 8u + (uint32_t)k;
            uint32_t c    = __atomic_fetch_add(&g_exp_cnt[e], 1u, __ATOMIC_RELAXED);
            tmp_ep[slot]  = (e << 24) | c;
            tmp_w[slot]   = top_w[k] * inv_w;
        }
    }
}

/* MoE Router Stage 2 (1 WG = 256 threads, 2 KB LDS): compacts experts, resets g_exp_cnt to 0, scatters CSR */
__kernel void moe_router_stage2(
    __global uint32_t    *g_exp_cnt,     /* [256] read & zeroed in-place */
    __global const uint32_t *tmp_ep,     /* [B * 8] */
    __global const float *tmp_w,         /* [B * 8] */
    __global uint32_t    *n_uniq_out,    /* [1] */
    __global uint32_t    *uniq_exp_id,   /* [256] */
    __global uint32_t    *uniq_tok_cnt,  /* [256] */
    __global uint32_t    *uniq_exp_off,  /* [256] */
    __global uint32_t    *uniq_tok_idx,  /* [B * 8] */
    __global uint32_t    *uniq_tok_slot, /* [B * 8] */
    __global float       *uniq_tok_w,    /* [B * 8] */
    uint32_t B)
{
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;

    __local uint32_t l_exp_cnt[256];
    __local uint32_t l_exp_off[256];
    __local uint32_t l_wcnt[8];
    __local uint32_t l_wsum[8];

    uint32_t cnt = g_exp_cnt[lid];
    g_exp_cnt[lid] = 0u;
    l_exp_cnt[lid] = cnt;

    uint32_t mask = (uint32_t)__builtin_amdgcn_ballot_w32(cnt > 0u);
    uint32_t wave_tot = (uint32_t)__builtin_popcount(mask);
    uint32_t lane_off = (uint32_t)__builtin_popcount(mask & ((1u << lane) - 1u));
    uint32_t w_slots  = (uint32_t)wave32_sum((float)cnt);
    if (lane == 0u) {
        l_wcnt[wave] = wave_tot;
        l_wsum[wave] = w_slots;
    }
    wg_barrier();
    if (lane == 0u) {
        uint32_t w_off = 0u;
        for (uint32_t w = 0; w < wave; w++) w_off += l_wsum[w];
        for (uint32_t i = 0; i < 32u; i++) {
            uint32_t idx = wave * 32u + i;
            uint32_t c = l_exp_cnt[idx];
            l_exp_off[idx] = w_off;
            w_off += c;
        }
    }
    wg_barrier();
    if (cnt > 0u) {
        uint32_t w_base = 0u;
        for (uint32_t w = 0; w < wave; w++) w_base += l_wcnt[w];
        uint32_t u = w_base + lane_off;
        uniq_exp_id[u]  = lid;
        uniq_tok_cnt[u] = cnt;
        uniq_exp_off[u] = l_exp_off[lid];
    }
    if (lid == 0u) {
        n_uniq_out[0] = l_wcnt[0]+l_wcnt[1]+l_wcnt[2]+l_wcnt[3]+l_wcnt[4]+l_wcnt[5]+l_wcnt[6]+l_wcnt[7];
    }

    uint32_t total_slots = B * 8u;
    for (uint32_t slot = lid; slot < total_slots; slot += 256u) {
        uint32_t ep  = tmp_ep[slot];
        uint32_t e   = ep >> 24;
        uint32_t pos = ep & 0x00FFFFFFu;
        uint32_t dst = l_exp_off[e] + pos;
        uniq_tok_idx[dst]  = slot >> 3;
        uniq_tok_slot[dst] = slot;
        uniq_tok_w[dst]    = tmp_w[slot];
    }
}

/* FUSED MoE 8-SLOT REDUCE + SHARED-EXPERT GATED ADD + HC POST-COMBINE
 *   Grid: (2048 / 256 = 8, B), WG: (256, 1)
 */
__kernel void moe_shexp_hc_combine(
    __global const float *moe_part,   /* [B * 8, 2048] */
    __global const float *shexp_out,  /* [B, 2048] */
    __global const float *shexp_gate, /* [B] */
    __global const float *inject,     /* [B, 4] */
    __global float       *res_hc,     /* [B, 4, 2048] IN-PLACE UPDATED */
    uint32_t B)
{
    uint32_t i = wg_x() * 256u + lid_x();
    uint32_t b = wg_y();
    if (i >= 2048u || b >= B) return;

    const __global float *mp = moe_part + (uint64_t)b * 8u * 2048u + i;
    float sum = mp[0*2048] + mp[1*2048] + mp[2*2048] + mp[3*2048] +
                mp[4*2048] + mp[5*2048] + mp[6*2048] + mp[7*2048];
    sum += shexp_out[(uint64_t)b * 2048u + i] * shexp_gate[b];

    const __global float *inj = inject + (uint64_t)b * 4u;
    __global float *rh = res_hc + (uint64_t)b * 8192u + i;
    rh[0u * 2048u] += sum * (2.0f * fast_sigmoid(inj[0]));
    rh[1u * 2048u] += sum * (2.0f * fast_sigmoid(inj[1]));
    rh[2u * 2048u] += sum * (2.0f * fast_sigmoid(inj[2]));
    rh[3u * 2048u] += sum * (2.0f * fast_sigmoid(inj[3]));
}

/* FUSED MoE + Shexp + HC Post-Combine + NEXT-LAYER RMSNorm + Q8 Quant
 *   Grid: (B * 4, 1, 1), WG: (256, 1, 1) -> avoids 39 launches, 39 barriers, and 39 res_hc round-trips */
__kernel void moe_shexp_hc_combine_rms_q8(
    __global const float *moe_part,   /* [B * 8, 2048] */
    __global const float *shexp_out,  /* [B, 2048] */
    __global const float *shexp_gate, /* [B] */
    __global const float *inject,     /* [B, 4] */
    __global float       *res_hc,     /* [B, 4, 2048] IN-PLACE UPDATED */
    __global const float *next_norm_w,/* [4, 2048] */
    __global float       *xn_out,     /* [B, 4, 2048] */
    __global act_q8_64   *xq8_out,    /* [B * 4, 32] */
    uint32_t B,
    float    eps)
{
    uint32_t row  = wg_x();          /* 0 .. B*4 - 1 */
    uint32_t lid  = lid_x();
    uint32_t b    = row >> 2;
    uint32_t c    = row & 3u;
    if (b >= B) return;
    uint32_t wave = lid >> 5;        /* 0..7 */
    uint32_t lane = lid & 31u;       /* 0..31 */

    float g_c  = 2.0f * fast_sigmoid(inject[(uint64_t)b * 4u + c]);
    float sg_b = shexp_gate[b];
    const __global float *mp  = moe_part + (uint64_t)b * 8u * 2048u;
    const __global float *so  = shexp_out + (uint64_t)b * 2048u;
    __global float       *rh  = res_hc + (uint64_t)row * 2048u;
    const __global float *nw  = next_norm_w + (uint64_t)c * 2048u;
    __global float       *yr  = xn_out + (uint64_t)row * 2048u;
    __global act_q8_64   *yq  = xq8_out + (uint64_t)row * 32u;

    float v0[4], v1[4];
    float ss = 0.0f;
    #pragma unroll
    for (uint32_t k = 0; k < 4u; k++) {
        uint32_t g = wave * 4u + k;
        uint32_t i0 = (g << 6) + lane;
        uint32_t i1 = i0 + 32u;
        float s0 = mp[0*2048 + i0] + mp[1*2048 + i0] + mp[2*2048 + i0] + mp[3*2048 + i0]
                 + mp[4*2048 + i0] + mp[5*2048 + i0] + mp[6*2048 + i0] + mp[7*2048 + i0]
                 + so[i0] * sg_b;
        float s1 = mp[0*2048 + i1] + mp[1*2048 + i1] + mp[2*2048 + i1] + mp[3*2048 + i1]
                 + mp[4*2048 + i1] + mp[5*2048 + i1] + mp[6*2048 + i1] + mp[7*2048 + i1]
                 + so[i1] * sg_b;
        float a = rh[i0] + s0 * g_c;
        float d = rh[i1] + s1 * g_c;
        rh[i0] = a; rh[i1] = d;
        v0[k] = a;  v1[k] = d;
        ss += a * a + d * d;
    }
    ss = wave32_sum(ss);
    __local float smem[8];
    if (lane == 0u) smem[wave] = ss;
    wg_barrier();
    if (lid < 8u) {
        float s = wave_sub_sum(smem[lid], 8u);
        if (lid == 0u) smem[0] = fast_rsqrtf(s * (1.0f / 2048.0f) + eps);
    }
    wg_barrier();
    float inv = smem[0];

    #pragma unroll
    for (uint32_t k = 0; k < 4u; k++) {
        uint32_t g = wave * 4u + k;
        uint32_t i0 = (g << 6) + lane;
        uint32_t i1 = i0 + 32u;
        float n0 = v0[k] * inv * nw[i0];
        float n1 = v1[k] * inv * nw[i1];
        yr[i0] = n0;
        yr[i1] = n1;
        quant_r2_to_act_q8(n0, n1, yq + g, lane);
    }
}
