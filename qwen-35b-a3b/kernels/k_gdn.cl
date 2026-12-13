/* Gated DeltaNet (30 linear layers): causal conv1d + SiLU and FP32/FP16 state recurrence kernels. */

/* ============================================================================
 * 5. GATED DELTANET (30 linear layers):
 *    Step A: conv1d + silu + split Q/K/V + L2-norm(Q, K) + beta/gate
 *      qkvz[B, 12288]: first 8192 = qkv (Q:2048, K:2048, V:4096), last 4096 = z
 *      ba[B, 64]: first 32 = beta_raw, last 32 = alpha_raw
 *      conv_state[8192 * 3]: committed last 3 tokens (layout: [ch, 3] or [3, ch] -> use [3, 8192] for coalescing)
 *      conv_hist_pend[MAX_V * 8192]: pending tokens from previous verify step (n_rep to commit first)
 *      conv_w[8192, 4] (ggml layout: ne0=4, ne1=8192 -> w[ch*4 + k])
 * ============================================================================ */
__kernel void gdn_conv_silu(
    __global const float *qkvz,       /* [B, 12288] */
    __global const float *conv_w,     /* [8192, 4] */
    __global float       *conv_state, /* [3, 8192] committed window (oldest=0, 1, 2=newest) */
    __global float       *conv_pend,  /* [16, 8192] pending from prev verify */
    __global float       *qkv_out,    /* [B, 8192] after conv1d + silu */
    uint32_t B,
    uint32_t n_rep,                   /* # of pending tokens accepted to commit before B */
    uint32_t commit_all,              /* 1 = prefill/single-tok commit directly, 0 = speculative keep pending */
    uint32_t rep_indices,             /* packed 4-bit slot indices for replay (0 -> identity 0,1,2...) */
    uint32_t k_split,                 /* fork parent index in [0..branch_split-1] */
    uint32_t branch_split)            /* 0 = linear chain, >0 = alt branch starts at t = branch_split */
{
    uint32_t ch = wg_x() * 256u + lid_x();
    if (ch >= 8192u) return;

    float w0 = conv_w[ch * 4u + 0u];
    float w1 = conv_w[ch * 4u + 1u];
    float w2 = conv_w[ch * 4u + 2u];
    float w3 = conv_w[ch * 4u + 3u];

    float h0 = conv_state[0u * 8192u + ch];
    float h1 = conv_state[1u * 8192u + ch];
    float h2 = conv_state[2u * 8192u + ch];

    /* Replay accepted pending tokens to advance committed window */
    for (uint32_t r = 0; r < n_rep; r++) {
        uint32_t rs = (rep_indices != 0u) ? ((rep_indices >> (4u * r)) & 15u) : r;
        float x = conv_pend[(uint64_t)rs * 8192u + ch];
        h0 = h1; h1 = h2; h2 = x;
    }
    if (n_rep > 0u && !commit_all) {
        conv_state[0u * 8192u + ch] = h0;
        conv_state[1u * 8192u + ch] = h1;
        conv_state[2u * 8192u + ch] = h2;
    }

    float fh0 = h0, fh1 = h1, fh2 = h2;
    for (uint32_t t = 0; t < B; t++) {
        if (branch_split > 0u && t == branch_split) {
            h0 = fh0; h1 = fh1; h2 = fh2;
        }
        float x = qkvz[(uint64_t)t * 12288u + ch];
        float y = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
        qkv_out[(uint64_t)t * 8192u + ch] = fast_silu(y);
        if (!commit_all && t < 16u) {
            conv_pend[(uint64_t)t * 8192u + ch] = x;
        }
        h0 = h1; h1 = h2; h2 = x;
        if (branch_split > 0u && t == k_split) {
            fh0 = h0; fh1 = h1; fh2 = h2;
        }
    }

    if (commit_all) {
        conv_state[0u * 8192u + ch] = h0;
        conv_state[1u * 8192u + ch] = h1;
        conv_state[2u * 8192u + ch] = h2;
    }
}

/* 512-THREAD (16-WAVE, 4 QUARTERS x 32 FLOATS/THREAD) GDN RECURRENCE + FUSED Q8
 *   Grid: (32, 1, 1), WG: (512, 1, 1) -> reqd_work_group_size(512,1,1) sets max_flat_workgroup_size=512 */
__kernel __attribute__((reqd_work_group_size(512, 1, 1)))
void gdn_recurrent_fused(
    __global const float *qkv_conv,  /* [B, 8192]: Q[0..2047], K[2048..4095], V[4096..8191] */
    __global const float *qkvz,      /* [B, 12288]: z at offset 8192 */
    __global const float *ba,        /* [B, 64]: beta[0..31], alpha[32..63] */
    __global const float *ssm_dt,    /* [32] */
    __global const float *ssm_a,     /* [32] */
    __global const float *ssm_norm,  /* [128] */
    __global float       *ssm_state, /* [32, 128_i, 128_j] exact FP32 storage */
    __global float       *ssm_fork,  /* [32, 128_i, 128_j] 2 MB shared scratch for tree fork */
    __global float       *pend_k,    /* [16, 32, 128] */
    __global float       *pend_v,    /* [16, 32, 128] */
    __global float       *pend_gb,   /* [16, 32, 2] (g, beta) */
    __global act_q8_64   *out_q8,    /* [B, 64] DIRECTLY QUANTIZED */
    uint32_t B,
    uint32_t n_rep,
    uint32_t commit_all,
    uint32_t rep_indices,
    uint32_t k_split,
    uint32_t branch_split,
    float    eps)
{
    uint32_t h   = wg_x();      /* 0..31 v_head */
    uint32_t hk  = h & 15u;     /* 0..15 k_head */
    uint32_t tid = lid_x();     /* 0..511 */
    uint32_t qid = tid >> 7;    /* 0..3 -> 32 rows of S per thread */
    uint32_t j   = tid & 127u;  /* 0..127 */
    uint32_t i_off = qid * 32u;

    __local float l_q[128];
    __local float l_k[128];
    __local float l_red[4];
    __local float l_kred[4];
    __local float l_sk_q[3][128];
    __local float l_out_q[3][128];
    __local float l_delta[128];

    __global float *S_base = ssm_state + (uint64_t)h * 16384u;
    __global float *F_base = ssm_fork  + (uint64_t)h * 16384u;
    float s0[8], s1[8], s2[8], s3[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        uint32_t ib = i_off + (uint32_t)k * 4u;
        s0[k] = S_base[(ib + 0u) * 128u + j];
        s1[k] = S_base[(ib + 1u) * 128u + j];
        s2[k] = S_base[(ib + 2u) * 128u + j];
        s3[k] = S_base[(ib + 3u) * 128u + j];
    }

    /* 1. Replay n_rep accepted pending tokens */
    for (uint32_t r = 0; r < n_rep; r++) {
        uint32_t rs = (rep_indices != 0u) ? ((rep_indices >> (4u * r)) & 15u) : r;
        if (qid == 0u) l_k[j] = pend_k[((uint64_t)rs * 32u + h) * 128u + j];
        float vj = (qid == 0u) ? pend_v[((uint64_t)rs * 32u + h) * 128u + j] : 0.0f;
        float g_val = pend_gb[((uint64_t)rs * 32u + h) * 2u + 0u];
        float b_val = pend_gb[((uint64_t)rs * 32u + h) * 2u + 1u];
        wg_barrier();

        float decay = fast_expf(g_val);
        float sk = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            uint32_t ib = i_off + (uint32_t)k * 4u;
            s0[k] *= decay; s1[k] *= decay; s2[k] *= decay; s3[k] *= decay;
            sk += s0[k]*l_k[ib+0u] + s1[k]*l_k[ib+1u] + s2[k]*l_k[ib+2u] + s3[k]*l_k[ib+3u];
        }
        if (qid > 0u) l_sk_q[qid - 1u][j] = sk;
        wg_barrier();
        if (qid == 0u) l_delta[j] = (vj - (sk + l_sk_q[0][j] + l_sk_q[1][j] + l_sk_q[2][j])) * b_val;
        wg_barrier();
        float delta = l_delta[j];
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            uint32_t ib = i_off + (uint32_t)k * 4u;
            s0[k] += delta * l_k[ib+0u]; s1[k] += delta * l_k[ib+1u];
            s2[k] += delta * l_k[ib+2u]; s3[k] += delta * l_k[ib+3u];
        }
        wg_barrier();
    }

    if (n_rep > 0u && !commit_all) {
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            uint32_t ib = i_off + (uint32_t)k * 4u;
            S_base[(ib + 0u) * 128u + j] = s0[k];
            S_base[(ib + 1u) * 128u + j] = s1[k];
            S_base[(ib + 2u) * 128u + j] = s2[k];
            S_base[(ib + 3u) * 128u + j] = s3[k];
        }
    }

    const float q_scale = 0.08838834764831845f;
    const float w_norm_j = ssm_norm[j];
    const float dt_h = ssm_dt[h];
    const float a_h  = ssm_a[h];

    /* 2. Run B tokens in registers (with optional 2-branch fork at k_split -> branch_split) */
    for (uint32_t t = 0; t < B; t++) {
        if (branch_split > 0u && t == branch_split) {
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                uint32_t ib = i_off + (uint32_t)k * 4u;
                s0[k] = F_base[(ib + 0u) * 128u + j];
                s1[k] = F_base[(ib + 1u) * 128u + j];
                s2[k] = F_base[(ib + 2u) * 128u + j];
                s3[k] = F_base[(ib + 3u) * 128u + j];
            }
        }

        const __global float *qkv_t = qkv_conv + (uint64_t)t * 8192u;
        float vj = (qid == 0u) ? qkv_t[4096u + h * 128u + j] : 0.0f;

        if (qid == 0u) {
            float q_raw = qkv_t[hk * 128u + j];
            float q2 = wave32_sum(q_raw * q_raw);
            if ((j & 31u) == 0u) l_red[j >> 5] = q2;
            l_q[j] = q_raw;
        } else if (qid == 1u) {
            float k_raw = qkv_t[2048u + hk * 128u + j];
            float k2 = wave32_sum(k_raw * k_raw);
            if ((j & 31u) == 0u) l_kred[j >> 5] = k2;
            l_k[j] = k_raw;
        }
        wg_barrier();
        if (qid == 0u) {
            l_q[j] *= fast_rsqrtf(l_red[0] + l_red[1] + l_red[2] + l_red[3] + eps);
            if (!commit_all && t < 16u) pend_v[((uint64_t)t * 32u + h) * 128u + j] = vj;
        } else if (qid == 1u) {
            float kn = l_k[j] * fast_rsqrtf(l_kred[0] + l_kred[1] + l_kred[2] + l_kred[3] + eps);
            l_k[j] = kn;
            if (!commit_all && t < 16u) pend_k[((uint64_t)t * 32u + h) * 128u + j] = kn;
        }
        wg_barrier();

        const __global float *ba_t = ba + (uint64_t)t * 64u;
        float b_val = fast_sigmoid(ba_t[h]);
        float g_val = fast_softplus(ba_t[32u + h] + dt_h) * a_h;

        if (!commit_all && t < 16u && tid == 0u) {
            pend_gb[((uint64_t)t * 32u + h) * 2u + 0u] = g_val;
            pend_gb[((uint64_t)t * 32u + h) * 2u + 1u] = b_val;
        }

        float decay = fast_expf(g_val);
        float sk = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            uint32_t ib = i_off + (uint32_t)k * 4u;
            s0[k] *= decay; s1[k] *= decay; s2[k] *= decay; s3[k] *= decay;
            sk += s0[k]*l_k[ib+0u] + s1[k]*l_k[ib+1u] + s2[k]*l_k[ib+2u] + s3[k]*l_k[ib+3u];
        }
        if (qid > 0u) l_sk_q[qid - 1u][j] = sk;
        wg_barrier();
        if (qid == 0u) l_delta[j] = (vj - (sk + l_sk_q[0][j] + l_sk_q[1][j] + l_sk_q[2][j])) * b_val;
        wg_barrier();
        float delta = l_delta[j];
        float out_p = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            uint32_t ib = i_off + (uint32_t)k * 4u;
            s0[k] += delta * l_k[ib+0u]; s1[k] += delta * l_k[ib+1u];
            s2[k] += delta * l_k[ib+2u]; s3[k] += delta * l_k[ib+3u];
            out_p += s0[k]*l_q[ib+0u] + s1[k]*l_q[ib+1u] + s2[k]*l_q[ib+2u] + s3[k]*l_q[ib+3u];
        }
        if (qid > 0u) l_out_q[qid - 1u][j] = out_p;
        if (branch_split > 0u && t == k_split) {
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                uint32_t ib = i_off + (uint32_t)k * 4u;
                F_base[(ib + 0u) * 128u + j] = s0[k];
                F_base[(ib + 1u) * 128u + j] = s1[k];
                F_base[(ib + 2u) * 128u + j] = s2[k];
                F_base[(ib + 3u) * 128u + j] = s3[k];
            }
        }
        wg_barrier();

        if (qid == 0u) {
            float out_j = (out_p + l_out_q[0][j] + l_out_q[1][j] + l_out_q[2][j]) * q_scale;
            float o2 = wave32_sum(out_j * out_j);
            if ((j & 31u) == 0u) l_red[j >> 5] = o2;
            l_delta[j] = out_j;
        }
        wg_barrier();
        if (qid == 0u) {
            float o_inv = fast_rsqrtf((l_red[0] + l_red[1] + l_red[2] + l_red[3]) * (1.0f / 128.0f) + eps);
            float z_j = qkvz[(uint64_t)t * 12288u + 8192u + h * 128u + j];
            l_delta[j] = (l_delta[j] * o_inv * w_norm_j) * fast_sigmoid(z_j);
        }
        wg_barrier();
        if (tid < 64u) {
            uint32_t sub = tid >> 5;
            uint32_t ln  = tid & 31u;
            quant_l64_to_act_q8(l_delta + sub * 64u, out_q8 + (uint64_t)t * 64u + (h * 2u + sub), ln);
        }
        if (t + 1u < B) wg_barrier();
    }

    if (commit_all) {
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            uint32_t ib = i_off + (uint32_t)k * 4u;
            S_base[(ib + 0u) * 128u + j] = s0[k];
            S_base[(ib + 1u) * 128u + j] = s1[k];
            S_base[(ib + 2u) * 128u + j] = s2[k];
            S_base[(ib + 3u) * 128u + j] = s3[k];
        }
    }
}

/* ============================================================================
 * FP16 Gated DeltaNet recurrence (512-thread WG, FP16 ssm_state with FP32 register accumulation)
 * ============================================================================ */

__kernel __attribute__((reqd_work_group_size(512, 1, 1)))
void gdn_rec_fp16_wg512(
    __global const float *qkv_conv,
    __global const float *qkvz,
    __global const float *ba,
    __global const float *ssm_dt,
    __global const float *ssm_a,
    __global const float *ssm_norm,
    __global uint16_t    *ssm_state,
    __global uint16_t    *ssm_fork,
    __global float       *pend_k,
    __global float       *pend_v,
    __global float       *pend_gb,
    __global act_q8_64   *out_q8,
    uint32_t B, uint32_t n_rep, uint32_t commit_all,
    uint32_t rep_indices, uint32_t k_split, uint32_t branch_split, float eps)
{
    uint32_t h   = wg_x();
    uint32_t hk  = h & 15u;
    uint32_t tid = lid_x();
    uint32_t qid = tid >> 7;
    uint32_t j   = tid & 127u;
    uint32_t i_off = qid * 32u;

    __local float l_q[128], l_k[128], l_red[4], l_kred[4];
    __local float l_sk_q[3][128], l_out_q[3][128], l_delta[128];

    __global uint16_t *S_base = ssm_state + (uint64_t)h * 16384u;
    __global uint16_t *F_base = ssm_fork  + (uint64_t)h * 16384u;
    float s0[8], s1[8], s2[8], s3[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        uint32_t ib = i_off + (uint32_t)k * 4u;
        s0[k] = f16_to_f32(S_base[(ib + 0u) * 128u + j]);
        s1[k] = f16_to_f32(S_base[(ib + 1u) * 128u + j]);
        s2[k] = f16_to_f32(S_base[(ib + 2u) * 128u + j]);
        s3[k] = f16_to_f32(S_base[(ib + 3u) * 128u + j]);
    }
    for (uint32_t r = 0; r < n_rep; r++) {
        uint32_t rs = (rep_indices != 0u) ? ((rep_indices >> (4u * r)) & 15u) : r;
        if (qid == 0u) l_k[j] = pend_k[((uint64_t)rs * 32u + h) * 128u + j];
        float vj = (qid == 0u) ? pend_v[((uint64_t)rs * 32u + h) * 128u + j] : 0.0f;
        float g_val = pend_gb[((uint64_t)rs * 32u + h) * 2u + 0u];
        float b_val = pend_gb[((uint64_t)rs * 32u + h) * 2u + 1u];
        wg_barrier();
        float decay = fast_expf(g_val);
        float sk = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            uint32_t ib = i_off + (uint32_t)k * 4u;
            s0[k] *= decay; s1[k] *= decay; s2[k] *= decay; s3[k] *= decay;
            sk += s0[k]*l_k[ib+0u] + s1[k]*l_k[ib+1u] + s2[k]*l_k[ib+2u] + s3[k]*l_k[ib+3u];
        }
        if (qid > 0u) l_sk_q[qid - 1u][j] = sk;
        wg_barrier();
        if (qid == 0u) l_delta[j] = (vj - (sk + l_sk_q[0][j] + l_sk_q[1][j] + l_sk_q[2][j])) * b_val;
        wg_barrier();
        float delta = l_delta[j];
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            uint32_t ib = i_off + (uint32_t)k * 4u;
            s0[k] += delta * l_k[ib+0u]; s1[k] += delta * l_k[ib+1u];
            s2[k] += delta * l_k[ib+2u]; s3[k] += delta * l_k[ib+3u];
        }
        wg_barrier();
    }
    if (n_rep > 0u && !commit_all) {
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            uint32_t ib = i_off + (uint32_t)k * 4u;
            S_base[(ib + 0u) * 128u + j] = f32_to_f16(s0[k]);
            S_base[(ib + 1u) * 128u + j] = f32_to_f16(s1[k]);
            S_base[(ib + 2u) * 128u + j] = f32_to_f16(s2[k]);
            S_base[(ib + 3u) * 128u + j] = f32_to_f16(s3[k]);
        }
    }
    const float q_scale = 0.08838834764831845f;
    const float w_norm_j = ssm_norm[j], dt_h = ssm_dt[h], a_h = ssm_a[h];
    for (uint32_t t = 0; t < B; t++) {
        if (branch_split > 0u && t == branch_split) {
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                uint32_t ib = i_off + (uint32_t)k * 4u;
                s0[k] = f16_to_f32(F_base[(ib + 0u) * 128u + j]);
                s1[k] = f16_to_f32(F_base[(ib + 1u) * 128u + j]);
                s2[k] = f16_to_f32(F_base[(ib + 2u) * 128u + j]);
                s3[k] = f16_to_f32(F_base[(ib + 3u) * 128u + j]);
            }
        }
        const __global float *qkv_t = qkv_conv + (uint64_t)t * 8192u;
        float vj = (qid == 0u) ? qkv_t[4096u + h * 128u + j] : 0.0f;
        if (qid == 0u) {
            float q_raw = qkv_t[hk * 128u + j];
            float q2 = wave32_sum(q_raw * q_raw);
            if ((j & 31u) == 0u) l_red[j >> 5] = q2;
            l_q[j] = q_raw;
        } else if (qid == 1u) {
            float k_raw = qkv_t[2048u + hk * 128u + j];
            float k2 = wave32_sum(k_raw * k_raw);
            if ((j & 31u) == 0u) l_kred[j >> 5] = k2;
            l_k[j] = k_raw;
        }
        wg_barrier();
        if (qid == 0u) {
            l_q[j] *= fast_rsqrtf(l_red[0] + l_red[1] + l_red[2] + l_red[3] + eps);
            if (!commit_all && t < 16u) pend_v[((uint64_t)t * 32u + h) * 128u + j] = vj;
        } else if (qid == 1u) {
            float kn = l_k[j] * fast_rsqrtf(l_kred[0] + l_kred[1] + l_kred[2] + l_kred[3] + eps);
            l_k[j] = kn;
            if (!commit_all && t < 16u) pend_k[((uint64_t)t * 32u + h) * 128u + j] = kn;
        }
        wg_barrier();
        const __global float *ba_t = ba + (uint64_t)t * 64u;
        float b_val = fast_sigmoid(ba_t[h]);
        float g_val = fast_softplus(ba_t[32u + h] + dt_h) * a_h;
        if (!commit_all && t < 16u && tid == 0u) {
            pend_gb[((uint64_t)t * 32u + h) * 2u + 0u] = g_val;
            pend_gb[((uint64_t)t * 32u + h) * 2u + 1u] = b_val;
        }
        float decay = fast_expf(g_val);
        float sk = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            uint32_t ib = i_off + (uint32_t)k * 4u;
            s0[k] *= decay; s1[k] *= decay; s2[k] *= decay; s3[k] *= decay;
            sk += s0[k]*l_k[ib+0u] + s1[k]*l_k[ib+1u] + s2[k]*l_k[ib+2u] + s3[k]*l_k[ib+3u];
        }
        if (qid > 0u) l_sk_q[qid - 1u][j] = sk;
        wg_barrier();
        if (qid == 0u) l_delta[j] = (vj - (sk + l_sk_q[0][j] + l_sk_q[1][j] + l_sk_q[2][j])) * b_val;
        wg_barrier();
        float delta = l_delta[j], out_p = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            uint32_t ib = i_off + (uint32_t)k * 4u;
            s0[k] += delta * l_k[ib+0u]; s1[k] += delta * l_k[ib+1u];
            s2[k] += delta * l_k[ib+2u]; s3[k] += delta * l_k[ib+3u];
            out_p += s0[k]*l_q[ib+0u] + s1[k]*l_q[ib+1u] + s2[k]*l_q[ib+2u] + s3[k]*l_q[ib+3u];
        }
        if (qid > 0u) l_out_q[qid - 1u][j] = out_p;
        if (branch_split > 0u && t == k_split) {
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                uint32_t ib = i_off + (uint32_t)k * 4u;
                F_base[(ib + 0u) * 128u + j] = f32_to_f16(s0[k]);
                F_base[(ib + 1u) * 128u + j] = f32_to_f16(s1[k]);
                F_base[(ib + 2u) * 128u + j] = f32_to_f16(s2[k]);
                F_base[(ib + 3u) * 128u + j] = f32_to_f16(s3[k]);
            }
        }
        wg_barrier();
        if (qid == 0u) {
            float out_j = (out_p + l_out_q[0][j] + l_out_q[1][j] + l_out_q[2][j]) * q_scale;
            float o2 = wave32_sum(out_j * out_j);
            if ((j & 31u) == 0u) l_red[j >> 5] = o2;
            l_delta[j] = out_j;
        }
        wg_barrier();
        if (qid == 0u) {
            float o_inv = fast_rsqrtf((l_red[0] + l_red[1] + l_red[2] + l_red[3]) * (1.0f / 128.0f) + eps);
            float z_j = qkvz[(uint64_t)t * 12288u + 8192u + h * 128u + j];
            l_delta[j] = (l_delta[j] * o_inv * w_norm_j) * fast_sigmoid(z_j);
        }
        wg_barrier();
        if (tid < 64u) {
            quant_l64_to_act_q8(l_delta + (tid >> 5) * 64u, out_q8 + (uint64_t)t * 64u + (h * 2u + (tid >> 5)), tid & 31u);
        }
        if (t + 1u < B) wg_barrier();
    }
    if (commit_all) {
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            uint32_t ib = i_off + (uint32_t)k * 4u;
            S_base[(ib + 0u) * 128u + j] = f32_to_f16(s0[k]);
            S_base[(ib + 1u) * 128u + j] = f32_to_f16(s1[k]);
            S_base[(ib + 2u) * 128u + j] = f32_to_f16(s2[k]);
            S_base[(ib + 3u) * 128u + j] = f32_to_f16(s3[k]);
        }
    }
}

/* FP16 Gated DeltaNet recurrence v2 (256-thread WG)
 *   - 2 adjacent columns/thread via coalesced 32-bit half2 global_load_b32 / global_store_b32 (2x fewer mem ops)
 *   - Shares l_k[ib] & l_q[ib] across both columns (2x fewer LDS loads)
 *   - Cuts barriers from 4/rep + 8/tok -> 2/rep + 4..5/tok (avoids ~700 512-thread barriers/step)
 *   - Exact same [32, 128, 128] uint16_t state layout */
/* 256-thread FP16 GDN recurrence:
 *   - 256 threads/WG (8 waves/WG -> ALL 32 heads run concurrently in 1 wave on 8 WGPs / 16 CUs)
 *   - 4 slices of 32 rows x 64 col-pairs -> HALF LDS (5.1 KB), no LDS bank conflicts (l_sk0/1, l_out0/1)
 *   - Avoids 4th wg_barrier/tok: Wave 0 final RMSNorm+sigmoid+Q8 overlaps with Waves 1..7 loading t+1 */

__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void gdn_rec_fp16_v2(
    __global const float *qkv_conv,
    __global const float *qkvz,
    __global const float *ba,
    __global const float *ssm_dt,
    __global const float *ssm_a,
    __global const float *ssm_norm,
    __global uint16_t    *ssm_state,
    __global uint16_t    *ssm_fork,
    __global float       *pend_k,
    __global float       *pend_v,
    __global float       *pend_gb,
    __global act_q8_64   *out_q8,
    uint32_t B, uint32_t n_rep, uint32_t commit_all,
    uint32_t rep_indices, uint32_t k_split, uint32_t branch_split, float eps)
{
    uint32_t h     = wg_x();
    uint32_t hk    = h & 15u;
    uint32_t tid   = lid_x();       /* 0..255 */
    uint32_t qid   = tid >> 6;      /* 0..3 -> 4 slices of 32 rows */
    uint32_t c     = tid & 63u;     /* 0..63 -> 2 adjacent cols j0=2c, j1=2c+1 */
    uint32_t j0    = c * 2u;
    uint32_t i_off = qid * 32u;

    __local float l_q[128], l_k[128], l_red[4], l_kred[4];
    __local float l_sk0[4][64], l_sk1[4][64], l_out0[4][64], l_out1[4][64];

    __global uint32_t *S32 = (__global uint32_t *)(ssm_state + (uint64_t)h * 16384u);
    __global uint32_t *F32 = (__global uint32_t *)(ssm_fork  + (uint64_t)h * 16384u);

    float s0[32], s1[32];
    #pragma unroll
    for (int k = 0; k < 32; k++) {
        uint32_t p = S32[(i_off + (uint32_t)k) * 64u + c];
        s0[k] = f16_to_f32((uint16_t)(p & 0xFFFFu));
        s1[k] = f16_to_f32((uint16_t)(p >> 16));
    }

    for (uint32_t r = 0; r < n_rep; r++) {
        uint32_t rs = (rep_indices != 0u) ? ((rep_indices >> (4u * r)) & 15u) : r;
        if (tid < 128u) l_k[tid] = pend_k[((uint64_t)rs * 32u + h) * 128u + tid];
        float2_t vj = *((const __global float2_t *)(pend_v + ((uint64_t)rs * 32u + h) * 128u + j0));
        float g_val = pend_gb[((uint64_t)rs * 32u + h) * 2u + 0u];
        float b_val = pend_gb[((uint64_t)rs * 32u + h) * 2u + 1u];
        wg_barrier();

        float decay = fast_expf(g_val);
        float sk0 = 0.0f, sk1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 32; k++) {
            float lk = l_k[i_off + (uint32_t)k];
            s0[k] *= decay; s1[k] *= decay;
            sk0 += s0[k] * lk;
            sk1 += s1[k] * lk;
        }
        l_sk0[qid][c] = sk0;
        l_sk1[qid][c] = sk1;
        wg_barrier();

        float tot0 = l_sk0[0][c] + l_sk0[1][c] + l_sk0[2][c] + l_sk0[3][c];
        float tot1 = l_sk1[0][c] + l_sk1[1][c] + l_sk1[2][c] + l_sk1[3][c];
        float d0 = (vj.x - tot0) * b_val;
        float d1 = (vj.y - tot1) * b_val;
        #pragma unroll
        for (int k = 0; k < 32; k++) {
            float lk = l_k[i_off + (uint32_t)k];
            s0[k] += d0 * lk;
            s1[k] += d1 * lk;
        }
        wg_barrier();
    }

    if (n_rep > 0u && !commit_all) {
        #pragma unroll
        for (int k = 0; k < 32; k++) {
            S32[(i_off + (uint32_t)k) * 64u + c] =
                (uint32_t)f32_to_f16(s0[k]) | ((uint32_t)f32_to_f16(s1[k]) << 16);
        }
    }

    const float q_scale = 0.08838834764831845f;
    const float dt_h = ssm_dt[h], a_h = ssm_a[h];

    for (uint32_t t = 0; t < B; t++) {
        if (branch_split > 0u && t == branch_split) {
            #pragma unroll
            for (int k = 0; k < 32; k++) {
                uint32_t p = F32[(i_off + (uint32_t)k) * 64u + c];
                s0[k] = f16_to_f32((uint16_t)(p & 0xFFFFu));
                s1[k] = f16_to_f32((uint16_t)(p >> 16));
            }
        }
        const __global float *qkv_t = qkv_conv + (uint64_t)t * 8192u;
        float2_t vj = *((const __global float2_t *)(qkv_t + 4096u + h * 128u + j0));
        if (tid < 128u) {
            float q_raw = qkv_t[hk * 128u + tid];
            float q2 = wave32_sum(q_raw * q_raw);
            if ((tid & 31u) == 0u) l_red[tid >> 5] = q2;
            l_q[tid] = q_raw;
        } else {
            uint32_t idx = tid - 128u;
            float k_raw = qkv_t[2048u + hk * 128u + idx];
            float k2 = wave32_sum(k_raw * k_raw);
            if ((idx & 31u) == 0u) l_kred[idx >> 5] = k2;
            l_k[idx] = k_raw;
        }
        wg_barrier();

        float inv_q = fast_rsqrtf(l_red[0]  + l_red[1]  + l_red[2]  + l_red[3]  + eps) * q_scale;
        float inv_k = fast_rsqrtf(l_kred[0] + l_kred[1] + l_kred[2] + l_kred[3] + eps);
        if (!commit_all && t < 16u) {
            if (tid < 128u) pend_v[((uint64_t)t * 32u + h) * 128u + tid] = qkv_t[4096u + h * 128u + tid];
            else            pend_k[((uint64_t)t * 32u + h) * 128u + (tid - 128u)] = l_k[tid - 128u] * inv_k;
        }

        const __global float *ba_t = ba + (uint64_t)t * 64u;
        float b_val = fast_sigmoid(ba_t[h]);
        float g_val = fast_softplus(ba_t[32u + h] + dt_h) * a_h;
        if (!commit_all && t < 16u && tid == 0u) {
            pend_gb[((uint64_t)t * 32u + h) * 2u + 0u] = g_val;
            pend_gb[((uint64_t)t * 32u + h) * 2u + 1u] = b_val;
        }
        float decay = fast_expf(g_val);
        float sk0 = 0.0f, sk1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 32; k++) {
            float lk = l_k[i_off + (uint32_t)k];
            s0[k] *= decay; s1[k] *= decay;
            sk0 += s0[k] * lk;
            sk1 += s1[k] * lk;
        }
        l_sk0[qid][c] = sk0 * inv_k;
        l_sk1[qid][c] = sk1 * inv_k;
        wg_barrier();

        float tot0 = l_sk0[0][c] + l_sk0[1][c] + l_sk0[2][c] + l_sk0[3][c];
        float tot1 = l_sk1[0][c] + l_sk1[1][c] + l_sk1[2][c] + l_sk1[3][c];
        float d0 = (vj.x - tot0) * (b_val * inv_k);
        float d1 = (vj.y - tot1) * (b_val * inv_k);
        float o0 = 0.0f, o1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 32; k++) {
            float lk = l_k[i_off + (uint32_t)k];
            float lq = l_q[i_off + (uint32_t)k];
            s0[k] += d0 * lk; s1[k] += d1 * lk;
            o0 += s0[k] * lq; o1 += s1[k] * lq;
        }
        l_out0[qid][c] = o0 * inv_q;
        l_out1[qid][c] = o1 * inv_q;

        if (branch_split > 0u && t == k_split) {
            #pragma unroll
            for (int k = 0; k < 32; k++) {
                F32[(i_off + (uint32_t)k) * 64u + c] =
                    (uint32_t)f32_to_f16(s0[k]) | ((uint32_t)f32_to_f16(s1[k]) << 16);
            }
        }
        wg_barrier();

        /* Single-wave32 bank-conflict-free RMSNorm + sigmoid + direct Q8 quant
         * NO trailing barrier needed: Waves 1..7 only touch l_q/l_k/l_red/l_kred before next Barrier 1 */
        if (tid < 32u) {
            uint32_t ln = tid;
            uint32_t c0 = ln, c1 = ln + 32u;
            float e0 = l_out0[0][c0] + l_out0[1][c0] + l_out0[2][c0] + l_out0[3][c0];
            float o0v= l_out1[0][c0] + l_out1[1][c0] + l_out1[2][c0] + l_out1[3][c0];
            float e1 = l_out0[0][c1] + l_out0[1][c1] + l_out0[2][c1] + l_out0[3][c1];
            float o1v= l_out1[0][c1] + l_out1[1][c1] + l_out1[2][c1] + l_out1[3][c1];
            float o2 = wave32_sum(e0*e0 + o0v*o0v + e1*e1 + o1v*o1v);
            float o_inv = fast_rsqrtf(o2 * (1.0f / 128.0f) + eps);
            const __global float *zt = qkvz + (uint64_t)t * 12288u + 8192u + h * 128u;
            uint32_t i0 = c0 * 2u, i1 = c1 * 2u;
            float ve0 = (e0  * o_inv * ssm_norm[i0     ]) * fast_sigmoid(zt[i0     ]);
            float vo0 = (o0v * o_inv * ssm_norm[i0 + 1u]) * fast_sigmoid(zt[i0 + 1u]);
            float ve1 = (e1  * o_inv * ssm_norm[i1     ]) * fast_sigmoid(zt[i1     ]);
            float vo1 = (o1v * o_inv * ssm_norm[i1 + 1u]) * fast_sigmoid(zt[i1 + 1u]);
            quant_r2_pair_to_act_q8(ve0, vo0, out_q8 + (uint64_t)t * 64u + (h * 2u + 0u), ln);
            quant_r2_pair_to_act_q8(ve1, vo1, out_q8 + (uint64_t)t * 64u + (h * 2u + 1u), ln);
        }
    }

    if (commit_all) {
        #pragma unroll
        for (int k = 0; k < 32; k++) {
            S32[(i_off + (uint32_t)k) * 64u + c] =
                (uint32_t)f32_to_f16(s0[k]) | ((uint32_t)f32_to_f16(s1[k]) << 16);
        }
    }
}
