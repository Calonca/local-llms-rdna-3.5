/* Attention: 32 heads of 128 values, which share 2 heads of keys and values
 *
 *   out = softmax(Q * K / sqrt(128)) * V * sigmoid(gate), as inputs of the next matrix (act_q8_64)
 *
 * The keys and values are read as 8-bit numbers, in the layout of common.cl. 39 layers see the last
 * 2048 tokens and read a ring, 13 see all tokens and read pages. The softmax goes over the keys once:
 * it keeps the largest score so far, and scales down the sums when a larger one comes.
 *
 * With at most 256 keys, one kernel does it all (flash_attn_*_gated_q8). With more keys, they are
 * cut into n_splits parts that run side by side (flash_attn_*_splitk), and a second kernel puts the
 * parts together (flash_attn_splitk_reduce_gated_q8).
 *   part_o[B, 32, n_splits, 128]  sum of the values of a part
 *   part_ml[B, 32, n_splits]      its largest score and its sum of weights */

/* The last 2048 tokens, from the ring, in one step.
 *   Grid: (8 * 128, B, 1), groups of 128: 4 heads per group */
__kernel void flash_attn_swa_gated_q8(
    __global const float   *Q,          /* [B, 32, 128] */
    __global const float   *attn_gate,  /* [B, 4096] raw pre-sigmoid gate */
    __global const uint8_t *swa_kv_base,
    __global act_q8_64     *out_q8,     /* [B, 64] = 4096/64 groups */
    uint32_t swa_idx,
    uint32_t pos0,
    uint32_t B)
{
    uint32_t grp  = wg_x();
    uint32_t hkv  = grp >> 2;  /* 16 heads share the keys and values of one KV head */
    uint32_t t    = wg_y();
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    uint32_t g    = lane >> 3; /* the scale for the 4 values of this lane */
    if (t >= B) return;

    uint32_t h = grp * 4u + wave;
    const float scale = 0.08838834764831845f; /* 1 / sqrt(128) */

    const __global float4_t *qptr = (const __global float4_t *)(Q + ((uint64_t)t * 32u + h) * 128u + lane * 4u);
    float4_t q4 = qptr[0];
    float q0 = q4.x * scale, q1 = q4.y * scale, q2 = q4.z * scale, q3 = q4.w * scale;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m_max = -1e30f, l_sum = 0.0f;

    __local uint32_t l_K[8][32];
    __local uint16_t l_Ksc[8][4];
    __local uint32_t l_V[8][32];
    __local uint16_t l_Vsc[8][4];
    __local float    l_out[4][128];

    uint32_t cur_pos = pos0 + t;
    uint32_t k_beg   = (cur_pos >= 2047u) ? (cur_pos - 2047u) : 0u;
    uint32_t k_end   = cur_pos + 1u;
    uint64_t lbase   = (uint64_t)(swa_kv_base + (uint64_t)swa_idx * MUSE_SWA_LAYER_STRIDE);

    for (uint32_t b0 = k_beg; b0 < k_end; b0 += 8u) {
        uint32_t bn = (k_end - b0 < 8u) ? (k_end - b0) : 8u;
        for (uint32_t pass = 0; pass < 2u; pass++) {
            uint32_t k = pass * 4u + wave;
            if (k < bn) {
                uint32_t off  = (b0 + k) & MUSE_SWA_RING_MASK;
                uint64_t ridx = (uint64_t)off * 2u + hkv;
                l_K[k][lane] = ((const __global uint32_t *)(lbase + MUSE_SWA_OFF_K_DATA))[ridx * 32u + lane];
                l_V[k][lane] = ((const __global uint32_t *)(lbase + MUSE_SWA_OFF_V_DATA))[ridx * 32u + lane];
                if (lane < 4u) {
                    l_Ksc[k][lane] = ((const __global uint16_t *)(lbase + MUSE_SWA_OFF_K_SCALE))[ridx * 4u + lane];
                    l_Vsc[k][lane] = ((const __global uint16_t *)(lbase + MUSE_SWA_OFF_V_SCALE))[ridx * 4u + lane];
                }
            }
        }
        wg_barrier();
        for (uint32_t k = 0; k < bn; k++) {
            uint32_t kw = l_K[k][lane];
            float sk = f16_to_f32(l_Ksc[k][g]);
            float dot = q0 * (float)(int8_t)(kw)       + q1 * (float)(int8_t)(kw >> 8)
                      + q2 * (float)(int8_t)(kw >> 16) + q3 * (float)(int8_t)(kw >> 24);
            float score = wave32_sum(dot * sk);
            float m_new = (score > m_max) ? score : m_max;
            float alpha = fast_expf(m_max - m_new);
            float p     = fast_expf(score - m_new);
            l_sum = l_sum * alpha + p;
            uint32_t vw = l_V[k][lane];
            float p_sv = p * f16_to_f32(l_Vsc[k][g]);
            o0 = o0 * alpha + p_sv * (float)(int8_t)(vw);
            o1 = o1 * alpha + p_sv * (float)(int8_t)(vw >> 8);
            o2 = o2 * alpha + p_sv * (float)(int8_t)(vw >> 16);
            o3 = o3 * alpha + p_sv * (float)(int8_t)(vw >> 24);
            m_max = m_new;
        }
        if (b0 + 8u < k_end) wg_barrier();
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const __global float4_t *gptr = (const __global float4_t *)(attn_gate + (uint64_t)t * 4096u + h * 128u + lane * 4u);
    float4_t g4 = gptr[0];
    l_out[wave][lane * 4u + 0u] = (o0 * inv_l) * fast_sigmoid(g4.x);
    l_out[wave][lane * 4u + 1u] = (o1 * inv_l) * fast_sigmoid(g4.y);
    l_out[wave][lane * 4u + 2u] = (o2 * inv_l) * fast_sigmoid(g4.z);
    l_out[wave][lane * 4u + 3u] = (o3 * inv_l) * fast_sigmoid(g4.w);
    __asm__ __volatile__("s_waitcnt lgkmcnt(0)" ::: "memory");
    __global act_q8_64 *qdst = out_q8 + (uint64_t)t * 64u + h * 2u;
    quant_l64_to_act_q8(l_out[wave] + 0u,  qdst + 0u, lane);
    quant_l64_to_act_q8(l_out[wave] + 64u, qdst + 1u, lane);
}

/* The last 2048 tokens, one part of the keys per group. The parts are rounded up to 8 keys, so the
 * last ones can be empty.
 *   Grid: (8 * 128, B, n_splits), groups of 128 */
__kernel void flash_attn_swa_splitk(
    __global const float   *Q,
    __global const uint8_t *swa_kv_base,
    __global float         *part_o,
    __global float2_t      *part_ml,
    uint32_t swa_idx,
    uint32_t pos0,
    uint32_t B,
    uint32_t n_splits)
{
    uint32_t grp  = wg_x();
    uint32_t hkv  = grp >> 2;
    uint32_t t    = wg_y();
    uint32_t sp   = wg_z();
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    uint32_t g    = lane >> 3;
    if (t >= B || sp >= n_splits) return;

    uint32_t h = grp * 4u + wave;
    uint32_t cur_pos = pos0 + t;
    uint32_t w_beg   = (cur_pos >= 2047u) ? (cur_pos - 2047u) : 0u;
    uint32_t w_end   = cur_pos + 1u;
    uint32_t w_len   = w_end - w_beg;
    uint32_t chunk   = ((w_len + n_splits - 1u) / n_splits + 7u) & ~7u;
    uint32_t k_beg   = w_beg + sp * chunk;
    uint32_t k_end   = k_beg + chunk;
    if (k_end > w_end) k_end = w_end;

    uint64_t slot_idx = ((uint64_t)t * 32u + h) * n_splits + sp;
    if (k_beg >= w_end) {
        if (lane == 0u) part_ml[slot_idx] = (float2_t)(-1e30f, 0.0f);
        return;
    }

    const float scale = 0.08838834764831845f;
    const __global float4_t *qptr = (const __global float4_t *)(Q + ((uint64_t)t * 32u + h) * 128u + lane * 4u);
    float4_t q4 = qptr[0];
    float q0 = q4.x * scale, q1 = q4.y * scale, q2 = q4.z * scale, q3 = q4.w * scale;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m_max = -1e30f, l_sum = 0.0f;

    __local uint32_t l_K[8][32];
    __local uint16_t l_Ksc[8][4];
    __local uint32_t l_V[8][32];
    __local uint16_t l_Vsc[8][4];

    uint64_t lbase = (uint64_t)(swa_kv_base + (uint64_t)swa_idx * MUSE_SWA_LAYER_STRIDE);

    for (uint32_t b0 = k_beg; b0 < k_end; b0 += 8u) {
        uint32_t bn = (k_end - b0 < 8u) ? (k_end - b0) : 8u;
        for (uint32_t pass = 0; pass < 2u; pass++) {
            uint32_t k = pass * 4u + wave;
            if (k < bn) {
                uint32_t off  = (b0 + k) & MUSE_SWA_RING_MASK;
                uint64_t ridx = (uint64_t)off * 2u + hkv;
                l_K[k][lane] = ((const __global uint32_t *)(lbase + MUSE_SWA_OFF_K_DATA))[ridx * 32u + lane];
                l_V[k][lane] = ((const __global uint32_t *)(lbase + MUSE_SWA_OFF_V_DATA))[ridx * 32u + lane];
                if (lane < 4u) {
                    l_Ksc[k][lane] = ((const __global uint16_t *)(lbase + MUSE_SWA_OFF_K_SCALE))[ridx * 4u + lane];
                    l_Vsc[k][lane] = ((const __global uint16_t *)(lbase + MUSE_SWA_OFF_V_SCALE))[ridx * 4u + lane];
                }
            }
        }
        wg_barrier();
        for (uint32_t k = 0; k < bn; k++) {
            uint32_t kw = l_K[k][lane];
            float sk = f16_to_f32(l_Ksc[k][g]);
            float dot = q0 * (float)(int8_t)(kw)       + q1 * (float)(int8_t)(kw >> 8)
                      + q2 * (float)(int8_t)(kw >> 16) + q3 * (float)(int8_t)(kw >> 24);
            float score = wave32_sum(dot * sk);
            float m_new = (score > m_max) ? score : m_max;
            float alpha = fast_expf(m_max - m_new);
            float p     = fast_expf(score - m_new);
            l_sum = l_sum * alpha + p;
            uint32_t vw = l_V[k][lane];
            float p_sv = p * f16_to_f32(l_Vsc[k][g]);
            o0 = o0 * alpha + p_sv * (float)(int8_t)(vw);
            o1 = o1 * alpha + p_sv * (float)(int8_t)(vw >> 8);
            o2 = o2 * alpha + p_sv * (float)(int8_t)(vw >> 16);
            o3 = o3 * alpha + p_sv * (float)(int8_t)(vw >> 24);
            m_max = m_new;
        }
        if (b0 + 8u < k_end) wg_barrier();
    }

    if (lane == 0u) part_ml[slot_idx] = (float2_t)(m_max, l_sum);
    if (l_sum > 0.0f) {
        ((__global float4_t *)(part_o + slot_idx * 128u + lane * 4u))[0] = (float4_t)(o0, o1, o2, o3);
    }
}

/* All tokens so far, from the pages, in one step.
 *   Grid: (8 * 128, B, 1), groups of 128 */
__kernel void flash_attn_global_gated_q8(
    __global const float    *Q,
    __global const float    *attn_gate,
    __global const uint64_t *kv_pages,
    __global act_q8_64      *out_q8,
    uint32_t global_idx,
    uint32_t pos0,
    uint32_t B)
{
    uint32_t grp  = wg_x();
    uint32_t hkv  = grp >> 2;
    uint32_t t    = wg_y();
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    uint32_t g    = lane >> 3;
    if (t >= B) return;

    uint32_t h = grp * 4u + wave;
    const float scale = 0.08838834764831845f;

    const __global float4_t *qptr = (const __global float4_t *)(Q + ((uint64_t)t * 32u + h) * 128u + lane * 4u);
    float4_t q4 = qptr[0];
    float q0 = q4.x * scale, q1 = q4.y * scale, q2 = q4.z * scale, q3 = q4.w * scale;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m_max = -1e30f, l_sum = 0.0f;

    __local uint32_t l_K[8][32];
    __local uint16_t l_Ksc[8][4];
    __local uint32_t l_V[8][32];
    __local uint16_t l_Vsc[8][4];
    __local float    l_out[4][128];

    uint32_t limit = pos0 + t + 1u;

    for (uint32_t b0 = 0; b0 < limit; b0 += 8u) {
        uint32_t bn = (limit - b0 < 8u) ? (limit - b0) : 8u;
        for (uint32_t pass = 0; pass < 2u; pass++) {
            uint32_t k = pass * 4u + wave;
            if (k < bn) {
                uint32_t kv_pos = b0 + k;
                uint32_t pg  = kv_pos >> MUSE_KV_PAGE_SHIFT;
                uint32_t off = kv_pos & MUSE_KV_PAGE_MASK;
                uint64_t lbase = kv_pages[pg] + (uint64_t)global_idx * MUSE_KV_LAYER_STRIDE;
                uint64_t ridx  = (uint64_t)off * 2u + hkv;
                l_K[k][lane] = ((const __global uint32_t *)(lbase + MUSE_KV_OFF_K_DATA))[ridx * 32u + lane];
                l_V[k][lane] = ((const __global uint32_t *)(lbase + MUSE_KV_OFF_V_DATA))[ridx * 32u + lane];
                if (lane < 4u) {
                    l_Ksc[k][lane] = ((const __global uint16_t *)(lbase + MUSE_KV_OFF_K_SCALE))[ridx * 4u + lane];
                    l_Vsc[k][lane] = ((const __global uint16_t *)(lbase + MUSE_KV_OFF_V_SCALE))[ridx * 4u + lane];
                }
            }
        }
        wg_barrier();
        for (uint32_t k = 0; k < bn; k++) {
            uint32_t kw = l_K[k][lane];
            float sk = f16_to_f32(l_Ksc[k][g]);
            float dot = q0 * (float)(int8_t)(kw)       + q1 * (float)(int8_t)(kw >> 8)
                      + q2 * (float)(int8_t)(kw >> 16) + q3 * (float)(int8_t)(kw >> 24);
            float score = wave32_sum(dot * sk);
            float m_new = (score > m_max) ? score : m_max;
            float alpha = fast_expf(m_max - m_new);
            float p     = fast_expf(score - m_new);
            l_sum = l_sum * alpha + p;
            uint32_t vw = l_V[k][lane];
            float p_sv = p * f16_to_f32(l_Vsc[k][g]);
            o0 = o0 * alpha + p_sv * (float)(int8_t)(vw);
            o1 = o1 * alpha + p_sv * (float)(int8_t)(vw >> 8);
            o2 = o2 * alpha + p_sv * (float)(int8_t)(vw >> 16);
            o3 = o3 * alpha + p_sv * (float)(int8_t)(vw >> 24);
            m_max = m_new;
        }
        if (b0 + 8u < limit) wg_barrier();
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const __global float4_t *gptr = (const __global float4_t *)(attn_gate + (uint64_t)t * 4096u + h * 128u + lane * 4u);
    float4_t g4 = gptr[0];
    l_out[wave][lane * 4u + 0u] = (o0 * inv_l) * fast_sigmoid(g4.x);
    l_out[wave][lane * 4u + 1u] = (o1 * inv_l) * fast_sigmoid(g4.y);
    l_out[wave][lane * 4u + 2u] = (o2 * inv_l) * fast_sigmoid(g4.z);
    l_out[wave][lane * 4u + 3u] = (o3 * inv_l) * fast_sigmoid(g4.w);
    __asm__ __volatile__("s_waitcnt lgkmcnt(0)" ::: "memory");
    __global act_q8_64 *qdst = out_q8 + (uint64_t)t * 64u + h * 2u;
    quant_l64_to_act_q8(l_out[wave] + 0u,  qdst + 0u, lane);
    quant_l64_to_act_q8(l_out[wave] + 64u, qdst + 1u, lane);
}

/* All tokens so far, one part of the keys per group.
 *   Grid: (8 * 128, B, n_splits), groups of 128 */
__kernel void flash_attn_global_splitk(
    __global const float    *Q,
    __global const uint64_t *kv_pages,
    __global float          *part_o,   /* [B, 32, n_splits, 128] */
    __global float2_t       *part_ml,  /* [B, 32, n_splits] */
    uint32_t global_idx,
    uint32_t pos0,
    uint32_t B,
    uint32_t n_splits)
{
    uint32_t grp  = wg_x();
    uint32_t hkv  = grp >> 2;
    uint32_t t    = wg_y();
    uint32_t sp   = wg_z();
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    uint32_t g    = lane >> 3;
    if (t >= B || sp >= n_splits) return;

    uint32_t h = grp * 4u + wave;
    uint32_t limit = pos0 + t + 1u;
    uint32_t chunk = ((limit + n_splits - 1u) / n_splits + 7u) & ~7u;
    uint32_t k_beg = sp * chunk;
    uint32_t k_end = k_beg + chunk;
    if (k_end > limit) k_end = limit;

    uint64_t slot_idx = ((uint64_t)t * 32u + h) * n_splits + sp;
    if (k_beg >= limit) {
        if (lane == 0u) part_ml[slot_idx] = (float2_t)(-1e30f, 0.0f);
        return;
    }

    const float scale = 0.08838834764831845f;
    const __global float4_t *qptr = (const __global float4_t *)(Q + ((uint64_t)t * 32u + h) * 128u + lane * 4u);
    float4_t q4 = qptr[0];
    float q0 = q4.x * scale, q1 = q4.y * scale, q2 = q4.z * scale, q3 = q4.w * scale;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m_max = -1e30f, l_sum = 0.0f;

    __local uint32_t l_K[8][32];
    __local uint16_t l_Ksc[8][4];
    __local uint32_t l_V[8][32];
    __local uint16_t l_Vsc[8][4];

    for (uint32_t b0 = k_beg; b0 < k_end; b0 += 8u) {
        uint32_t bn = (k_end - b0 < 8u) ? (k_end - b0) : 8u;
        for (uint32_t pass = 0; pass < 2u; pass++) {
            uint32_t k = pass * 4u + wave;
            if (k < bn) {
                uint32_t kv_pos = b0 + k;
                uint32_t pg  = kv_pos >> MUSE_KV_PAGE_SHIFT;
                uint32_t off = kv_pos & MUSE_KV_PAGE_MASK;
                uint64_t lbase = kv_pages[pg] + (uint64_t)global_idx * MUSE_KV_LAYER_STRIDE;
                uint64_t ridx  = (uint64_t)off * 2u + hkv;
                l_K[k][lane] = ((const __global uint32_t *)(lbase + MUSE_KV_OFF_K_DATA))[ridx * 32u + lane];
                l_V[k][lane] = ((const __global uint32_t *)(lbase + MUSE_KV_OFF_V_DATA))[ridx * 32u + lane];
                if (lane < 4u) {
                    l_Ksc[k][lane] = ((const __global uint16_t *)(lbase + MUSE_KV_OFF_K_SCALE))[ridx * 4u + lane];
                    l_Vsc[k][lane] = ((const __global uint16_t *)(lbase + MUSE_KV_OFF_V_SCALE))[ridx * 4u + lane];
                }
            }
        }
        wg_barrier();
        for (uint32_t k = 0; k < bn; k++) {
            uint32_t kw = l_K[k][lane];
            float sk = f16_to_f32(l_Ksc[k][g]);
            float dot = q0 * (float)(int8_t)(kw)       + q1 * (float)(int8_t)(kw >> 8)
                      + q2 * (float)(int8_t)(kw >> 16) + q3 * (float)(int8_t)(kw >> 24);
            float score = wave32_sum(dot * sk);
            float m_new = (score > m_max) ? score : m_max;
            float alpha = fast_expf(m_max - m_new);
            float p     = fast_expf(score - m_new);
            l_sum = l_sum * alpha + p;
            uint32_t vw = l_V[k][lane];
            float p_sv = p * f16_to_f32(l_Vsc[k][g]);
            o0 = o0 * alpha + p_sv * (float)(int8_t)(vw);
            o1 = o1 * alpha + p_sv * (float)(int8_t)(vw >> 8);
            o2 = o2 * alpha + p_sv * (float)(int8_t)(vw >> 16);
            o3 = o3 * alpha + p_sv * (float)(int8_t)(vw >> 24);
            m_max = m_new;
        }
        if (b0 + 8u < k_end) wg_barrier();
    }

    if (lane == 0u) part_ml[slot_idx] = (float2_t)(m_max, l_sum);
    if (l_sum > 0.0f) {
        ((__global float4_t *)(part_o + slot_idx * 128u + lane * 4u))[0] = (float4_t)(o0, o1, o2, o3);
    }
}

/* Puts the parts together, for both kinds of layer.
 *   Grid: (32 * 32, B, 1), groups of 32: one head per group */
__kernel void flash_attn_splitk_reduce_gated_q8(
    __global const float    *part_o,
    __global const float2_t *part_ml,
    __global const float    *attn_gate,
    __global act_q8_64      *out_q8,
    uint32_t B,
    uint32_t n_splits)
{
    uint32_t h    = wg_x();
    uint32_t t    = wg_y();
    uint32_t lane = lid_x();
    if (h >= 32u || t >= B) return;

    __local float l_out[128];
    uint64_t base_slot = ((uint64_t)t * 32u + h) * n_splits;

    float m_max = -1e30f;
    for (uint32_t sp = 0; sp < n_splits; sp++) {
        float2_t ml = part_ml[base_slot + sp];
        if (ml.y > 0.0f && ml.x > m_max) m_max = ml.x;
    }

    float l_tot = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (uint32_t sp = 0; sp < n_splits; sp++) {
        float2_t ml = part_ml[base_slot + sp];
        if (ml.y > 0.0f) {
            float w = fast_expf(ml.x - m_max);
            l_tot += ml.y * w;
            float4_t v = ((const __global float4_t *)(part_o + (base_slot + sp) * 128u + lane * 4u))[0];
            o0 += v.x * w; o1 += v.y * w; o2 += v.z * w; o3 += v.w * w;
        }
    }

    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    const __global float4_t *gptr = (const __global float4_t *)(attn_gate + (uint64_t)t * 4096u + h * 128u + lane * 4u);
    float4_t g4 = gptr[0];
    l_out[lane * 4u + 0u] = (o0 * inv_l) * fast_sigmoid(g4.x);
    l_out[lane * 4u + 1u] = (o1 * inv_l) * fast_sigmoid(g4.y);
    l_out[lane * 4u + 2u] = (o2 * inv_l) * fast_sigmoid(g4.z);
    l_out[lane * 4u + 3u] = (o3 * inv_l) * fast_sigmoid(g4.w);
    __asm__ __volatile__("s_waitcnt lgkmcnt(0)" ::: "memory");
    __global act_q8_64 *qdst = out_q8 + (uint64_t)t * 64u + h * 2u;
    quant_l64_to_act_q8(l_out + 0u,  qdst + 0u, lane);
    quant_l64_to_act_q8(l_out + 64u, qdst + 1u, lane);
}
