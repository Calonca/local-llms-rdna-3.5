/* Normalization (RMSNorm), the residual sum, and storing keys and values */

/* Start of the model: normalize the token embeddings, then normalize for the first layer
 *   res[B, D]     = rms_norm(raw_embd)
 *   x_q8[B, D/64] = rms_norm(res) * w_attn0, in the 8-bit format
 * Grid: (256, B, 1), groups of 256. D is a multiple of 256, at most 8192 */
__kernel void embed_rms_norm_q8(
    __global const float *raw_embd,
    __global const float *w_attn0,
    __global float       *res,
    __global act_q8_64   *x_q8,
    uint32_t D,
    uint32_t B,
    float    rms_eps)
{
    uint32_t t = wg_y();
    if (t >= B) return;
    uint32_t lid = lid_x(), wave = lid >> 5, lane = lid & 31u;

    __local float l_sum[8], l_sum2[8]; /* two arrays: a slow wave may still read the first sum */
    __local float l_buf[8192];

    const __global float *src = raw_embd + (uint64_t)t * D;
    __global float       *dst = res      + (uint64_t)t * D;

    /* Pass 1: sum of squares of raw_embd */
    float s0 = 0.0f;
    for (uint32_t i = lid; i < D; i += 256u) {
        float v = src[i];
        l_buf[i] = v;
        s0 += v * v;
    }
    s0 = wave32_sum(s0);
    if (lane == 0u) l_sum[wave] = s0;
    wg_barrier();
    float tot0 = l_sum[0] + l_sum[1] + l_sum[2] + l_sum[3] + l_sum[4] + l_sum[5] + l_sum[6] + l_sum[7];
    float inv0 = fast_rsqrtf(tot0 / (float)D + rms_eps);

    /* Pass 2: store res, sum of squares for the next norm */
    float s1 = 0.0f;
    for (uint32_t i = lid; i < D; i += 256u) {
        float v = l_buf[i] * inv0;
        dst[i] = v;
        l_buf[i] = v;
        s1 += v * v;
    }
    s1 = wave32_sum(s1);
    if (lane == 0u) l_sum2[wave] = s1;
    wg_barrier();
    float tot1 = l_sum2[0] + l_sum2[1] + l_sum2[2] + l_sum2[3] + l_sum2[4] + l_sum2[5] + l_sum2[6] + l_sum2[7];
    float inv1 = fast_rsqrtf(tot1 / (float)D + rms_eps);

    for (uint32_t i = lid; i < D; i += 256u) {
        l_buf[i] = l_buf[i] * inv1 * w_attn0[i];
    }
    wg_barrier();

    uint32_t ng = D >> 6;
    __global act_q8_64 *qdst = x_q8 + (uint64_t)t * ng;
    for (uint32_t g = wave; g < ng; g += 8u) {
        quant_l64_to_act_q8(l_buf + (g << 6), qdst + g, lane);
    }
}

/* Between two parts of a layer: normalize the output of the last part, add it to the residual,
 * then normalize the residual for the next part
 *   res[B, D]     += rms_norm(cur, post_eps) * w_post
 *   tap_dst[B, D]  = res                               (if tap_dst is set)
 *   x_q8[B, D/64]  = rms_norm(res, pre_eps) * w_pre    (if x_q8 is set, in the 8-bit format)
 *   out_f32[B, D]  = the same as floats                (if out_f32 is set)
 * Grid: (256, B, 1), groups of 256. D is a multiple of 256, at most 8192 */
__kernel void post_norm_add_pre_norm_q8(
    __global const float *cur,
    __global float       *res,
    __global const float *w_post,
    __global const float *w_pre,
    __global act_q8_64   *x_q8,
    __global float       *out_f32,
    __global float       *tap_dst,
    uint32_t D,
    uint32_t B,
    float    post_eps,
    float    pre_eps)
{
    uint32_t t = wg_y();
    if (t >= B) return;
    uint32_t lid = lid_x(), wave = lid >> 5, lane = lid & 31u;

    __local float l_sum[8], l_sum2[8]; /* two arrays: a slow wave may still read the first sum */
    __local float l_buf[8192];

    const __global float *cp = cur + (uint64_t)t * D;
    __global float       *rp = res + (uint64_t)t * D;

    /* Pass 1: sum of squares of cur */
    float s0 = 0.0f;
    for (uint32_t i = lid; i < D; i += 256u) {
        float v = cp[i];
        l_buf[i] = v;
        s0 += v * v;
    }
    s0 = wave32_sum(s0);
    if (lane == 0u) l_sum[wave] = s0;
    wg_barrier();
    float tot0 = l_sum[0] + l_sum[1] + l_sum[2] + l_sum[3] + l_sum[4] + l_sum[5] + l_sum[6] + l_sum[7];
    float inv0 = fast_rsqrtf(tot0 / (float)D + post_eps);

    /* Pass 2: add to res, optional copy, sum of squares of the new res */
    float s1 = 0.0f;
    for (uint32_t i = lid; i < D; i += 256u) {
        float r = rp[i] + l_buf[i] * inv0 * w_post[i];
        rp[i] = r;
        if (tap_dst != 0) tap_dst[(uint64_t)t * D + i] = r;
        l_buf[i] = r;
        s1 += r * r;
    }
    s1 = wave32_sum(s1);
    if (lane == 0u) l_sum2[wave] = s1;
    wg_barrier();
    float tot1 = l_sum2[0] + l_sum2[1] + l_sum2[2] + l_sum2[3] + l_sum2[4] + l_sum2[5] + l_sum2[6] + l_sum2[7];
    float inv1 = fast_rsqrtf(tot1 / (float)D + pre_eps);

    for (uint32_t i = lid; i < D; i += 256u) {
        float v = l_buf[i] * inv1 * w_pre[i];
        l_buf[i] = v;
        if (out_f32 != 0) out_f32[(uint64_t)t * D + i] = v;
    }
    wg_barrier();

    if (x_q8 != 0) {
        uint32_t ng = D >> 6;
        __global act_q8_64 *qdst = x_q8 + (uint64_t)t * ng;
        for (uint32_t g = wave; g < ng; g += 8u) {
            quant_l64_to_act_q8(l_buf + (g << 6), qdst + g, lane);
        }
    }
}

/* Normalize queries and keys per head, rotate them by position (RoPE, only if is_swa), and store
 * keys and values
 *   Q[B, 32, 128] is changed in place. K[B, 2, 128] and V[B, 2, 128] are stored as 8 bits:
 *   - is_swa = 1: in the ring of layer layer_slot of swa_kv_base, at pos & 4095
 *   - is_swa = 0: in page kv_pages[pos >> 11], layer layer_slot, at pos & 2047
 * Grid: (34 * 64, B, 1), groups of 64: groups 0 to 31 do one Q head, 32 and 33 one K and V head.
 * Each of the 64 lanes does the pair of values (2 * lid, 2 * lid + 1) */
__kernel void qk_norm_rope_kv_q8(
    __global float          *Q,
    __global const float    *K,
    __global const float    *V,
    __global const float    *w_q_norm,
    __global const float    *w_k_norm,
    __global const uint64_t *kv_pages,
    __global uint8_t        *swa_kv_base,
    uint32_t layer_slot,   /* 0 to 38 if is_swa, else 0 to 12 */
    uint32_t is_swa,
    uint32_t pos0,
    uint32_t B,
    float    rms_eps,
    float    rope_freq_base)
{
    uint32_t head = wg_x(); /* 0..31 = Q, 32..33 = K+V */
    uint32_t t    = wg_y();
    if (t >= B) return;
    uint32_t lid  = lid_x(); /* 0..63 */
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;

    __local float l_sum[2];
    __local float l_kv[128];

    uint32_t pos = pos0 + t;

    if (head < 32u) {
        __global float *qp = Q + ((uint64_t)t * 32u + head) * 128u;
        float x0 = qp[lid * 2u + 0u];
        float x1 = qp[lid * 2u + 1u];
        float ss = wave32_sum(x0 * x0 + x1 * x1);
        if (lane == 0u) l_sum[wave] = ss;
        wg_barrier();
        float inv = fast_rsqrtf((l_sum[0] + l_sum[1]) * (1.0f / 128.0f) + rms_eps);
        float y0 = x0 * inv * w_q_norm[lid * 2u + 0u];
        float y1 = x1 * inv * w_q_norm[lid * 2u + 1u];

        if (is_swa != 0u) {
            /* RoPE on the pair */
            float freq = __builtin_elementwise_exp2(-((float)(lid * 2u) / 128.0f) * __builtin_elementwise_log2(rope_freq_base));
            float ang = (float)pos * freq;
            float cs = fast_cosf(ang), sn = fast_sinf(ang);
            float r0 = y0 * cs - y1 * sn;
            float r1 = y0 * sn + y1 * cs;
            y0 = r0; y1 = r1;
        }
        qp[lid * 2u + 0u] = y0;
        qp[lid * 2u + 1u] = y1;
        return;
    }

    /* KV head (head = 32 or 33 -> hkv = 0 or 1) */
    uint32_t hkv = head - 32u;
    const __global float *kp = K + ((uint64_t)t * 2u + hkv) * 128u;
    const __global float *vp = V + ((uint64_t)t * 2u + hkv) * 128u;

    /* Normalize K, then RoPE */
    float x0 = kp[lid * 2u + 0u];
    float x1 = kp[lid * 2u + 1u];
    float ss = wave32_sum(x0 * x0 + x1 * x1);
    if (lane == 0u) l_sum[wave] = ss;
    wg_barrier();
    float inv = fast_rsqrtf((l_sum[0] + l_sum[1]) * (1.0f / 128.0f) + rms_eps);
    float y0 = x0 * inv * w_k_norm[lid * 2u + 0u];
    float y1 = x1 * inv * w_k_norm[lid * 2u + 1u];

    if (is_swa != 0u) {
        float freq = __builtin_elementwise_exp2(-((float)(lid * 2u) / 128.0f) * __builtin_elementwise_log2(rope_freq_base));
        float ang = (float)pos * freq;
        float cs = fast_cosf(ang), sn = fast_sinf(ang);
        float r0 = y0 * cs - y1 * sn;
        float r1 = y0 * sn + y1 * cs;
        y0 = r0; y1 = r1;
    }
    l_kv[lid * 2u + 0u] = y0;
    l_kv[lid * 2u + 1u] = y1;
    wg_barrier();

    /* Where to store: start of the layer, then row (pos & mask) * 2 + hkv */
    uint64_t lbase, off_kd, off_vd, off_ks, off_vs;
    uint32_t off;
    if (is_swa != 0u) {
        lbase  = (uint64_t)(swa_kv_base + (uint64_t)layer_slot * MUSE_SWA_LAYER_STRIDE);
        off    = pos & MUSE_SWA_RING_MASK;
        off_kd = MUSE_SWA_OFF_K_DATA;  off_vd = MUSE_SWA_OFF_V_DATA;
        off_ks = MUSE_SWA_OFF_K_SCALE; off_vs = MUSE_SWA_OFF_V_SCALE;
    } else {
        uint32_t pg = pos >> MUSE_KV_PAGE_SHIFT;
        lbase  = kv_pages[pg] + (uint64_t)layer_slot * MUSE_KV_LAYER_STRIDE;
        off    = pos & MUSE_KV_PAGE_MASK;
        off_kd = MUSE_KV_OFF_K_DATA;  off_vd = MUSE_KV_OFF_V_DATA;
        off_ks = MUSE_KV_OFF_K_SCALE; off_vs = MUSE_KV_OFF_V_SCALE;
    }
    uint64_t ridx = (uint64_t)off * 2u + hkv;

    /* Quantize K (4 groups of 32 floats -> 2 waves x 2 passes of 32 lanes) */
    __global int8_t   *kd = (__global int8_t   *)(lbase + off_kd) + ridx * 128u;
    __global uint16_t *ks = (__global uint16_t *)(lbase + off_ks) + ridx * 4u;
    for (uint32_t pass = 0; pass < 2u; pass++) {
        uint32_t g = wave * 2u + pass;
        float val = l_kv[g * 32u + lane];
        float amax = wave32_max(fast_fabsf(val));
        float sc = amax * (1.0f / 127.0f);
        float iq = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        int q = (int)(val * iq + (val >= 0.0f ? 0.5f : -0.5f));
        if (q > 127) q = 127; else if (q < -127) q = -127;
        kd[g * 32u + lane] = (int8_t)q;
        if (lane == 0u) ks[g] = f32_to_f16(sc);
    }

    /* Quantize V (4 groups of 32 floats directly from V) */
    __global int8_t   *vd = (__global int8_t   *)(lbase + off_vd) + ridx * 128u;
    __global uint16_t *vs = (__global uint16_t *)(lbase + off_vs) + ridx * 4u;
    for (uint32_t pass = 0; pass < 2u; pass++) {
        uint32_t g = wave * 2u + pass;
        float val = vp[g * 32u + lane];
        float amax = wave32_max(fast_fabsf(val));
        float sc = amax * (1.0f / 127.0f);
        float iq = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        int q = (int)(val * iq + (val >= 0.0f ? 0.5f : -0.5f));
        if (q > 127) q = 127; else if (q < -127) q = -127;
        vd[g * 32u + lane] = (int8_t)q;
        if (lane == 0u) vs[g] = f32_to_f16(sc);
    }
}
