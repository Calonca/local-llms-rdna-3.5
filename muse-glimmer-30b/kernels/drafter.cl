/* The drafter (DFlash 2): a small model that guesses the next tokens, all at once
 *
 * It sees the text through the big model: drafter_tap keeps the output of a few layers of the big model.
 * From these, src/muse_drafter.c makes keys and values, and drafter_rope stores them in a ring. To guess,
 * the drafter reads a block of tokens: the last one of the text, then a mask token for every guess.
 *
 * Its matrices are Q4_K, with the kernels of the big model, and BF16 (dense_bf16). */

#define DRAFTER_RING_MASK  4095u  /* tokens in the ring of a layer, as for the big model */
#define DRAFTER_RING_V     (4096u * 1024u) /* the values come after the keys: [4096, 8, 128] 16-bit floats each */

/* 64 values, two per lane, in the 8-bit format */
static inline void drafter_store_q8(float v0, float v1, __global act_q8_64 *dst, uint32_t lane) {
    float amax = fast_fabsf(v0);
    float a1   = fast_fabsf(v1);
    if (a1 > amax) amax = a1;
    amax = wave32_max(amax);
    float sum = wave32_sum(v0 + v1);
    float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    int q0 = (int)(v0 * inv + (v0 >= 0.0f ? 0.5f : -0.5f));
    int q1 = (int)(v1 * inv + (v1 >= 0.0f ? 0.5f : -0.5f));
    if (q0 > 127) q0 = 127; else if (q0 < -127) q0 = -127;
    if (q1 > 127) q1 = 127; else if (q1 < -127) q1 = -127;
    if (lane == 0u) { dst->scale = amax * (1.0f / 127.0f); dst->sum_x = sum; }
    __global int8_t *qdst = (__global int8_t *)dst->qs;
    qdst[lane]       = (int8_t)q0;
    qdst[lane + 32u] = (int8_t)q1;
}

/* Keeps the output of a layer of the big model, as part `tap` of the `taps` parts of a token
 *   x[B, D] -> out[B, taps, D / 64]
 * Grid: ((D / 64) * 32, B, 1), groups of 32 */
__kernel void drafter_tap(
    __global const float *x,
    __global act_q8_64   *out,
    uint32_t D,
    uint32_t B,
    uint32_t taps,
    uint32_t tap)
{
    uint32_t g = wg_x(), t = wg_y(), lane = lid_x(), ng = D >> 6;
    if (g >= ng || t >= B) return;
    const __global float *xp = x + (uint64_t)t * D + (g << 6);
    drafter_store_q8(xp[lane], xp[lane + 32u], out + ((uint64_t)t * taps + tap) * ng + g, lane);
}

/* A BF16 matrix times the inputs of up to 16 tokens, as floats: Y[B, N] = W[N, K] * X[B, K]
 * K is a multiple of 256. A wave does one row.
 * Grid: (ceil(N / 8) * 256, 1, 1), groups of 256 */
__kernel void dense_bf16(
    __global const uint16_t *W,
    __global const float    *X,
    __global float          *Y,
    uint32_t N,
    uint32_t K,
    uint32_t B)
{
    uint32_t lid = lid_x(), wave = lid >> 5, lane = lid & 31u;
    uint32_t row = wg_x() * 8u + wave;
    if (row >= N) return;
    const __global uint4_t *wp = (const __global uint4_t *)(W + (uint64_t)row * K);
    float acc[16];
    #pragma unroll
    for (uint32_t t = 0; t < 16u; t++) acc[t] = 0.0f;
    #pragma clang loop unroll(disable)
    for (uint32_t j = lane; j < (K >> 3); j += 32u) {
        uint4_t q = wp[j];
        /* a BF16 number is the upper half of a float */
        float4_t wa = __builtin_astype((uint4_t)(q.x << 16, q.x & 0xFFFF0000u, q.y << 16, q.y & 0xFFFF0000u), float4_t);
        float4_t wb = __builtin_astype((uint4_t)(q.z << 16, q.z & 0xFFFF0000u, q.w << 16, q.w & 0xFFFF0000u), float4_t);
        #pragma unroll
        for (uint32_t t = 0; t < 16u; t++) {
            if (t < B) {
                const __global float4_t *xp = (const __global float4_t *)(X + (uint64_t)t * K + (j << 3));
                float4_t a = wa * xp[0] + wb * xp[1];
                acc[t] += a.x + a.y + a.z + a.w;
            }
        }
    }
    #pragma unroll
    for (uint32_t t = 0; t < 16u; t++) {
        if (t < B) {
            float s = wave32_sum(acc[t]);
            if (lane == 0u) Y[(uint64_t)t * N + row] = s;
        }
    }
}

/* out = rms_norm(x) * w, as floats (if out is set) and in the 8-bit format (if out_q8 is set)
 * Grid: (256, B, 1), groups of 256. D is a multiple of 256, at most 8192 */
__kernel void drafter_norm(
    __global const float *x,
    __global const float *w,
    __global float       *out,
    __global act_q8_64   *out_q8,
    uint32_t D,
    uint32_t B,
    float    eps)
{
    uint32_t t = wg_y();
    if (t >= B) return;
    uint32_t lid = lid_x(), wave = lid >> 5, lane = lid & 31u;
    __local float l_sum[8];
    __local float l_buf[8192];

    const __global float *xp = x + (uint64_t)t * D;
    float s = 0.0f;
    for (uint32_t i = lid; i < D; i += 256u) {
        float v = xp[i];
        l_buf[i] = v;
        s += v * v;
    }
    s = wave32_sum(s);
    if (lane == 0u) l_sum[wave] = s;
    wg_barrier();
    float tot = l_sum[0] + l_sum[1] + l_sum[2] + l_sum[3] + l_sum[4] + l_sum[5] + l_sum[6] + l_sum[7];
    float inv = fast_rsqrtf(tot / (float)D + eps);
    for (uint32_t i = lid; i < D; i += 256u) {
        float v = l_buf[i] * inv * w[i];
        l_buf[i] = v;
        if (out != 0) out[(uint64_t)t * D + i] = v;
    }
    wg_barrier();
    if (out_q8 != 0) {
        uint32_t ng = D >> 6;
        for (uint32_t g = wave; g < ng; g += 8u) quant_l64_to_act_q8(l_buf + (g << 6), out_q8 + (uint64_t)t * ng + g, lane);
    }
}

/* Mixes every token of the block with the one before it, value by value:
 *   y[t] = (base[0] + dyn[t][0]) * x[t] + (base[1] + dyn[t][1]) * x[t - 1]
 * dyn depends on the text, with one number per 16 values: [B, 2 sides, 2, D / 16]. base: [2 sides, 2, D].
 * Side 0 comes before a part of a layer, side 1 after it. This is side 0, with an 8-bit result.
 * Grid: ((D / 64) * 32, B, 1), groups of 32 */
__kernel void drafter_mix_before(
    __global const float *x,
    __global const float *dyn,
    __global const float *base,
    __global act_q8_64   *out,
    uint32_t D,
    uint32_t B)
{
    uint32_t g = wg_x(), t = wg_y(), lane = lid_x(), ng = D >> 6, nd = D >> 4;
    if (g >= ng || t >= B) return;
    const __global float *xp = x + (uint64_t)t * D, *dp = dyn + (uint64_t)t * 4u * nd;
    float v[2];
    #pragma unroll
    for (uint32_t k = 0; k < 2u; k++) {
        uint32_t i = (g << 6) + k * 32u + lane;
        v[k] = (base[i] + dp[i >> 4]) * xp[i];
        if (t > 0u) v[k] += (base[D + i] + dp[nd + (i >> 4)]) * (xp - D)[i];
    }
    drafter_store_q8(v[0], v[1], out + (uint64_t)t * ng + g, lane);
}

/* The same with side 1, then the residual sum, then the norm for the next part:
 *   res[B, D] += y
 *   out = rms_norm(res) * w, as floats, and in the 8-bit format (if out_q8 is set)
 * skip = 1: the first token has no output, and the others move up by one. x and out must not overlap.
 * Grid: (256, B, 1), groups of 256. D is a multiple of 256, at most 8192 */
__kernel void drafter_mix_after(
    __global const float *x,
    __global const float *dyn,
    __global const float *base,
    __global float       *res,
    __global const float *w,
    __global float       *out,
    __global act_q8_64   *out_q8,
    uint32_t D,
    uint32_t B,
    uint32_t skip,
    float    eps)
{
    uint32_t t = wg_y();
    if (t >= B || t < skip) return;
    uint32_t lid = lid_x(), wave = lid >> 5, lane = lid & 31u, nd = D >> 4;
    __local float l_sum[8];
    __local float l_buf[8192];

    const __global float *xp = x + (uint64_t)t * D, *dp = dyn + ((uint64_t)t * 4u + 2u) * nd;
    const __global float *bp = base + 2u * D;
    __global float *rp = res + (uint64_t)t * D;
    float s = 0.0f;
    for (uint32_t i = lid; i < D; i += 256u) {
        float v = rp[i] + (bp[i] + dp[i >> 4]) * xp[i];
        if (t > 0u) v += (bp[D + i] + dp[nd + (i >> 4)]) * (xp - D)[i];
        rp[i] = v;
        l_buf[i] = v;
        s += v * v;
    }
    s = wave32_sum(s);
    if (lane == 0u) l_sum[wave] = s;
    wg_barrier();
    float tot = l_sum[0] + l_sum[1] + l_sum[2] + l_sum[3] + l_sum[4] + l_sum[5] + l_sum[6] + l_sum[7];
    float inv = fast_rsqrtf(tot / (float)D + eps);
    for (uint32_t i = lid; i < D; i += 256u) {
        float v = l_buf[i] * inv * w[i];
        l_buf[i] = v;
        out[(uint64_t)(t - skip) * D + i] = v;
    }
    wg_barrier();
    if (out_q8 != 0) {
        uint32_t ng = D >> 6;
        for (uint32_t g = wave; g < ng; g += 8u) quant_l64_to_act_q8(l_buf + (g << 6), out_q8 + (uint64_t)(t - skip) * ng + g, lane);
    }
}

/* Normalizes keys and queries per head, and turns them by their position (RoPE). Here the pairs are the
 * values i and i + 64 of a head, not neighbours as in the big model.
 *   ring = 0: K[B, 8, 128] and Q[B, 32, 128] are changed in place
 *   otherwise: only the keys, and these and V[B, 8, 128] are stored in the ring of a layer
 * Grid: (heads * 64, B, 1), groups of 64. Heads 0 to 7 are keys, 8 to 39 queries (only if ring = 0). */
__kernel void drafter_rope(
    __global float       *Q,
    __global float       *K,
    __global const float *V,
    __global const float *q_norm,
    __global const float *k_norm,
    __global uint16_t    *ring,
    uint32_t pos0,
    uint32_t B,
    float    eps,
    float    freq_base)
{
    uint32_t head = wg_x(), t = wg_y(), lid = lid_x();
    if (t >= B) return;
    __local float l_sum[2];

    bool is_q = head >= 8u;
    __global float *xp = is_q ? Q + ((uint64_t)t * 32u + head - 8u) * 128u : K + ((uint64_t)t * 8u + head) * 128u;
    const __global float *w = is_q ? q_norm : k_norm;
    float x0 = xp[lid], x1 = xp[lid + 64u];
    float s = wave32_sum(x0 * x0 + x1 * x1);
    if ((lid & 31u) == 0u) l_sum[lid >> 5] = s;
    wg_barrier();
    float inv = fast_rsqrtf((l_sum[0] + l_sum[1]) * (1.0f / 128.0f) + eps);
    x0 *= inv * w[lid];
    x1 *= inv * w[lid + 64u];

    uint32_t pos = pos0 + t;
    float freq = __builtin_elementwise_exp2(-((float)lid / 64.0f) * __builtin_elementwise_log2(freq_base));
    float ang = (float)pos * freq;
    float cs = fast_cosf(ang), sn = fast_sinf(ang);
    float y0 = x0 * cs - x1 * sn, y1 = x0 * sn + x1 * cs;

    if (ring == 0) {
        xp[lid] = y0;
        xp[lid + 64u] = y1;
        return;
    }
    if (is_q) return;
    __global uint16_t *kp = ring + ((uint64_t)(pos & DRAFTER_RING_MASK) * 8u + head) * 128u;
    const __global float *vp = V + ((uint64_t)t * 8u + head) * 128u;
    kp[lid]       = f32_to_f16(y0);
    kp[lid + 64u] = f32_to_f16(y1);
    kp[DRAFTER_RING_V + lid]       = f32_to_f16(vp[lid]);
    kp[DRAFTER_RING_V + lid + 64u] = f32_to_f16(vp[lid + 64u]);
}

/* Attention of the block. A token sees the last 2048 positions up to its own, and the tokens of the block
 * that come after it. Those before pos0 are in the ring, the block itself is in K and V.
 *   out[B, 64]: 32 heads of 128 values in the 8-bit format
 * Grid: (8 * 256, B, 1), groups of 256: a group does the 4 heads that share keys and values. The 8 waves
 * share the keys, and wave w takes every 8th from w on. */
__kernel void drafter_attention(
    __global const float    *Q,    /* [B, 32, 128] */
    __global const float    *K,    /* [B, 8, 128] */
    __global const float    *V,
    __global const uint16_t *ring,
    __global act_q8_64      *out,
    uint32_t pos0,
    uint32_t B)
{
    uint32_t hkv = wg_x(), t = wg_y(), lid = lid_x(), wave = lid >> 5, lane = lid & 31u;
    if (hkv >= 8u || t >= B) return;
    __local float l_m[8][4], l_l[8][4];
    __local float4_t l_o[8][4][32];

    uint32_t pos = pos0 + t, first = pos >= 2047u ? pos - 2047u : 0u;
    uint32_t n_ring = first < pos0 ? pos0 - first : 0u, n = n_ring + B;
    float4_t q[4], o[4];
    float m[4], l[4];
    #pragma unroll
    for (uint32_t i = 0; i < 4u; i++) {
        q[i] = ((const __global float4_t *)(Q + ((uint64_t)t * 32u + hkv * 4u + i) * 128u))[lane] * 0.08838834764831845f; /* 1 / sqrt(128) */
        o[i] = (float4_t)(0.0f, 0.0f, 0.0f, 0.0f);
        m[i] = -1e30f;
        l[i] = 0.0f;
    }
    #pragma clang loop unroll(disable)
    for (uint32_t j = wave; j < n; j += 8u) {
        float4_t k, v;
        if (j < n_ring) {
            const __global uint16_t *kp = ring + ((uint64_t)((first + j) & DRAFTER_RING_MASK) * 8u + hkv) * 128u + lane * 4u;
            const __global uint16_t *vp = kp + DRAFTER_RING_V;
            k = (float4_t)(f16_to_f32(kp[0]), f16_to_f32(kp[1]), f16_to_f32(kp[2]), f16_to_f32(kp[3]));
            v = (float4_t)(f16_to_f32(vp[0]), f16_to_f32(vp[1]), f16_to_f32(vp[2]), f16_to_f32(vp[3]));
        } else {
            uint64_t at = (uint64_t)(j - n_ring) * 8u + hkv;
            k = ((const __global float4_t *)(K + at * 128u))[lane];
            v = ((const __global float4_t *)(V + at * 128u))[lane];
        }
        #pragma unroll
        for (uint32_t i = 0; i < 4u; i++) {
            float4_t p = q[i] * k;
            float score = wave32_sum(p.x + p.y + p.z + p.w);
            float most  = (score > m[i]) ? score : m[i];
            float old   = fast_expf(m[i] - most);
            float new   = fast_expf(score - most);
            l[i] = l[i] * old + new;
            o[i] = o[i] * old + v * new;
            m[i] = most;
        }
    }
    #pragma unroll
    for (uint32_t i = 0; i < 4u; i++) {
        l_o[wave][i][lane] = o[i];
        if (lane == 0u) { l_m[wave][i] = m[i]; l_l[wave][i] = l[i]; }
    }
    wg_barrier();

    /* A wave puts together one half of a head. A wave without keys has l = 0. */
    uint32_t i = wave >> 1, half_i = wave & 1u;
    float most = l_m[0][i];
    for (uint32_t w = 1; w < 8u; w++) if (l_m[w][i] > most) most = l_m[w][i];
    float sum = 0.0f, v0 = 0.0f, v1 = 0.0f;
    __local const float *op = (__local const float *)l_o + i * 128u + half_i * 64u + lane;
    for (uint32_t w = 0; w < 8u; w++) {
        float part = (l_l[w][i] > 0.0f) ? fast_expf(l_m[w][i] - most) : 0.0f;
        sum += l_l[w][i] * part;
        v0  += op[w * 512u] * part;
        v1  += op[w * 512u + 32u] * part;
    }
    float inv = 1.0f / sum;
    drafter_store_q8(v0 * inv, v1 * inv, out + (uint64_t)t * 64u + (hkv * 4u + i) * 2u + half_i, lane);
}
