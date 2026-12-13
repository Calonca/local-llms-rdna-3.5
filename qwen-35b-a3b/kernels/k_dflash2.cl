/* DFlash2 speculative drafter kernels: MXFP4 GEMM/FFN, conv2, QK-norm/RoPE, and SWA attention. */

/* ============================================================================
 * 16. SAGITTARIUS-A DFLASH2 PARALLEL BLOCK DRAFTER KERNELS (MXFP4, prv=0B)
 * ============================================================================ */

typedef struct {
    uint32_t e01;   /* byte 0 = E8M0 scale for elems 0..31, byte 1 = E8M0 scale for elems 32..63 */
    uint32_t qs[8]; /* 64 contiguous 4-bit FP4 nibbles (qs[0..3]=0..31, qs[4..7]=32..63) */
} blk_mxfp4_64;

static inline float e8m0_to_f32_half(uint32_t x) {
    uint32_t bits = (x < 2u) ? (0x00200000u << x) : ((x - 1u) << 23);
    return __builtin_bit_cast(float, bits);
}

static inline float mxfp4_nib_f32(uint32_t nib) {
    int32_t m = (int32_t)((0xC8643210u >> ((nib & 7u) * 4u)) & 0xFu);
    return (float)((nib & 8u) ? -m : m);
}

/* Exact FP32 x MXFP4 GEMM (8 rows/WG, 8-token LDS tile, supports column slicing for fc [10240->2048])
 *   Grid: (ceil(N / 8) * 256, 1, 1), WG: (256, 1, 1) -> 8 KB LDS, prv=0B */
__kernel void gemm_mxfp4(
    __global const blk_mxfp4_64 *W,
    __global const float        *X,        /* [B, K] (contiguous K slice) */
    __global float              *Y,        /* [B, N] */
    uint32_t N,
    uint32_t K,            /* multiple of 256 */
    uint32_t stride_blks,  /* blocks per row in W (K_total / 64) */
    uint32_t blk_off,      /* starting block offset in W (k_start / 64) */
    uint32_t B,
    uint32_t add_mode)     /* 0 = overwrite Y, 1 = Y += out */
{
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    uint32_t row  = wg_x() * 8u + wave;

    __local float l_x[8][256]; /* 8 KB LDS */

    uint32_t b_lane = lane >> 3; /* 0..3 within 256-elem tile */
    uint32_t q_sub  = lane & 7u; /* 0..7 -> 8 contiguous weights */
    uint32_t e_sh   = (q_sub >= 4u) ? 8u : 0u;
    uint32_t x_base = lane * 8u;

    for (uint32_t b0 = 0; b0 < B; b0 += 8u) {
        uint32_t bn = (B - b0 < 8u) ? (B - b0) : 8u;
        float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

        #pragma clang loop unroll(disable)
        for (uint32_t k0 = 0; k0 < K; k0 += 256u) {
            if (wave < bn) {
                const __global float *xp = X + (uint64_t)(b0 + wave) * K + k0;
                #pragma unroll
                for (uint32_t i = 0; i < 8u; i++) {
                    l_x[wave][lane + i * 32u] = xp[lane + i * 32u];
                }
            }
            wg_barrier();

            if (row < N) {
                const __global blk_mxfp4_64 *bp = W + (uint64_t)row * stride_blks + blk_off + (k0 >> 6) + b_lane;
                float sc = e8m0_to_f32_half((bp->e01 >> e_sh) & 0xFFu);
                uint32_t q = bp->qs[q_sub];
                float w0 = mxfp4_nib_f32(q        ) * sc;
                float w1 = mxfp4_nib_f32(q >>  4u ) * sc;
                float w2 = mxfp4_nib_f32(q >>  8u ) * sc;
                float w3 = mxfp4_nib_f32(q >> 12u ) * sc;
                float w4 = mxfp4_nib_f32(q >> 16u ) * sc;
                float w5 = mxfp4_nib_f32(q >> 20u ) * sc;
                float w6 = mxfp4_nib_f32(q >> 24u ) * sc;
                float w7 = mxfp4_nib_f32(q >> 28u ) * sc;

                for (uint32_t t = 0; t < bn; t++) {
                    const __local float *lx = &l_x[t][x_base];
                    acc[t] += w0 * lx[0] + w1 * lx[1] + w2 * lx[2] + w3 * lx[3]
                            + w4 * lx[4] + w5 * lx[5] + w6 * lx[6] + w7 * lx[7];
                }
            }
            wg_barrier();
        }

        if (row < N) {
            for (uint32_t t = 0; t < bn; t++) {
                float s = wave32_sum(acc[t]);
                if (lane == 0u) {
                    uint64_t idx = (uint64_t)(b0 + t) * N + row;
                    if (add_mode) Y[idx] += s;
                    else          Y[idx]  = s;
                }
            }
        }
    }
}

/* Fused DFlash2 FFN Gate + Up + SiLU (MXFP4 [6144, 2048], reads X ONCE across gate & up)
 *   Grid: (ceil(N / 8) * 256, 1, 1), WG: (256, 1, 1) -> 8 KB LDS, prv=0B */
__kernel void dflash2_ffn_gu_silu_mxfp4(
    __global const blk_mxfp4_64 *W_gate,
    __global const blk_mxfp4_64 *W_up,
    __global const float        *X,     /* [B, K] */
    __global float              *Y,     /* [B, N] */
    uint32_t N,
    uint32_t K,
    uint32_t B)
{
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    uint32_t row  = wg_x() * 8u + wave;

    __local float l_x[8][256];

    uint32_t nb     = K >> 6;
    uint32_t b_lane = lane >> 3;
    uint32_t q_sub  = lane & 7u;
    uint32_t e_sh   = (q_sub >= 4u) ? 8u : 0u;
    uint32_t x_base = lane * 8u;

    for (uint32_t b0 = 0; b0 < B; b0 += 8u) {
        uint32_t bn = (B - b0 < 8u) ? (B - b0) : 8u;
        float ag[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        float au[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

        #pragma clang loop unroll(disable)
        for (uint32_t k0 = 0; k0 < K; k0 += 256u) {
            if (wave < bn) {
                const __global float *xp = X + (uint64_t)(b0 + wave) * K + k0;
                #pragma unroll
                for (uint32_t i = 0; i < 8u; i++) {
                    l_x[wave][lane + i * 32u] = xp[lane + i * 32u];
                }
            }
            wg_barrier();

            if (row < N) {
                uint64_t boff = (uint64_t)row * nb + (k0 >> 6) + b_lane;
                {
                    const __global blk_mxfp4_64 *bg = W_gate + boff;
                    float sc = e8m0_to_f32_half((bg->e01 >> e_sh) & 0xFFu);
                    uint32_t q = bg->qs[q_sub];
                    float w0 = mxfp4_nib_f32(q        ) * sc;
                    float w1 = mxfp4_nib_f32(q >>  4u ) * sc;
                    float w2 = mxfp4_nib_f32(q >>  8u ) * sc;
                    float w3 = mxfp4_nib_f32(q >> 12u ) * sc;
                    float w4 = mxfp4_nib_f32(q >> 16u ) * sc;
                    float w5 = mxfp4_nib_f32(q >> 20u ) * sc;
                    float w6 = mxfp4_nib_f32(q >> 24u ) * sc;
                    float w7 = mxfp4_nib_f32(q >> 28u ) * sc;
                    for (uint32_t t = 0; t < bn; t++) {
                        const __local float *lx = &l_x[t][x_base];
                        ag[t] += w0 * lx[0] + w1 * lx[1] + w2 * lx[2] + w3 * lx[3]
                               + w4 * lx[4] + w5 * lx[5] + w6 * lx[6] + w7 * lx[7];
                    }
                }
                {
                    const __global blk_mxfp4_64 *bu = W_up + boff;
                    float sc = e8m0_to_f32_half((bu->e01 >> e_sh) & 0xFFu);
                    uint32_t q = bu->qs[q_sub];
                    float w0 = mxfp4_nib_f32(q        ) * sc;
                    float w1 = mxfp4_nib_f32(q >>  4u ) * sc;
                    float w2 = mxfp4_nib_f32(q >>  8u ) * sc;
                    float w3 = mxfp4_nib_f32(q >> 12u ) * sc;
                    float w4 = mxfp4_nib_f32(q >> 16u ) * sc;
                    float w5 = mxfp4_nib_f32(q >> 20u ) * sc;
                    float w6 = mxfp4_nib_f32(q >> 24u ) * sc;
                    float w7 = mxfp4_nib_f32(q >> 28u ) * sc;
                    for (uint32_t t = 0; t < bn; t++) {
                        const __local float *lx = &l_x[t][x_base];
                        au[t] += w0 * lx[0] + w1 * lx[1] + w2 * lx[2] + w3 * lx[3]
                               + w4 * lx[4] + w5 * lx[5] + w6 * lx[6] + w7 * lx[7];
                    }
                }
            }
            wg_barrier();
        }

        if (row < N) {
            for (uint32_t t = 0; t < bn; t++) {
                float sg = wave32_sum(ag[t]);
                float su = wave32_sum(au[t]);
                if (lane == 0u) Y[(uint64_t)(b0 + t) * N + row] = fast_silu(sg) * su;
            }
        }
    }
}

/* DFlash2 2-Tap Dynamic Grouped Causal Conv (group_size=16, kernel=2, optional residual add)
 *   Grid: (8 * 256, B, 1), WG: (256, 1, 1) -> prv=0B */
__kernel void dflash2_conv2(
    __global const float *hidden,   /* [B, 2048] */
    __global const float *dynamic,  /* [B, 512] = [B, side=2, tap=2, group=128] */
    __global const float *base,     /* [side=2, tap=2, 2048] */
    __global const float *res_in,   /* optional [B, 2048] residual add (NULL if none) */
    __global float       *out,      /* [B, 2048] */
    uint32_t B,
    uint32_t side)                  /* 0 = pre, 1 = post */
{
    uint32_t ch = wg_x() * 256u + lid_x();
    uint32_t t  = wg_y();
    if (ch >= 2048u || t >= B) return;

    uint32_t g = ch >> 4; /* ch / 16 (0..127) */
    uint32_t dbase = (t * 2u + side) * 256u;
    uint32_t bbase = side * 4096u;
    float w0 = dynamic[dbase + 0u   + g] + base[bbase + 0u    + ch];
    float w1 = dynamic[dbase + 128u + g] + base[bbase + 2048u + ch];

    float y = w0 * hidden[(uint64_t)t * 2048u + ch];
    if (t > 0u) y += w1 * hidden[(uint64_t)(t - 1u) * 2048u + ch];
    if (res_in != 0) y += res_in[(uint64_t)t * 2048u + ch];
    out[(uint64_t)t * 2048u + ch] = y;
}

/* DFlash2 Per-Head RMSNorm + 128-dim NEOX RoPE + FP16 Ring/Block KV Store
 *   mode == 0 (inject): Grid (2 * 128, B, 1), WG (128, 1, 1) -> stores K/V into SWA-2048 ring at (pos0+t)&2047
 *   mode == 1 (draft):  Grid (18 * 128, B, 1), WG (128, 1, 1) -> Q[0..15] to Q_out, K/V[16..17] to blk_k/blk_v */
__kernel void dflash2_qk_norm_rope(
    __global const float *Q_in,       /* [B, 2048] (draft only, NULL on inject) */
    __global const float *K_in,       /* [B, 256] */
    __global const float *V_in,       /* [B, 256] */
    __global const float *q_norm_w,   /* [128] (draft only) */
    __global const float *k_norm_w,   /* [128] */
    __global const float *rope_cs,    /* [B, 64, 2] (cos, sin) precomputed on CPU */
    __global float       *Q_out,      /* [B, 16, 128] FP32 (draft only) */
    __global uint16_t    *K_dst,      /* ring [2048, 2, 128] (inject) or blk [B, 2, 128] (draft) FP16 */
    __global uint16_t    *V_dst,      /* ring [2048, 2, 128] (inject) or blk [B, 2, 128] (draft) FP16 */
    uint32_t pos0,
    uint32_t B,
    uint32_t mode,                    /* 0 = inject ring, 1 = draft block */
    float    eps)
{
    uint32_t hd  = wg_x();
    uint32_t t   = wg_y();
    uint32_t lid = lid_x(); /* 0..127 */
    if (t >= B) return;

    __local float l_red[4];
    __local float l_v[128];

    bool is_q = (mode == 1u && hd < 16u);
    uint32_t kh = (mode == 0u) ? hd : (hd - 16u);

    const __global float *src = is_q ? (Q_in + ((uint64_t)t * 16u + hd) * 128u)
                                     : (K_in + ((uint64_t)t * 2u  + kh) * 128u);
    const __global float *nw  = is_q ? q_norm_w : k_norm_w;

    float v = src[lid];
    float s2 = wave32_sum(v * v);
    if ((lid & 31u) == 0u) l_red[lid >> 5] = s2;
    wg_barrier();
    float inv = fast_rsqrtf((l_red[0] + l_red[1] + l_red[2] + l_red[3]) * (1.0f / 128.0f) + eps);
    l_v[lid] = v * inv * nw[lid];
    wg_barrier();

    uint32_t pair = lid & 63u;
    float c = rope_cs[(uint64_t)t * 128u + pair * 2u + 0u];
    float s = rope_cs[(uint64_t)t * 128u + pair * 2u + 1u];
    float x0 = l_v[pair];
    float x1 = l_v[pair + 64u];
    float out_v = (lid < 64u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);

    if (is_q) {
        Q_out[((uint64_t)t * 16u + hd) * 128u + lid] = out_v;
    } else {
        uint32_t dst_slot = (mode == 0u) ? ((pos0 + t) & 2047u) : t;
        K_dst[((uint64_t)dst_slot * 2u + kh) * 128u + lid] = f32_to_f16(out_v);
        float vv = V_in[((uint64_t)t * 2u + kh) * 128u + lid];
        V_dst[((uint64_t)dst_slot * 2u + kh) * 128u + lid] = f32_to_f16(vv);
    }
}

/* DFlash2 Causal SWA-2048 GQA-8 Attention over [ring KV (pos0+t-2047..pos0-1)] U [block KV (0..t)]
 *   Grid: (16 * 128, B, 1), WG: (128, 1, 1) -> 4 waves Split-K per (head, token), 2.1 KB LDS, prv=0B */
__kernel void dflash2_swa_attn(
    __global const float    *Q,      /* [B, 16, 128] FP32 */
    __global const uint16_t *ring_k, /* [2048, 2, 128] FP16 */
    __global const uint16_t *ring_v, /* [2048, 2, 128] FP16 */
    __global const uint16_t *blk_k,  /* [B, 2, 128] FP16 */
    __global const uint16_t *blk_v,  /* [B, 2, 128] FP16 */
    __global float          *O,      /* [B, 16, 128] FP32 */
    uint32_t pos0,
    uint32_t ctx_len,                /* valid committed tokens in ring (<= pos0) */
    uint32_t B)
{
    uint32_t h    = wg_x();          /* 0..15 */
    uint32_t h_kv = h >> 3;          /* 0..1 (GQA-8) */
    uint32_t t    = wg_y();          /* 0..B-1 */
    uint32_t lid  = lid_x();         /* 0..127 */
    uint32_t wave = lid >> 5;        /* 0..3 */
    uint32_t lane = lid & 31u;       /* 0..31 -> 4 head dims */
    if (h >= 16u || t >= B) return;

    const float scale = 0.08838834764831845f; /* 1 / sqrt(128) */
    const __global float *qt = Q + ((uint64_t)t * 16u + h) * 128u + lane * 4u;
    float q0 = qt[0], q1 = qt[1], q2 = qt[2], q3 = qt[3];

    uint32_t qpos  = pos0 + t;
    uint32_t p_beg = (qpos >= 2047u) ? (qpos - 2047u) : 0u;
    uint32_t p_min = (pos0 > ctx_len) ? (pos0 - ctx_len) : 0u;
    if (p_beg < p_min) p_beg = p_min;
    uint32_t n_ctx = (pos0 > p_beg) ? (pos0 - p_beg) : 0u;
    uint32_t n_tot = n_ctx + t + 1u;

    float m = -1e30f;
    float l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    #pragma clang loop unroll(disable)
    for (uint32_t ki = wave; ki < n_tot; ki += 4u) {
        const __global uint16_t *kp;
        const __global uint16_t *vp;
        if (ki < n_ctx) {
            uint32_t slot = (p_beg + ki) & 2047u;
            uint64_t off  = ((uint64_t)slot * 2u + h_kv) * 128u + lane * 4u;
            kp = ring_k + off;
            vp = ring_v + off;
        } else {
            uint32_t j   = ki - n_ctx;
            uint64_t off = ((uint64_t)j * 2u + h_kv) * 128u + lane * 4u;
            kp = blk_k + off;
            vp = blk_v + off;
        }
        float dot = q0 * f16_to_f32(kp[0]) + q1 * f16_to_f32(kp[1])
                  + q2 * f16_to_f32(kp[2]) + q3 * f16_to_f32(kp[3]);
        float sc = wave32_sum(dot) * scale;
        float mn = (sc > m) ? sc : m;
        float alpha = (l > 0.0f) ? fast_expf(m - mn) : 0.0f;
        float w     = fast_expf(sc - mn);
        o0 = o0 * alpha + w * f16_to_f32(vp[0]);
        o1 = o1 * alpha + w * f16_to_f32(vp[1]);
        o2 = o2 * alpha + w * f16_to_f32(vp[2]);
        o3 = o3 * alpha + w * f16_to_f32(vp[3]);
        l  = l * alpha + w;
        m  = mn;
    }

    __local float l_m[4];
    __local float l_l[4];
    __local float l_o[4][128];
    if (lane == 0u) { l_m[wave] = m; l_l[wave] = l; }
    l_o[wave][lane * 4u + 0u] = o0;
    l_o[wave][lane * 4u + 1u] = o1;
    l_o[wave][lane * 4u + 2u] = o2;
    l_o[wave][lane * 4u + 3u] = o3;
    wg_barrier();

    if (wave == 0u) {
        float gm = l_m[0];
        if (l_m[1] > gm) gm = l_m[1];
        if (l_m[2] > gm) gm = l_m[2];
        if (l_m[3] > gm) gm = l_m[3];
        float a0 = (l_l[0] > 0.0f) ? fast_expf(l_m[0] - gm) : 0.0f;
        float a1 = (l_l[1] > 0.0f) ? fast_expf(l_m[1] - gm) : 0.0f;
        float a2 = (l_l[2] > 0.0f) ? fast_expf(l_m[2] - gm) : 0.0f;
        float a3 = (l_l[3] > 0.0f) ? fast_expf(l_m[3] - gm) : 0.0f;
        float gl = l_l[0] * a0 + l_l[1] * a1 + l_l[2] * a2 + l_l[3] * a3;
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        __global float *ot = O + ((uint64_t)t * 16u + h) * 128u + lane * 4u;
        #pragma unroll
        for (uint32_t j = 0; j < 4u; j++) {
            uint32_t d = lane * 4u + j;
            ot[j] = (l_o[0][d] * a0 + l_o[1][d] * a1 + l_o[2][d] * a2 + l_o[3][d] * a3) * inv_l;
        }
    }
}

/* ---------------- sdot4_ss Q8 MXFP4 kernels (~1.8 ms / 5-layer block) ---------------- */

static inline uint32_t mxfp4_nib_s8(uint32_t nib) {
    int32_t m = (int32_t)((0xC8643210u >> ((nib & 7u) * 4u)) & 0xFu);
    int32_t s = (nib & 8u) ? -m : m;
    return (uint32_t)s & 0xFFu;
}

/* Decode 32 MXFP4 weights (4 uint32_t) via 512B LDS LUT into 8 int8x4 words & dot against x0,x1 */
static inline int32_t dot_mxfp4_32_q8(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
                                      uint32_t w4, uint32_t w5, uint32_t w6, uint32_t w7,
                                      uint4_t x0, uint4_t x1)
{
    int32_t d = 0;
    d = sdot4_ss(w0, x0.x, d); d = sdot4_ss(w1, x0.y, d);
    d = sdot4_ss(w2, x0.z, d); d = sdot4_ss(w3, x0.w, d);
    d = sdot4_ss(w4, x1.x, d); d = sdot4_ss(w5, x1.y, d);
    d = sdot4_ss(w6, x1.z, d); d = sdot4_ss(w7, x1.w, d);
    return d;
}

/* Fast act_q8_64 x MXFP4 GEMM (16 rows/WG = 2 rows/wave, ZERO K=2048 loop barriers, ZERO bank conflicts)
 *   Grid: (ceil(N / 16) * 256, 1, 1), WG: (256, 1, 1) -> 18.5 KB LDS, prv=0B
 *   Requires K multiple of 2048 (supports 2048, 6144, and sliced fc 10240). */
__kernel void gemm_mxfp4_q8(
    __global const blk_mxfp4_64 *W,
    __global const act_q8_64    *X_q8,
    __global float              *Y,
    uint32_t N,
    uint32_t K,
    uint32_t stride_blks,
    uint32_t blk_off,
    uint32_t B,
    uint32_t add_mode)
{
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    uint32_t r0   = wg_x() * 16u + wave * 2u;
    uint32_t r1   = r0 + 1u;

    __local uint32_t l_lut[256];
    __local float    l_xs[8][32];
    __local uint4_t  l_xq[8][4][32];

    l_lut[lid] = (uint32_t)(mxfp4_nib_s8(lid & 0xFu) | (mxfp4_nib_s8(lid >> 4) << 8));
    uint32_t ng = K >> 6; /* K / 64 (multiple of 32) */

    for (uint32_t b0 = 0; b0 < B; b0 += 8u) {
        uint32_t bn = (B - b0 < 8u) ? (B - b0) : 8u;
        float acc0[8] = { 0,0,0,0,0,0,0,0 };
        float acc1[8] = { 0,0,0,0,0,0,0,0 };

        #pragma clang loop unroll(disable)
        for (uint32_t g0 = 0; g0 < ng; g0 += 32u) {
            if (wave < bn) {
                const __global act_q8_64 *ag = X_q8 + (uint64_t)(b0 + wave) * ng + g0 + lane;
                l_xs[wave][lane]    = ag->scale;
                l_xq[wave][0][lane] = *((const __global uint4_t *)&ag->qs[0]);
                l_xq[wave][1][lane] = *((const __global uint4_t *)&ag->qs[4]);
                l_xq[wave][2][lane] = *((const __global uint4_t *)&ag->qs[8]);
                l_xq[wave][3][lane] = *((const __global uint4_t *)&ag->qs[12]);
            }
            wg_barrier();

            #define DO_ROW(R, ACC) do { \
                if ((R) < N) { \
                    const __global blk_mxfp4_64 *bp = W + (uint64_t)(R) * stride_blks + blk_off + g0 + lane; \
                    uint32_t e01 = bp->e01; \
                    float sc0 = e8m0_to_f32_half(e01 & 0xFFu); \
                    float sc1 = e8m0_to_f32_half((e01 >> 8) & 0xFFu); \
                    uint32_t q0 = bp->qs[0], q1 = bp->qs[1], q2 = bp->qs[2], q3 = bp->qs[3]; \
                    uint32_t w0 = (uint32_t)l_lut[q0 & 0xFFu] | ((uint32_t)l_lut[(q0 >> 8) & 0xFFu] << 16); \
                    uint32_t w1 = (uint32_t)l_lut[(q0 >> 16) & 0xFFu] | ((uint32_t)l_lut[q0 >> 24] << 16); \
                    uint32_t w2 = (uint32_t)l_lut[q1 & 0xFFu] | ((uint32_t)l_lut[(q1 >> 8) & 0xFFu] << 16); \
                    uint32_t w3 = (uint32_t)l_lut[(q1 >> 16) & 0xFFu] | ((uint32_t)l_lut[q1 >> 24] << 16); \
                    uint32_t w4 = (uint32_t)l_lut[q2 & 0xFFu] | ((uint32_t)l_lut[(q2 >> 8) & 0xFFu] << 16); \
                    uint32_t w5 = (uint32_t)l_lut[(q2 >> 16) & 0xFFu] | ((uint32_t)l_lut[q2 >> 24] << 16); \
                    uint32_t w6 = (uint32_t)l_lut[q3 & 0xFFu] | ((uint32_t)l_lut[(q3 >> 8) & 0xFFu] << 16); \
                    uint32_t w7 = (uint32_t)l_lut[(q3 >> 16) & 0xFFu] | ((uint32_t)l_lut[q3 >> 24] << 16); \
                    for (uint32_t t = 0; t < bn; t++) { \
                        int32_t d0 = dot_mxfp4_32_q8(w0,w1,w2,w3,w4,w5,w6,w7, l_xq[t][0][lane], l_xq[t][1][lane]); \
                        (ACC)[t] += (float)d0 * (sc0 * l_xs[t][lane]); \
                    } \
                    q0 = bp->qs[4]; q1 = bp->qs[5]; q2 = bp->qs[6]; q3 = bp->qs[7]; \
                    w0 = (uint32_t)l_lut[q0 & 0xFFu] | ((uint32_t)l_lut[(q0 >> 8) & 0xFFu] << 16); \
                    w1 = (uint32_t)l_lut[(q0 >> 16) & 0xFFu] | ((uint32_t)l_lut[q0 >> 24] << 16); \
                    w2 = (uint32_t)l_lut[q1 & 0xFFu] | ((uint32_t)l_lut[(q1 >> 8) & 0xFFu] << 16); \
                    w3 = (uint32_t)l_lut[(q1 >> 16) & 0xFFu] | ((uint32_t)l_lut[q1 >> 24] << 16); \
                    w4 = (uint32_t)l_lut[q2 & 0xFFu] | ((uint32_t)l_lut[(q2 >> 8) & 0xFFu] << 16); \
                    w5 = (uint32_t)l_lut[(q2 >> 16) & 0xFFu] | ((uint32_t)l_lut[q2 >> 24] << 16); \
                    w6 = (uint32_t)l_lut[q3 & 0xFFu] | ((uint32_t)l_lut[(q3 >> 8) & 0xFFu] << 16); \
                    w7 = (uint32_t)l_lut[(q3 >> 16) & 0xFFu] | ((uint32_t)l_lut[q3 >> 24] << 16); \
                    for (uint32_t t = 0; t < bn; t++) { \
                        int32_t d1 = dot_mxfp4_32_q8(w0,w1,w2,w3,w4,w5,w6,w7, l_xq[t][2][lane], l_xq[t][3][lane]); \
                        (ACC)[t] += (float)d1 * (sc1 * l_xs[t][lane]); \
                    } \
                } \
            } while (0)
            DO_ROW(r0, acc0);
            DO_ROW(r1, acc1);
            #undef DO_ROW

            if (g0 + 32u < ng) wg_barrier();
        }

        if (r0 < N) {
            for (uint32_t t = 0; t < bn; t++) {
                float s = wave32_sum(acc0[t]);
                if (lane == 0u) {
                    uint64_t idx = (uint64_t)(b0 + t) * N + r0;
                    if (add_mode) Y[idx] += s; else Y[idx] = s;
                }
            }
        }
        if (r1 < N) {
            for (uint32_t t = 0; t < bn; t++) {
                float s = wave32_sum(acc1[t]);
                if (lane == 0u) {
                    uint64_t idx = (uint64_t)(b0 + t) * N + r1;
                    if (add_mode) Y[idx] += s; else Y[idx] = s;
                }
            }
        }
        if (b0 + 8u < B) wg_barrier();
    }
}

/* Fused DFlash2 FFN Gate + Up + SiLU -> DIRECT act_q8_64 output (64 rows/WG = 96 WGs, 21 KB LDS, prv=0B)
 *   Grid: ((N / 64) * 256, 1, 1), WG: (256, 1, 1) -> K = 2048 fixed */
__kernel void dflash2_ffn_gu_silu_mxfp4_q8(
    __global const blk_mxfp4_64 *W_gate,
    __global const blk_mxfp4_64 *W_up,
    __global const act_q8_64    *X_q8,
    __global act_q8_64          *out_q8, /* [B, N / 64] */
    uint32_t N,
    uint32_t B)
{
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    uint32_t grp  = wg_x(); /* 0 .. N/64 - 1 */
    uint32_t n_grps = N >> 6;

    __local uint32_t l_lut[256];
    __local float    l_xs[8][32];
    __local uint4_t  l_xq[8][4][32];
    __local float    l_out[8][64];

    l_lut[lid] = (uint32_t)(mxfp4_nib_s8(lid & 0xFu) | (mxfp4_nib_s8(lid >> 4) << 8));

    for (uint32_t b0 = 0; b0 < B; b0 += 8u) {
        uint32_t bn = (B - b0 < 8u) ? (B - b0) : 8u;
        if (wave < bn) {
            const __global act_q8_64 *ag = X_q8 + (uint64_t)(b0 + wave) * 32u + lane;
            l_xs[wave][lane]    = ag->scale;
            l_xq[wave][0][lane] = *((const __global uint4_t *)&ag->qs[0]);
            l_xq[wave][1][lane] = *((const __global uint4_t *)&ag->qs[4]);
            l_xq[wave][2][lane] = *((const __global uint4_t *)&ag->qs[8]);
            l_xq[wave][3][lane] = *((const __global uint4_t *)&ag->qs[12]);
        }
        wg_barrier();

        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 8u; r++) {
            uint32_t row = grp * 64u + r * 8u + wave;
            float ag_t[8] = { 0,0,0,0,0,0,0,0 };
            float au_t[8] = { 0,0,0,0,0,0,0,0 };

            #define DO_MAT(WPTR, ACC) do { \
                const __global blk_mxfp4_64 *bp = (WPTR) + (uint64_t)row * 32u + lane; \
                uint32_t e01 = bp->e01; \
                float sc0 = e8m0_to_f32_half(e01 & 0xFFu); \
                float sc1 = e8m0_to_f32_half((e01 >> 8) & 0xFFu); \
                uint32_t q0 = bp->qs[0], q1 = bp->qs[1], q2 = bp->qs[2], q3 = bp->qs[3]; \
                uint32_t w0 = (uint32_t)l_lut[q0 & 0xFFu] | ((uint32_t)l_lut[(q0 >> 8) & 0xFFu] << 16); \
                uint32_t w1 = (uint32_t)l_lut[(q0 >> 16) & 0xFFu] | ((uint32_t)l_lut[q0 >> 24] << 16); \
                uint32_t w2 = (uint32_t)l_lut[q1 & 0xFFu] | ((uint32_t)l_lut[(q1 >> 8) & 0xFFu] << 16); \
                uint32_t w3 = (uint32_t)l_lut[(q1 >> 16) & 0xFFu] | ((uint32_t)l_lut[q1 >> 24] << 16); \
                uint32_t w4 = (uint32_t)l_lut[q2 & 0xFFu] | ((uint32_t)l_lut[(q2 >> 8) & 0xFFu] << 16); \
                uint32_t w5 = (uint32_t)l_lut[(q2 >> 16) & 0xFFu] | ((uint32_t)l_lut[q2 >> 24] << 16); \
                uint32_t w6 = (uint32_t)l_lut[q3 & 0xFFu] | ((uint32_t)l_lut[(q3 >> 8) & 0xFFu] << 16); \
                uint32_t w7 = (uint32_t)l_lut[(q3 >> 16) & 0xFFu] | ((uint32_t)l_lut[q3 >> 24] << 16); \
                for (uint32_t t = 0; t < bn; t++) { \
                    int32_t d0 = dot_mxfp4_32_q8(w0,w1,w2,w3,w4,w5,w6,w7, l_xq[t][0][lane], l_xq[t][1][lane]); \
                    (ACC)[t] = (float)d0 * (sc0 * l_xs[t][lane]); \
                } \
                q0 = bp->qs[4]; q1 = bp->qs[5]; q2 = bp->qs[6]; q3 = bp->qs[7]; \
                w0 = (uint32_t)l_lut[q0 & 0xFFu] | ((uint32_t)l_lut[(q0 >> 8) & 0xFFu] << 16); \
                w1 = (uint32_t)l_lut[(q0 >> 16) & 0xFFu] | ((uint32_t)l_lut[q0 >> 24] << 16); \
                w2 = (uint32_t)l_lut[q1 & 0xFFu] | ((uint32_t)l_lut[(q1 >> 8) & 0xFFu] << 16); \
                w3 = (uint32_t)l_lut[(q1 >> 16) & 0xFFu] | ((uint32_t)l_lut[q1 >> 24] << 16); \
                w4 = (uint32_t)l_lut[q2 & 0xFFu] | ((uint32_t)l_lut[(q2 >> 8) & 0xFFu] << 16); \
                w5 = (uint32_t)l_lut[(q2 >> 16) & 0xFFu] | ((uint32_t)l_lut[q2 >> 24] << 16); \
                w6 = (uint32_t)l_lut[q3 & 0xFFu] | ((uint32_t)l_lut[(q3 >> 8) & 0xFFu] << 16); \
                w7 = (uint32_t)l_lut[(q3 >> 16) & 0xFFu] | ((uint32_t)l_lut[q3 >> 24] << 16); \
                for (uint32_t t = 0; t < bn; t++) { \
                    int32_t d1 = dot_mxfp4_32_q8(w0,w1,w2,w3,w4,w5,w6,w7, l_xq[t][2][lane], l_xq[t][3][lane]); \
                    (ACC)[t] += (float)d1 * (sc1 * l_xs[t][lane]); \
                } \
            } while (0)
            DO_MAT(W_gate, ag_t);
            DO_MAT(W_up,   au_t);
            #undef DO_MAT

            for (uint32_t t = 0; t < bn; t++) {
                float sg = wave32_sum(ag_t[t]);
                float su = wave32_sum(au_t[t]);
                if (lane == 0u) l_out[t][r * 8u + wave] = fast_silu(sg) * su;
            }
        }
        wg_barrier();
        if (wave < bn) {
            quant_l64_to_act_q8(l_out[wave], out_q8 + (uint64_t)(b0 + wave) * n_grps + grp, lane);
        }
        if (b0 + 8u < B) wg_barrier();
    }
}

/* FUSED DFlash2 Conv2 (side=1) + Residual Add + NEXT RMSNorm + Q8 Quant
 *   Grid: (B * 256, 1, 1), WG: (256, 1, 1) -> avoids 10 launches + 10 GPU barriers per draft step
 *   If skip_t0 != 0: writes norm_out/norm_q8 for t >= 1 at index (t - 1) (for final output_norm on draft positions 1..n_draft) */
__kernel void dflash2_conv2_res_rms_q8(
    __global const float *hidden,   /* [B, 2048] */
    __global const float *dynamic,  /* [B, 512] */
    __global const float *base,     /* [2, 2, 2048] */
    __global const float *res_in,   /* [B, 2048] */
    __global const float *norm_w,   /* [2048] */
    __global float       *res_out,  /* [B, 2048] (updated hidden state, NULL if not needed) */
    __global float       *norm_out, /* [B_out, 2048] */
    __global act_q8_64   *norm_q8,  /* [B_out, 32] */
    uint32_t B,
    uint32_t skip_t0,
    float    eps)
{
    uint32_t t    = wg_x();
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    if (t >= B) return;

    uint32_t dbase = (t * 2u + 1u) * 256u;
    const __global float *ht = hidden + (uint64_t)t * 2048u;
    const __global float *hp = (t > 0u) ? (hidden + (uint64_t)(t - 1u) * 2048u) : ht;
    const __global float *ri = res_in + (uint64_t)t * 2048u;
    __global float       *ro = (res_out != 0) ? (res_out + (uint64_t)t * 2048u) : 0;

    float v0[4], v1[4];
    float ss = 0.0f;
    #pragma unroll
    for (uint32_t k = 0; k < 4u; k++) {
        uint32_t g  = wave * 4u + k;
        uint32_t c0 = (g << 6) + lane;
        uint32_t c1 = c0 + 32u;
        uint32_t g0 = c0 >> 4, g1 = c1 >> 4;
        float w0a = dynamic[dbase + g0] + base[4096u + c0];
        float w1a = dynamic[dbase + 128u + g0] + base[6144u + c0];
        float a   = w0a * ht[c0] + ri[c0];
        if (t > 0u) a += w1a * hp[c0];
        float w0b = dynamic[dbase + g1] + base[4096u + c1];
        float w1b = dynamic[dbase + 128u + g1] + base[6144u + c1];
        float b   = w0b * ht[c1] + ri[c1];
        if (t > 0u) b += w1b * hp[c1];
        if (ro != 0) { ro[c0] = a; ro[c1] = b; }
        v0[k] = a; v1[k] = b;
        ss += a * a + b * b;
    }
    if (skip_t0 != 0u && t == 0u) return;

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

    uint32_t ot = (skip_t0 != 0u) ? (t - 1u) : t;
    __global float     *yr = norm_out + (uint64_t)ot * 2048u;
    __global act_q8_64 *yq = norm_q8  + (uint64_t)ot * 32u;
    #pragma unroll
    for (uint32_t k = 0; k < 4u; k++) {
        uint32_t g  = wave * 4u + k;
        uint32_t c0 = (g << 6) + lane;
        uint32_t c1 = c0 + 32u;
        float n0 = v0[k] * inv * norm_w[c0];
        float n1 = v1[k] * inv * norm_w[c1];
        yr[c0] = n0; yr[c1] = n1;
        quant_r2_to_act_q8(n0, n1, yq + g, lane);
    }
}

/* Fused DFlash2 Conv2 (side=0) -> DIRECT act_q8_64 output (32 groups x B, WG=32 = 1 wave/group, prv=0B) */
__kernel void dflash2_conv2_q8(
    __global const float *hidden,   /* [B, 2048] */
    __global const float *dynamic,  /* [B, 512] */
    __global const float *base,     /* [2, 2, 2048] */
    __global act_q8_64   *out_q8,   /* [B, 32] */
    uint32_t B)
{
    uint32_t grp  = wg_x(); /* 0..31 -> 64 channels */
    uint32_t t    = wg_y(); /* 0..B-1 */
    uint32_t lane = lid_x(); /* 0..31 -> 2 channels: lane, lane+32 */
    if (grp >= 32u || t >= B) return;

    uint32_t c0 = grp * 64u + lane;
    uint32_t c1 = c0 + 32u;
    uint32_t g0 = c0 >> 4, g1 = c1 >> 4;
    uint32_t dbase = (t * 2u) * 256u;

    float w0a = dynamic[dbase + g0] + base[c0];
    float w1a = dynamic[dbase + 128u + g0] + base[2048u + c0];
    float v0 = w0a * hidden[(uint64_t)t * 2048u + c0];
    if (t > 0u) v0 += w1a * hidden[(uint64_t)(t - 1u) * 2048u + c0];

    float w0b = dynamic[dbase + g1] + base[c1];
    float w1b = dynamic[dbase + 128u + g1] + base[2048u + c1];
    float v1 = w0b * hidden[(uint64_t)t * 2048u + c1];
    if (t > 0u) v1 += w1b * hidden[(uint64_t)(t - 1u) * 2048u + c1];

    quant_r2_to_act_q8(v0, v1, out_q8 + (uint64_t)t * 32u + grp, lane);
}

/* Fused DFlash2 SWA Attention -> DIRECT act_q8_64 output (Grid: (16 * 128, B, 1), WG: (128, 1, 1), prv=0B) */
__kernel void dflash2_swa_attn_q8(
    __global const float    *Q,
    __global const uint16_t *ring_k,
    __global const uint16_t *ring_v,
    __global const uint16_t *blk_k,
    __global const uint16_t *blk_v,
    __global act_q8_64      *O_q8,   /* [B, 32] (2 groups per head) */
    uint32_t pos0,
    uint32_t ctx_len,
    uint32_t B)
{
    uint32_t h    = wg_x();
    uint32_t h_kv = h >> 3;
    uint32_t t    = wg_y();
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    if (h >= 16u || t >= B) return;

    const float scale = 0.08838834764831845f;
    const __global float *qt = Q + ((uint64_t)t * 16u + h) * 128u + lane * 4u;
    float q0 = qt[0], q1 = qt[1], q2 = qt[2], q3 = qt[3];

    uint32_t qpos  = pos0 + t;
    uint32_t p_beg = (qpos >= 2047u) ? (qpos - 2047u) : 0u;
    uint32_t p_min = (pos0 > ctx_len) ? (pos0 - ctx_len) : 0u;
    if (p_beg < p_min) p_beg = p_min;
    uint32_t n_ctx = (pos0 > p_beg) ? (pos0 - p_beg) : 0u;
    uint32_t n_tot = n_ctx + t + 1u;

    float m = -1e30f, l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    #pragma clang loop unroll(disable)
    for (uint32_t ki = wave; ki < n_tot; ki += 4u) {
        const __global uint16_t *kp;
        const __global uint16_t *vp;
        if (ki < n_ctx) {
            uint32_t slot = (p_beg + ki) & 2047u;
            uint64_t off  = ((uint64_t)slot * 2u + h_kv) * 128u + lane * 4u;
            kp = ring_k + off; vp = ring_v + off;
        } else {
            uint32_t j   = ki - n_ctx;
            uint64_t off = ((uint64_t)j * 2u + h_kv) * 128u + lane * 4u;
            kp = blk_k + off; vp = blk_v + off;
        }
        float dot = q0 * f16_to_f32(kp[0]) + q1 * f16_to_f32(kp[1])
                  + q2 * f16_to_f32(kp[2]) + q3 * f16_to_f32(kp[3]);
        float sc = wave32_sum(dot) * scale;
        float mn = (sc > m) ? sc : m;
        float alpha = (l > 0.0f) ? fast_expf(m - mn) : 0.0f;
        float w     = fast_expf(sc - mn);
        o0 = o0 * alpha + w * f16_to_f32(vp[0]);
        o1 = o1 * alpha + w * f16_to_f32(vp[1]);
        o2 = o2 * alpha + w * f16_to_f32(vp[2]);
        o3 = o3 * alpha + w * f16_to_f32(vp[3]);
        l  = l * alpha + w;
        m  = mn;
    }

    __local float l_m[4];
    __local float l_l[4];
    __local float l_o[4][128];
    if (lane == 0u) { l_m[wave] = m; l_l[wave] = l; }
    l_o[wave][lane * 4u + 0u] = o0;
    l_o[wave][lane * 4u + 1u] = o1;
    l_o[wave][lane * 4u + 2u] = o2;
    l_o[wave][lane * 4u + 3u] = o3;
    wg_barrier();

    /* Waves 0 & 1 reduce and quantize half 0 (0..63) and half 1 (64..127) directly to act_q8_64 */
    if (wave < 2u) {
        float gm = l_m[0];
        if (l_m[1] > gm) gm = l_m[1];
        if (l_m[2] > gm) gm = l_m[2];
        if (l_m[3] > gm) gm = l_m[3];
        float a0 = (l_l[0] > 0.0f) ? fast_expf(l_m[0] - gm) : 0.0f;
        float a1 = (l_l[1] > 0.0f) ? fast_expf(l_m[1] - gm) : 0.0f;
        float a2 = (l_l[2] > 0.0f) ? fast_expf(l_m[2] - gm) : 0.0f;
        float a3 = (l_l[3] > 0.0f) ? fast_expf(l_m[3] - gm) : 0.0f;
        float gl = l_l[0] * a0 + l_l[1] * a1 + l_l[2] * a2 + l_l[3] * a3;
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        uint32_t d0 = wave * 64u + lane;
        uint32_t d1 = d0 + 32u;
        float v0 = (l_o[0][d0] * a0 + l_o[1][d0] * a1 + l_o[2][d0] * a2 + l_o[3][d0] * a3) * inv_l;
        float v1 = (l_o[0][d1] * a0 + l_o[1][d1] * a1 + l_o[2][d1] * a2 + l_o[3][d1] * a3) * inv_l;
        quant_r2_to_act_q8(v0, v1, O_q8 + (uint64_t)t * 32u + (h * 2u + wave), lane);
    }
}

__kernel void dflash2_swa_attn_splitk(
    __global const float    *Q,       /* [B, 16, 128] FP32 */
    __global const uint16_t *ring_k,  /* [2048, 2, 128] FP16 */
    __global const uint16_t *ring_v,  /* [2048, 2, 128] FP16 */
    __global const uint16_t *blk_k,   /* [B, 2, 128] FP16 */
    __global const uint16_t *blk_v,   /* [B, 2, 128] FP16 */
    __global float          *part_o,  /* [B, 16, n_splits, 128] FP32 */
    __global float2_t       *part_ml, /* [B, 16, n_splits] (m, l) */
    uint32_t pos0,
    uint32_t ctx_len,
    uint32_t B,
    uint32_t n_splits)
{
    uint32_t sp   = wg_x();
    uint32_t h_kv = wg_y();
    uint32_t tb   = wg_z() * 8u;
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;   /* 0..7 -> all 8 query heads sharing h_kv */
    uint32_t lane = lid & 31u;  /* 0..31 -> 4 dims [lane*4 .. lane*4+3] */
    if (sp >= n_splits || h_kv >= 2u || tb >= B) return;

    uint32_t h  = h_kv * 8u + wave;
    uint32_t t0 = tb, t1 = tb + 1u, t2 = tb + 2u, t3 = tb + 3u;
    uint32_t t4 = tb + 4u, t5 = tb + 5u, t6 = tb + 6u, t7 = tb + 7u;
    bool v0 = (t0 < B), v1 = (t1 < B), v2 = (t2 < B), v3 = (t3 < B);
    bool v4 = (t4 < B), v5 = (t5 < B), v6 = (t6 < B), v7 = (t7 < B);

    uint32_t p_min  = (pos0 > ctx_len) ? (pos0 - ctx_len) : 0u;
    uint32_t p_beg0 = (pos0 >= 2047u) ? (pos0 - 2047u) : 0u;
    if (p_beg0 < p_min) p_beg0 = p_min;
    uint32_t n_ring = (pos0 > p_beg0) ? (pos0 - p_beg0) : 0u;

    uint32_t chunk = (n_ring > 0u) ? (((n_ring + n_splits - 1u) / n_splits + 7u) & ~7u) : 0u;
    uint32_t k_beg = sp * chunk;
    uint32_t k_end = k_beg + chunk;
    if (k_end > n_ring) k_end = n_ring;
    bool do_blk = (sp == n_splits - 1u);

    if (k_beg >= n_ring && !do_blk) {
        if (lane == 0u) {
            if (v0) part_ml[((uint64_t)t0 * 16u + h) * n_splits + sp] = (float2_t)(-1e30f, 0.0f);
            if (v1) part_ml[((uint64_t)t1 * 16u + h) * n_splits + sp] = (float2_t)(-1e30f, 0.0f);
            if (v2) part_ml[((uint64_t)t2 * 16u + h) * n_splits + sp] = (float2_t)(-1e30f, 0.0f);
            if (v3) part_ml[((uint64_t)t3 * 16u + h) * n_splits + sp] = (float2_t)(-1e30f, 0.0f);
            if (v4) part_ml[((uint64_t)t4 * 16u + h) * n_splits + sp] = (float2_t)(-1e30f, 0.0f);
            if (v5) part_ml[((uint64_t)t5 * 16u + h) * n_splits + sp] = (float2_t)(-1e30f, 0.0f);
            if (v6) part_ml[((uint64_t)t6 * 16u + h) * n_splits + sp] = (float2_t)(-1e30f, 0.0f);
            if (v7) part_ml[((uint64_t)t7 * 16u + h) * n_splits + sp] = (float2_t)(-1e30f, 0.0f);
        }
        return;
    }

    /* Pack ALL B<=8 Q tokens into FP16x4 once -> reads ring_k/v ONCE instead of TWICE (-50% SWA KV traffic) */
    const float scale = 0.08838834764831845f; /* 1 / sqrt(128) */
    uint2_t q0 = (uint2_t)(0u, 0u), q1 = (uint2_t)(0u, 0u), q2 = (uint2_t)(0u, 0u), q3 = (uint2_t)(0u, 0u);
    uint2_t q4 = (uint2_t)(0u, 0u), q5 = (uint2_t)(0u, 0u), q6 = (uint2_t)(0u, 0u), q7 = (uint2_t)(0u, 0u);
    if (v0) q0 = pack_f4_to_f16x4(((const __global float4_t *)(Q + ((uint64_t)t0 * 16u + h) * 128u))[lane] * scale);
    if (v1) q1 = pack_f4_to_f16x4(((const __global float4_t *)(Q + ((uint64_t)t1 * 16u + h) * 128u))[lane] * scale);
    if (v2) q2 = pack_f4_to_f16x4(((const __global float4_t *)(Q + ((uint64_t)t2 * 16u + h) * 128u))[lane] * scale);
    if (v3) q3 = pack_f4_to_f16x4(((const __global float4_t *)(Q + ((uint64_t)t3 * 16u + h) * 128u))[lane] * scale);
    if (v4) q4 = pack_f4_to_f16x4(((const __global float4_t *)(Q + ((uint64_t)t4 * 16u + h) * 128u))[lane] * scale);
    if (v5) q5 = pack_f4_to_f16x4(((const __global float4_t *)(Q + ((uint64_t)t5 * 16u + h) * 128u))[lane] * scale);
    if (v6) q6 = pack_f4_to_f16x4(((const __global float4_t *)(Q + ((uint64_t)t6 * 16u + h) * 128u))[lane] * scale);
    if (v7) q7 = pack_f4_to_f16x4(((const __global float4_t *)(Q + ((uint64_t)t7 * 16u + h) * 128u))[lane] * scale);

    float4_t o0 = (float4_t)(0.0f), o1 = (float4_t)(0.0f), o2 = (float4_t)(0.0f), o3 = (float4_t)(0.0f);
    float4_t o4 = (float4_t)(0.0f), o5 = (float4_t)(0.0f), o6 = (float4_t)(0.0f), o7 = (float4_t)(0.0f);
    float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
    float m4 = -1e30f, m5 = -1e30f, m6 = -1e30f, m7 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f,   l2 = 0.0f,   l3 = 0.0f;
    float l4 = 0.0f,   l5 = 0.0f,   l6 = 0.0f,   l7 = 0.0f;

    uint32_t pb0 = ((pos0 + t0) >= 2047u) ? (pos0 + t0 - 2047u) : 0u; if (pb0 < p_min) pb0 = p_min;
    uint32_t pb1 = ((pos0 + t1) >= 2047u) ? (pos0 + t1 - 2047u) : 0u; if (pb1 < p_min) pb1 = p_min;
    uint32_t pb2 = ((pos0 + t2) >= 2047u) ? (pos0 + t2 - 2047u) : 0u; if (pb2 < p_min) pb2 = p_min;
    uint32_t pb3 = ((pos0 + t3) >= 2047u) ? (pos0 + t3 - 2047u) : 0u; if (pb3 < p_min) pb3 = p_min;
    uint32_t pb4 = ((pos0 + t4) >= 2047u) ? (pos0 + t4 - 2047u) : 0u; if (pb4 < p_min) pb4 = p_min;
    uint32_t pb5 = ((pos0 + t5) >= 2047u) ? (pos0 + t5 - 2047u) : 0u; if (pb5 < p_min) pb5 = p_min;
    uint32_t pb6 = ((pos0 + t6) >= 2047u) ? (pos0 + t6 - 2047u) : 0u; if (pb6 < p_min) pb6 = p_min;
    uint32_t pb7 = ((pos0 + t7) >= 2047u) ? (pos0 + t7 - 2047u) : 0u; if (pb7 < p_min) pb7 = p_min;

    __local uint2_t l_K[8][32];
    __local uint2_t l_V[8][32];

    /* Wave-uniform 1-expf online softmax + native v_dot2_f32_f16 */
    #define DF2_ATTN_STEP(VV, QQ, OO, MM, LL) do { \
        if (VV) { \
            float dot = fdot2_u32((QQ).x, kw.x, 0.0f); \
            dot = fdot2_u32((QQ).y, kw.y, dot); \
            float sc = wave32_sum(dot); \
            if (sc > (MM)) { \
                float al = ((LL) > 0.0f) ? fast_expf((MM) - sc) : 0.0f; \
                (OO) = (OO) * al + vf; \
                (LL) = (LL) * al + 1.0f; \
                (MM) = sc; \
            } else { \
                float ww = fast_expf(sc - (MM)); \
                (OO) += vf * ww; \
                (LL) += ww; \
            } \
        } \
    } while (0)

    #pragma clang loop unroll(disable)
    for (uint32_t b0 = k_beg; b0 < k_end; b0 += 8u) {
        uint32_t bn = (k_end - b0 < 8u) ? (k_end - b0) : 8u;
        if (wave < bn) {
            uint32_t slot = (p_beg0 + b0 + wave) & 2047u;
            uint64_t off  = ((uint64_t)slot * 2u + h_kv) * 32u + lane;
            l_K[wave][lane] = ((const __global uint2_t *)ring_k)[off];
            l_V[wave][lane] = ((const __global uint2_t *)ring_v)[off];
        }
        wg_barrier();
        #pragma clang loop unroll(disable)
        for (uint32_t k = 0; k < bn; k++) {
            uint32_t abs_p = p_beg0 + b0 + k;
            uint2_t kw = l_K[k][lane];
            uint2_t vw = l_V[k][lane];
            float4_t vf = (float4_t)(f16_to_f32(vw.x & 0xFFFFu), f16_to_f32(vw.x >> 16),
                                     f16_to_f32(vw.y & 0xFFFFu), f16_to_f32(vw.y >> 16));
            DF2_ATTN_STEP(v0 && abs_p >= pb0, q0, o0, m0, l0);
            DF2_ATTN_STEP(v1 && abs_p >= pb1, q1, o1, m1, l1);
            DF2_ATTN_STEP(v2 && abs_p >= pb2, q2, o2, m2, l2);
            DF2_ATTN_STEP(v3 && abs_p >= pb3, q3, o3, m3, l3);
            DF2_ATTN_STEP(v4 && abs_p >= pb4, q4, o4, m4, l4);
            DF2_ATTN_STEP(v5 && abs_p >= pb5, q5, o5, m5, l5);
            DF2_ATTN_STEP(v6 && abs_p >= pb6, q6, o6, m6, l6);
            DF2_ATTN_STEP(v7 && abs_p >= pb7, q7, o7, m7, l7);
        }
        if (b0 + 8u < k_end || do_blk) wg_barrier();
    }

    if (do_blk) {
        if (wave < B) {
            uint64_t off = ((uint64_t)wave * 2u + h_kv) * 32u + lane;
            l_K[wave][lane] = ((const __global uint2_t *)blk_k)[off];
            l_V[wave][lane] = ((const __global uint2_t *)blk_v)[off];
        }
        wg_barrier();
        #pragma clang loop unroll(disable)
        for (uint32_t j = 0; j < B; j++) {
            uint2_t kw = l_K[j][lane];
            uint2_t vw = l_V[j][lane];
            float4_t vf = (float4_t)(f16_to_f32(vw.x & 0xFFFFu), f16_to_f32(vw.x >> 16),
                                     f16_to_f32(vw.y & 0xFFFFu), f16_to_f32(vw.y >> 16));
            DF2_ATTN_STEP(v0 && j <= t0, q0, o0, m0, l0);
            DF2_ATTN_STEP(v1 && j <= t1, q1, o1, m1, l1);
            DF2_ATTN_STEP(v2 && j <= t2, q2, o2, m2, l2);
            DF2_ATTN_STEP(v3 && j <= t3, q3, o3, m3, l3);
            DF2_ATTN_STEP(v4 && j <= t4, q4, o4, m4, l4);
            DF2_ATTN_STEP(v5 && j <= t5, q5, o5, m5, l5);
            DF2_ATTN_STEP(v6 && j <= t6, q6, o6, m6, l6);
            DF2_ATTN_STEP(v7 && j <= t7, q7, o7, m7, l7);
        }
    }
    #undef DF2_ATTN_STEP

    #define DF2_STORE(VV, TT, OO, MM, LL) do { \
        if (VV) { \
            uint64_t sidx = ((uint64_t)(TT) * 16u + h) * n_splits + sp; \
            if (lane == 0u) part_ml[sidx] = (float2_t)((MM), (LL)); \
            if ((LL) > 0.0f) ((__global float4_t *)(part_o + sidx * 128u))[lane] = (OO); \
        } \
    } while (0)
    DF2_STORE(v0, t0, o0, m0, l0);
    DF2_STORE(v1, t1, o1, m1, l1);
    DF2_STORE(v2, t2, o2, m2, l2);
    DF2_STORE(v3, t3, o3, m3, l3);
    DF2_STORE(v4, t4, o4, m4, l4);
    DF2_STORE(v5, t5, o5, m5, l5);
    DF2_STORE(v6, t6, o6, m6, l6);
    DF2_STORE(v7, t7, o7, m7, l7);
    #undef DF2_STORE
}

/* Zero-LDS, zero-barrier DFlash2 Split-K reducer -> direct act_q8_64
 *   Grid: (16 * 64, B, 1), WG: (64, 1, 1) -> 2 waves handle halves 0..63 and 64..127 */
__kernel void dflash2_swa_attn_reduce_q8(
    __global const float    *part_o,
    __global const float2_t *part_ml,
    __global act_q8_64      *O_q8,
    uint32_t B,
    uint32_t n_splits)
{
    uint32_t h    = wg_x();
    uint32_t t    = wg_y();
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;  /* 0..1 */
    uint32_t lane = lid & 31u; /* 0..31 */
    if (h >= 16u || t >= B) return;

    uint64_t base = ((uint64_t)t * 16u + h) * n_splits;
    float gm = -1e30f;
    for (uint32_t sp = 0; sp < n_splits; sp++) {
        float2_t ml = part_ml[base + sp];
        if (ml.y > 0.0f && ml.x > gm) gm = ml.x;
    }
    uint32_t d0 = wave * 64u + lane;
    uint32_t d1 = d0 + 32u;
    float gl = 0.0f, v0 = 0.0f, v1 = 0.0f;
    for (uint32_t sp = 0; sp < n_splits; sp++) {
        float2_t ml = part_ml[base + sp];
        if (ml.y > 0.0f) {
            float a = fast_expf(ml.x - gm);
            gl += ml.y * a;
            const __global float *po = part_o + (base + sp) * 128u;
            v0 += po[d0] * a;
            v1 += po[d1] * a;
        }
    }
    float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    quant_r2_to_act_q8(v0 * inv_l, v1 * inv_l, O_q8 + (uint64_t)t * 32u + (h * 2u + wave), lane);
}
