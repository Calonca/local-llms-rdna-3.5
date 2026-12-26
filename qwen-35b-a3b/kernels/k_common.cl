/* Common types, RDNA 3.5 (gfx1150) wave32/DPP/dot4 helpers, block layouts,
 * activation quantization, RMSNorm, PLE application, and MTP input prep. */


typedef unsigned long  uint64_t;
typedef long           int64_t;
typedef unsigned int   uint32_t;
typedef int            int32_t;
typedef unsigned short uint16_t;
typedef short          int16_t;
typedef unsigned char  uint8_t;
typedef signed char    int8_t;

typedef uint32_t uint2_t __attribute__((ext_vector_type(2)));
typedef uint32_t uint4_t __attribute__((ext_vector_type(4)));
typedef int32_t  int4_v  __attribute__((ext_vector_type(4)));
typedef int32_t  int8_v  __attribute__((ext_vector_type(8)));
typedef float    float2_t __attribute__((ext_vector_type(2)));
typedef float    float4_t __attribute__((ext_vector_type(4)));

#include "../../common/iq_tables.h"

/* ---------------- Low-level RDNA 3.5 gfx1150 helpers ---------------- */

static inline uint32_t wg_x(void)  { return __builtin_amdgcn_workgroup_id_x(); }
static inline uint32_t wg_y(void)  { return __builtin_amdgcn_workgroup_id_y(); }
static inline uint32_t wg_z(void)  { return __builtin_amdgcn_workgroup_id_z(); }
static inline uint32_t lid_x(void) { return __builtin_amdgcn_workitem_id_x(); }
static inline void wg_barrier(void) {
    __asm__ __volatile__("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

static inline float f16_to_f32(uint16_t h) {
    union { uint16_t u; half f; } v;
    v.u = h;
    return (float)v.f;
}

static inline uint16_t f32_to_f16(float x) {
    union { uint16_t u; half f; } v;
    v.f = (half)x;
    return v.u;
}

static inline float fast_expf(float x) {
    return __builtin_elementwise_exp2(x * 1.4426950408889634f);
}

static inline float fast_logf(float x) {
    return __builtin_elementwise_log2(x) * 0.6931471805599453f;
}

static inline float fast_sqrtf(float x) {
    return __builtin_elementwise_sqrt(x);
}

static inline float fast_rsqrtf(float x) {
    return 1.0f / __builtin_elementwise_sqrt(x);
}

static inline float fast_sigmoid(float x) {
    return 1.0f / (1.0f + fast_expf(-x));
}

static inline float fast_silu(float x) {
    return x / (1.0f + fast_expf(-x));
}

static inline float fast_softplus(float x) {
    return (x > 20.0f) ? x : fast_logf(1.0f + fast_expf(x));
}

static inline float fast_fabsf(float x) {
    return x < 0.0f ? -x : x;
}

static inline int32_t sdot4_ss(uint32_t a, uint32_t b, int32_t c) {
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
}

static inline int32_t sdot4_us(uint32_t a_u8, uint32_t b_s8, int32_t c) {
    return __builtin_amdgcn_sudot4(false, a_u8, true, b_s8, c, false);
}

#define DPP_F32(v, ctrl) ({ \
    union { float f; int i; } _u; _u.f = (v); \
    _u.i = __builtin_amdgcn_update_dpp(_u.i, _u.i, (ctrl), 0xf, 0xf, true); \
    _u.f; \
})

static inline float permlanex16_f32(float v) {
    union { float f; int i; } u; u.f = v;
    u.i = __builtin_amdgcn_permlanex16(u.i, u.i, 0, 0, false, false);
    return u.f;
}

static inline float wave32_sum(float v) {
    v += DPP_F32(v, 0x0b1); /* quad_perm:[1,0,3,2] (^1) */
    v += DPP_F32(v, 0x04e); /* quad_perm:[2,3,0,1] (^2) */
    v += DPP_F32(v, 0x141); /* row_half_mirror     (^4) */
    v += DPP_F32(v, 0x140); /* row_mirror          (^8) */
    v += permlanex16_f32(v); /* swap halves        (^16) */
    return v;
}

static inline float wave_sub_sum(float v, uint32_t width) {
    if (width >= 2u)  v += DPP_F32(v, 0x0b1);
    if (width >= 4u)  v += DPP_F32(v, 0x04e);
    if (width >= 8u)  v += DPP_F32(v, 0x141);
    if (width >= 16u) v += DPP_F32(v, 0x140);
    if (width >= 32u) v += permlanex16_f32(v);
    return v;
}

static inline float wave32_max(float v) {
    float t;
    t = DPP_F32(v, 0x0b1);  if (t > v) v = t;
    t = DPP_F32(v, 0x04e);  if (t > v) v = t;
    t = DPP_F32(v, 0x141);  if (t > v) v = t;
    t = DPP_F32(v, 0x140);  if (t > v) v = t;
    t = permlanex16_f32(v); if (t > v) v = t;
    return v;
}

static inline void wave32_argmax(float val, uint32_t idx, float *out_v, uint32_t *out_i) {
    uint32_t lane = lid_x() & 31u;
    #define WAMAX(m) do { \
        union { float f; int i; } uv; uv.f = val; \
        uv.i = __builtin_amdgcn_ds_bpermute((int)((lane ^ (m)) << 2), uv.i); \
        uint32_t oi = (uint32_t)__builtin_amdgcn_ds_bpermute((int)((lane ^ (m)) << 2), (int)idx); \
        if (uv.f > val || (uv.f == val && oi < idx)) { val = uv.f; idx = oi; } \
    } while(0)
    WAMAX(16u); WAMAX(8u); WAMAX(4u); WAMAX(2u); WAMAX(1u);
    #undef WAMAX
    *out_v = val; *out_i = idx;
}

/* ---------------- Block & Activation Structs ---------------- */

/* 64-float quantized activation group (72 bytes, 8-byte aligned) */
typedef struct {
    float    scale;
    float    sum_x;
    uint32_t qs[16]; /* 64 signed int8 quants */
} act_q8_64;

typedef struct {
    uint16_t d[8];
    uint32_t qs[64]; /* 256 signed int8 */
} blk_q8f;

typedef struct {
    uint16_t d[4];
    uint16_t m[4];
    uint32_t qs[32]; /* 256 nibbles, v_dot4 packed */
} blk_q4f;

typedef struct {
    uint16_t d[4];
    uint32_t bits[8];
} blk_q1f;

typedef struct {
    uint16_t d[4];
    uint16_t m[4];
    uint32_t qs[16];
} blk_q2f;

typedef struct {
    uint16_t d[4];
    uint16_t m[4];
    uint32_t ql[16];
    uint32_t qh[8];
} blk_q3f;

typedef struct {
    uint16_t d[4];
    uint32_t qs[16];
} blk_q2lm;

/* LUT-free bit-spread helper: expands 4 bits (b0..b3) into bytes 0..3 as 0x01 or 0x00
 * Bit ranges [0..3], [7..10], [14..17], [21..24] never overlap for any 4-bit value 0..15 */
static inline uint32_t spread4_to_b01(uint32_t bits4) {
    return ((bits4 & 15u) * 0x00204081u) & 0x01010101u;
}
static inline uint32_t spread4_to_b04(uint32_t bits4) {
    return ((bits4 & 15u) * 0x00810204u) & 0x04040404u;
}

/* All IQ block sizes (50,56,66,74,82,98,110) and Q5_K (176) are even -> 2-byte aligned */
static inline uint16_t rd_u16(__global const uint8_t *p) {
    return *(const __global uint16_t *)p;
}
static inline uint32_t rd_u32(__global const uint8_t *p) {
    const __global uint16_t *q = (const __global uint16_t *)p;
    return (uint32_t)q[0] | ((uint32_t)q[1] << 16);
}

/* Shared Wave32 helper: quantize 64 floats in LDS directly into one act_q8_64 block */
static inline void quant_l64_to_act_q8(__local const float *src64, __global act_q8_64 *dst, uint32_t lane) {
    float v0 = src64[lane];
    float v1 = src64[lane + 32u];
    float amax = fast_fabsf(v0);
    float a1   = fast_fabsf(v1);
    if (a1 > amax) amax = a1;
    amax = wave32_max(amax);
    float sum = wave32_sum(v0 + v1);
    float scale = amax * (1.0f / 127.0f);
    float inv   = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    int q0 = (int)(v0 * inv + (v0 >= 0.0f ? 0.5f : -0.5f));
    int q1 = (int)(v1 * inv + (v1 >= 0.0f ? 0.5f : -0.5f));
    if (q0 > 127) q0 = 127; else if (q0 < -127) q0 = -127;
    if (q1 > 127) q1 = 127; else if (q1 < -127) q1 = -127;
    if (lane == 0u) { dst->scale = scale; dst->sum_x = sum; }
    __global int8_t *qdst = (__global int8_t *)dst->qs;
    qdst[lane]       = (int8_t)q0;
    qdst[lane + 32u] = (int8_t)q1;
}


static inline void quant_r2_to_act_q8(float v0, float v1, __global act_q8_64 *dst, uint32_t lane) {
    float amax = fast_fabsf(v0);
    float a1   = fast_fabsf(v1);
    if (a1 > amax) amax = a1;
    amax = wave32_max(amax);
    float sum = wave32_sum(v0 + v1);
    float scale = amax * (1.0f / 127.0f);
    float inv   = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    int q0 = (int)(v0 * inv + (v0 >= 0.0f ? 0.5f : -0.5f));
    int q1 = (int)(v1 * inv + (v1 >= 0.0f ? 0.5f : -0.5f));
    if (q0 > 127) q0 = 127; else if (q0 < -127) q0 = -127;
    if (q1 > 127) q1 = 127; else if (q1 < -127) q1 = -127;
    if (lane == 0u) { dst->scale = scale; dst->sum_x = sum; }
    __global int8_t *qdst = (__global int8_t *)dst->qs;
    qdst[lane]       = (int8_t)q0;
    qdst[lane + 32u] = (int8_t)q1;
}

static inline void quant_r2_pair_to_act_q8(float v_even, float v_odd, __global act_q8_64 *dst, uint32_t lane) {
    float a = fast_fabsf(v_even), b = fast_fabsf(v_odd);
    float amax = wave32_max((b > a) ? b : a);
    float sum  = wave32_sum(v_even + v_odd);
    float scale = amax * (1.0f / 127.0f);
    float inv   = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    int q0 = (int)(v_even * inv + (v_even >= 0.0f ? 0.5f : -0.5f));
    int q1 = (int)(v_odd  * inv + (v_odd  >= 0.0f ? 0.5f : -0.5f));
    if (q0 > 127) q0 = 127; else if (q0 < -127) q0 = -127;
    if (q1 > 127) q1 = 127; else if (q1 < -127) q1 = -127;
    if (lane == 0u) { dst->scale = scale; dst->sum_x = sum; }
    __global uint16_t *q16 = (__global uint16_t *)dst->qs;
    q16[lane] = (uint16_t)((uint8_t)(int8_t)q0) | ((uint16_t)((uint8_t)(int8_t)q1) << 8);
}

typedef half half2_t __attribute__((ext_vector_type(2)));

static inline float fdot2_u32(uint32_t a, uint32_t b, float acc) {
    union { uint32_t u; half2_t h; } ua, ub;
    ua.u = a; ub.u = b;
    return __builtin_amdgcn_fdot2(ua.h, ub.h, acc, false);
}

static inline uint2_t pack_f4_to_f16x4(float4_t v) {
    uint2_t r;
    r.x = (uint32_t)f32_to_f16(v.x) | ((uint32_t)f32_to_f16(v.y) << 16);
    r.y = (uint32_t)f32_to_f16(v.z) | ((uint32_t)f32_to_f16(v.w) << 16);
    return r;
}

static inline uint32_t pack_s8_4(float a, float b, float c, float d) {
    int ia = (int)(a + (a >= 0.0f ? 0.5f : -0.5f));
    int ib = (int)(b + (b >= 0.0f ? 0.5f : -0.5f));
    int ic = (int)(c + (c >= 0.0f ? 0.5f : -0.5f));
    int id = (int)(d + (d >= 0.0f ? 0.5f : -0.5f));
    ia = (ia > 127) ? 127 : ((ia < -127) ? -127 : ia);
    ib = (ib > 127) ? 127 : ((ib < -127) ? -127 : ib);
    ic = (ic > 127) ? 127 : ((ic < -127) ? -127 : ic);
    id = (id > 127) ? 127 : ((id < -127) ? -127 : id);
    return ((uint32_t)(uint8_t)(int8_t)ia) |
           ((uint32_t)(uint8_t)(int8_t)ib << 8) |
           ((uint32_t)(uint8_t)(int8_t)ic << 16) |
           ((uint32_t)(uint8_t)(int8_t)id << 24);
}

static inline void quant_q32_lane8(float4_t qa, float4_t qb, uint2_t *q_i8_out, float *q_sc_out) {
    float am = fast_fabsf(qa.x);
    float t;
    t = fast_fabsf(qa.y); if (t > am) am = t;
    t = fast_fabsf(qa.z); if (t > am) am = t;
    t = fast_fabsf(qa.w); if (t > am) am = t;
    t = fast_fabsf(qb.x); if (t > am) am = t;
    t = fast_fabsf(qb.y); if (t > am) am = t;
    t = fast_fabsf(qb.z); if (t > am) am = t;
    t = fast_fabsf(qb.w); if (t > am) am = t;
    t = DPP_F32(am, 0x0b1); if (t > am) am = t;
    t = DPP_F32(am, 0x04e); if (t > am) am = t;
    float inv = (am > 1e-12f) ? (127.0f / am) : 0.0f;
    *q_sc_out = am * (1.0f / 127.0f);
    uint2_t q;
    q.x = pack_s8_4(qa.x * inv, qa.y * inv, qa.z * inv, qa.w * inv);
    q.y = pack_s8_4(qb.x * inv, qb.y * inv, qb.z * inv, qb.w * inv);
    *q_i8_out = q;
}

/* ============================================================================
 * 1. ACTIVATION QUANTIZATION: x[B, K] (F32) -> act_q8_64[B, K/64]
 *    Grid: (K/64, B), WG: (64, 1) (2 waves, or 32 threads x 2 elems -> 1 wave)
 *    Use WG=32 (1 wave32 per 64-element group -> no LDS or barriers)
 * ============================================================================ */
__kernel void quant_x_q8(
    __global const float *x,
    __global act_q8_64   *out,
    uint32_t K,
    uint32_t B)
{
    uint32_t g = wg_x();
    uint32_t b = wg_y();
    uint32_t lane = lid_x(); /* 0..31 */
    uint32_t n_groups = K >> 6;
    if (g >= n_groups || b >= B) return;

    const __global float *xp = x + (uint64_t)b * K + (g << 6);
    float v0 = xp[lane];
    float v1 = xp[lane + 32u];

    float amax = fast_fabsf(v0);
    float a1   = fast_fabsf(v1);
    if (a1 > amax) amax = a1;
    amax = wave32_max(amax);

    float sum = wave32_sum(v0 + v1);

    float scale = amax * (1.0f / 127.0f);
    float inv   = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;

    int q0 = (int)(v0 * inv + (v0 >= 0.0f ? 0.5f : -0.5f));
    int q1 = (int)(v1 * inv + (v1 >= 0.0f ? 0.5f : -0.5f));
    if (q0 > 127) q0 = 127; else if (q0 < -127) q0 = -127;
    if (q1 > 127) q1 = 127; else if (q1 < -127) q1 = -127;

    /* Pack 4 lanes into 1 uint32 via ds_bpermute */
    __global act_q8_64 *dst = out + (uint64_t)b * n_groups + g;
    if (lane == 0u) {
        dst->scale = scale;
        dst->sum_x = sum;
    }
    /* Write as int8 directly: coalesced 32-byte writes */
    __global int8_t *qdst = (__global int8_t *)dst->qs;
    qdst[lane]       = (int8_t)q0;
    qdst[lane + 32u] = (int8_t)q1;
}

/* ============================================================================
 * 4. FUSED RMS NORM (+ optional direct Q8 quantization)
 *    Normalizes rows of length `dim` with weight `w[dim]` (or `w[row_mod * dim]`
 *    when norm_stride > 0, e.g., grouped HC norm with [2048, 4] weight)
 *    Grid: (n_rows, 1, 1), WG: (256, 1, 1) -> 8 waves
 * ============================================================================ */
__kernel void rms_norm_f32(
    __global const float *x,
    __global const float *w,
    __global float       *y,
    uint32_t dim,
    uint32_t n_rows,
    uint32_t w_mod,  /* weight row = row % w_mod (1 for standard, 4 for HC [2048,4]) */
    float    eps)
{
    uint32_t row = wg_x();
    uint32_t lid = lid_x();
    if (row >= n_rows) return;

    const __global float *xr = x + (uint64_t)row * dim;
    const __global float *wr = w + (uint64_t)(row % w_mod) * dim;
    __global float *yr = y + (uint64_t)row * dim;

    float ss = 0.0f;
    for (uint32_t i = lid; i < dim; i += 256u) {
        float v = xr[i];
        ss += v * v;
    }
    ss = wave32_sum(ss);
    __local float smem[8];
    if ((lid & 31u) == 0u) smem[lid >> 5] = ss;
    wg_barrier();
    if (lid < 8u) {
        float s = smem[lid];
        s = wave_sub_sum(s, 8u);
        if (lid == 0u) smem[0] = fast_rsqrtf(s / (float)dim + eps);
    }
    wg_barrier();
    float inv = smem[0];
    for (uint32_t i = lid; i < dim; i += 256u) {
        yr[i] = xr[i] * inv * wr[i];
    }
}

/* FUSED RMS_NORM(dim=2048) + ACT_Q8_64 QUANT
 *   Grid: (n_rows, 1, 1), WG: (256, 1, 1) -> 8 waves, wave w handles 4 groups of 64
 *   Reads xr ONCE (keeps 8 floats/thread in VGPRs), writes BOTH FP32 y AND act_q8_64 y_q8
 *   Saves 80 kernel launches + 80 full-GPU barriers + 2x global memory reads of buf_xn
 */
__kernel void rms_norm_quant_q8(
    __global const float *x,
    __global const float *w,
    __global float       *y,
    __global act_q8_64   *y_q8,
    uint32_t n_rows,
    uint32_t w_mod,
    float    eps)
{
    uint32_t row  = wg_x();
    uint32_t lid  = lid_x();
    if (row >= n_rows) return;
    uint32_t wave = lid >> 5;   /* 0..7 */
    uint32_t lane = lid & 31u;  /* 0..31 */

    const __global float *xr = x + (uint64_t)row * 2048u;
    const __global float *wr = w + (uint64_t)(row % w_mod) * 2048u;
    __global float       *yr = y + (uint64_t)row * 2048u;
    __global act_q8_64   *yq = y_q8 + (uint64_t)row * 32u;

    float v0[4], v1[4];
    float ss = 0.0f;
    #pragma unroll
    for (uint32_t k = 0; k < 4u; k++) {
        uint32_t g = wave * 4u + k;
        uint32_t base = g << 6;
        float a = xr[base + lane];
        float b = xr[base + lane + 32u];
        v0[k] = a; v1[k] = b;
        ss += a * a + b * b;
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
        uint32_t base = g << 6;
        float n0 = v0[k] * inv * wr[base + lane];
        float n1 = v1[k] * inv * wr[base + lane + 32u];
        yr[base + lane]       = n0;
        yr[base + lane + 32u] = n1;

        float amax = fast_fabsf(n0);
        float a1   = fast_fabsf(n1);
        if (a1 > amax) amax = a1;
        amax = wave32_max(amax);
        float sum = wave32_sum(n0 + n1);
        float scale = amax * (1.0f / 127.0f);
        float qinv  = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        int q0 = (int)(n0 * qinv + (n0 >= 0.0f ? 0.5f : -0.5f));
        int q1 = (int)(n1 * qinv + (n1 >= 0.0f ? 0.5f : -0.5f));
        if (q0 > 127) q0 = 127; else if (q0 < -127) q0 = -127;
        if (q1 > 127) q1 = 127; else if (q1 < -127) q1 = -127;
        __global act_q8_64 *dst = yq + g;
        if (lane == 0u) { dst->scale = scale; dst->sum_x = sum; }
        __global int8_t *qdst = (__global int8_t *)dst->qs;
        qdst[lane]       = (int8_t)q0;
        qdst[lane + 32u] = (int8_t)q1;
    }
}

/* ============================================================================
 * 7. PLE (Per-Layer Embedding) at blk.1:
 *    ple_key[B, 8192] = W_ple_key @ ple_emb[B, 2048]
 *    ple_val[B, 2048] = W_ple_val @ ple_emb[B, 2048]
 *    Kernel computes grouped norm(key), grouped norm(hidden), per-stream dot ->
 *    signed sqrt -> sigmoid gate -> gated = value * gate -> grouped norm ->
 *    dilated causal depthwise conv1d (kern=4, dil=3, hist=9) -> silu -> residual add
 *    Grid: (4, 1) -> 1 WG per HC stream (c = 0..3), WG: (256, 1)
 * ============================================================================ */
__kernel void ple_apply_fused(
    __global const float *ple_key,       /* [B, 8192] */
    __global const float *ple_val,       /* [B, 2048] */
    __global const float *norm_key_w,    /* [4, 2048] */
    __global const float *norm_qry_w,    /* [4, 2048] */
    __global const float *norm_conv_w,   /* [4, 2048] */
    __global const float *conv_w,        /* [8192, 4] (ggml ne0=4, ne1=8192) */
    __global float       *ple_conv_st,   /* [9, 8192] committed hist (0=oldest .. 8=newest) */
    __global float       *ple_conv_pend, /* [16, 8192] pending from prev verify */
    __global float       *res_hc,        /* [B, 4, 2048] IN-PLACE UPDATED */
    uint32_t B,
    uint32_t n_rep,
    uint32_t commit_all,
    uint32_t rep_indices,
    uint32_t k_split,
    uint32_t branch_split,
    float    eps)
{
    uint32_t c   = wg_x(); /* 0..3 */
    uint32_t lid = lid_x(); /* 0..255 (each thread handles 8 channels: lid + k*256) */
    __local float l_red[8];

    /* Replay accepted pending conv inputs first */
    if (n_rep > 0u) {
        for (uint32_t k = 0; k < 8u; k++) {
            uint32_t i = lid + k * 256u;
            uint32_t ch = c * 2048u + i;
            float h[9];
            for (int m = 0; m < 9; m++) h[m] = ple_conv_st[(uint32_t)m * 8192u + ch];
            for (uint32_t r = 0; r < n_rep; r++) {
                uint32_t rs = (rep_indices != 0u) ? ((rep_indices >> (4u * r)) & 15u) : r;
                float x = ple_conv_pend[(uint64_t)rs * 8192u + ch];
                for (int m = 0; m < 8; m++) h[m] = h[m + 1];
                h[8] = x;
            }
            for (int m = 0; m < 9; m++) ple_conv_st[(uint32_t)m * 8192u + ch] = h[m];
        }
        wg_barrier();
    }

    for (uint32_t t = 0; t < B; t++) {
        const __global float *kr = ple_key + ((uint64_t)t * 4u + c) * 2048u;
        const __global float *vr = ple_val + (uint64_t)t * 2048u;
        __global float       *hr = res_hc  + ((uint64_t)t * 4u + c) * 2048u;

        /* 1. Compute RMS of key and query (hr) */
        float sk2 = 0.0f, sq2 = 0.0f;
        for (uint32_t i = lid; i < 2048u; i += 256u) {
            float kv = kr[i], qv = hr[i];
            sk2 += kv * kv;
            sq2 += qv * qv;
        }
        sk2 = wave32_sum(sk2);
        sq2 = wave32_sum(sq2);
        if ((lid & 31u) == 0u) l_red[lid >> 5] = sk2;
        wg_barrier();
        float inv_k = fast_rsqrtf((l_red[0]+l_red[1]+l_red[2]+l_red[3]+l_red[4]+l_red[5]+l_red[6]+l_red[7]) * (1.0f/2048.0f) + eps);
        wg_barrier();
        if ((lid & 31u) == 0u) l_red[lid >> 5] = sq2;
        wg_barrier();
        float inv_q = fast_rsqrtf((l_red[0]+l_red[1]+l_red[2]+l_red[3]+l_red[4]+l_red[5]+l_red[6]+l_red[7]) * (1.0f/2048.0f) + eps);

        /* 2. Dot product of normed key & query -> signed sqrt -> sigmoid gate */
        float dot = 0.0f;
        for (uint32_t i = lid; i < 2048u; i += 256u) {
            float kn = kr[i] * inv_k * norm_key_w[c * 2048u + i];
            float qn = hr[i] * inv_q * norm_qry_w[c * 2048u + i];
            dot += kn * qn;
        }
        dot = wave32_sum(dot);
        wg_barrier();
        if ((lid & 31u) == 0u) l_red[lid >> 5] = dot;
        wg_barrier();
        float s = (l_red[0]+l_red[1]+l_red[2]+l_red[3]+l_red[4]+l_red[5]+l_red[6]+l_red[7]) * 0.02209708691207961f; /* 1/sqrt(2048) */
        float abs_s = fast_fabsf(s);
        if (abs_s < 1e-6f) abs_s = 1e-6f;
        float sgn_s = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        float gate  = fast_sigmoid(sgn_s * fast_sqrtf(abs_s));

        /* 3. gated = value * gate, RMSNorm(gated) * norm_conv_w */
        float sg2 = 0.0f;
        for (uint32_t i = lid; i < 2048u; i += 256u) {
            float gv = vr[i] * gate;
            sg2 += gv * gv;
        }
        sg2 = wave32_sum(sg2);
        wg_barrier();
        if ((lid & 31u) == 0u) l_red[lid >> 5] = sg2;
        wg_barrier();
        float inv_g = fast_rsqrtf((l_red[0]+l_red[1]+l_red[2]+l_red[3]+l_red[4]+l_red[5]+l_red[6]+l_red[7]) * (1.0f/2048.0f) + eps);

        /* 4. Dilated depthwise causal conv1d (kern=4, dil=3 -> taps at t-9, t-6, t-3, t) */
        for (uint32_t i = lid; i < 2048u; i += 256u) {
            uint32_t ch = c * 2048u + i;
            float gv = vr[i] * gate;
            float xn = gv * inv_g * norm_conv_w[ch];

            /* Logical stream:
             *   main: [st[0..8], pend[0..t-1], xn] -> depth = t
             *   alt (t >= branch_split): [st[0..8], pend[0..k_split], pend[branch_split..t-1], xn] -> depth = k_split + 1 + (t - branch_split) */
            bool is_alt = (branch_split > 0u && t >= branch_split);
            int depth = is_alt ? (int)(k_split + 1u + (t - branch_split)) : (int)t;
            int idxs[3] = { depth, depth + 3, depth + 6 };
            float taps[3];
            #pragma unroll
            for (int m = 0; m < 3; m++) {
                int ix = idxs[m];
                if (ix < 9) {
                    taps[m] = ple_conv_st[(uint32_t)ix * 8192u + ch];
                } else {
                    int p = ix - 9;
                    if (is_alt && p > (int)k_split) p = (int)branch_split + (p - (int)(k_split + 1u));
                    taps[m] = ple_conv_pend[(uint64_t)p * 8192u + ch];
                }
            }
            float tap0 = taps[0], tap1 = taps[1], tap2 = taps[2];

            /* Save xn into ple_conv_pend[t] for subsequent t in this batch & next replay */
            if (commit_all || t < 16u) ple_conv_pend[(uint64_t)t * 8192u + ch] = xn;

            float cw0 = conv_w[ch * 4u + 0u];
            float cw1 = conv_w[ch * 4u + 1u];
            float cw2 = conv_w[ch * 4u + 2u];
            float cw3 = conv_w[ch * 4u + 3u];
            float y   = fast_silu(cw0 * tap0 + cw1 * tap1 + cw2 * tap2 + cw3 * xn);

            hr[i] = hr[i] + gv + y;
        }
        wg_barrier();
    }

    if (commit_all) {
        /* Shift ple_conv_st forward by B using ple_conv_pend (for prefill B<=16; if B>16 host runs chunks of 16) */
        for (uint32_t i = lid; i < 2048u; i += 256u) {
            uint32_t ch = c * 2048u + i;
            float nh[9];
            for (int m = 0; m < 9; m++) {
                int pos = (int)B + m; /* from combined [st[0..8], pend[0..B-1]] take last 9 */
                nh[m] = (pos < 9) ? ple_conv_st[(uint32_t)pos * 8192u + ch]
                                  : ple_conv_pend[(uint64_t)(pos - 9) * 8192u + ch];
            }
            for (int m = 0; m < 9; m++) ple_conv_st[(uint32_t)m * 8192u + ch] = nh[m];
        }
    }
}

/* ============================================================================
 * 10. MTP blk.40 INPUT PREP:
 *     enorm(tok_embd) [B, 2048] repeated x4, hnorm(h_trunk) [B, 8192] (single RMS over 8192)
 *     concat per stream: eh_in[B, 4, 4096] = [e_norm[2048] | h_norm_s[2048]]
 *     Grid: (B, 1), WG: (256, 1)
 * ============================================================================ */
__kernel void mtp_prep_eh(
    __global const float *tok_embd,  /* [B, 2048] */
    __global const float *h_trunk,   /* [B, 8192] */
    __global const float *enorm_w,   /* [2048] */
    __global const float *hnorm_w,   /* [8192] */
    __global float       *eh_out,    /* [B * 4, 4096] */
    uint32_t B,
    float    eps)
{
    uint32_t b   = wg_x();
    uint32_t lid = lid_x();
    if (b >= B) return;

    __local float l_red[8];
    const __global float *et = tok_embd + (uint64_t)b * 2048u;
    const __global float *ht = h_trunk  + (uint64_t)b * 8192u;

    /* RMS over 2048 for e */
    float se = 0.0f;
    for (uint32_t i = lid; i < 2048u; i += 256u) { float v = et[i]; se += v * v; }
    se = wave32_sum(se);
    if ((lid & 31u) == 0u) l_red[lid >> 5] = se;
    wg_barrier();
    float inv_e = fast_rsqrtf((l_red[0]+l_red[1]+l_red[2]+l_red[3]+l_red[4]+l_red[5]+l_red[6]+l_red[7]) * (1.0f/2048.0f) + eps);

    /* Single RMS over ALL 8192 for h */
    float sh = 0.0f;
    for (uint32_t i = lid; i < 8192u; i += 256u) { float v = ht[i]; sh += v * v; }
    sh = wave32_sum(sh);
    wg_barrier();
    if ((lid & 31u) == 0u) l_red[lid >> 5] = sh;
    wg_barrier();
    float inv_h = fast_rsqrtf((l_red[0]+l_red[1]+l_red[2]+l_red[3]+l_red[4]+l_red[5]+l_red[6]+l_red[7]) * (1.0f/8192.0f) + eps);

    for (uint32_t c = 0; c < 4u; c++) {
        __global float *dst = eh_out + ((uint64_t)b * 4u + c) * 4096u;
        for (uint32_t i = lid; i < 2048u; i += 256u) {
            dst[i]         = et[i] * inv_e * enorm_w[i];
            dst[2048u + i] = ht[c * 2048u + i] * inv_h * hnorm_w[c * 2048u + i];
        }
    }
}

/* FUSED MTP PREP EH -> DIRECT ACT_Q8_64 (eliminates buf_mtp_eh writes + disp_quant launch)
 *   Grid: (B, 1, 1), WG: (256, 1, 1) -> writes [B * 4, 64] act_q8_64 directly */
__kernel void mtp_prep_eh_q8(
    __global const float *tok_embd, /* [B, 2048] */
    __global const float *h_trunk,  /* [B, 8192] */
    __global const float *enorm_w,  /* [2048] */
    __global const float *hnorm_w,  /* [8192] */
    __global act_q8_64   *eh_q8,    /* [B * 4, 64] */
    uint32_t B,
    float    eps)
{
    uint32_t b    = wg_x();
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    if (b >= B) return;

    __local float l_red[8];
    const __global float *et = tok_embd + (uint64_t)b * 2048u;
    const __global float *ht = h_trunk  + (uint64_t)b * 8192u;

    float se = 0.0f;
    for (uint32_t i = lid; i < 2048u; i += 256u) { float v = et[i]; se += v * v; }
    se = wave32_sum(se);
    if (lane == 0u) l_red[wave] = se;
    wg_barrier();
    float inv_e = fast_rsqrtf((l_red[0]+l_red[1]+l_red[2]+l_red[3]+l_red[4]+l_red[5]+l_red[6]+l_red[7]) * (1.0f/2048.0f) + eps);

    float sh = 0.0f;
    for (uint32_t i = lid; i < 8192u; i += 256u) { float v = ht[i]; sh += v * v; }
    sh = wave32_sum(sh);
    wg_barrier();
    if (lane == 0u) l_red[wave] = sh;
    wg_barrier();
    float inv_h = fast_rsqrtf((l_red[0]+l_red[1]+l_red[2]+l_red[3]+l_red[4]+l_red[5]+l_red[6]+l_red[7]) * (1.0f/8192.0f) + eps);

    /* Groups 0..31: e_norm quantized ONCE and replicated to all 4 streams */
    for (uint32_t r = 0; r < 4u; r++) {
        uint32_t g = r * 8u + wave;
        uint32_t idx0 = g * 64u + lane, idx1 = idx0 + 32u;
        float v0 = et[idx0] * inv_e * enorm_w[idx0];
        float v1 = et[idx1] * inv_e * enorm_w[idx1];
        float amax = fast_fabsf(v0), a1 = fast_fabsf(v1);
        if (a1 > amax) amax = a1;
        amax = wave32_max(amax);
        float sum = wave32_sum(v0 + v1);
        float scale = amax * (1.0f / 127.0f);
        float inv   = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        int q0 = (int)(v0 * inv + (v0 >= 0.0f ? 0.5f : -0.5f));
        int q1 = (int)(v1 * inv + (v1 >= 0.0f ? 0.5f : -0.5f));
        if (q0 > 127) q0 = 127; else if (q0 < -127) q0 = -127;
        if (q1 > 127) q1 = 127; else if (q1 < -127) q1 = -127;
        #pragma unroll
        for (uint32_t c = 0; c < 4u; c++) {
            __global act_q8_64 *dst = eh_q8 + ((uint64_t)b * 4u + c) * 64u + g;
            if (lane == 0u) { dst->scale = scale; dst->sum_x = sum; }
            __global int8_t *qdst = (__global int8_t *)dst->qs;
            qdst[lane]       = (int8_t)q0;
            qdst[lane + 32u] = (int8_t)q1;
        }
    }
    /* Groups 32..63: h_norm[c] for each stream c = 0..3 */
    for (uint32_t c = 0; c < 4u; c++) {
        const __global float *hc = ht      + c * 2048u;
        const __global float *hw = hnorm_w + c * 2048u;
        __global act_q8_64 *base_dst = eh_q8 + ((uint64_t)b * 4u + c) * 64u + 32u;
        for (uint32_t r = 0; r < 4u; r++) {
            uint32_t g = r * 8u + wave;
            uint32_t idx0 = g * 64u + lane, idx1 = idx0 + 32u;
            quant_r2_to_act_q8(hc[idx0] * inv_h * hw[idx0], hc[idx1] * inv_h * hw[idx1], base_dst + g, lane);
        }
    }
}
