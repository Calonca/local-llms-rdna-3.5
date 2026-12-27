/* Kernel helpers shared by all models: types, small helpers for RDNA 3.5 (gfx1150) with 32 lanes
 * per wave, and the 8-bit format of the inputs of a matrix. */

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

static inline float fast_rsqrtf(float x) {
    return 1.0f / __builtin_elementwise_sqrt(x);
}

static inline float fast_sigmoid(float x) {
    return 1.0f / (1.0f + fast_expf(-x));
}

static inline float fast_silu(float x) {
    return x / (1.0f + fast_expf(-x));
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

static inline float wave32_max(float v) {
    float t;
    t = DPP_F32(v, 0x0b1);  if (t > v) v = t;
    t = DPP_F32(v, 0x04e);  if (t > v) v = t;
    t = DPP_F32(v, 0x141);  if (t > v) v = t;
    t = DPP_F32(v, 0x140);  if (t > v) v = t;
    t = permlanex16_f32(v); if (t > v) v = t;
    return v;
}

/* 4 bits -> 4 bytes, each 0x01 or 0x00
 * Bit ranges [0..3], [7..10], [14..17], [21..24] never overlap for any 4-bit value 0..15 */
static inline uint32_t spread4_to_b01(uint32_t bits4) {
    return ((bits4 & 15u) * 0x00204081u) & 0x01010101u;
}

/* All IQ block sizes (50,56,66,74,82,98,110) and Q5_K (176) are even -> 2-byte aligned */
static inline uint16_t rd_u16(__global const uint8_t *p) {
    return *(const __global uint16_t *)p;
}
static inline uint32_t rd_u32(__global const uint8_t *p) {
    const __global uint16_t *q = (const __global uint16_t *)p;
    return (uint32_t)q[0] | ((uint32_t)q[1] << 16);
}

/* 64-float quantized activation group (72 bytes, 8-byte aligned) */
typedef struct {
    float    scale;
    float    sum_x;
    uint32_t qs[16]; /* 64 signed int8 quants */
} act_q8_64;

/* 256 weights with 1 bit each, 1 = positive. One 16-bit float scale per 64: their mean size. */
typedef struct {
    uint16_t d[4];
    uint32_t bits[8];
} blk_q1f;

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

/* Turn floats into the 8-bit format: x[B, K] -> out[B, K/64]
 * Grid: ((K / 64) * 32, B, 1), groups of 32: one wave per 64 values, so no local memory and no barrier */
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
