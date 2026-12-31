/* Expert kernels for prompts (64 or more tokens), for the IQ formats
 *
 * Compared with the kernels in k_moe_wmma_indirect.cl, which do the same calculation:
 *   - a block of 256 weights comes into registers with a few wide reads, and the table of the format is in
 *     local memory. The others read single bytes and look every group of weights up in graphics memory.
 *   - gate and up share the inputs, and so do 128 rows instead of 64.
 *   - the next inputs load while the products of the current ones run.
 *   - 16 tokens or fewer cost one product instead of two. */

/* The 32-bit words after the block's scale. The address is a multiple of 2 only, which the card allows. */
#define LOAD_BLOCK(D, P) do { \
    const __global uint8_t *p_ = (P) + 2u; \
    _Pragma("unroll") \
    for (uint32_t j_ = 0; j_ + 4u <= sizeof(D) / 4u; j_ += 4u) { \
        uint4_t v_ = *(const __global uint4_t *)(p_ + j_ * 4u); \
        (D)[j_] = v_.x; (D)[j_ + 1u] = v_.y; (D)[j_ + 2u] = v_.z; (D)[j_ + 3u] = v_.w; \
    } \
    if (sizeof(D) / 4u % 4u != 0u) { /* 2 or 3 words are left */ \
        uint32_t j_ = sizeof(D) / 16u * 4u; \
        uint2_t v_ = *(const __global uint2_t *)(p_ + j_ * 4u); \
        (D)[j_] = v_.x; (D)[j_ + 1u] = v_.y; \
        if (sizeof(D) / 4u % 4u == 3u) (D)[sizeof(D) / 4u - 1u] = *(const __global uint32_t *)(p_ + sizeof(D) - 4u); \
    } \
} while (0)

/* Where the scale of token t (0 to 31) is: the 8 tokens that a lane needs together are neighbours */
#define XS_AT(t) (((t) & 16u) | (((t) & 1u) << 3) | (((t) & 15u) >> 1))

/* 32 inputs of 16 tokens times 32 weights of 16 rows, 16 at a time because the scales can differ.
 * XQ: the inputs, [16 values][token]. XS: where the 8 scales are. */
#define MOE_ADD(ACC, XQ0, XQ1, W, E0, E1, XS) do { \
    int4_v X0 = __builtin_bit_cast(int4_v, XQ0), X1 = __builtin_bit_cast(int4_v, XQ1); \
    float4_t s0_ = ((const __local float4_t *)(XS))[0], s1_ = ((const __local float4_t *)(XS))[1]; \
    float s_[8] = { s0_.x, s0_.y, s0_.z, s0_.w, s1_.x, s1_.y, s1_.z, s1_.w }; \
    int8_v z_ = {0,0,0,0,0,0,0,0}; \
    int8_v p0_ = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, X0, 1, (int4_v)((int32_t)(W)[0], (int32_t)(W)[1], (int32_t)(W)[2], (int32_t)(W)[3]), z_, 0); \
    int8_v p1_ = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, X1, 1, (int4_v)((int32_t)(W)[4], (int32_t)(W)[5], (int32_t)(W)[6], (int32_t)(W)[7]), z_, 0); \
    _Pragma("unroll") \
    for (uint32_t i_ = 0; i_ < 8u; i_++) (ACC)[i_] += s_[i_] * ((E0) * (float)p0_[i_] + (E1) * (float)p1_[i_]); \
    /* The sums are done here. Otherwise the compiler keeps the products of many rounds. */ \
    __asm__ __volatile__("" : "+v"((ACC)[0]), "+v"((ACC)[1]), "+v"((ACC)[2]), "+v"((ACC)[3]), \
                              "+v"((ACC)[4]), "+v"((ACC)[5]), "+v"((ACC)[6]), "+v"((ACC)[7])); \
} while (0)

/* A word of a block, not touched before this place in the program */
static inline uint32_t word_of(const uint32_t *d, uint32_t i) { uint32_t v = d[i]; OPAQUE(v); return v; }
static inline uint32_t byte_of(uint32_t w, uint32_t i) { return (w >> (i * 8u)) & 255u; }

static inline __attribute__((always_inline))
void dec_iq2xs(const uint32_t *d, uint32_t ib, float ds, __local const uint2_t *grid, uint32_t w[8], float *e0, float *e1) {
    uint32_t sc = byte_of(word_of(d, 16u + (ib >> 2)), ib & 3u), qw[2];
    qw[0] = word_of(d, ib * 2u); qw[1] = word_of(d, ib * 2u + 1u);
    *e0 = ds * (0.125f + 0.25f * (float)(sc & 15u));
    *e1 = ds * (0.125f + 0.25f * (float)(sc >> 4));
    #pragma unroll
    for (uint32_t l = 0; l < 4u; l++) {
        uint32_t q = (qw[l >> 1] >> ((l & 1u) * 16u)) & 0xffffu;
        uint2_t  g = grid[q & 511u];
        uint32_t s = fast_ksign_iq2xs(q >> 9);
        w[2u * l] = apply_sgn4_s8(g.x, s & 15u); w[2u * l + 1u] = apply_sgn4_s8(g.y, s >> 4);
    }
}
static inline __attribute__((always_inline))
void dec_iq2s(const uint32_t *d, uint32_t ib, float ds, __local const uint2_t *grid, uint32_t w[8], float *e0, float *e1) {
    uint32_t qh = byte_of(word_of(d, 16u + (ib >> 2)), ib & 3u), sc = byte_of(word_of(d, 18u + (ib >> 2)), ib & 3u);
    uint32_t qs = word_of(d, ib), sg = word_of(d, 8u + ib);
    *e0 = ds * (0.125f + 0.25f * (float)(sc & 15u));
    *e1 = ds * (0.125f + 0.25f * (float)(sc >> 4));
    #pragma unroll
    for (uint32_t l = 0; l < 4u; l++) {
        uint2_t  g = grid[byte_of(qs, l) | ((qh << (8u - 2u * l)) & 0x300u)];
        uint32_t s = byte_of(sg, l);
        w[2u * l] = apply_sgn4_s8(g.x, s & 15u); w[2u * l + 1u] = apply_sgn4_s8(g.y, s >> 4);
    }
}
static inline __attribute__((always_inline))
void dec_iq2xxs(const uint32_t *d, uint32_t ib, float ds, __local const uint2_t *grid, uint32_t w[8], float *e0, float *e1) {
    uint32_t a0 = word_of(d, ib * 2u), a1 = word_of(d, ib * 2u + 1u);
    *e0 = *e1 = ds * (0.125f + 0.25f * (float)(a1 >> 28));
    #pragma unroll
    for (uint32_t l = 0; l < 4u; l++) {
        uint2_t  g = grid[byte_of(a0, l)];
        uint32_t s = fast_ksign_iq2xs((a1 >> (7u * l)) & 127u);
        w[2u * l] = apply_sgn4_s8(g.x, s & 15u); w[2u * l + 1u] = apply_sgn4_s8(g.y, s >> 4);
    }
}
static inline __attribute__((always_inline))
void dec_iq3xxs(const uint32_t *d, uint32_t ib, float ds, __local const uint32_t *grid, uint32_t w[8], float *e0, float *e1) {
    uint32_t aux = word_of(d, 16u + ib), qw[2];
    qw[0] = word_of(d, ib * 2u); qw[1] = word_of(d, ib * 2u + 1u);
    *e0 = *e1 = ds * (0.25f + 0.5f * (float)(aux >> 28));
    #pragma unroll
    for (uint32_t l = 0; l < 4u; l++) {
        uint32_t q = qw[l >> 1] >> ((l & 1u) * 16u);
        uint32_t s = fast_ksign_iq2xs((aux >> (7u * l)) & 127u);
        w[2u * l] = apply_sgn4_s8(grid[q & 255u], s & 15u); w[2u * l + 1u] = apply_sgn4_s8(grid[(q >> 8) & 255u], s >> 4);
    }
}
static inline __attribute__((always_inline))
void dec_iq3s(const uint32_t *d, uint32_t ib, float ds, __local const uint32_t *grid, uint32_t w[8], float *e0, float *e1) {
    uint32_t qh = byte_of(word_of(d, 16u + (ib >> 2)), ib & 3u), sg = word_of(d, 18u + ib), qw[2];
    qw[0] = word_of(d, ib * 2u); qw[1] = word_of(d, ib * 2u + 1u);
    *e0 = *e1 = ds * (float)(1u + 2u * ((word_of(d, 26u) >> (ib * 4u)) & 15u));
    #pragma unroll
    for (uint32_t l = 0; l < 4u; l++) {
        uint32_t q = qw[l >> 1] >> ((l & 1u) * 16u);
        uint32_t s = byte_of(sg, l);
        w[2u * l]      = apply_sgn4_s8(grid[(q & 255u) | ((qh << (8u - 2u * l)) & 256u)], s & 15u);
        w[2u * l + 1u] = apply_sgn4_s8(grid[((q >> 8) & 255u) | ((qh << (7u - 2u * l)) & 256u)], s >> 4);
    }
}

#define FMT(name) name##_iq2xs
#define BLK_BYTES 74u
#define BLK_WORDS 18u
#define GRID_T uint2_t
#define GRID_N 512u
#define GRID ((const __constant uint2_t *)iq2xs_grid)
#define MIN_WAVES 8
#define DECODE dec_iq2xs
#include "k_moe_prompt.inc"

#define FMT(name) name##_iq2s
#define BLK_BYTES 82u
#define BLK_WORDS 20u
#define GRID_T uint2_t
#define GRID_N 1024u
#define GRID ((const __constant uint2_t *)iq2s_grid)
#define MIN_WAVES 8
#define DECODE dec_iq2s
#include "k_moe_prompt.inc"

#define FMT(name) name##_iq2xxs
#define BLK_BYTES 66u
#define BLK_WORDS 16u
#define GRID_T uint2_t
#define GRID_N 256u
#define GRID ((const __constant uint2_t *)iq2xxs_grid)
#define MIN_WAVES 8
#define DECODE dec_iq2xxs
#include "k_moe_prompt.inc"

#define FMT(name) name##_iq3xxs
#define BLK_BYTES 98u
#define BLK_WORDS 24u
#define GRID_T uint32_t
#define GRID_N 256u
#define GRID iq3xxs_grid
#define MIN_WAVES 7
#define DECODE dec_iq3xxs
#include "k_moe_prompt.inc"

#define FMT(name) name##_iq3s
#define BLK_BYTES 110u
#define BLK_WORDS 27u
#define GRID_T uint32_t
#define GRID_N 512u
#define GRID iq3s_grid
#define MIN_WAVES 7
#define DECODE dec_iq3s
#include "k_moe_prompt.inc"

/* The sum of a token's 8 experts and the shared one, added to its 4 streams. With next_norm_w also the next
 * layer's first step: the normalized streams, as floats and as 8-bit values.
 * Grid: (B * 256), groups of 256: one token, so the experts' parts are read once and not once per stream. */
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void moe_sum_prompt(
    __global const half  *moe_part,    /* [B, 8, 2048] */
    __global const float *shexp_out,   /* [B, 2048] */
    __global const float *shexp_gate,  /* [B] */
    __global const float *inject,      /* [B, 4] */
    __global float       *res_hc,      /* [B, 4, 2048], changed in place */
    __global const float *next_norm_w, /* [4, 2048] or NULL */
    __global float       *xn_out,      /* [B, 4, 2048] */
    __global act_q8_64   *xq8_out,     /* [B, 4, 32] */
    uint32_t B,
    float    eps)
{
    uint32_t b = wg_x();
    if (b >= B) return;
    uint32_t lid = lid_x(), wave = __builtin_amdgcn_readfirstlane(lid >> 5), lane = lid & 31u;
    float    sg = shexp_gate[b];
    __local float l_ss[4][8];

    /* A thread has the columns col to col + 3 and col + 128 to col + 131 */
    uint32_t col = wave * 256u + lane * 4u;
    float4_t v[4][2];
    float4_t sum[2];
    #pragma unroll
    for (uint32_t k = 0; k < 2u; k++) {
        const __global half4_v *mp = (const __global half4_v *)(moe_part + (uint64_t)b * 16384u + col + k * 128u);
        half4_v p[8];
        #pragma unroll
        for (uint32_t s = 0; s < 8u; s++) p[s] = mp[s * 512u];
        sum[k] = *(const __global float4_t *)(shexp_out + (uint64_t)b * 2048u + col + k * 128u) * sg;
        #pragma unroll
        for (uint32_t s = 0; s < 8u; s++) sum[k] += (float4_t)((float)p[s][0], (float)p[s][1], (float)p[s][2], (float)p[s][3]);
    }
    #pragma unroll
    for (uint32_t c = 0; c < 4u; c++) {
        float g = 2.0f * fast_sigmoid(inject[(uint64_t)b * 4u + c]), ss = 0.0f;
        #pragma unroll
        for (uint32_t k = 0; k < 2u; k++) {
            __global float4_t *rh = (__global float4_t *)(res_hc + ((uint64_t)b * 4u + c) * 2048u + col + k * 128u);
            v[c][k] = *rh + sum[k] * g;
            *rh = v[c][k];
            ss += v[c][k].x * v[c][k].x + v[c][k].y * v[c][k].y + v[c][k].z * v[c][k].z + v[c][k].w * v[c][k].w;
        }
        ss = wave32_sum(ss);
        if (lane == 0u) l_ss[c][wave] = ss;
    }
    if (next_norm_w == 0) return;
    wg_barrier();
    #pragma unroll
    for (uint32_t c = 0; c < 4u; c++) {
        float ss = 0.0f;
        #pragma unroll
        for (uint32_t w = 0; w < 8u; w++) ss += l_ss[c][w];
        float inv = fast_rsqrtf(ss * (1.0f / 2048.0f) + eps);
        #pragma unroll
        for (uint32_t k = 0; k < 2u; k++) {
            float4_t x = v[c][k] * inv * *(const __global float4_t *)(next_norm_w + c * 2048u + col + k * 128u);
            uint64_t row = (uint64_t)b * 4u + c;
            *(__global float4_t *)(xn_out + row * 2048u + col + k * 128u) = x;
            /* 64 columns are 16 threads */
            float m = __builtin_elementwise_max(__builtin_elementwise_max(fast_fabsf(x.x), fast_fabsf(x.y)),
                                                __builtin_elementwise_max(fast_fabsf(x.z), fast_fabsf(x.w)));
            m = half_wave_max(m);
            float s = half_wave_sum(x.x + x.y + x.z + x.w), iq = (m > 1e-12f) ? (127.0f / m) : 0.0f;
            __global act_q8_64 *q = xq8_out + row * 32u + (col >> 6) + k * 2u;
            if ((lane & 15u) == 0u) { q->scale = m * (1.0f / 127.0f); q->sum_x = s; }
            uint32_t w = 0u;
            #pragma unroll
            for (uint32_t j = 0; j < 4u; j++) {
                float f = x[j];
                int   i = (int)(f * iq + (f >= 0.0f ? 0.5f : -0.5f));
                if (i > 127) i = 127; else if (i < -127) i = -127;
                w |= ((uint32_t)i & 255u) << (j * 8u);
            }
            ((__global uint32_t *)q->qs)[lane & 15u] = w;
        }
    }
}
