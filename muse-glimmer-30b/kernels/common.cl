/* What the Muse Glimmer kernels share, on top of ../common */

#include "../../common/kernel_common.cl"
#include "../../common/iq_tables.h"
#include "../../common/iq_decode.cl"

/* Memory for keys and values: 2 heads of 128 values per token, stored as 8 bits with one
 * 16-bit float scale per 32 values. The offsets are bytes from the start of a layer.
 * The 13 layers that see all tokens use pages of 2048 tokens. */
#define MUSE_KV_PAGE_SHIFT    11u
#define MUSE_KV_PAGE_MASK     2047u
#define MUSE_KV_OFF_K_DATA    0u
#define MUSE_KV_OFF_V_DATA    524288u
#define MUSE_KV_OFF_K_SCALE   1048576u
#define MUSE_KV_OFF_V_SCALE   1081344u
#define MUSE_KV_LAYER_STRIDE  1114112u

/* The 39 layers that see the last 2048 tokens (SWA) use a ring of 4096 tokens, so up to 2048
 * tokens can be taken back. */
#define MUSE_SWA_RING_MASK    4095u
#define MUSE_SWA_OFF_K_DATA   0u
#define MUSE_SWA_OFF_V_DATA   1048576u
#define MUSE_SWA_OFF_K_SCALE  2097152u
#define MUSE_SWA_OFF_V_SCALE  2162688u
#define MUSE_SWA_LAYER_STRIDE 2228224u

typedef uint32_t u32_a2 __attribute__((aligned(2)));

static inline float fast_sinf(float x) { return __builtin_elementwise_sin(x); }
static inline float fast_cosf(float x) { return __builtin_elementwise_cos(x); }

/* SiLU(gate) * up -> 8-bit format, for the feed-forward part
 * Grid: ((K / 64) * 32, B, 1), groups of 32 */
__kernel void silu_mul_quant_q8(
    __global const float *gate,
    __global const float *up,
    __global act_q8_64   *out_q8,
    uint32_t K,
    uint32_t B)
{
    uint32_t g = wg_x();
    uint32_t b = wg_y();
    uint32_t lane = lid_x();
    uint32_t n_groups = K >> 6;
    if (g >= n_groups || b >= B) return;

    uint64_t off = (uint64_t)b * K + (g << 6);
    float v0 = fast_silu(gate[off + lane])       * up[off + lane];
    float v1 = fast_silu(gate[off + lane + 32u]) * up[off + lane + 32u];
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
    __global act_q8_64 *dst = out_q8 + (uint64_t)b * n_groups + g;
    if (lane == 0u) { dst->scale = scale; dst->sum_x = sum; }
    __global int8_t *qdst = (__global int8_t *)dst->qs;
    qdst[lane]       = (int8_t)q0;
    qdst[lane + 32u] = (int8_t)q1;
}
