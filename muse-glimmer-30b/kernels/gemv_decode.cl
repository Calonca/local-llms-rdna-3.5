/* One matrix times the inputs of one token, for the formats IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S, Q4_K
 * and Q3_K of ggml. The inputs X are in the 8-bit format of ../common/kernel_common.cl. The
 * weights stay packed as in the GGUF file and are unpacked on the fly.
 *
 * dense_gemv_T: Y[N] = W[N, K] * X[K]
 *   Groups of 64 inputs with a scale of at most sparse_thresh are skipped. 0 skips only zeros. The idea is from
 *   TEAL, "Training-Free Activation Sparsity in Large Language Models" (https://arxiv.org/abs/2408.14690).
 *   Grid: (ceil(N / 8) * 256, 1, 1), groups of 256: 8 rows, one wave per row
 *
 * ffn_gu_silu_q8_T: Y_q8[N] = SiLU(W_gate[N, K] * X) * (W_up[N, K] * X), in the 8-bit format
 *   Outputs with |SiLU(gate)| < gate_thresh become 0 without reading W_up. 0 turns this off.
 *   Q4_K and Q3_K ignore gate_thresh.
 *   Grid: (ceil(N / 64) * 256, 1, 1), groups of 256: 64 rows, 8 per wave */

/* IQ2_XXS, IQ3_XXS and IQ3_S: one scale per 32 weights */
#define DEFINE_DENSE_GEMV_IQ_1SC(SUFFIX, BLK_BYTES, DEC_FN, GRID_T, GRID_SRC, GRID_N) \
__kernel void dense_gemv_##SUFFIX( \
    __global const uint8_t   *W, \
    __global const act_q8_64 *X, \
    __global float           *Y, \
    uint32_t N, uint32_t K, float sparse_thresh) \
{ \
    uint32_t lid  = lid_x(); \
    uint32_t wave = lid >> 5; \
    uint32_t lane = lid & 31u; \
    uint32_t row  = wg_x() * 8u + wave; \
    __local GRID_T l_grid[GRID_N]; \
    for (uint32_t i = lid; i < (uint32_t)(GRID_N); i += 256u) l_grid[i] = GRID_SRC[i]; \
    wg_barrier(); \
    if (row >= N) return; \
    uint32_t nb = K >> 8; \
    uint32_t ng = K >> 6; \
    uint64_t row_off = (uint64_t)row * (uint64_t)nb * (uint64_t)(BLK_BYTES); \
    float acc = 0.0f; \
    _Pragma("clang loop unroll(disable)") \
    for (uint32_t g = lane; g < ng; g += 32u) { \
        const __global act_q8_64 *ag = X + g; \
        float xs = ag->scale; \
        if (xs <= sparse_thresh) continue; \
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs; \
        uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3]; \
        const __global uint8_t *blk = W + row_off + (uint64_t)(g >> 2) * (uint64_t)(BLK_BYTES); \
        float ds = iq_block_d_std(blk); \
        uint32_t ib0 = (g & 3u) * 2u; \
        uint32_t w8[8]; float db0, db1; \
        DEC_FN(blk, ib0,      ds, l_grid, w8, &db0); int32_t a0 = dot_s8_8(w8, x0, x1); \
        DEC_FN(blk, ib0 + 1u, ds, l_grid, w8, &db1); int32_t a1 = dot_s8_8(w8, x2, x3); \
        acc += (db0 * (float)a0 + db1 * (float)a1) * xs; \
    } \
    float s = wave32_sum(acc); \
    if (lane == 0u) Y[row] = s; \
} \
__kernel void ffn_gu_silu_q8_##SUFFIX( \
    __global const uint8_t   *W_gate, \
    __global const uint8_t   *W_up, \
    __global const act_q8_64 *X, \
    __global act_q8_64       *Y_q8, \
    uint32_t N, uint32_t K, float gate_thresh) \
{ \
    uint32_t lid  = lid_x(); \
    uint32_t wave = lid >> 5; \
    uint32_t lane = lid & 31u; \
    uint32_t grp  = wg_x(); \
    __local GRID_T l_grid[GRID_N]; \
    __local float  l_out[64]; \
    for (uint32_t i = lid; i < (uint32_t)(GRID_N); i += 256u) l_grid[i] = GRID_SRC[i]; \
    wg_barrier(); \
    uint32_t nb = K >> 8; \
    uint32_t ng = K >> 6; \
    uint64_t row_bytes = (uint64_t)nb * (uint64_t)(BLK_BYTES); \
    _Pragma("clang loop unroll(disable)") \
    for (uint32_t r = 0; r < 8u; r++) { \
        uint32_t row = grp * 64u + r * 8u + wave; \
        float val = 0.0f; \
        if (row < N) { \
            uint64_t roff = (uint64_t)row * row_bytes; \
            if (gate_thresh <= 0.0f) { \
                float acc_g = 0.0f, acc_u = 0.0f; \
                _Pragma("clang loop unroll(disable)") \
                for (uint32_t g = lane; g < ng; g += 32u) { \
                    const __global act_q8_64 *ag = X + g; \
                    float xs = ag->scale; \
                    const __global uint4_t *xp = (const __global uint4_t *)ag->qs; \
                    uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3]; \
                    uint64_t boff = roff + (uint64_t)(g >> 2) * (uint64_t)(BLK_BYTES); \
                    uint32_t ib0 = (g & 3u) * 2u; \
                    uint32_t w8[8]; float db0, db1; \
                    const __global uint8_t *bg = W_gate + boff; \
                    float dg = iq_block_d_std(bg); \
                    DEC_FN(bg, ib0,      dg, l_grid, w8, &db0); int32_t ag0 = dot_s8_8(w8, x0, x1); \
                    DEC_FN(bg, ib0 + 1u, dg, l_grid, w8, &db1); int32_t ag1 = dot_s8_8(w8, x2, x3); \
                    acc_g += (db0 * (float)ag0 + db1 * (float)ag1) * xs; \
                    const __global uint8_t *bu = W_up + boff; \
                    float du = iq_block_d_std(bu); \
                    DEC_FN(bu, ib0,      du, l_grid, w8, &db0); int32_t au0 = dot_s8_8(w8, x0, x1); \
                    DEC_FN(bu, ib0 + 1u, du, l_grid, w8, &db1); int32_t au1 = dot_s8_8(w8, x2, x3); \
                    acc_u += (db0 * (float)au0 + db1 * (float)au1) * xs; \
                } \
                val = fast_silu(wave32_sum(acc_g)) * wave32_sum(acc_u); \
            } else { \
                /* W_gate first; W_up only where |SiLU(gate)| >= gate_thresh */ \
                float acc_g = 0.0f; \
                _Pragma("clang loop unroll(disable)") \
                for (uint32_t g = lane; g < ng; g += 32u) { \
                    const __global act_q8_64 *ag = X + g; \
                    float xs = ag->scale; \
                    const __global uint4_t *xp = (const __global uint4_t *)ag->qs; \
                    uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3]; \
                    const __global uint8_t *bg = W_gate + roff + (uint64_t)(g >> 2) * (uint64_t)(BLK_BYTES); \
                    float dg = iq_block_d_std(bg); \
                    uint32_t ib0 = (g & 3u) * 2u; \
                    uint32_t w8[8]; float db0, db1; \
                    DEC_FN(bg, ib0,      dg, l_grid, w8, &db0); int32_t ag0 = dot_s8_8(w8, x0, x1); \
                    DEC_FN(bg, ib0 + 1u, dg, l_grid, w8, &db1); int32_t ag1 = dot_s8_8(w8, x2, x3); \
                    acc_g += (db0 * (float)ag0 + db1 * (float)ag1) * xs; \
                } \
                float sg = fast_silu(wave32_sum(acc_g)); \
                if (fast_fabsf(sg) >= gate_thresh) { \
                    float acc_u = 0.0f; \
                    _Pragma("clang loop unroll(disable)") \
                    for (uint32_t g = lane; g < ng; g += 32u) { \
                        const __global act_q8_64 *ag = X + g; \
                        float xs = ag->scale; \
                        const __global uint4_t *xp = (const __global uint4_t *)ag->qs; \
                        uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3]; \
                        const __global uint8_t *bu = W_up + roff + (uint64_t)(g >> 2) * (uint64_t)(BLK_BYTES); \
                        float du = iq_block_d_std(bu); \
                        uint32_t ib0 = (g & 3u) * 2u; \
                        uint32_t w8[8]; float db0, db1; \
                        DEC_FN(bu, ib0,      du, l_grid, w8, &db0); int32_t au0 = dot_s8_8(w8, x0, x1); \
                        DEC_FN(bu, ib0 + 1u, du, l_grid, w8, &db1); int32_t au1 = dot_s8_8(w8, x2, x3); \
                        acc_u += (db0 * (float)au0 + db1 * (float)au1) * xs; \
                    } \
                    val = sg * wave32_sum(acc_u); \
                } \
            } \
        } \
        if (lane == 0u) l_out[r * 8u + wave] = val; \
    } \
    wg_barrier(); \
    if (wave == 0u) quant_l64_to_act_q8(l_out, Y_q8 + grp, lane); \
}

/* IQ2_S: two scales per 32 weights */
#define DEFINE_DENSE_GEMV_IQ_2SC(SUFFIX, BLK_BYTES, DEC_FN, GRID_T, GRID_SRC, GRID_N) \
__kernel void dense_gemv_##SUFFIX( \
    __global const uint8_t   *W, \
    __global const act_q8_64 *X, \
    __global float           *Y, \
    uint32_t N, uint32_t K, float sparse_thresh) \
{ \
    uint32_t lid  = lid_x(); \
    uint32_t wave = lid >> 5; \
    uint32_t lane = lid & 31u; \
    uint32_t row  = wg_x() * 8u + wave; \
    __local GRID_T l_grid[GRID_N]; \
    for (uint32_t i = lid; i < (uint32_t)(GRID_N); i += 256u) l_grid[i] = GRID_SRC[i]; \
    wg_barrier(); \
    if (row >= N) return; \
    uint32_t nb = K >> 8; \
    uint32_t ng = K >> 6; \
    uint64_t row_off = (uint64_t)row * (uint64_t)nb * (uint64_t)(BLK_BYTES); \
    float acc = 0.0f; \
    _Pragma("clang loop unroll(disable)") \
    for (uint32_t g = lane; g < ng; g += 32u) { \
        const __global act_q8_64 *ag = X + g; \
        float xs = ag->scale; \
        if (xs <= sparse_thresh) continue; \
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs; \
        uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3]; \
        const __global uint8_t *blk = W + row_off + (uint64_t)(g >> 2) * (uint64_t)(BLK_BYTES); \
        float ds = iq_block_d_std(blk); \
        uint32_t ib0 = (g & 3u) * 2u; \
        uint32_t w8[8]; float db0, db1; \
        DEC_FN(blk, ib0,      ds, l_grid, w8, &db0, &db1); float p0 = dot_s8_8_2sc(w8, db0, db1, x0, x1); \
        DEC_FN(blk, ib0 + 1u, ds, l_grid, w8, &db0, &db1); float p1 = dot_s8_8_2sc(w8, db0, db1, x2, x3); \
        acc += (p0 + p1) * xs; \
    } \
    float s = wave32_sum(acc); \
    if (lane == 0u) Y[row] = s; \
} \
__kernel void ffn_gu_silu_q8_##SUFFIX( \
    __global const uint8_t   *W_gate, \
    __global const uint8_t   *W_up, \
    __global const act_q8_64 *X, \
    __global act_q8_64       *Y_q8, \
    uint32_t N, uint32_t K, float gate_thresh) \
{ \
    uint32_t lid  = lid_x(); \
    uint32_t wave = lid >> 5; \
    uint32_t lane = lid & 31u; \
    uint32_t grp  = wg_x(); \
    __local GRID_T l_grid[GRID_N]; \
    __local float  l_out[64]; \
    for (uint32_t i = lid; i < (uint32_t)(GRID_N); i += 256u) l_grid[i] = GRID_SRC[i]; \
    wg_barrier(); \
    uint32_t nb = K >> 8; \
    uint32_t ng = K >> 6; \
    uint64_t row_bytes = (uint64_t)nb * (uint64_t)(BLK_BYTES); \
    _Pragma("clang loop unroll(disable)") \
    for (uint32_t r = 0; r < 8u; r++) { \
        uint32_t row = grp * 64u + r * 8u + wave; \
        float val = 0.0f; \
        if (row < N) { \
            uint64_t roff = (uint64_t)row * row_bytes; \
            if (gate_thresh <= 0.0f) { \
                float acc_g = 0.0f, acc_u = 0.0f; \
                _Pragma("clang loop unroll(disable)") \
                for (uint32_t g = lane; g < ng; g += 32u) { \
                    const __global act_q8_64 *ag = X + g; \
                    float xs = ag->scale; \
                    const __global uint4_t *xp = (const __global uint4_t *)ag->qs; \
                    uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3]; \
                    uint64_t boff = roff + (uint64_t)(g >> 2) * (uint64_t)(BLK_BYTES); \
                    uint32_t ib0 = (g & 3u) * 2u; \
                    uint32_t w8[8]; float db0, db1; \
                    const __global uint8_t *bg = W_gate + boff; \
                    float dg = iq_block_d_std(bg); \
                    DEC_FN(bg, ib0,      dg, l_grid, w8, &db0, &db1); float g0 = dot_s8_8_2sc(w8, db0, db1, x0, x1); \
                    DEC_FN(bg, ib0 + 1u, dg, l_grid, w8, &db0, &db1); float g1 = dot_s8_8_2sc(w8, db0, db1, x2, x3); \
                    acc_g += (g0 + g1) * xs; \
                    const __global uint8_t *bu = W_up + boff; \
                    float du = iq_block_d_std(bu); \
                    DEC_FN(bu, ib0,      du, l_grid, w8, &db0, &db1); float u0 = dot_s8_8_2sc(w8, db0, db1, x0, x1); \
                    DEC_FN(bu, ib0 + 1u, du, l_grid, w8, &db0, &db1); float u1 = dot_s8_8_2sc(w8, db0, db1, x2, x3); \
                    acc_u += (u0 + u1) * xs; \
                } \
                val = fast_silu(wave32_sum(acc_g)) * wave32_sum(acc_u); \
            } else { \
                float acc_g = 0.0f; \
                _Pragma("clang loop unroll(disable)") \
                for (uint32_t g = lane; g < ng; g += 32u) { \
                    const __global act_q8_64 *ag = X + g; \
                    float xs = ag->scale; \
                    const __global uint4_t *xp = (const __global uint4_t *)ag->qs; \
                    uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3]; \
                    const __global uint8_t *bg = W_gate + roff + (uint64_t)(g >> 2) * (uint64_t)(BLK_BYTES); \
                    float dg = iq_block_d_std(bg); \
                    uint32_t ib0 = (g & 3u) * 2u; \
                    uint32_t w8[8]; float db0, db1; \
                    DEC_FN(bg, ib0,      dg, l_grid, w8, &db0, &db1); float g0 = dot_s8_8_2sc(w8, db0, db1, x0, x1); \
                    DEC_FN(bg, ib0 + 1u, dg, l_grid, w8, &db0, &db1); float g1 = dot_s8_8_2sc(w8, db0, db1, x2, x3); \
                    acc_g += (g0 + g1) * xs; \
                } \
                float sg = fast_silu(wave32_sum(acc_g)); \
                if (fast_fabsf(sg) >= gate_thresh) { \
                    float acc_u = 0.0f; \
                    _Pragma("clang loop unroll(disable)") \
                    for (uint32_t g = lane; g < ng; g += 32u) { \
                        const __global act_q8_64 *ag = X + g; \
                        float xs = ag->scale; \
                        const __global uint4_t *xp = (const __global uint4_t *)ag->qs; \
                        uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3]; \
                        const __global uint8_t *bu = W_up + roff + (uint64_t)(g >> 2) * (uint64_t)(BLK_BYTES); \
                        float du = iq_block_d_std(bu); \
                        uint32_t ib0 = (g & 3u) * 2u; \
                        uint32_t w8[8]; float db0, db1; \
                        DEC_FN(bu, ib0,      du, l_grid, w8, &db0, &db1); float u0 = dot_s8_8_2sc(w8, db0, db1, x0, x1); \
                        DEC_FN(bu, ib0 + 1u, du, l_grid, w8, &db0, &db1); float u1 = dot_s8_8_2sc(w8, db0, db1, x2, x3); \
                        acc_u += (u0 + u1) * xs; \
                    } \
                    val = sg * wave32_sum(acc_u); \
                } \
            } \
        } \
        if (lane == 0u) l_out[r * 8u + wave] = val; \
    } \
    wg_barrier(); \
    if (wave == 0u) quant_l64_to_act_q8(l_out, Y_q8 + grp, lane); \
}

DEFINE_DENSE_GEMV_IQ_1SC(iq2xxs,  66, decode_iq2xxs_32_lds, uint64_t, iq2xxs_grid,  256)
DEFINE_DENSE_GEMV_IQ_1SC(iq3xxs,  98, decode_iq3xxs_32_lds, uint32_t, iq3xxs_grid,  256)
DEFINE_DENSE_GEMV_IQ_1SC(iq3s,   110, decode_iq3s_32_lds,   uint32_t, iq3s_grid,    512)
DEFINE_DENSE_GEMV_IQ_2SC(iq2s,    82, decode_iq2s_32_lds,   uint64_t, iq2s_grid,   1024)

/* ---------------- Q4_K ---------------- */

static inline float dot_q4k_g64(const __global uint32_t *blk, uint32_t gi,
                                uint4_t x0, uint4_t x1, uint4_t x2, uint4_t x3,
                                float sq0, float sq1, float xs)
{
    const uint32_t M4 = 0x0F0F0F0Fu;
    float d1, m1, d2, m2;
    decode_q4k_dm(blk[0], blk[1], blk[2], blk[3], gi, &d1, &m1, &d2, &m2);
    uint4_t q0 = *((const __global uint4_t *)(blk + 4u + gi * 8u));
    uint4_t q1 = *((const __global uint4_t *)(blk + 8u + gi * 8u));
    int32_t a0 = 0, a1 = 0;
    a0 = sdot4_us(q0.x & M4, x0.x, a0); a0 = sdot4_us(q0.y & M4, x0.y, a0);
    a0 = sdot4_us(q0.z & M4, x0.z, a0); a0 = sdot4_us(q0.w & M4, x0.w, a0);
    a0 = sdot4_us(q1.x & M4, x1.x, a0); a0 = sdot4_us(q1.y & M4, x1.y, a0);
    a0 = sdot4_us(q1.z & M4, x1.z, a0); a0 = sdot4_us(q1.w & M4, x1.w, a0);
    a1 = sdot4_us((q0.x >> 4) & M4, x2.x, a1); a1 = sdot4_us((q0.y >> 4) & M4, x2.y, a1);
    a1 = sdot4_us((q0.z >> 4) & M4, x2.z, a1); a1 = sdot4_us((q0.w >> 4) & M4, x2.w, a1);
    a1 = sdot4_us((q1.x >> 4) & M4, x3.x, a1); a1 = sdot4_us((q1.y >> 4) & M4, x3.y, a1);
    a1 = sdot4_us((q1.z >> 4) & M4, x3.z, a1); a1 = sdot4_us((q1.w >> 4) & M4, x3.w, a1);
    return ((d1 * (float)a0 + d2 * (float)a1) - (m1 * sq0 + m2 * sq1)) * xs;
}

__kernel void dense_gemv_q4k(
    __global const uint8_t   *W,
    __global const act_q8_64 *X,
    __global float           *Y,
    uint32_t N, uint32_t K, float sparse_thresh)
{
    uint32_t lid = lid_x(), wave = lid >> 5, lane = lid & 31u;
    uint32_t row = wg_x() * 8u + wave;
    if (row >= N) return;
    uint32_t nb = K >> 8, ng = K >> 6;
    uint64_t row_off = (uint64_t)row * (uint64_t)nb * 144ULL;
    float acc = 0.0f;
    #pragma clang loop unroll(disable)
    for (uint32_t g = lane; g < ng; g += 32u) {
        const __global act_q8_64 *ag = X + g;
        float xs = ag->scale;
        if (xs <= sparse_thresh) continue;
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
        uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        const __global uint32_t *blk = (const __global uint32_t *)(W + row_off + (uint64_t)(g >> 2) * 144ULL);
        acc += dot_q4k_g64(blk, g & 3u, x0, x1, x2, x3, (float)sum_q8_32(x0, x1), (float)sum_q8_32(x2, x3), xs);
    }
    float s = wave32_sum(acc);
    if (lane == 0u) Y[row] = s;
}

__kernel void ffn_gu_silu_q8_q4k(
    __global const uint8_t   *W_gate,
    __global const uint8_t   *W_up,
    __global const act_q8_64 *X,
    __global act_q8_64       *Y_q8,
    uint32_t N, uint32_t K, float gate_thresh)
{
    (void)gate_thresh;
    uint32_t lid = lid_x(), wave = lid >> 5, lane = lid & 31u, grp = wg_x();
    __local float l_out[64];
    uint32_t nb = K >> 8, ng = K >> 6;
    uint64_t row_bytes = (uint64_t)nb * 144ULL;
    #pragma clang loop unroll(disable)
    for (uint32_t r = 0; r < 8u; r++) {
        uint32_t row = grp * 64u + r * 8u + wave;
        float acc_g = 0.0f, acc_u = 0.0f;
        if (row < N) {
            uint64_t roff = (uint64_t)row * row_bytes;
            #pragma clang loop unroll(disable)
            for (uint32_t g = lane; g < ng; g += 32u) {
                const __global act_q8_64 *ag = X + g;
                float xs = ag->scale;
                const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
                uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                float sq0 = (float)sum_q8_32(x0, x1), sq1 = (float)sum_q8_32(x2, x3);
                uint64_t boff = roff + (uint64_t)(g >> 2) * 144ULL;
                acc_g += dot_q4k_g64((const __global uint32_t *)(W_gate + boff), g & 3u, x0, x1, x2, x3, sq0, sq1, xs);
                acc_u += dot_q4k_g64((const __global uint32_t *)(W_up   + boff), g & 3u, x0, x1, x2, x3, sq0, sq1, xs);
            }
        }
        float sg = wave32_sum(acc_g), su = wave32_sum(acc_u);
        if (lane == 0u) l_out[r * 8u + wave] = (row < N) ? (fast_silu(sg) * su) : 0.0f;
    }
    wg_barrier();
    if (wave == 0u) quant_l64_to_act_q8(l_out, Y_q8 + grp, lane);
}

/* ---------------- Q3_K ---------------- */

static inline uint4_t rd_u4_u16(__global const uint8_t *p) {
    return (uint4_t)(rd_u32(p + 0u), rd_u32(p + 4u), rd_u32(p + 8u), rd_u32(p + 12u));
}

static inline uint32_t unpack_q3k_4(uint32_t qw, uint32_t hmw, uint32_t sh, uint32_t hb) {
    uint32_t lo = (qw >> sh) & 0x03030303u;
    uint32_t hi = ((hmw >> hb) & 0x01010101u) << 2;
    return ((lo | hi) + 0x7C7C7C7Cu) ^ 0x80808080u;
}

static inline int32_t q3k_half_dot(uint4_t qw, uint4_t hmw, uint32_t sh0, uint32_t hb0,
                                   int32_t sca, int32_t scb, uint4_t xa, uint4_t xb)
{
    uint32_t sh2 = sh0 + 2u, hb1 = hb0 + 1u;
    int32_t da = 0, db = 0;
    da = sdot4_ss(unpack_q3k_4(qw.x, hmw.x, sh0, hb0), xa.x, da);
    da = sdot4_ss(unpack_q3k_4(qw.y, hmw.y, sh0, hb0), xa.y, da);
    da = sdot4_ss(unpack_q3k_4(qw.z, hmw.z, sh0, hb0), xa.z, da);
    da = sdot4_ss(unpack_q3k_4(qw.w, hmw.w, sh0, hb0), xa.w, da);
    db = sdot4_ss(unpack_q3k_4(qw.x, hmw.x, sh2, hb1), xb.x, db);
    db = sdot4_ss(unpack_q3k_4(qw.y, hmw.y, sh2, hb1), xb.y, db);
    db = sdot4_ss(unpack_q3k_4(qw.z, hmw.z, sh2, hb1), xb.z, db);
    db = sdot4_ss(unpack_q3k_4(qw.w, hmw.w, sh2, hb1), xb.w, db);
    return sca * da + scb * db;
}

static inline void q3k_load_scales4(const __global uint8_t *blk, uint32_t gi,
                                    int32_t *sc0, int32_t *sc1, int32_t *sc2, int32_t *sc3)
{
    const __global uint8_t *s = blk + 96u;
    uint32_t lo_off = 4u * (gi & 1u);
    uint32_t lo_sh  = (gi >> 1) * 4u;
    uint32_t hi_sh  = gi * 2u;
    *sc0 = (int32_t)((((s[lo_off + 0u] >> lo_sh) & 0xFu) | (((s[8u]  >> hi_sh) & 3u) << 4))) - 32;
    *sc1 = (int32_t)((((s[lo_off + 1u] >> lo_sh) & 0xFu) | (((s[9u]  >> hi_sh) & 3u) << 4))) - 32;
    *sc2 = (int32_t)((((s[lo_off + 2u] >> lo_sh) & 0xFu) | (((s[10u] >> hi_sh) & 3u) << 4))) - 32;
    *sc3 = (int32_t)((((s[lo_off + 3u] >> lo_sh) & 0xFu) | (((s[11u] >> hi_sh) & 3u) << 4))) - 32;
}

__kernel void dense_gemv_q3k(
    __global const uint8_t   *W,
    __global const act_q8_64 *X,
    __global float           *Y,
    uint32_t N, uint32_t K, float sparse_thresh)
{
    uint32_t lid = lid_x(), wave = lid >> 5, lane = lid & 31u;
    uint32_t row = wg_x() * 8u + wave;
    if (row >= N) return;
    uint32_t nb = K >> 8, ng = K >> 6;
    uint64_t row_off = (uint64_t)row * (uint64_t)nb * 110ULL;
    float acc = 0.0f;
    #pragma clang loop unroll(disable)
    for (uint32_t g = lane; g < ng; g += 32u) {
        const __global act_q8_64 *ag = X + g;
        float xs = ag->scale;
        if (xs <= sparse_thresh) continue;
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
        uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        uint32_t gi = g & 3u, h = gi >> 1, sh0 = (gi & 1u) * 4u, hb0 = gi * 2u;
        const __global uint8_t *blk = W + row_off + (uint64_t)(g >> 2) * 110ULL;
        int32_t sc0, sc1, sc2, sc3;
        q3k_load_scales4(blk, gi, &sc0, &sc1, &sc2, &sc3);
        float dd = f16_to_f32(rd_u16(blk + 108u));
        int32_t tot = q3k_half_dot(rd_u4_u16(blk + 32u + h * 32u), rd_u4_u16(blk),       sh0, hb0, sc0, sc2, x0, x2)
                    + q3k_half_dot(rd_u4_u16(blk + 48u + h * 32u), rd_u4_u16(blk + 16u), sh0, hb0, sc1, sc3, x1, x3);
        acc += dd * xs * (float)tot;
    }
    float s = wave32_sum(acc);
    if (lane == 0u) Y[row] = s;
}

__kernel void ffn_gu_silu_q8_q3k(
    __global const uint8_t   *W_gate,
    __global const uint8_t   *W_up,
    __global const act_q8_64 *X,
    __global act_q8_64       *Y_q8,
    uint32_t N, uint32_t K, float gate_thresh)
{
    (void)gate_thresh;
    uint32_t lid = lid_x(), wave = lid >> 5, lane = lid & 31u, grp = wg_x();
    __local float l_out[64];
    uint32_t nb = K >> 8, ng = K >> 6;
    uint64_t row_bytes = (uint64_t)nb * 110ULL;
    #pragma clang loop unroll(disable)
    for (uint32_t r = 0; r < 8u; r++) {
        uint32_t row = grp * 64u + r * 8u + wave;
        float acc_g = 0.0f, acc_u = 0.0f;
        if (row < N) {
            uint64_t roff = (uint64_t)row * row_bytes;
            #pragma clang loop unroll(disable)
            for (uint32_t g = lane; g < ng; g += 32u) {
                const __global act_q8_64 *ag = X + g;
                float xs = ag->scale;
                const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
                uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                uint32_t gi = g & 3u, h = gi >> 1, sh0 = (gi & 1u) * 4u, hb0 = gi * 2u;
                uint64_t boff = roff + (uint64_t)(g >> 2) * 110ULL;
                int32_t sc0, sc1, sc2, sc3;
                const __global uint8_t *bg = W_gate + boff;
                q3k_load_scales4(bg, gi, &sc0, &sc1, &sc2, &sc3);
                float dg = f16_to_f32(rd_u16(bg + 108u));
                int32_t tg = q3k_half_dot(rd_u4_u16(bg + 32u + h * 32u), rd_u4_u16(bg),       sh0, hb0, sc0, sc2, x0, x2)
                           + q3k_half_dot(rd_u4_u16(bg + 48u + h * 32u), rd_u4_u16(bg + 16u), sh0, hb0, sc1, sc3, x1, x3);
                acc_g += dg * xs * (float)tg;
                const __global uint8_t *bu = W_up + boff;
                q3k_load_scales4(bu, gi, &sc0, &sc1, &sc2, &sc3);
                float du = f16_to_f32(rd_u16(bu + 108u));
                int32_t tu = q3k_half_dot(rd_u4_u16(bu + 32u + h * 32u), rd_u4_u16(bu),       sh0, hb0, sc0, sc2, x0, x2)
                           + q3k_half_dot(rd_u4_u16(bu + 48u + h * 32u), rd_u4_u16(bu + 16u), sh0, hb0, sc1, sc3, x1, x3);
                acc_u += du * xs * (float)tu;
            }
        }
        float sg = wave32_sum(acc_g), su = wave32_sum(acc_u);
        if (lane == 0u) l_out[r * 8u + wave] = (row < N) ? (fast_silu(sg) * su) : 0.0f;
    }
    wg_barrier();
    if (wave == 0u) quant_l64_to_act_q8(l_out, Y_q8 + grp, lane);
}
