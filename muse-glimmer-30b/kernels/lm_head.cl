/* The output layer: finds the most likely next tokens without multiplying the whole matrix
 *
 *   1. lm_head_q1f_top works out a rough value for every token, from a copy of the matrix with 1 bit
 *      per weight (blk_q1f, made by muse_build_q1f_file)
 *   2. lm_select_top_pairs picks the best of them
 *   3. lm_head_stage2_T works out the exact values of those few with the real matrix, in the
 *      format IQ3_S or IQ3_XXS */

/* Sum of the inputs whose bit is set. m: the 32 bits, unpacked to bytes of 0 and 1. */
static inline int32_t dot_q1f_32_unpacked(const uint32_t m[8], uint4_t xa, uint4_t xb) {
    int32_t acc = 0;
    acc = sdot4_us(m[0], xa.x, acc); acc = sdot4_us(m[1], xa.y, acc);
    acc = sdot4_us(m[2], xa.z, acc); acc = sdot4_us(m[3], xa.w, acc);
    acc = sdot4_us(m[4], xb.x, acc); acc = sdot4_us(m[5], xb.y, acc);
    acc = sdot4_us(m[6], xb.z, acc); acc = sdot4_us(m[7], xb.w, acc);
    return acc;
}

static inline void unpack_q1f_32(uint32_t bits, uint32_t m[8]) {
    m[0] = spread4_to_b01(bits      ); m[1] = spread4_to_b01(bits >>  4);
    m[2] = spread4_to_b01(bits >>  8); m[3] = spread4_to_b01(bits >> 12);
    m[4] = spread4_to_b01(bits >> 16); m[5] = spread4_to_b01(bits >> 20);
    m[6] = spread4_to_b01(bits >> 24); m[7] = spread4_to_b01(bits >> 28);
}

/* The largest value of each half of the wave */
static inline float half_max(float v) {
    float t;
    t = DPP_F32(v, 0x0b1); if (t > v) v = t;
    t = DPP_F32(v, 0x04e); if (t > v) v = t;
    t = DPP_F32(v, 0x141); if (t > v) v = t;
    t = DPP_F32(v, 0x140); if (t > v) v = t;
    return v;
}

#define LM_Q1F_STEP_64(IDX, ACC) \
    if ((IDX) < tn) { \
        const __global act_q8_64 *ag = X + (uint64_t)(t0 + (IDX)) * ng + gg; \
        const __global uint4_t *xp = (const __global uint4_t *)ag->qs; \
        int32_t d = dot_q1f_32_unpacked(m0, xp[0], xp[1]) + dot_q1f_32_unpacked(m1, xp[2], xp[3]); \
        (ACC) += dw * (2.0f * ag->scale * (float)d - ag->sum_x); \
    }

#define LM_Q1F_REDUCE(IDX, ACC) \
    if ((IDX) < tn) { \
        float v = wave32_sum(ACC); \
        if (lane == 0u) { \
            if (g < 16u) { \
                uint64_t oi = (uint64_t)(t0 + (IDX)) * M + row; \
                out_v[oi] = v; out_id[oi] = row; \
            } else if (v > l_bv[wave][(IDX)]) { \
                l_bv[wave][(IDX)] = v; l_bi[wave][(IDX)] = row; \
            } \
        } \
    }

/* Rough values of all N tokens, for each of B outputs.
 * The first 16 groups keep the values of all their 256 tokens, 4096 in total. In later groups, every
 * wave keeps only the best of its 32 tokens. With more than 16 groups, the last one needs at least 8
 * tokens: a wave without any would give -1e30, and spoil the search in lm_select_top_pairs.
 *   out_v, out_id [B, M], with M = 4096 + (groups - 16) * 8, or groups * 256 with up to 16 groups
 *   Grid: (ceil(N / 256) * 256, 1, 1), groups of 256 */
__kernel void lm_head_q1f_top(
    __global const blk_q1f   *W,
    __global const act_q8_64 *X,
    __global float           *out_v,
    __global uint32_t        *out_id,
    uint32_t N,
    uint32_t K,
    uint32_t B)
{
    uint32_t g    = wg_x();
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    uint32_t nb   = K >> 8;
    uint32_t ng   = K >> 6;
    uint32_t n_wg = (N + 255u) >> 8;
    uint32_t M    = (n_wg > 16u) ? (4096u + (n_wg - 16u) * 8u) : (n_wg * 256u);

    __local float    l_bv[8][8];
    __local uint32_t l_bi[8][8];

    for (uint32_t t0 = 0; t0 < B; t0 += 8u) {
        uint32_t tn = (B - t0 < 8u) ? (B - t0) : 8u;
        if (lane < 8u) { l_bv[wave][lane] = -1e30f; l_bi[wave][lane] = 0u; }
        wg_barrier();

        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 32u; r++) {
            uint32_t row = g * 256u + r * 8u + wave;
            if (row < N) {
                float a0=0, a1=0, a2=0, a3=0, a4=0, a5=0, a6=0, a7=0;
                const __global blk_q1f *wrow = W + (uint64_t)row * nb;
                #pragma clang loop unroll(disable)
                for (uint32_t g0 = 0; g0 < ng; g0 += 32u) {
                    uint32_t gg = g0 + lane;
                    if (gg < ng) {
                        const __global blk_q1f *blk = wrow + (gg >> 2);
                        uint32_t gi = gg & 3u;
                        float dw = f16_to_f32(blk->d[gi]);
                        uint2_t bw = *((const __global uint2_t *)&blk->bits[gi * 2u]);
                        uint32_t m0[8], m1[8];
                        unpack_q1f_32(bw.x, m0);
                        unpack_q1f_32(bw.y, m1);
                        LM_Q1F_STEP_64(0u, a0); LM_Q1F_STEP_64(1u, a1);
                        LM_Q1F_STEP_64(2u, a2); LM_Q1F_STEP_64(3u, a3);
                        LM_Q1F_STEP_64(4u, a4); LM_Q1F_STEP_64(5u, a5);
                        LM_Q1F_STEP_64(6u, a6); LM_Q1F_STEP_64(7u, a7);
                    }
                }
                LM_Q1F_REDUCE(0u, a0); LM_Q1F_REDUCE(1u, a1);
                LM_Q1F_REDUCE(2u, a2); LM_Q1F_REDUCE(3u, a3);
                LM_Q1F_REDUCE(4u, a4); LM_Q1F_REDUCE(5u, a5);
                LM_Q1F_REDUCE(6u, a6); LM_Q1F_REDUCE(7u, a7);
            }
        }
        if (g >= 16u) {
            __asm__ __volatile__("s_waitcnt lgkmcnt(0)" ::: "memory");
            if (lane < tn) {
                uint64_t oi = (uint64_t)(t0 + lane) * M + 4096u + (g - 16u) * 8u + wave;
                out_v[oi]  = l_bv[wave][lane];
                out_id[oi] = l_bi[wave][lane];
            }
        }
        if (t0 + 8u < B) wg_barrier();
    }
}

#undef LM_Q1F_STEP_64
#undef LM_Q1F_REDUCE

/* The same for 2 to 16 outputs at once, with the matrix instruction (WMMA). A wave does 16 tokens of the
 * vocabulary at a time, so it reads the inputs 16 times less often.
 *   Grid: (ceil(N / 256) * 256, 1, 1), groups of 256 */
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void lm_head_q1f_top_wmma(
    __global const blk_q1f   *W,
    __global const act_q8_64 *X,
    __global float           *out_v,
    __global uint32_t        *out_id,
    uint32_t N,
    uint32_t K,
    uint32_t B)
{
    uint32_t g    = wg_x();
    uint32_t lid  = lid_x(), wave = __builtin_amdgcn_readfirstlane(lid >> 5), lane = lid & 31u;
    uint32_t id16 = lane & 15u, hi16 = lane >> 4;
    uint32_t nb   = K >> 8, ng = K >> 6;
    uint32_t n_wg = (N + 255u) >> 8;
    uint32_t M    = (n_wg > 16u) ? (4096u + (n_wg - 16u) * 8u) : (n_wg * 256u);

    float acc[2][8]; /* tokens r * 16 + id16 of this wave, outputs hi16 + 2 * i */
    #pragma unroll
    for (uint32_t r = 0; r < 2u; r++)
        #pragma unroll
        for (uint32_t i = 0; i < 8u; i++) acc[r][i] = 0.0f;
    /* As above, a wave has every eighth token of the group */
    uint32_t rows[2] = { g * 256u + id16 * 8u + wave, g * 256u + (16u + id16) * 8u + wave };

    #pragma clang loop unroll(disable)
    for (uint32_t gg = 0; gg < ng; gg++) {
        /* 64 inputs of output id16 */
        uint4_t x[4];
        float scale = 0.0f, sum = 0.0f;
        #pragma unroll
        for (uint32_t c = 0; c < 4u; c++) x[c] = (uint4_t)(0u);
        if (id16 < B) {
            const __global act_q8_64 *ag = X + (uint64_t)id16 * ng + gg;
            scale = ag->scale; sum = ag->sum_x;
            #pragma unroll
            for (uint32_t c = 0; c < 4u; c++) x[c] = ((const __global uint4_t *)ag->qs)[c];
        }
        #pragma unroll
        for (uint32_t r = 0; r < 2u; r++) {
            uint32_t row = rows[r], bits0 = 0u, bits1 = 0u;
            float dw = 0.0f;
            if (row < N) {
                const __global blk_q1f *blk = W + (uint64_t)row * nb + (gg >> 2);
                uint2_t b = *(const __global uint2_t *)&blk->bits[(gg & 3u) * 2u];
                bits0 = b.x; bits1 = b.y;
                dw = f16_to_f32(blk->d[gg & 3u]);
            }
            uint32_t m0[8], m1[8];
            unpack_q1f_32(bits0, m0);
            unpack_q1f_32(bits1, m1);
            int8_v v = (int8_v)(0);
            v = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, x[0]), 0, (int4_v)(m0[0], m0[1], m0[2], m0[3]), v, 0);
            v = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, x[1]), 0, (int4_v)(m0[4], m0[5], m0[6], m0[7]), v, 0);
            v = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, x[2]), 0, (int4_v)(m1[0], m1[1], m1[2], m1[3]), v, 0);
            v = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, x[3]), 0, (int4_v)(m1[4], m1[5], m1[6], m1[7]), v, 0);
            #pragma unroll
            for (uint32_t i = 0; i < 8u; i++) {
                float s0 = readlane_f32(scale, i * 2u), s1 = readlane_f32(scale, i * 2u + 1u);
                float u0 = readlane_f32(sum, i * 2u),   u1 = readlane_f32(sum, i * 2u + 1u);
                acc[r][i] += dw * (2.0f * (hi16 ? s1 : s0) * (float)v[i] - (hi16 ? u1 : u0));
            }
        }
    }

    #pragma unroll
    for (uint32_t i = 0; i < 8u; i++) {
        uint32_t t = hi16 + i * 2u;
        if (g < 16u) {
            #pragma unroll
            for (uint32_t r = 0; r < 2u; r++) {
                uint32_t row = rows[r];
                if (t < B && row < N) { out_v[(uint64_t)t * M + row] = acc[r][i]; out_id[(uint64_t)t * M + row] = row; }
            }
            continue;
        }
        /* The best of the 32, and the first one if two are equal. Each half of the wave has another output. */
        #pragma unroll
        for (uint32_t r = 0; r < 2u; r++) if (rows[r] >= N) acc[r][i] = -1e30f;
        uint32_t r = acc[1][i] > acc[0][i];
        float v = r ? acc[1][i] : acc[0][i], best = half_max(v);
        uint32_t here = __builtin_amdgcn_ballot_w32(v == best);
        uint32_t of_mine = hi16 ? here >> 16 : here & 0xFFFFu;
        if (t < B && id16 == (uint32_t)__builtin_ctz(of_mine)) {
            uint64_t oi = (uint64_t)t * M + 4096u + (g - 16u) * 8u + wave;
            out_v[oi]  = v;
            out_id[oi] = rows[r];
        }
    }
}

/* Room for the chosen tokens of one text. The list is cut at LM_LIST; the rest is for the tokens that
 * lm_head_stage2_T adds. */
#define LM_TARGET 2048u
#define LM_LIST   2112u
#define LM_ROOM   2176u

/* The best of the M values: between target_cands and LM_LIST of them, in no order.
 * It looks for a limit between the smallest and the largest value, by halving the range 14 times.
 *   Grid: (256, B, 1), groups of 256 */
__kernel void lm_select_top_pairs(
    __global const float    *in_v,     /* [B, M] */
    __global const uint32_t *in_id,    /* [B, M] */
    __global uint32_t       *cand_ids, /* [B, LM_ROOM] */
    __global uint32_t       *cand_cnt, /* [B] */
    uint32_t M,
    uint32_t B,
    uint32_t target_cands)
{
    uint32_t t    = wg_y();
    uint32_t lid  = lid_x();
    uint32_t wave = lid >> 5;
    uint32_t lane = lid & 31u;
    if (t >= B) return;

    const __global float    *vp = in_v  + (uint64_t)t * M;
    const __global uint32_t *ip = in_id + (uint64_t)t * M;

    __local float    l_max[8];
    __local float    l_min[8];
    __local uint32_t l_wcnt[8];
    __local float    l_lo, l_hi;
    __local uint32_t l_cnt;

    float mx = -1e30f, mn = 1e30f;
    for (uint32_t i = lid; i < M; i += 256u) {
        float v = vp[i];
        if (v > mx) mx = v;
        if (v < mn) mn = v;
    }
    mx = wave32_max(mx);
    mn = -wave32_max(-mn);
    if (lane == 0u) { l_max[wave] = mx; l_min[wave] = mn; }
    wg_barrier();

    if (lid == 0u) {
        float gmax = l_max[0], gmin = l_min[0];
        for (int w = 1; w < 8; w++) {
            if (l_max[w] > gmax) gmax = l_max[w];
            if (l_min[w] < gmin) gmin = l_min[w];
        }
        l_lo = gmin;
        l_hi = gmax;
        l_cnt = 0u;
    }
    wg_barrier();

    /* target_cands is kept between 32 and LM_TARGET */
    uint32_t tgt = (target_cands > LM_TARGET) ? LM_TARGET : ((target_cands < 32u) ? 32u : target_cands);
    #pragma clang loop unroll(disable)
    for (int iter = 0; iter < 14; iter++) {
        float mid = 0.5f * (l_lo + l_hi);
        uint32_t c = 0u;
        for (uint32_t i = lid; i < M; i += 256u) {
            if (vp[i] >= mid) c++;
        }
        float fc = wave32_sum((float)c);
        if (lane == 0u) l_wcnt[wave] = (uint32_t)(fc + 0.5f);
        wg_barrier();
        if (lid == 0u) {
            uint32_t tot = l_wcnt[0] + l_wcnt[1] + l_wcnt[2] + l_wcnt[3]
                         + l_wcnt[4] + l_wcnt[5] + l_wcnt[6] + l_wcnt[7];
            if (tot >= tgt) l_lo = mid;
            else            l_hi = mid;
        }
        wg_barrier();
    }

    float thresh_hi = l_hi;
    float thresh_lo = l_lo;
    __global uint32_t *out_ptr = cand_ids + (uint64_t)t * LM_ROOM;

    /* first all values above the limit, so that they always fit */
    for (uint32_t i = lid; i < M; i += 256u) {
        if (vp[i] > thresh_hi) {
            uint32_t pos = __atomic_fetch_add(&l_cnt, 1u, __ATOMIC_RELAXED);
            if (pos < LM_LIST) out_ptr[pos] = ip[i];
        }
    }
    wg_barrier();
    /* then those at the limit, up to LM_LIST in total */
    for (uint32_t i = lid; i < M; i += 256u) {
        float v = vp[i];
        if (v >= thresh_lo && v <= thresh_hi) {
            uint32_t pos = __atomic_fetch_add(&l_cnt, 1u, __ATOMIC_RELAXED);
            if (pos < LM_LIST) out_ptr[pos] = ip[i];
        }
    }
    wg_barrier();
    if (lid == 0u) {
        uint32_t c = l_cnt;
        if (c > LM_LIST) c = LM_LIST;
        cand_cnt[t] = c;
    }
}

/* The exact values of the chosen tokens: row of W_out * H_f32
 * Adds the control tokens 200000 to 200031, and extra_ids[t] if it is a token. They can come twice.
 *   out_ids, out_raw [B, LM_ROOM]
 *   Grid: (ceil(tokens / 8) * 256, B, 1), groups of 256: one wave per token */
#define DEFINE_LM_STAGE2(T, BYTES, GRID_SRC, GRID_N) \
__kernel void lm_head_stage2_##T( \
    __global const uint8_t  *W_out, \
    __global const float    *H_f32, \
    __global const uint32_t *cand_ids, \
    __global const uint32_t *cand_cnt, \
    __global const int32_t  *extra_ids, \
    __global uint32_t       *out_ids, \
    __global float          *out_raw, \
    __global uint32_t       *out_cnt, \
    uint32_t N, \
    uint32_t K, \
    uint32_t B, \
    uint32_t max_raw_cands) \
{ \
    uint32_t t    = wg_y(); \
    uint32_t lid  = lid_x(); \
    uint32_t wave = lid >> 5; \
    uint32_t lane = lid & 31u; \
    if (t >= B) return; \
 \
    __local uint32_t l_grid[GRID_N]; \
    for (uint32_t i = lid; i < (uint32_t)(GRID_N); i += 256u) l_grid[i] = GRID_SRC[i]; \
    wg_barrier(); \
 \
    uint32_t n_raw = cand_cnt[t]; \
    if (n_raw > max_raw_cands) n_raw = max_raw_cands; \
    int32_t ex_id = (extra_ids != 0) ? extra_ids[t] : -1; \
    uint32_t n_sp = (N > 200000u) ? ((N - 200000u < 32u) ? (N - 200000u) : 32u) : 0u; \
    uint32_t n_ex = (ex_id >= 0 && (uint32_t)ex_id < N) ? 1u : 0u; \
    uint32_t n_tot = n_raw + n_sp + n_ex; \
    if (wg_x() == 0u && lid == 0u) out_cnt[t] = n_tot; \
 \
    uint32_t ci = wg_x() * 8u + wave; \
    if (ci >= n_tot) return; \
 \
    uint32_t id; \
    if (ci < n_raw) { \
        id = cand_ids[(uint64_t)t * LM_ROOM + ci]; \
    } else if (ci < n_raw + n_sp) { \
        id = 200000u + (ci - n_raw); \
    } else { \
        id = (uint32_t)ex_id; \
    } \
    if (id >= N) id = 0u; \
 \
    uint32_t nb = K >> 8; \
    uint32_t ns = K >> 5; \
    uint64_t row_off = (uint64_t)id * (uint64_t)nb * (uint64_t)(BYTES); \
    const __global float *hp = H_f32 + (uint64_t)t * K; \
 \
    float acc = 0.0f; \
    _Pragma("clang loop unroll(disable)") \
    for (uint32_t s = lane; s < ns; s += 32u) { \
        const __global uint8_t *blk = W_out + row_off + (uint64_t)(s >> 3) * (uint64_t)(BYTES); \
        float ds = iq_block_d_std(blk); \
        uint32_t w8[8]; \
        float db; \
        decode_##T##_32_lds(blk, s & 7u, ds, l_grid, w8, &db); \
        const __global float4_t *xp = (const __global float4_t *)(hp + (s << 5)); \
        float loc = 0.0f; \
        _Pragma("unroll") \
        for (int j = 0; j < 8; j++) { \
            uint32_t w = w8[j]; \
            float4_t xv = xp[j]; \
            loc += (float)(int8_t)(w      ) * xv.x \
                 + (float)(int8_t)(w >>  8) * xv.y \
                 + (float)(int8_t)(w >> 16) * xv.z \
                 + (float)(int8_t)(w >> 24) * xv.w; \
        } \
        acc += db * loc; \
    } \
    float raw = wave32_sum(acc); \
    if (lane == 0u) { \
        out_ids[(uint64_t)t * LM_ROOM + ci] = id; \
        out_raw[(uint64_t)t * LM_ROOM + ci] = raw; \
    } \
}

DEFINE_LM_STAGE2(iq3s,   110, iq3s_grid,   512)
DEFINE_LM_STAGE2(iq3xxs,  98, iq3xxs_grid, 256)
