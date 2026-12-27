/* A Q4_K matrix times the inputs of 2 to 16 tokens at once: Y[B, N] = W[N, K] * X[B, K]
 *
 * dense_gemv_b8_q4k: up to 8 tokens, meant for 2 to 6. A wave does one row, with dot products.
 *   Grid: (ceil(N / 8) * 256, 1, 1), groups of 256
 *
 * dense_wmma_v8_q4k and dense_wmma_v16_q4k: up to 8 and 16 tokens. They use the matrix instruction
 *   (WMMA), 16 rows at a time. Four waves share the weights of a row, and add up their parts at the end.
 *   Grid: (ceil(N / 32) * 256, 1, 1), groups of 256 */

#define GEMV_B_LDS_Q4K_HALF(IDX, ACC, QA, QB, D_SC, M_SC, L_SQ) \
    if ((IDX) < B) { \
        uint4_t xa = l_xq[(IDX)][QA][lane]; \
        uint4_t xb = l_xq[(IDX)][QB][lane]; \
        int32_t p = 0; \
        p = sdot4_us(w0, xa.x, p); p = sdot4_us(w1, xa.y, p); \
        p = sdot4_us(w2, xa.z, p); p = sdot4_us(w3, xa.w, p); \
        p = sdot4_us(w4, xb.x, p); p = sdot4_us(w5, xb.y, p); \
        p = sdot4_us(w6, xb.z, p); p = sdot4_us(w7, xb.w, p); \
        (ACC) += ((D_SC) * (float)p - (M_SC) * (L_SQ)[(IDX)][lane]) * l_xs[(IDX)][lane]; \
    }

#define GEMV_B_STORE(IDX, ACC) \
    if ((IDX) < B) { float s = wave32_sum(ACC); if (lane == 0u) Y[(uint64_t)(IDX) * N + row] = s; }

__kernel void dense_gemv_b8_q4k(
    __global const uint8_t   *W,
    __global const act_q8_64 *X,
    __global float           *Y,
    uint32_t N, uint32_t K, uint32_t B)
{
    uint32_t lid = lid_x(), wave = lid >> 5, lane = lid & 31u;
    uint32_t row = wg_x() * 8u + wave;
    __local uint4_t l_xq[8][4][32];
    __local float   l_xs[8][32];
    __local float   l_sq0[8][32];
    __local float   l_sq1[8][32];
    uint32_t nb = K >> 8, ng = K >> 6;
    uint64_t row_off = (uint64_t)row * (uint64_t)nb * 144ULL;
    float a0=0, a1=0, a2=0, a3=0, a4=0, a5=0, a6=0, a7=0;
    const uint32_t M4 = 0x0F0F0F0Fu;
    #pragma clang loop unroll(disable)
    for (uint32_t g0 = 0; g0 < ng; g0 += 32u) {
        uint32_t g = g0 + lane;
        if (wave < B && g < ng) {
            const __global act_q8_64 *ag = X + (uint64_t)wave * ng + g;
            const __global uint4_t *xp = (const __global uint4_t *)ag->qs;
            uint4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            l_xq[wave][0][lane]  = x0; l_xq[wave][1][lane] = x1;
            l_xq[wave][2][lane]  = x2; l_xq[wave][3][lane] = x3;
            l_xs[wave][lane]     = ag->scale;
            l_sq0[wave][lane]    = (float)sum_q8_32(x0, x1);
            l_sq1[wave][lane]    = (float)sum_q8_32(x2, x3);
        }
        wg_barrier();
        if (row < N && g < ng) {
            const __global uint32_t *blk = (const __global uint32_t *)(W + row_off + (uint64_t)(g >> 2) * 144ULL);
            uint32_t gi = g & 3u;
            float d1, m1, d2, m2;
            decode_q4k_dm(blk[0], blk[1], blk[2], blk[3], gi, &d1, &m1, &d2, &m2);
            uint4_t q0 = *((const __global uint4_t *)(blk + 4u + gi * 8u));
            uint4_t q1 = *((const __global uint4_t *)(blk + 8u + gi * 8u));
            uint32_t w0 = q0.x & M4, w1 = q0.y & M4, w2 = q0.z & M4, w3 = q0.w & M4;
            uint32_t w4 = q1.x & M4, w5 = q1.y & M4, w6 = q1.z & M4, w7 = q1.w & M4;
            GEMV_B_LDS_Q4K_HALF(0u, a0, 0, 1, d1, m1, l_sq0); GEMV_B_LDS_Q4K_HALF(1u, a1, 0, 1, d1, m1, l_sq0);
            GEMV_B_LDS_Q4K_HALF(2u, a2, 0, 1, d1, m1, l_sq0); GEMV_B_LDS_Q4K_HALF(3u, a3, 0, 1, d1, m1, l_sq0);
            GEMV_B_LDS_Q4K_HALF(4u, a4, 0, 1, d1, m1, l_sq0); GEMV_B_LDS_Q4K_HALF(5u, a5, 0, 1, d1, m1, l_sq0);
            GEMV_B_LDS_Q4K_HALF(6u, a6, 0, 1, d1, m1, l_sq0); GEMV_B_LDS_Q4K_HALF(7u, a7, 0, 1, d1, m1, l_sq0);
            w0 = (q0.x >> 4) & M4; w1 = (q0.y >> 4) & M4; w2 = (q0.z >> 4) & M4; w3 = (q0.w >> 4) & M4;
            w4 = (q1.x >> 4) & M4; w5 = (q1.y >> 4) & M4; w6 = (q1.z >> 4) & M4; w7 = (q1.w >> 4) & M4;
            GEMV_B_LDS_Q4K_HALF(0u, a0, 2, 3, d2, m2, l_sq1); GEMV_B_LDS_Q4K_HALF(1u, a1, 2, 3, d2, m2, l_sq1);
            GEMV_B_LDS_Q4K_HALF(2u, a2, 2, 3, d2, m2, l_sq1); GEMV_B_LDS_Q4K_HALF(3u, a3, 2, 3, d2, m2, l_sq1);
            GEMV_B_LDS_Q4K_HALF(4u, a4, 2, 3, d2, m2, l_sq1); GEMV_B_LDS_Q4K_HALF(5u, a5, 2, 3, d2, m2, l_sq1);
            GEMV_B_LDS_Q4K_HALF(6u, a6, 2, 3, d2, m2, l_sq1); GEMV_B_LDS_Q4K_HALF(7u, a7, 2, 3, d2, m2, l_sq1);
        }
        if (g0 + 32u < ng) wg_barrier();
    }
    if (row < N) {
        GEMV_B_STORE(0u, a0); GEMV_B_STORE(1u, a1); GEMV_B_STORE(2u, a2); GEMV_B_STORE(3u, a3);
        GEMV_B_STORE(4u, a4); GEMV_B_STORE(5u, a5); GEMV_B_STORE(6u, a6); GEMV_B_STORE(7u, a7);
    }
}

static inline uint32_t swap16_u32(uint32_t v) {
    return (uint32_t)__builtin_amdgcn_permlanex16((int)v, (int)v, 0x76543210u, 0xFEDCBA98u, false, false);
}

static inline float readlane_f32(float v, uint32_t src_lane) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_readlane(u, (int)src_lane));
}

#define WMMA_V_REDUCE_STORE(NACC) \
    do { \
        if (wk > 0u) { \
            _Pragma("unroll") \
            for (int _i = 0; _i < 4; _i++) { \
                uint32_t _t0 = hi16 + (uint32_t)(_i * 2); \
                l_red[((wk - 1u) * 32u + r_me) * 8u + _t0] = acc[_i]; \
            } \
        } \
        wg_barrier(); \
        if (wk == 0u && row < N) { \
            _Pragma("unroll") \
            for (int _i = 0; _i < 4; _i++) { \
                uint32_t _t0 = hi16 + (uint32_t)(_i * 2); \
                if (_t0 < B) { \
                    float _s = acc[_i] \
                             + l_red[(0u * 32u + r_me) * 8u + _t0] \
                             + l_red[(1u * 32u + r_me) * 8u + _t0] \
                             + l_red[(2u * 32u + r_me) * 8u + _t0]; \
                    Y[(uint64_t)_t0 * N + row] = _s; \
                } \
            } \
        } \
        if ((NACC) > 4 && B > 8u) { \
            wg_barrier(); \
            if (wk > 0u) { \
                _Pragma("unroll") \
                for (int _i = 0; _i < 4; _i++) { \
                    uint32_t _t0 = hi16 + (uint32_t)(_i * 2); \
                    l_red[((wk - 1u) * 32u + r_me) * 8u + _t0] = acc[((NACC) > 4) ? (4 + _i) : _i]; \
                } \
            } \
            wg_barrier(); \
            if (wk == 0u && row < N) { \
                _Pragma("unroll") \
                for (int _i = 0; _i < 4; _i++) { \
                    uint32_t _u0 = hi16 + (uint32_t)(_i * 2); \
                    uint32_t _t0 = 8u + _u0; \
                    if (_t0 < B) { \
                        float _s = acc[((NACC) > 4) ? (4 + _i) : _i] \
                                 + l_red[(0u * 32u + r_me) * 8u + _u0] \
                                 + l_red[(1u * 32u + r_me) * 8u + _u0] \
                                 + l_red[(2u * 32u + r_me) * 8u + _u0]; \
                        Y[(uint64_t)_t0 * N + row] = _s; \
                    } \
                } \
            } \
        } \
    } while (0)

#define DEFINE_WMMA_V_Q4K(VTAG, NACC) \
__attribute__((reqd_work_group_size(256, 1, 1))) \
__kernel void dense_wmma_##VTAG##_q4k( \
    __global const uint8_t   *W, \
    __global const act_q8_64 *X_q8, \
    __global float           *Y, \
    uint32_t N, uint32_t K, uint32_t B) \
{ \
    uint32_t lid  = lid_x(), wave = __builtin_amdgcn_readfirstlane(lid >> 5), lane = lid & 31u; \
    uint32_t id16 = lane & 15u, hi16 = lane >> 4; \
    uint32_t w_r  = wave & 1u, wk = wave >> 1; \
    uint32_t grp  = wg_x(); \
    uint32_t r_me = w_r * 16u + id16; \
    uint32_t row  = grp * 32u + r_me; \
    uint32_t row_safe = (row < N) ? row : 0u; \
    uint32_t nb   = K >> 8, ng = K >> 6; \
    const uint32_t M4 = 0x0F0F0F0Fu; \
    __local float l_red[3 * 32 * 8]; \
    float acc[NACC]; \
    _Pragma("unroll") \
    for (int _i = 0; _i < (NACC); _i++) acc[_i] = 0.0f; \
    const __global uint32_t *w32 = (const __global uint32_t *)(W + ((uint64_t)row_safe * nb + (uint64_t)wk) * 144ULL); \
    _Pragma("clang loop unroll(disable)") \
    for (uint32_t bi = wk; bi < nb; bi += 4u) { \
        const __global uint4_t *w128 = (const __global uint4_t *)w32; \
        uint4_t hv = w128[0]; \
        float d_r  = f16_to_f32((uint16_t)(hv.x & 0xFFFFu)); \
        float dm_r = f16_to_f32((uint16_t)(hv.x >> 16)); \
        _Pragma("clang loop unroll(disable)") \
        for (uint32_t gi = 0; gi < 4u; gi++) { \
            uint4_t qv = w128[1u + gi * 2u + hi16]; \
            uint32_t q0 = qv.x, q1 = qv.y, q2 = qv.z, q3 = qv.w; \
            uint4_t x0 = (uint4_t)(0u,0u,0u,0u), x1 = (uint4_t)(0u,0u,0u,0u); \
            uint4_t x2 = (uint4_t)(0u,0u,0u,0u), x3 = (uint4_t)(0u,0u,0u,0u); \
            float xs_me = 0.0f, sqf0_me = 0.0f, sqf1_me = 0.0f; \
            if (id16 < B) { \
                const __global act_q8_64 *ag = X_q8 + (uint64_t)id16 * ng + (bi * 4u + gi); \
                const __global uint4_t *xp = (const __global uint4_t *)ag->qs; \
                x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3]; \
                xs_me = ag->scale; \
                sqf0_me = (float)sum_q8_32(x0, x1) * xs_me; \
                sqf1_me = (float)sum_q8_32(x2, x3) * xs_me; \
            } \
            int32_t sc0, mm0, sc1, mm1; \
            decode_q4k_int(hv.y, hv.z, hv.w, gi, &sc0, &mm0, &sc1, &mm1); \
            int32_t iacc[NACC]; \
            _Pragma("unroll") \
            for (int _i = 0; _i < (NACC); _i++) iacc[_i] = 0; \
            { \
                uint4_t w_me = (uint4_t)(q0 & M4, q1 & M4, q2 & M4, q3 & M4); \
                uint32_t wp0 = swap16_u32(w_me.x), wp1 = swap16_u32(w_me.y); \
                uint32_t wp2 = swap16_u32(w_me.z), wp3 = swap16_u32(w_me.w); \
                int4_v bwa = hi16 ? (int4_v)((int32_t)wp0,(int32_t)wp1,(int32_t)wp2,(int32_t)wp3) \
                                  : (int4_v)((int32_t)w_me.x,(int32_t)w_me.y,(int32_t)w_me.z,(int32_t)w_me.w); \
                int4_v bwb = hi16 ? (int4_v)((int32_t)w_me.x,(int32_t)w_me.y,(int32_t)w_me.z,(int32_t)w_me.w) \
                                  : (int4_v)((int32_t)wp0,(int32_t)wp1,(int32_t)wp2,(int32_t)wp3); \
                int8_v c = wmma_su_z(__builtin_bit_cast(int4_v, x0), bwa); \
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, x1), 0, bwb, c, 0); \
                float mf = -(dm_r * (float)mm0); \
                _Pragma("unroll") \
                for (int _i = 0; _i < (NACC); _i++) { \
                    iacc[_i] = mad_i24(c[_i], sc0, iacc[_i]); \
                    float se = readlane_f32(sqf0_me, (uint32_t)(_i * 2)); \
                    float so = readlane_f32(sqf0_me, (uint32_t)(_i * 2 + 1)); \
                    acc[_i] += mf * (hi16 ? so : se); \
                } \
            } \
            { \
                uint4_t w_me = (uint4_t)((q0 >> 4) & M4, (q1 >> 4) & M4, (q2 >> 4) & M4, (q3 >> 4) & M4); \
                uint32_t wp0 = swap16_u32(w_me.x), wp1 = swap16_u32(w_me.y); \
                uint32_t wp2 = swap16_u32(w_me.z), wp3 = swap16_u32(w_me.w); \
                int4_v bwa = hi16 ? (int4_v)((int32_t)wp0,(int32_t)wp1,(int32_t)wp2,(int32_t)wp3) \
                                  : (int4_v)((int32_t)w_me.x,(int32_t)w_me.y,(int32_t)w_me.z,(int32_t)w_me.w); \
                int4_v bwb = hi16 ? (int4_v)((int32_t)w_me.x,(int32_t)w_me.y,(int32_t)w_me.z,(int32_t)w_me.w) \
                                  : (int4_v)((int32_t)wp0,(int32_t)wp1,(int32_t)wp2,(int32_t)wp3); \
                int8_v c = wmma_su_z(__builtin_bit_cast(int4_v, x2), bwa); \
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, __builtin_bit_cast(int4_v, x3), 0, bwb, c, 0); \
                float mf = -(dm_r * (float)mm1); \
                _Pragma("unroll") \
                for (int _i = 0; _i < (NACC); _i++) { \
                    iacc[_i] = mad_i24(c[_i], sc1, iacc[_i]); \
                    float se = readlane_f32(sqf1_me, (uint32_t)(_i * 2)); \
                    float so = readlane_f32(sqf1_me, (uint32_t)(_i * 2 + 1)); \
                    acc[_i] += mf * (hi16 ? so : se); \
                } \
            } \
            _Pragma("unroll") \
            for (int _i = 0; _i < (NACC); _i++) { \
                float xs_e = readlane_f32(xs_me, (uint32_t)(_i * 2)); \
                float xs_o = readlane_f32(xs_me, (uint32_t)(_i * 2 + 1)); \
                acc[_i] += (d_r * (hi16 ? xs_o : xs_e)) * (float)iacc[_i]; \
            } \
        } \
        w32 += 4u * 36u; \
    } \
    WMMA_V_REDUCE_STORE(NACC); \
}

DEFINE_WMMA_V_Q4K(v8, 4)
DEFINE_WMMA_V_Q4K(v16, 8)
