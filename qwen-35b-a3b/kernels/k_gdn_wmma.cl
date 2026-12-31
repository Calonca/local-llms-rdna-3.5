/* Gated DeltaNet state for prompts: 32 tokens at a time, with the matrix instruction (WMMA)
 *
 * For one head, the state S [128 key dims, 128 value dims] goes through each token t like this:
 *     S = decay_t S;  delta_t = beta_t (v_t - k_t S);  S = S + k_t^T delta_t;  out_t = q_t S
 * With S0 the state before the 32 tokens, G_t the summed log2 of the decays, and D_ts = 2^(G_t - G_s):
 *     (I + L) delta = beta (v - 2^G (K S0))        L_ts = beta_t D_ts (k_t . k_s) for s < t
 *     out           = 2^G (Q S0) + M delta         M_ts = D_ts (q_t . k_s)        for s <= t
 *     S             = 2^G_end S0 + sum_s 2^(G_end - G_s) k_s^T delta_s
 * so everything but the inverse of the small triangle (I + L) is a matrix product. S stays in registers with
 * 32 bits. The factors of the products have 16 bits, the sums 32.
 *
 * The chunks of 32 tokens and the inverse in blocks of 16 follow gdn_rec_b.comp in shifter-780m (Apache-2.0),
 * the rest is written for this engine. See THIRD_PARTY_NOTICES.md.
 *
 * In a product, lane r of each half of the wave gives row r of the first factor and column r of the second one.
 * The result has rows 2i + half and columns r, which is also the form of the second factor after packing. */

typedef float float8_g __attribute__((ext_vector_type(8)));
#define GMUL(A, B, ACC) __builtin_amdgcn_wmma_f32_16x16x16_f16_w32((A), (B), (ACC))
/* ACC += A B, done here. Without OPAQUE some compilers (clang 22) load the factors of many products first, and run
 * out of registers. */
#define GADD(A, B, ACC) do { (ACC) = GMUL((A), (B), (ACC)); OPAQUE(ACC); } while (0)

static inline half16_v gdn_pack(float8_g x, uint32_t hi16) {
    float p[8];
    #pragma unroll
    for (uint32_t i = 0; i < 8u; i++) p[i] = x[i];
    return pack_p8_to_half16(p, hi16);
}

/* Sum over the 16 lanes of the same half */
static inline float half_wave_sum(float v) {
    v += DPP_F32(v, 0x0b1);
    v += DPP_F32(v, 0x04e);
    v += DPP_F32(v, 0x141);
    v += DPP_F32(v, 0x140);
    return v;
}
static inline float half_wave_max(float v) {
    v = __builtin_elementwise_max(v, DPP_F32(v, 0x0b1));
    v = __builtin_elementwise_max(v, DPP_F32(v, 0x04e));
    v = __builtin_elementwise_max(v, DPP_F32(v, 0x141));
    v = __builtin_elementwise_max(v, DPP_F32(v, 0x140));
    return v;
}

/* Grid: (32 heads * 512, 1), groups of 512: 16 waves, and each holds 32 x 32 values of S */
__kernel __attribute__((reqd_work_group_size(512, 1, 1), amdgpu_waves_per_eu(8, 16))) /* two groups fit side by side */
void gdn_prompt_wmma(
    __global const float *qkv_conv,  /* [B, 8192]: Q[0..2047], K[2048..4095], V[4096..8191] */
    __global const float *qkvz,      /* [B, 12288]: z at offset 8192 */
    __global const float *ba,        /* [B, 64]: beta[0..31], alpha[32..63] */
    __global const float *ssm_dt,    /* [32] */
    __global const float *ssm_a,     /* [32] */
    __global const float *ssm_norm,  /* [128] */
    __global float       *ssm_state, /* [32, 128, 128] */
    __global act_q8_64   *out_q8,    /* [B, 64] */
    uint32_t B,
    float    eps)
{
    uint32_t h    = wg_x();
    uint32_t hk   = h & 15u;
    uint32_t lid0 = lid_x();
    uint32_t wave = __builtin_amdgcn_readfirstlane(lid0 >> 5);
    uint32_t wr   = wave >> 2, wc = wave & 3u;

    __local half16_v l_kq[2][8][32];   /* K, Q: [16-dim block][token][dim] */
    __local half16_v l_s[4][128];      /* first half of S: [16-row block][column][row]; later L_D and L_KT */
    __local float    l_kk[2][32][32];  /* K K^T, Q K^T */
    __local float    l_l[32][32];
    __local half16_v l_m[2][32];       /* M: [16-token block][row][column] */
    __local half16_v l_ai[2][32];      /* (I + L)^-1, same */
    __local float    l_t[3][16][16];
    __local float    l_g[32], l_b[32];
    __local float    l_red[2][16][4][2];
    #define L_D  (l_s)                 /* right sides, then delta: [16-token block][column][token] */
    #define L_KT (l_s + 2)             /* decayed keys: [16-token block][key dim][token] */

    /* This wave's part of S: rows wr * 32 + mi * 16 + 2i + hi16, columns wc * 32 + nj * 16 + id16 */
    #define S_AT(L) (ssm_state + (uint64_t)h * 16384u + (wr * 32u + (((L) >> 4) & 1u)) * 128u + wc * 32u + ((L) & 15u))
    const __global float *S_in = S_AT(lid0);
    float8_g S[2][2];
    #pragma unroll
    for (uint32_t mi = 0; mi < 2u; mi++)
        #pragma unroll
        for (uint32_t nj = 0; nj < 2u; nj++)
            #pragma unroll
            for (uint32_t i = 0; i < 8u; i++) S[mi][nj][i] = S_in[(mi * 16u + i * 2u) * 128u + nj * 16u];

    const float dt_h = ssm_dt[h], a_h = ssm_a[h] * 1.4426950408889634f;

    #pragma clang loop unroll(disable)
    for (uint32_t t0 = 0; t0 < B; t0 += 32u) {
        /* New for the compiler each time. Otherwise it keeps dozens of addresses in registers over the whole loop. */
        uint32_t lid = lid0;
        OPAQUE(lid);
        uint32_t lane = lid & 31u, id16 = lane & 15u, hi16 = lane >> 4;
        uint32_t nt = (B - t0 < 32u) ? (B - t0) : 32u;
        const __global float *qkv_t = qkv_conv + (uint64_t)t0 * 8192u;

        /* Decays and write gates. Tokens after the last one change nothing: no decay, zero vectors. */
        if (wave == 0u) {
            float g = 0.0f, b = 0.0f;
            if (lane < nt) {
                const __global float *bp = ba + (uint64_t)(t0 + lane) * 64u;
                b = fast_sigmoid(bp[h]);
                g = fast_softplus(bp[32u + h] + dt_h) * a_h;
            }
            l_g[lane] = g; l_b[lane] = b;
        }
        /* Keys and queries, one token per wave and pass, normalized */
        #pragma unroll
        for (uint32_t ps = 0; ps < 4u; ps++) {
            uint32_t t = wave + (ps & 1u) * 16u, isq = ps >> 1;
            float4_t x = (float4_t)(0.0f);
            if (t < nt) x = ((const __global float4_t *)(qkv_t + (uint64_t)t * 8192u + (isq ? 0u : 2048u) + hk * 128u))[lane];
            float n = fast_rsqrtf(wave32_sum(x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w) + eps);
            if (isq) n *= 0.08838834764831845f;
            x *= n;
            ((__local uint2_t *)&l_kq[isq][lane >> 2][t])[lane & 3u] =
                (uint2_t)((uint32_t)f32_to_f16(x.x) | ((uint32_t)f32_to_f16(x.y) << 16),
                          (uint32_t)f32_to_f16(x.z) | ((uint32_t)f32_to_f16(x.w) << 16));
        }
        wg_barrier();

        /* K K^T and Q K^T, and the running sums of the decays */
        if (wave < 8u) {
            uint32_t isq = wave >> 2, tr = (wave >> 1) & 1u, tc = wave & 1u;
            float8_g c = (float8_g)(0.0f);
            #pragma unroll
            for (uint32_t d = 0; d < 8u; d++)
                c = GMUL(l_kq[isq][d][tr * 16u + id16], l_kq[0][d][tc * 16u + id16], c);
            #pragma unroll
            for (uint32_t i = 0; i < 8u; i++) l_kk[isq][tr * 16u + i * 2u + hi16][tc * 16u + id16] = c[i];
        } else if (wave == 8u) {
            float sum = 0.0f;
            #pragma clang loop unroll(disable)
            for (uint32_t s = 0; s < 32u; s++) sum += (s <= lane) ? l_g[s] : 0.0f;
            IN_ORDER();
            l_red[0][lane & 15u][lane >> 4][0] = sum;
        }
        wg_barrier();
        if (wave == 8u) l_g[lane] = l_red[0][lane & 15u][lane >> 4][0];
        wg_barrier();
        const float g_end = l_g[31];

        /* L and M: two values per thread */
        {
            uint32_t r = lid >> 4, c = (lid & 15u) * 2u;
            float gr = l_g[r], br = l_b[r];
            #pragma unroll
            for (uint32_t u = 0; u < 2u; u++) {
                uint32_t s = c + u;
                float d = (s <= r) ? __builtin_elementwise_exp2(gr - l_g[s]) : 0.0f;
                l_l[r][s] = (s < r) ? br * d * l_kk[0][r][s] : 0.0f;
                ((__local uint16_t *)&l_m[s >> 4][r])[s & 15u] = f32_to_f16(d * l_kk[1][r][s]);
            }
        }

        /* Y = K S0 (waves 0 to 7) and Q S0 (8 to 15): 16 tokens and 32 columns per wave. S goes through local
         * memory in two halves of 64 rows. */
        float8_g Y[2];
        Y[0] = (float8_g)(0.0f); Y[1] = (float8_g)(0.0f);
        #pragma unroll
        for (uint32_t hs = 0; hs < 2u; hs++) {
            if (hs == 1u) wg_barrier();
            if ((wr >> 1) == hs) {
                #pragma unroll
                for (uint32_t mi = 0; mi < 2u; mi++)
                    #pragma unroll
                    for (uint32_t nj = 0; nj < 2u; nj++) {
                        IN_ORDER();
                        half16_v c = gdn_pack(S[mi][nj], hi16);
                        if (hi16 == 0u) l_s[(wr & 1u) * 2u + mi][wc * 32u + nj * 16u + id16] = c;
                    }
            }
            wg_barrier();
            #pragma unroll
            for (uint32_t d = 0; d < 4u; d++) {
                IN_ORDER();
                half16_v a = l_kq[wr >> 1][hs * 4u + d][(wr & 1u) * 16u + id16];
                GADD(a, l_s[d][wc * 32u + id16], Y[0]);
                GADD(a, l_s[d][wc * 32u + 16u + id16], Y[1]);
            }
        }
        wg_barrier();

        /* Right sides beta (v - 2^G Y), and the decayed keys by columns */
        if (wave < 8u) {
            #pragma unroll
            for (uint32_t nj = 0; nj < 2u; nj++) {
                float8_g r;
                #pragma unroll
                for (uint32_t i = 0; i < 8u; i++) {
                    uint32_t t = (wr & 1u) * 16u + hi16 + i * 2u, tv = (t < nt) ? t : 0u;
                    float v = qkv_t[(uint64_t)tv * 8192u + 4096u + h * 128u + wc * 32u + nj * 16u + id16];
                    r[i] = l_b[t] * (v - __builtin_elementwise_exp2(l_g[t]) * Y[nj][i]); /* beta is 0 after the last token */
                }
                half16_v c = gdn_pack(r, hi16);
                if (hi16 == 0u) L_D[wr][wc * 32u + nj * 16u + id16] = c;
            }
        } else {
            uint32_t x = lid - 256u, dim = x & 127u, tb = x >> 7;
            half16_v c;
            #pragma unroll
            for (uint32_t s = 0; s < 16u; s++) {
                uint32_t t = tb * 16u + s;
                float k = f16_to_f32(((const __local uint16_t *)&l_kq[0][dim >> 4][t])[dim & 15u]);
                c[s] = (half)(k * __builtin_elementwise_exp2(g_end - l_g[t]));
            }
            L_KT[tb][dim] = c;
        }

        /* (I + L)^-1 = [A00 0; A10 A11]: the two triangles, one column per thread */
        if (wave < 2u && lane < 16u) {
            uint32_t o = wave * 16u, c = lane;
            #pragma clang loop unroll(disable)
            for (uint32_t r = 0; r < 16u; r++) {
                float s = (r == c) ? 1.0f : 0.0f;
                #pragma clang loop unroll(disable)
                for (uint32_t k = 0; k < r; k++) s -= l_l[o + r][o + k] * l_t[wave][k][c];
                l_t[wave][r][c] = s;
            }
        }
        wg_barrier();
        if (lid < 256u) { /* L10 A00 */
            uint32_t r = lid >> 4, c = lid & 15u;
            float s = 0.0f;
            #pragma unroll 4
            for (uint32_t k = 0; k < 16u; k++) s += l_l[16u + r][k] * l_t[0][k][c];
            l_t[2][r][c] = s;
        }
        wg_barrier();
        if (lid < 256u) { /* A10 = -A11 (L10 A00) */
            uint32_t r = lid >> 4, c = lid & 15u;
            float s = 0.0f;
            #pragma unroll 4
            for (uint32_t k = 0; k < 16u; k++) s -= l_t[1][r][k] * l_t[2][k][c];
            ((__local uint16_t *)&l_ai[0][r])[c]        = f32_to_f16(l_t[0][r][c]);
            ((__local uint16_t *)&l_ai[1][r])[c]        = 0u;
            ((__local uint16_t *)&l_ai[0][16u + r])[c]  = f32_to_f16(s);
            ((__local uint16_t *)&l_ai[1][16u + r])[c]  = f32_to_f16(l_t[1][r][c]);
        }
        wg_barrier();

        /* delta */
        {
            uint32_t tb = wave >> 3, cb = wave & 7u;
            float8_g d = (float8_g)(0.0f);
            #pragma unroll
            for (uint32_t s = 0; s < 2u; s++) d = GMUL(l_ai[s][tb * 16u + id16], L_D[s][cb * 16u + id16], d);
            half16_v c = gdn_pack(d, hi16);
            wg_barrier();
            if (hi16 == 0u) L_D[tb][cb * 16u + id16] = c;
        }
        wg_barrier();

        /* The new state */
        {
            float ge = __builtin_elementwise_exp2(g_end);
            #pragma unroll
            for (uint32_t mi = 0; mi < 2u; mi++) {
                #pragma unroll
                for (uint32_t nj = 0; nj < 2u; nj++) S[mi][nj] *= ge;
            }
            #pragma unroll
            for (uint32_t s = 0; s < 2u; s++) {
                IN_ORDER();
                half16_v d0 = L_D[s][wc * 32u + id16], d1 = L_D[s][wc * 32u + 16u + id16];
                #pragma unroll
                for (uint32_t mi = 0; mi < 2u; mi++) {
                    IN_ORDER();
                    half16_v k = L_KT[s][wr * 32u + mi * 16u + id16];
                    GADD(k, d0, S[mi][0]);
                    GADD(k, d1, S[mi][1]);
                }
            }
        }

        /* The output: norm, gate and rounding. Waves 8 to 15 have 16 tokens and 32 columns each. */
        if (wave >= 8u) {
            #pragma unroll
            for (uint32_t i = 0; i < 8u; i++) {
                float e = __builtin_elementwise_exp2(l_g[(wr & 1u) * 16u + hi16 + i * 2u]);
                Y[0][i] *= e; Y[1][i] *= e;
            }
            #pragma unroll
            for (uint32_t s = 0; s < 2u; s++) {
                IN_ORDER();
                half16_v a = l_m[s][(wr & 1u) * 16u + id16];
                GADD(a, L_D[s][wc * 32u + id16], Y[0]);
                GADD(a, L_D[s][wc * 32u + 16u + id16], Y[1]);
            }
            #pragma unroll
            for (uint32_t i = 0; i < 8u; i++) {
                IN_ORDER();
                float s = half_wave_sum(Y[0][i] * Y[0][i] + Y[1][i] * Y[1][i]);
                if (id16 == 0u) l_red[wr & 1u][i * 2u + hi16][wc][0] = s;
            }
        }
        wg_barrier();
        OPAQUE(lid);
        lane = lid & 31u; id16 = lane & 15u; hi16 = lane >> 4;
        float amax[8], sum[8];
        if (wave >= 8u) {
            float nw[2];
            nw[0] = ssm_norm[wc * 32u + id16]; nw[1] = ssm_norm[wc * 32u + 16u + id16];
            #pragma unroll
            for (uint32_t i = 0; i < 8u; i++) {
                IN_ORDER();
                __local float *rp = &l_red[wr & 1u][i * 2u + hi16][0][0];
                float inv = fast_rsqrtf((rp[0] + rp[2] + rp[4] + rp[6]) * (1.0f / 128.0f) + eps);
                uint32_t t = (wr & 1u) * 16u + hi16 + i * 2u, tv = (t < nt) ? t : 0u;
                const __global float *zp = qkvz + (uint64_t)(t0 + tv) * 12288u + 8192u + h * 128u + wc * 32u + id16;
                Y[0][i] *= inv * nw[0] * fast_sigmoid(zp[0]);
                Y[1][i] *= inv * nw[1] * fast_sigmoid(zp[16]);
                amax[i] = half_wave_max(__builtin_elementwise_max(fast_fabsf(Y[0][i]), fast_fabsf(Y[1][i])));
                sum[i]  = half_wave_sum(Y[0][i] + Y[1][i]);
                OPAQUE(amax[i]); OPAQUE(sum[i]);
            }
        }
        wg_barrier(); /* all have read the first sums */
        if (wave >= 8u && id16 == 0u) {
            #pragma unroll
            for (uint32_t i = 0; i < 8u; i++) {
                l_red[wr & 1u][i * 2u + hi16][wc][0] = amax[i];
                l_red[wr & 1u][i * 2u + hi16][wc][1] = sum[i];
            }
        }
        wg_barrier();
        if (wave >= 8u) {
            #pragma unroll
            for (uint32_t i = 0; i < 8u; i++) {
                uint32_t t = (wr & 1u) * 16u + hi16 + i * 2u;
                if (t < nt) {
                    __local float *rp = &l_red[wr & 1u][i * 2u + hi16][wc & 2u][0]; /* 64 columns are two waves */
                    float am  = __builtin_elementwise_max(rp[0], rp[2]);
                    float inv = (am > 1e-12f) ? (127.0f / am) : 0.0f;
                    __global act_q8_64 *qd = out_q8 + (uint64_t)(t0 + t) * 64u + h * 2u + (wc >> 1);
                    if (id16 == 0u && (wc & 1u) == 0u) { qd->scale = am * (1.0f / 127.0f); qd->sum_x = rp[1] + rp[3]; }
                    __global int8_t *qb = (__global int8_t *)qd->qs + (wc & 1u) * 32u + id16;
                    #pragma unroll
                    for (uint32_t nj = 0; nj < 2u; nj++) {
                        float v = Y[nj][i];
                        int q = (int)(v * inv + (v >= 0.0f ? 0.5f : -0.5f));
                        if (q > 127) q = 127; else if (q < -127) q = -127;
                        qb[nj * 16u] = (int8_t)q;
                    }
                }
            }
        }
        if (t0 + 32u < B) wg_barrier();
    }

    OPAQUE(lid0); /* so that the address is not kept in registers over the loop */
    __global float *S_out = S_AT(lid0);
    #pragma unroll
    for (uint32_t mi = 0; mi < 2u; mi++)
        #pragma unroll
        for (uint32_t nj = 0; nj < 2u; nj++)
            #pragma unroll
            for (uint32_t i = 0; i < 8u; i++) S_out[(mi * 16u + i * 2u) * 128u + nj * 16u] = S[mi][nj][i];
    #undef S_AT
    #undef L_D
    #undef L_KT
}
