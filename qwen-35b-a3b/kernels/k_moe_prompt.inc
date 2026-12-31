/* The expert kernels for prompts, for one weight format. k_moe_prompt.cl includes this once per format, with
 *   FMT(name)     the kernel's name for this format
 *   BLK_BYTES     size of a block of 256 weights
 *   BLK_WORDS     32-bit words of a block after its first 2 bytes, which are the block's scale
 *   GRID_T, GRID_N, GRID     type, length and name of the table of weight groups
 *   MIN_WAVES     8 gives at most 128 registers, so two groups fit side by side; 7 gives 144
 *   DECODE        block words, 32 weights of 8, block scale, table -> 8 words with 4 weights each, and 2 scales */

/* gate and up: hidden = silu(gate x) * (up x), as 8-bit values.
 * Grid: (4 * 256, experts), groups of 256 = 8 waves. A wave makes 16 rows, for 32 tokens at a time. */
__kernel __attribute__((reqd_work_group_size(256, 1, 1), amdgpu_waves_per_eu(MIN_WAVES, 16)))
void FMT(moe_gu_prompt)(
    __global const uint8_t   *W_gate,
    __global const uint8_t   *W_up,
    __global const act_q8_64 *X_q8,
    __global const uint32_t  *n_uniq_ptr,
    __global const uint32_t  *uniq_exp_id,
    __global const uint32_t  *uniq_tok_cnt,
    __global const uint32_t  *uniq_exp_off,
    __global const uint32_t  *uniq_tok_idx,
    __global const uint32_t  *uniq_tok_slot,
    __global act_q8_64       *moe_hid_q8)
{
    uint32_t u = wg_y();
    if (u >= n_uniq_ptr[0]) return;
    uint32_t lid = lid_x(), wave = __builtin_amdgcn_readfirstlane(lid >> 5), lane = lid & 31u;
    uint32_t id16 = lane & 15u, hi16 = lane >> 4;
    uint32_t cnt = __builtin_amdgcn_readfirstlane(uniq_tok_cnt[u]), off = __builtin_amdgcn_readfirstlane(uniq_exp_off[u]);
    uint64_t exp_base = (uint64_t)__builtin_amdgcn_readfirstlane(uniq_exp_id[u]) * (512u * 8u * (uint64_t)BLK_BYTES);
    uint32_t lid0 = lid;

    __local GRID_T   l_grid[GRID_N];
    __local uint4_t  l_xq[2][4][4][32]; /* inputs of this block and of the next one: [64 values][16 values][token] */
    __local float4_t l_xs[2][4][8];     /* see XS_AT */
    __local uint32_t l_tok[32];
    __local float    l_red[32][8][2];

    for (uint32_t i = lid; i < GRID_N; i += 256u) l_grid[i] = GRID[i];

    #pragma clang loop unroll(disable)
    for (uint32_t c0 = 0; c0 < cnt; c0 += 32u) {
        uint32_t cn = (cnt - c0 < 32u) ? (cnt - c0) : 32u;
        bool two = cn > 16u;
        if (lid < 32u) l_tok[lid] = (lid < cn) ? uniq_tok_idx[off + c0 + lid] : 0xffffffffu;
        wg_barrier();

        /* A thread loads 32 of the 64 values of one of 32 * 4 parts. Missing tokens have the scale 0. */
        uint32_t x_t = lid & 31u, x_g = (lid >> 5) & 3u, x_h = (lid >> 7) * 2u;
        uint32_t tok = l_tok[x_t];
        bool     has = tok != 0xffffffffu;
        const __global act_q8_64 *xp = X_q8 + (uint64_t)(has ? tok : 0u) * 32u + x_g;
        {
            const __global uint4_t *q = (const __global uint4_t *)xp->qs + x_h;
            l_xq[0][x_g][x_h][x_t] = q[0]; l_xq[0][x_g][x_h + 1u][x_t] = q[1];
            if (x_h == 0u) ((__local float *)l_xs[0][x_g])[XS_AT(x_t)] = has ? xp->scale : 0.0f;
        }

        float g0[8], g1[8], u0[8], u1[8]; /* sums for tokens 2i + hi16 and 16 + 2i + hi16 */
        #pragma unroll
        for (uint32_t i = 0; i < 8u; i++) { g0[i] = 0.0f; g1[i] = 0.0f; u0[i] = 0.0f; u1[i] = 0.0f; }

        #pragma clang loop unroll(disable)
        for (uint32_t bi = 0; bi < 8u; bi++) {
            /* New for the compiler in each round. Otherwise it keeps many addresses in registers. */
            lid = lid0;
            OPAQUE(lid);
            lane = lid & 31u; id16 = lane & 15u; hi16 = lane >> 4;
            x_t = lane; x_g = (lid >> 5) & 3u; x_h = (lid >> 7) * 2u;
            uint32_t at = ((wg_x() * 128u + wave * 16u + id16) * 8u + bi) * BLK_BYTES;
            const __global uint8_t *bg = W_gate + exp_base + at;
            const __global uint8_t *bu = W_up   + exp_base + at;
            uint32_t dg[BLK_WORDS], du[BLK_WORDS];
            LOAD_BLOCK(dg, bg);
            LOAD_BLOCK(du, bu);
            float sg = iq_block_d_std(bg), su = iq_block_d_std(bu);
            uint4_t n0 = (uint4_t)(0u), n1 = (uint4_t)(0u);
            float ns = 0.0f;
            if (bi < 7u) {
                uint32_t tk = l_tok[x_t];
                const __global act_q8_64 *xn = X_q8 + (uint64_t)(tk != 0xffffffffu ? tk : 0u) * 32u + (bi + 1u) * 4u + x_g;
                const __global uint4_t *q = (const __global uint4_t *)xn->qs + x_h;
                n0 = q[0]; n1 = q[1];
                ns = (tk != 0xffffffffu) ? xn->scale : 0.0f;
            }
            wg_barrier();
            uint32_t b = bi & 1u;
            if (bi < 7u) { /* nobody reads the other half any more */
                l_xq[b ^ 1u][x_g][x_h][x_t] = n0; l_xq[b ^ 1u][x_g][x_h + 1u][x_t] = n1;
                if (x_h == 0u) ((__local float *)l_xs[b ^ 1u][x_g])[XS_AT(x_t)] = ns;
            }
            #pragma unroll
            for (uint32_t gi = 0; gi < 4u; gi++) {
                #pragma unroll
                for (uint32_t h = 0; h < 2u; h++) {
                    /* First gate, then up, for one lane's 16 rows and tokens 0 to 15 and 16 to 31 */
                    uint32_t w[8];
                    float e0, e1;
                    IN_ORDER(); /* otherwise the compiler decodes everything first and runs out of registers */
                    DECODE(dg, gi * 2u + h, sg, l_grid, w, &e0, &e1);
                    MOE_ADD(g0, l_xq[b][gi][h * 2u][id16], l_xq[b][gi][h * 2u + 1u][id16], w, e0, e1, l_xs[b][gi] + hi16 * 2u);
                    if (two) MOE_ADD(g1, l_xq[b][gi][h * 2u][16u + id16], l_xq[b][gi][h * 2u + 1u][16u + id16], w, e0, e1, l_xs[b][gi] + 4u + hi16 * 2u);
                    IN_ORDER();
                    DECODE(du, gi * 2u + h, su, l_grid, w, &e0, &e1);
                    MOE_ADD(u0, l_xq[b][gi][h * 2u][id16], l_xq[b][gi][h * 2u + 1u][id16], w, e0, e1, l_xs[b][gi] + hi16 * 2u);
                    if (two) MOE_ADD(u1, l_xq[b][gi][h * 2u][16u + id16], l_xq[b][gi][h * 2u + 1u][16u + id16], w, e0, e1, l_xs[b][gi] + 4u + hi16 * 2u);
                }
            }
        }

        uint32_t row = wg_x() * 128u + wave * 16u + id16;
        /* The largest value and the sum of each token's 64 rows, which are 4 waves */
        #pragma unroll
        for (uint32_t i = 0; i < 16u; i++) {
            bool second = i >= 8u;
            float v = second ? fast_silu(g1[i - 8u]) * u1[i - 8u] : fast_silu(g0[i]) * u0[i];
            if (second) u1[i - 8u] = v; else u0[i] = v;
            float m = half_wave_max(fast_fabsf(v)), s = half_wave_sum(v);
            if (id16 == 0u) { l_red[i * 2u + hi16][wave][0] = m; l_red[i * 2u + hi16][wave][1] = s; }
        }
        wg_barrier();
        #pragma unroll
        for (uint32_t i = 0; i < 16u; i++) {
            uint32_t t = i * 2u + hi16;
            if (t < cn) {
                __local float *r = &l_red[t][wave & 4u][0];
                float m   = __builtin_elementwise_max(__builtin_elementwise_max(r[0], r[2]), __builtin_elementwise_max(r[4], r[6]));
                float inv = (m > 1e-12f) ? (127.0f / m) : 0.0f;
                float v   = (i >= 8u) ? u1[i - 8u] : u0[i];
                __global act_q8_64 *d = moe_hid_q8 + (uint64_t)uniq_tok_slot[off + c0 + t] * 8u + (row >> 6);
                if (id16 == 0u && (wave & 3u) == 0u) { d->scale = m * (1.0f / 127.0f); d->sum_x = r[1] + r[3] + r[5] + r[7]; }
                int q = (int)(v * inv + (v >= 0.0f ? 0.5f : -0.5f));
                if (q > 127) q = 127; else if (q < -127) q = -127;
                ((__global int8_t *)d->qs)[row & 63u] = (int8_t)q;
            }
        }
        if (c0 + 32u < cnt) wg_barrier();
    }
}

/* down: the hidden values back to 2,048, times the router's weight.
 * Grid: (16 * 256, experts), groups of 256 = 8 waves. A row has only two blocks, which stay in registers. */
__kernel __attribute__((reqd_work_group_size(256, 1, 1), amdgpu_waves_per_eu(MIN_WAVES, 16)))
void FMT(moe_dn_prompt)(
    __global const uint8_t   *W_down,
    __global const act_q8_64 *moe_hid_q8,
    __global const uint32_t  *n_uniq_ptr,
    __global const uint32_t  *uniq_exp_id,
    __global const uint32_t  *uniq_tok_cnt,
    __global const uint32_t  *uniq_exp_off,
    __global const uint32_t  *uniq_tok_slot,
    __global const float     *uniq_tok_w,
    __global uint16_t        *moe_part)   /* 16-bit floats, for moe_sum_prompt */
{
    uint32_t u = wg_y();
    if (u >= n_uniq_ptr[0]) return;
    uint32_t lid = lid_x(), wave = __builtin_amdgcn_readfirstlane(lid >> 5), lane = lid & 31u;
    uint32_t id16 = lane & 15u, hi16 = lane >> 4;
    uint32_t cnt = __builtin_amdgcn_readfirstlane(uniq_tok_cnt[u]), off = __builtin_amdgcn_readfirstlane(uniq_exp_off[u]);
    uint32_t row = wg_x() * 128u + wave * 16u + id16;
    const __global uint8_t *b0 = W_down + ((uint64_t)uniq_exp_id[u] * 2048u + row) * (2u * (uint64_t)BLK_BYTES);

    __local GRID_T   l_grid[GRID_N];
    __local uint4_t  l_xq[8][4][32]; /* [64 values][16 values][token] */
    __local float4_t l_xs[8][8];     /* see XS_AT */
    __local uint32_t l_slot[32];
    __local float    l_rw[32];

    for (uint32_t i = lid; i < GRID_N; i += 256u) l_grid[i] = GRID[i];
    uint32_t d0[BLK_WORDS], d1[BLK_WORDS];
    LOAD_BLOCK(d0, b0);
    LOAD_BLOCK(d1, b0 + BLK_BYTES);
    float ds[2];
    ds[0] = iq_block_d_std(b0); ds[1] = iq_block_d_std(b0 + BLK_BYTES);

    uint32_t lid0 = lid, x_t = lid & 31u, x_g = lid >> 5;
    uint4_t  n0, n1, n2, n3;
    float    ns, nw;
    uint32_t nslot;
    #define LOAD_TOKENS(FIRST) do { \
        n0 = (uint4_t)(0u); n1 = n0; n2 = n0; n3 = n0; ns = 0.0f; nw = 0.0f; nslot = 0xffffffffu; \
        if ((FIRST) + x_t < cnt) { \
            nslot = uniq_tok_slot[off + (FIRST) + x_t]; \
            nw    = uniq_tok_w[off + (FIRST) + x_t]; \
            const __global act_q8_64 *xp = moe_hid_q8 + (uint64_t)nslot * 8u + x_g; \
            const __global uint4_t *q = (const __global uint4_t *)xp->qs; \
            n0 = q[0]; n1 = q[1]; n2 = q[2]; n3 = q[3]; \
            ns = xp->scale; \
        } \
    } while (0)
    LOAD_TOKENS(0u);
    #pragma clang loop unroll(disable)
    for (uint32_t c0 = 0; c0 < cnt; c0 += 32u) {
        lid = lid0;
        OPAQUE(lid); /* as above */
        lane = lid & 31u; id16 = lane & 15u; hi16 = lane >> 4; x_t = lane; x_g = lid >> 5;
        row = wg_x() * 128u + wave * 16u + id16;
        l_xq[x_g][0][x_t] = n0; l_xq[x_g][1][x_t] = n1; l_xq[x_g][2][x_t] = n2; l_xq[x_g][3][x_t] = n3;
        ((__local float *)l_xs[x_g])[XS_AT(x_t)] = ns;
        if (x_g == 0u) { l_slot[x_t] = nslot; l_rw[x_t] = nw; }
        LOAD_TOKENS(c0 + 32u); /* the next ones arrive during the products */
        wg_barrier();
        bool two = cnt - c0 > 16u;
        float a0[8], a1[8];
        #pragma unroll
        for (uint32_t i = 0; i < 8u; i++) { a0[i] = 0.0f; a1[i] = 0.0f; }
        #pragma unroll
        for (uint32_t gi = 0; gi < 8u; gi++) {
            #pragma unroll
            for (uint32_t h = 0; h < 2u; h++) {
                uint32_t w[8];
                float e0, e1;
                IN_ORDER();
                if (gi < 4u) DECODE(d0, gi * 2u + h, ds[0], l_grid, w, &e0, &e1);
                else         DECODE(d1, (gi - 4u) * 2u + h, ds[1], l_grid, w, &e0, &e1);
                MOE_ADD(a0, l_xq[gi][h * 2u][id16], l_xq[gi][h * 2u + 1u][id16], w, e0, e1, l_xs[gi] + hi16 * 2u);
                if (two) MOE_ADD(a1, l_xq[gi][h * 2u][16u + id16], l_xq[gi][h * 2u + 1u][16u + id16], w, e0, e1, l_xs[gi] + 4u + hi16 * 2u);
            }
        }
        #pragma unroll
        for (uint32_t i = 0; i < 16u; i++) {
            uint32_t t = i * 2u + hi16, slot = l_slot[t];
            float v = (i >= 8u) ? a1[i - 8u] : a0[i];
            if (slot != 0xffffffffu) moe_part[(uint64_t)slot * 2048u + row] = f32_to_f16(v * l_rw[t]);
        }
        if (c0 + 32u < cnt) wg_barrier();
    }
}
#undef LOAD_TOKENS
#undef FMT
#undef BLK_BYTES
#undef BLK_WORDS
#undef MIN_WAVES
#undef GRID_T
#undef GRID_N
#undef GRID
#undef DECODE
