/* Part of test_kernels.c: the kernels of the drafter (kernels/drafter.cl) */

static uint16_t f32_to_bf16(float x) { uint32_t u; memcpy(&u, &x, 4); return (uint16_t)(u >> 16); }
static double bf16_value(uint16_t v) { uint32_t u = (uint32_t)v << 16; float f; memcpy(&f, &u, 4); return f; }

static void test_drafter_parts(void) {
    enum { N = 100, TOKENS = 16, TAPS = 3 }; /* the last group of rows is not full */
    float *x = gpu_random(D * TOKENS, 0, 2), *w = gpu_random(D, 1, 0.5f), *res = gpu_random(D * TOKENS, 0, 1);
    float *dyn = gpu_random(D / 4 * TOKENS, 0, 1), *base = gpu_random(4 * D, 0, 1), *out = gpu_alloc((D * TOKENS + D) * 4);
    act64 *q = gpu_alloc((D / 64 * TOKENS * TAPS + 1) * sizeof(act64));
    double *want = calloc(D * TOKENS, sizeof(double)), *sum = calloc(D * TOKENS, sizeof(double));

    struct { void *x, *out; uint32_t D, n, taps, tap; } t = { x, q, D, 3, TAPS, 1 };
    run("drafter_tap", D / 64, 3, 32, &t, sizeof(t));
    for (int i = 0; i < 3; i++) {
        for (int k = 0; k < D; k++) want[k] = x[i * D + k];
        check_act64(i ? "" : "drafter_tap", q + (i * TAPS + 1) * (D / 64), want, D);
        for (int k = 0; k < D / 64; k++) if (q[i * TAPS * (D / 64) + k].scale != 0 || q[(i * TAPS + 2) * (D / 64) + k].scale != 0) { report("  the other parts", 1, 0, "changed"); break; }
    }

    uint16_t *W = gpu_alloc(N * D * 2);
    float *Y = gpu_alloc((N * TOKENS + N) * 4);
    for (int i = 0; i < N * D; i++) W[i] = f32_to_bf16(rnd());
    struct { void *W, *X, *Y; uint32_t N, K, n; } m = { W, x, Y, N, D, TOKENS };
    run("dense_bf16", (N + 7) / 8, 1, 256, &m, sizeof(m));
    for (int b = 0; b < TOKENS; b++) for (int r = 0; r < N; r++) {
        double s = 0;
        for (int k = 0; k < D; k++) s += bf16_value(W[r * D + k]) * x[b * D + k];
        want[b * N + r] = s;
    }
    check_floats("dense_bf16", Y, want, N * TOKENS, 1e-5);
    check_untouched(Y + N * TOKENS, N);

    struct { void *x, *w, *out, *q; uint32_t D, n; float eps; } o = { x, w, out, q, D, 3, 1e-5f };
    run("drafter_norm", 1, 3, 256, &o, sizeof(o));
    double line[D];
    for (int b = 0; b < 3; b++) {
        for (int k = 0; k < D; k++) line[k] = x[b * D + k];
        rms_norm(want + b * D, line, w, D, 1e-5);
    }
    check_floats("drafter_norm", out, want, D * 3, 1e-5);
    check_act64("", q, want, D * 3);

    /* the first token has none before it */
    for (int side = 0; side < 2; side++) for (int b = 0; b < TOKENS; b++) for (int k = 0; k < D; k++) {
        double v = (base[(side * 2) * D + k] + dyn[(b * 4 + side * 2) * (D / 16) + k / 16]) * x[b * D + k];
        if (b) v += (base[(side * 2 + 1) * D + k] + dyn[(b * 4 + side * 2 + 1) * (D / 16) + k / 16]) * x[(b - 1) * D + k];
        (side ? sum : want)[b * D + k] = v + (side ? res[b * D + k] : 0);
    }
    struct { void *x, *dyn, *base, *out; uint32_t D, n; } before = { x, dyn, base, q, D, TOKENS };
    run("drafter_mix_before", D / 64, TOKENS, 32, &before, sizeof(before));
    check_act64("drafter_mix_before", q, want, D * TOKENS);

    float *start = malloc(D * TOKENS * 4);
    memcpy(start, res, D * TOKENS * 4);
    for (uint32_t skip = 0; skip < 2; skip++) {
        memcpy(res, start, D * TOKENS * 4);
        memset(out, 0, (D * TOKENS + D) * 4);
        struct { void *x, *dyn, *base, *res, *w, *out, *q; uint32_t D, n, skip; float eps; } after = { x, dyn, base, res, w, out, q, D, TOKENS, skip, 1e-5f };
        run("drafter_mix_after", 1, TOKENS, 256, &after, sizeof(after));
        for (uint32_t b = skip; b < TOKENS; b++) rms_norm(want + (b - skip) * D, sum + b * D, w, D, 1e-5);
        check_floats(skip ? "  without the first token" : "drafter_mix_after", out, want, D * (TOKENS - skip), 1e-5);
        check_act64("", q, want, D * (TOKENS - skip));
        check_floats("  the sum", res + skip * D, sum + skip * D, D * (TOKENS - skip), 1e-6);
        check_untouched(out + D * (TOKENS - skip), D);
    }
    free(want); free(sum); free(start);
    void *all[] = { x, w, res, dyn, base, out, q, W, Y };
    for (int i = 0; i < 9; i++) drm_rt_free(&rt, all[i]);
}

enum { D_RING = 4096, D_KV = 1024, D_Q = 4096 };

/* Norm and rotation of one head. The angle is worked out in 32-bit floats, as in the kernel. */
static void drafter_turn(double *out, const float *x, const float *w, uint32_t pos) {
    double y[128];
    for (int i = 0; i < 128; i++) y[i] = x[i];
    rms_norm(y, y, w, 128, 1e-5);
    for (int i = 0; i < 64; i++) {
        float turns = (float)pos * exp2f(-((float)i / 64) * log2f(500000)) * 0.15915494309189535f;
        double a = 2 * M_PI * (turns - floorf(turns));
        out[i] = y[i] * cos(a) - y[i + 64] * sin(a);
        out[i + 64] = y[i] * sin(a) + y[i + 64] * cos(a);
    }
}

static void test_drafter_attention(void) {
    enum { TOKENS = 16 };
    float *Q = gpu_random(TOKENS * D_Q, 0, 2), *K = gpu_random(TOKENS * D_KV, 0, 2), *V = gpu_random(TOKENS * D_KV, 0, 2);
    float *qn = gpu_random(128, 1, 0.5f), *kn = gpu_random(128, 1, 0.5f);
    uint16_t *ring = gpu_alloc(D_RING * D_KV * 2 * 2);
    act64 *out = gpu_alloc((TOKENS * 64 + 1) * sizeof(act64));
    double *want = malloc(TOKENS * D_Q * sizeof(double)), *want_k = malloc(TOKENS * D_KV * sizeof(double));
    float *got = malloc(TOKENS * D_KV * sizeof(float));

    /* the text: over the end of the ring */
    for (int t = 0; t < TOKENS; t++) for (int h = 0; h < 8; h++) drafter_turn(want_k + (t * 8 + h) * 128, K + (t * 8 + h) * 128, kn, 4090 + t);
    struct { void *Q, *K, *V, *qn, *kn, *ring; uint32_t pos, n; float eps, base; } r = { NULL, K, V, NULL, kn, ring, 4090, TOKENS, 1e-5f, 500000 };
    run("drafter_rope", 8, TOKENS, 64, &r, sizeof(r));
    for (int part = 0; part < 2; part++) {
        for (int t = 0; t < TOKENS; t++) for (int i = 0; i < D_KV; i++) {
            got[t * D_KV + i] = muse_fp16_to_f32(ring[(size_t)part * D_RING * D_KV + (4090 + t) % D_RING * D_KV + i]);
            if (part) want_k[t * D_KV + i] = V[t * D_KV + i];
        }
        check_floats(part ? "  values" : "drafter_rope, keys of the text", got, want_k, TOKENS * D_KV, 2e-3); /* 16-bit floats */
    }
    /* the block */
    for (int t = 0; t < TOKENS; t++) {
        for (int h = 0; h < 8; h++) drafter_turn(want_k + (t * 8 + h) * 128, K + (t * 8 + h) * 128, kn, 100 + t);
        for (int h = 0; h < 32; h++) drafter_turn(want + (t * 32 + h) * 128, Q + (t * 32 + h) * 128, qn, 100 + t);
    }
    r.Q = Q; r.qn = qn; r.ring = NULL; r.pos = 100;
    run("drafter_rope", 40, TOKENS, 64, &r, sizeof(r));
    check_floats("drafter_rope, keys of the block", K, want_k, TOKENS * D_KV, 1e-3);
    check_floats("  queries", Q, want, TOKENS * D_Q, 1e-3);

    for (size_t i = 0; i < (size_t)D_RING * D_KV * 2; i++) ring[i] = muse_f32_to_fp16(rnd() * 2);
    static const struct { const char *name; uint32_t pos, n; } cases[] = {
        { "drafter_attention, start of a text", 0, 8 }, { "  300 tokens", 300, 16 }, { "  window begins inside the block", 2040, 16 }, { "  over the end of the ring", 5000, 8 } };
    for (int c = 0; c < 4; c++) {
        const uint32_t pos0 = cases[c].pos, n = cases[c].n;
        struct { void *Q, *K, *V, *ring, *out; uint32_t pos, n; } a = { Q, K, V, ring, out, pos0, n };
        run("drafter_attention", 8, n, 256, &a, sizeof(a));
        #pragma omp parallel for
        for (uint32_t t = 0; t < n; t++) for (int h = 0; h < 32; h++) {
            uint32_t pos = pos0 + t, first = pos >= 2047 ? pos - 2047 : 0, end = pos0 + n;
            double total = 0, most = -INFINITY, o[128] = { 0 }, *score = malloc((end - first) * sizeof(double));
            for (int pass = 0; pass < 2; pass++) for (uint32_t p = first; p < end; p++) {
                double s = 0;
                #define AT(RING, BLOCK, i) (p < pos0 ? muse_fp16_to_f32((RING)[(size_t)(p % D_RING) * D_KV + h / 4 * 128 + (i)]) : (BLOCK)[(p - pos0) * D_KV + h / 4 * 128 + (i)])
                if (pass == 0) {
                    for (int i = 0; i < 128; i++) s += Q[(t * 32 + h) * 128 + i] * AT(ring, K, i);
                    score[p - first] = s / sqrt(128);
                    most = fmax(most, score[p - first]);
                } else {
                    double e = exp(score[p - first] - most);
                    total += e;
                    for (int i = 0; i < 128; i++) o[i] += e * AT(ring + (size_t)D_RING * D_KV, V, i);
                }
                #undef AT
            }
            for (int i = 0; i < 128; i++) want[(t * 32 + h) * 128 + i] = o[i] / total;
            free(score);
        }
        check_act64(cases[c].name, out, want, n * D_Q);
    }
    free(want); free(want_k); free(got);
    void *all[] = { Q, K, V, qn, kn, ring, out };
    for (int i = 0; i < 7; i++) drm_rt_free(&rt, all[i]);
}
