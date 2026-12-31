/* Part of test_engine.c: a made-up drafter for the made-up model. Its guesses are always wrong, so some
 * tests replace them by guesses that are right. */
#include "muse_drafter.h"

static const char *drafter_path = "build/test_drafter.gguf";

enum { DRAFTER_N = 2, N_TAPS = 2, MASK = 77, D_TENSORS = 6 + DRAFTER_N * 15 };
static made_tensor dt[D_TENSORS];

static void drafter_add(int *n, int layer, const char *name, uint32_t type, uint32_t N, uint32_t K) {
    made_tensor *t = &dt[(*n)++];
    *t = (made_tensor){ .type = type, .N = N, .K = K };
    if (layer < 0) snprintf(t->name, sizeof(t->name), "%s", name);
    else snprintf(t->name, sizeof(t->name), "blk.%d.%s", layer, name);
    if (type != MUSE_T_BF16) { made_fill(t); return; }
    /* The tables of the selector are as large as needed to change some guesses */
    const float size = layer < 0 && N == VOCAB ? 3 : 0.05f;
    uint16_t *w = malloc((size_t)N * K * 2);
    for (size_t i = 0; i < (size_t)N * K; i++) { float v = size * rnd(); uint32_t u; memcpy(&u, &v, 4); w[i] = (uint16_t)(u >> 16); }
    t->data = (uint8_t *)w;
}

static void make_drafter(void) {
    int n = 0;
    drafter_add(&n, -1, "fc.weight", MUSE_T_Q4_K, WIDTH, N_TAPS * WIDTH);
    drafter_add(&n, -1, "enc.output_norm.weight", MUSE_T_F32, 1, WIDTH);
    drafter_add(&n, -1, "output_norm.weight", MUSE_T_F32, 1, WIDTH);
    drafter_add(&n, -1, "selector_hidden.weight", MUSE_T_BF16, 256, WIDTH);
    drafter_add(&n, -1, "selector_predecessor.weight", MUSE_T_BF16, VOCAB, 256);
    drafter_add(&n, -1, "selector_successor.weight", MUSE_T_BF16, VOCAB, 256);
    for (int l = 0; l < DRAFTER_N; l++) {
        const struct { const char *name; uint32_t N, K; } mats[] = {
            { "attn_q.weight", 4096, WIDTH }, { "attn_k.weight", 1024, WIDTH }, { "attn_v.weight", 1024, WIDTH }, { "attn_output.weight", WIDTH, 4096 },
            { "ffn_gate.weight", FF, WIDTH }, { "ffn_up.weight", FF, WIDTH }, { "ffn_down.weight", WIDTH, FF } };
        for (int i = 0; i < 7; i++) drafter_add(&n, l, mats[i].name, MUSE_T_Q4_K, mats[i].N, mats[i].K);
        drafter_add(&n, l, "attn_conv_proj.weight", MUSE_T_BF16, WIDTH / 4, WIDTH);
        drafter_add(&n, l, "ffn_conv_proj.weight", MUSE_T_BF16, WIDTH / 4, WIDTH);
        drafter_add(&n, l, "attn_conv_base", MUSE_T_F32, 4, WIDTH);
        drafter_add(&n, l, "ffn_conv_base", MUSE_T_F32, 4, WIDTH);
        const char *norms[] = { "attn_norm.weight", "ffn_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight" };
        for (int i = 0; i < 4; i++) drafter_add(&n, l, norms[i], MUSE_T_F32, 1, i < 2 ? WIDTH : 128);
    }
}

static made_tensor *drafter_find(int layer, const char *name) {
    char full[64];
    if (layer < 0) snprintf(full, sizeof(full), "%s", name);
    else snprintf(full, sizeof(full), "blk.%d.%s", layer, name);
    for (int i = 0; i < D_TENSORS; i++) if (!strcmp(dt[i].name, full)) return &dt[i];
    fprintf(stderr, "no tensor %s\n", full);
    exit(1);
}

static void write_drafter(uint32_t width, uint32_t second_tap) {
    static const char *keys[] = { "block_count", "embedding_length", "feed_forward_length", "attention.head_count", "attention.head_count_kv", "attention.key_length",
                                  "attention.sliding_window", "block_size", "conv_kernel_size", "conv_group_size", "selector_rank", "selector_top_k" };
    const uint32_t values[] = { DRAFTER_N, width, FF, 32, 8, 128, 2048, 16, 2, 16, 256, 16 };
    FILE *f = fopen(drafter_path, "wb");
    if (!f) { perror(drafter_path); exit(1); }
    put(f, "GGUF", 4); put32(f, 3); put64(f, D_TENSORS); put64(f, 12 + 7);
    put_text(f, "general.architecture"); put32(f, 8); put_text(f, "dflash");
    char key[96];
    for (int i = 0; i < 12; i++) { snprintf(key, sizeof(key), "dflash.%s", keys[i]); put_number(f, key, values[i]); }
    put_text(f, "dflash.attention.causal"); put32(f, 7); put(f, "", 1);
    const float eps = 1e-5f, base = 500000;
    put_text(f, "dflash.attention.layer_norm_rms_epsilon"); put32(f, 6); put(f, &eps, 4);
    put_text(f, "dflash.rope.freq_base"); put32(f, 6); put(f, &base, 4);
    put_text(f, "dflash.target_layers"); put32(f, 9); put32(f, 4); put64(f, N_TAPS); put32(f, 1); put32(f, second_tap);
    put_number(f, "tokenizer.ggml.mask_token_id", MASK);
    put_text(f, "tokenizer.ggml.tokens"); put32(f, 9); put32(f, 8); put64(f, VOCAB);
    for (uint32_t i = 0; i < VOCAB; i++) put64(f, 0);
    uint64_t offset = 0;
    for (int i = 0; i < D_TENSORS; i++) {
        const made_tensor *t = &dt[i];
        put_text(f, t->name); put32(f, 2); put64(f, t->K); put64(f, t->N); put32(f, t->type); put64(f, offset);
        offset += (t->N * muse_ggml_row_bytes(t->type, t->K) + 31) / 32 * 32;
    }
    for (int i = 0; i < D_TENSORS; i++) { put_padding(f); put(f, dt[i].data, dt[i].N * muse_ggml_row_bytes(dt[i].type, dt[i].K)); }
    fclose(f);
}

static muse_engine *load_with_drafter(uint32_t max_ctx, uint32_t n_draft) {
    return muse_engine_load(&(muse_load_opts){ .gguf_path = model_path, .hsaco_path = hsaco, .max_ctx = max_ctx, .drafter_path = drafter_path, .n_draft = n_draft });
}

/* ---------------- The drafter on the CPU ---------------- */

static void drafter_mul(int layer, const char *name, const float *x, float *y) {
    const made_tensor *t = drafter_find(layer, name);
    const size_t row = muse_ggml_row_bytes(t->type, t->K);
    #pragma omp parallel for
    for (uint32_t r = 0; r < t->N; r++) {
        float w[4096];
        muse_dequant_row(t->type, t->data + r * row, w, t->K);
        y[r] = cpu_dot(w, x, t->K);
    }
}

static const float *drafter_floats(int layer, const char *name) { return (const float *)(const void *)drafter_find(layer, name)->data; }

/* Pairs i and i + 64 */
static void drafter_rope(float *x, uint32_t pos) {
    float y[128];
    for (int i = 0; i < 64; i++) { y[2 * i] = x[i]; y[2 * i + 1] = x[i + 64]; }
    cpu_rope(y, pos);
    for (int i = 0; i < 64; i++) { x[i] = y[2 * i]; x[i + 64] = y[2 * i + 1]; }
}

static void drafter_heads(int l, float *x, int heads, const char *norm, uint32_t pos) {
    for (int h = 0; h < heads; h++) {
        cpu_norm(x + h * 128, x + h * 128, drafter_floats(l, norm), 128, 1e-5f);
        drafter_rope(x + h * 128, pos);
    }
}

/* y[t] = weights that depend on the text * x[t] + others * x[t - 1] */
static void drafter_mix(int l, const char *base_name, const float *dyn, const float *x, float *y, uint32_t block, int side) {
    const float *base = drafter_floats(l, base_name) + side * 2 * WIDTH;
    for (uint32_t t = 0; t < block; t++) for (int i = 0; i < WIDTH; i++) {
        const float *d = dyn + t * (WIDTH / 4) + side * 2 * (WIDTH / 16) + i / 16;
        y[t * WIDTH + i] = (base[i] + d[0]) * x[t * WIDTH + i] + (t ? (base[WIDTH + i] + d[WIDTH / 16]) * x[(t - 1) * WIDTH + i] : 0);
    }
}

/* The normalized output for the token at pos and n mask tokens. ring: keys and values of the text. */
static void drafter_block(const muse_engine *e, const cpu_model *c, int32_t token, uint32_t pos, uint32_t n, float *out) {
    enum { MOST = 16 };
    static float h[MOST * WIDTH], a[MOST * WIDTH], x[MOST * WIDTH], y[MOST * WIDTH], dyn[MOST * WIDTH / 4];
    static float Q[MOST * 4096], K[MOST * 1024], V[MOST * 1024], o[MOST * 4096], fg[MOST * FF], fu[MOST * FF];
    const float *table = cpu_get(c, -1, "token_embd")->w;
    const uint32_t block = n + 1;
    for (uint32_t t = 0; t < block; t++) memcpy(h + t * WIDTH, table + (size_t)(t ? MASK : token) * WIDTH, WIDTH * sizeof(float));
    for (int l = 0; l < DRAFTER_N; l++) {
        const uint16_t *ring = (const uint16_t *)(const void *)(e->drafter->ring + (size_t)l * DRAFTER_RING);
        for (uint32_t t = 0; t < block; t++) {
            cpu_norm(a + t * WIDTH, h + t * WIDTH, drafter_floats(l, "attn_norm.weight"), WIDTH, 1e-5f);
            drafter_mul(l, "attn_conv_proj.weight", a + t * WIDTH, dyn + t * WIDTH / 4);
        }
        drafter_mix(l, "attn_conv_base", dyn, a, x, block, 0);
        for (uint32_t t = 0; t < block; t++) {
            cpu_round(x + t * WIDTH, WIDTH, 64, false);
            drafter_mul(l, "attn_q.weight", x + t * WIDTH, Q + t * 4096);
            drafter_mul(l, "attn_k.weight", x + t * WIDTH, K + t * 1024);
            drafter_mul(l, "attn_v.weight", x + t * WIDTH, V + t * 1024);
            drafter_heads(l, Q + t * 4096, 32, "attn_q_norm.weight", pos + t);
            drafter_heads(l, K + t * 1024, 8, "attn_k_norm.weight", pos + t);
        }
        #pragma omp parallel for collapse(2)
        for (uint32_t t = 0; t < block; t++) for (int head = 0; head < 32; head++) {
            const uint32_t first = pos + t >= 2047 ? pos + t - 2047 : 0, end = pos + block;
            float *score = malloc((end - first) * sizeof(float)), best = -INFINITY;
            double sum[128] = { 0 }, total = 0;
            for (int pass = 0; pass < 2; pass++) for (uint32_t p = first; p < end; p++) {
                float kv[128];
                for (int i = 0; i < 128; i++) {
                    if (p < pos) kv[i] = muse_fp16_to_f32(ring[((size_t)pass * MUSE_RING + p % MUSE_RING) * 1024 + head / 4 * 128 + i]);
                    else kv[i] = (pass ? V : K)[(p - pos) * 1024 + head / 4 * 128 + i];
                }
                if (!pass) { score[p - first] = cpu_dot(Q + t * 4096 + head * 128, kv, 128) / sqrtf(128); best = fmaxf(best, score[p - first]); }
                else { double w = exp(score[p - first] - best); total += w; for (int i = 0; i < 128; i++) sum[i] += w * kv[i]; }
            }
            for (int i = 0; i < 128; i++) o[t * 4096 + head * 128 + i] = (float)(sum[i] / total);
            free(score);
        }
        for (uint32_t t = 0; t < block; t++) {
            cpu_round(o + t * 4096, 4096, 64, false);
            drafter_mul(l, "attn_output.weight", o + t * 4096, x + t * WIDTH);
        }
        drafter_mix(l, "attn_conv_base", dyn, x, y, block, 1);
        for (uint32_t i = 0; i < block * WIDTH; i++) h[i] += y[i];
        for (uint32_t t = 0; t < block; t++) {
            cpu_norm(a + t * WIDTH, h + t * WIDTH, drafter_floats(l, "ffn_norm.weight"), WIDTH, 1e-5f);
            drafter_mul(l, "ffn_conv_proj.weight", a + t * WIDTH, dyn + t * WIDTH / 4);
        }
        drafter_mix(l, "ffn_conv_base", dyn, a, x, block, 0);
        for (uint32_t t = 0; t < block; t++) {
            cpu_round(x + t * WIDTH, WIDTH, 64, false);
            drafter_mul(l, "ffn_gate.weight", x + t * WIDTH, fg + t * FF);
            drafter_mul(l, "ffn_up.weight", x + t * WIDTH, fu + t * FF);
            for (uint32_t i = t * FF; i < (t + 1) * FF; i++) fg[i] = fg[i] / (1 + expf(-fg[i])) * fu[i];
            cpu_round(fg + t * FF, FF, 64, false);
        }
        for (uint32_t t = 0; t < block; t++) drafter_mul(l, "ffn_down.weight", fg + t * FF, x + t * WIDTH);
        drafter_mix(l, "ffn_conv_base", dyn, x, y, block, 1);
        for (uint32_t i = 0; i < block * WIDTH; i++) h[i] += y[i];
    }
    for (uint32_t t = 0; t < n; t++) cpu_norm(out + t * WIDTH, h + (t + 1) * WIDTH, drafter_floats(-1, "output_norm.weight"), WIDTH, 1e-5f);
}

/* The rough value that the output layer should have for a token, from the same inputs. text: which of the outputs */
static double rough_value(const muse_engine *e, uint32_t text, uint32_t id) {
    const muse_act *x = e->x + (size_t)text * (WIDTH / 64);
    double sum = 0;
    for (int g = 0; g < WIDTH / 64; g++) {
        const muse_blk_q1f *b = &e->output_q1f[(size_t)id * (WIDTH / 256) + g / 4];
        _Float16 size;
        memcpy(&size, &b->d[g % 4], 2);
        int positive = 0;
        for (int i = 0; i < 64; i++) if (b->bits[g % 4 * 2 + i / 32] >> (i % 32) & 1) positive += x[g].q[i];
        sum += (double)size * (2.0 * x[g].scale * positive - x[g].sum_x);
    }
    return sum;
}

/* Compares all rough values that the card kept with the CPU's, and looks if each is the highest of its 32 tokens.
 * Without this, a wrong value would show only if the best token gets lost. */
static double rough_error(const muse_engine *e, uint32_t text) {
    static double want[VOCAB];
    double sq = 0, worst = 0;
    for (uint32_t t = 0; t < VOCAB; t++) { want[t] = rough_value(e, text, t); sq += want[t] * want[t]; }
    const double size = sqrt(sq / VOCAB);
    for (uint32_t i = 0; i < e->n_rough; i++) {
        const uint32_t first = i < 4096 ? i : 4096 + (i - 4096) / 8 * 256 + i % 8, kept = e->rough_id[text * e->n_rough + i];
        double best = want[first];
        for (uint32_t t = first; i >= 4096 && t < first / 256 * 256 + 256 && t < VOCAB; t += 8) best = fmax(best, want[t]);
        const bool in_place = kept < VOCAB && (i < 4096 ? kept == i : kept / 256 == first / 256 && kept % 8 == i % 8);
        worst = fmax(worst, in_place ? fmax(fabs(e->rough[text * e->n_rough + i] - want[kept]), best - want[kept]) / size : INFINITY);
    }
    return worst;
}

/* What the drafter keeps of the text, against the outputs of the layers of the model on the CPU, then its
 * calculation for a block, step by step, and at last its choice */
static void test_drafter_calculation(made_model *m) {
    enum { TEXT = 100, GUESSES = 7 };
    muse_engine *e = load_with_drafter(MAX_POS, 0);
    if (!e) { report("loading the drafter", 1, 0, "failed"); return; }
    muse_drafter *d = e->drafter;
    cpu_model *c = cpu_start(m);
    int32_t text[TEXT];
    static float taps[TEXT][N_TAPS * WIDTH];
    float out[WIDTH];
    for (int i = 0; i < TEXT; i++) text[i] = random_token();
    bool ok = true;
    double first_tap = 0, worst_tap = 0, worst_kv = 0;
    for (uint32_t pos = 0, n; pos < TEXT; pos += n) { /* 3 tokens, then 97: in two pieces */
        n = pos ? TEXT - pos : 3;
        double tap[TEXT];
        for (uint32_t t = 0; t < n; t++) {
            cpu_token(c, text[pos + t], pos + t, out, n, pos + n);
            memcpy(taps[t], cpu_res[0], sizeof(cpu_res[0]));
            memcpy(taps[t] + WIDTH, cpu_res[2], sizeof(cpu_res[2]));
        }
        ok = ok && muse_forward(e, text + pos, n, pos, 1) == 0;
        take_kv(c, e, pos, n);
        for (uint32_t t = 0; t < n; t++) {
            static float x[N_TAPS * WIDTH], g[WIDTH], kv[2048], got[2048];
            const muse_act *q = d->taps + t * (N_TAPS * WIDTH / 64);
            for (int i = 0; i < N_TAPS * WIDTH; i++) x[i] = q[i / 64].q[i % 64] * q[i / 64].scale;
            first_tap = fmax(first_tap, difference(x, taps[t], WIDTH));
            tap[t] = difference(x + WIDTH, taps[t] + WIDTH, WIDTH);
            drafter_mul(-1, "fc.weight", x, g);
            cpu_norm(g, g, drafter_floats(-1, "enc.output_norm.weight"), WIDTH, 1e-5f);
            cpu_round(g, WIDTH, 64, false);
            for (int l = 0; l < DRAFTER_N; l++) {
                drafter_mul(l, "attn_k.weight", g, kv);
                drafter_mul(l, "attn_v.weight", g, kv + 1024);
                drafter_heads(l, kv, 8, "attn_k_norm.weight", pos + t);
                const uint16_t *ring = (const uint16_t *)(const void *)(d->ring + (size_t)l * DRAFTER_RING);
                for (int i = 0; i < 2048; i++) got[i] = muse_fp16_to_f32(ring[(size_t)(i / 1024) * MUSE_RING * 1024 + (pos + t) * 1024 + i % 1024]);
                worst_kv = fmax(worst_kv, fmax(difference(got, kv, 1024), difference(got + 1024, kv + 1024, 1024)));
            }
        }
        qsort(tap, n, sizeof(double), by_size);
        worst_tap = fmax(worst_tap, tap[n / 2]);
    }
    /* Roundings that go the other way grow from layer to layer, see test_pieces */
    report("drafter: what it sees of layer 0", ok ? first_tap : INFINITY, 0.05, "largest difference");
    report("  and of layer 2", ok ? worst_tap : INFINITY, 0.2, "middle token");
    report("  its keys and values", worst_kv, 0.01, "largest difference");

    memcpy(e->tokens, text, sizeof(text));
    e->pos = TEXT;
    static float want[GUESSES * WIDTH];
    drafter_block(e, c, 5, TEXT, GUESSES, want);
    e->draft_limit = 0; /* do not stop early */
    ok = muse_guess(e, 5, GUESSES) == GUESSES;
    double hidden = 0;
    for (int t = 0; t < GUESSES; t++) hidden = fmax(hidden, difference(e->out + t * WIDTH, want + t * WIDTH, WIDTH));
    report("  its output for a block", ok ? hidden : INFINITY, 0.05, "largest difference");
    double rough = 0;
    for (uint32_t t = 0; t < GUESSES; t++) rough = fmax(rough, rough_error(e, t));
    report("  rough values of its output layer", ok ? rough : INFINITY, 1e-4, "error / rms");

    /* The choice, from the exact outputs of the listed tokens. temperature 0 */
    int wrong = 0, changed = 0;
    int32_t last = 5;
    muse_candidate first[MUSE_DRAFT_TOP];
    const cpu_mat *W = cpu_get(c, -1, "output");
    for (int t = 0; t < GUESSES; t++) {
        muse_candidate list[MUSE_MAX_CANDIDATES], top[MUSE_DRAFT_TOP];
        int n = muse_list_candidates(e, (uint32_t)t, list, true);
        for (int i = 0; i < n; i++) list[i].logit = cpu_dot(W->w + (size_t)list[i].id * WIDTH, e->out + t * WIDTH, WIDTH);
        muse_sort_candidates(list, n);
        memcpy(top, list, sizeof(top));
        static float before[256], after[256], gate[256];
        drafter_mul(-1, "selector_hidden.weight", e->out + t * WIDTH, gate);
        const made_tensor *b = drafter_find(-1, "selector_predecessor.weight"), *a = drafter_find(-1, "selector_successor.weight");
        muse_dequant_row(MUSE_T_BF16, b->data + (size_t)last * 512, before, 256);
        for (int k = 0; k < MUSE_DRAFT_TOP; k++) {
            muse_dequant_row(MUSE_T_BF16, a->data + (size_t)top[k].id * 512, after, 256);
            for (int r = 0; r < 256; r++) top[k].logit += before[r] * gate[r] * after[r];
        }
        muse_sort_candidates(top, MUSE_DRAFT_TOP);
        if (t == 0) memcpy(first, top, sizeof(top));
        wrong += e->draft[t].id != top[0].id || e->tokens[TEXT + 1 + t] != top[0].id || e->draft[t].n != 1;
        changed += top[0].id != list[0].id;
        last = top[0].id;
    }
    report("  its guesses", wrong, 0, "wrong");
    report("  guesses that depend on the one before", changed == 0, 0, "none");

    /* It stops before the guess that brings the chance of all of them below the limit, but not too early */
    double all = 0, used = 1;
    for (int k = 0; k < MUSE_DRAFT_TOP; k++) all += exp(first[k].logit - first[0].logit);
    report("  how sure it is", fabs(e->draft[0].sure - 1 / all), 1e-4, "difference");
    for (int t = 0; t < 4; t++) used *= e->draft[t].sure;
    int stops = 0;
    e->least_draft = 0; e->draft_limit = (float)(used * 1.001); stops += muse_guess(e, 5, GUESSES) != 3;
    e->draft_limit = (float)(used * 0.999); stops += muse_guess(e, 5, GUESSES) < 4;
    e->draft_limit = 2; e->least_draft = 5; stops += muse_guess(e, 5, GUESSES) != 5;
    e->least_draft = 0; stops += muse_guess(e, 5, GUESSES) != 0;
    e->draft_limit = 0;
    report("  it stops when it is unsure", stops, 0, "wrong");

    /* With a temperature, guesses are drawn from the softmax of the same values. Other chances would not
     * spoil the text, but fewer guesses would be right. */
    const float warm = (first[0].logit - first[4].logit) / 2; /* so that several have a chance */
    double total = 0, chances = 0;
    for (int k = 0; k < MUSE_DRAFT_TOP; k++) total += exp((first[k].logit - first[0].logit) / warm);
    e->sampling = (muse_sampling){ .temperature = warm };
    e->draft_random = 42;
    ok = muse_guess(e, 5, GUESSES) == GUESSES && e->draft[0].n == MUSE_DRAFT_TOP;
    for (int k = 0; k < MUSE_DRAFT_TOP && ok; k++) {
        int i = 0;
        while (i < MUSE_DRAFT_TOP && e->draft[0].from[i].id != first[k].id) i++;
        chances = fmax(chances, i < MUSE_DRAFT_TOP ? fabs(e->draft[0].from[i].chance - exp((first[k].logit - first[0].logit) / warm) / total) : 1);
    }
    report("  chances of its guesses", ok ? chances : INFINITY, 1e-4, "largest difference");
    cpu_free(c);
    muse_engine_free(e);
}

/* ---------------- Reading ahead ---------------- */

/* Replaces the drafter. The guesses are right up to the position `until`, if it is known what comes, and
 * from there on wrong: tokens that depend on `salt`. */
static struct { const int32_t *text; uint32_t len, every; int32_t salt; } known;

static int known_guess(muse_engine *e, int32_t token, uint32_t n) {
    (void)token;
    for (uint32_t t = 0; t < n; t++) {
        const uint32_t p = e->pos + 1 + t;
        const int32_t right = p < known.len ? known.text[p] : 0;
        const bool good = known.every && p < known.len && p % known.every;
        const int32_t id = good ? right : (right + 1 + known.salt) % VOCAB;
        e->draft[t] = (muse_draft){ .id = id, .n = 1, .from = { { .id = id, .chance = 1 } } };
        e->tokens[p] = id;
    }
    return (int)n;
}

/* Writes up to `to`, always the most likely token */
static bool write_on(muse_engine *e, int32_t *text, uint32_t from, uint32_t to) {
    uint64_t random = 1;
    const muse_sampling s = { 0 };
    for (uint32_t p = from; p < to; p++) {
        if ((text[p] = muse_engine_next(e, &s, &random)) < 0 || muse_engine_read(e, text, p + 1) != (int)p) return false;
    }
    return true;
}

/* The value of any token after the last one that was read, from the whole matrix */
static float exact_logit(const muse_engine *e, int32_t id) {
    static float w[WIDTH];
    muse_dequant_row(e->t_output->type, e->map + e->gguf.data_offset + e->t_output->offset + (size_t)id * muse_ggml_row_bytes(e->t_output->type, WIDTH), w, WIDTH);
    return muse_to_logit(e, cpu_dot(w, e->out + (size_t)(e->pos - 1 - e->out_pos) * WIDTH, WIDTH));
}

/* The list of candidates comes from the rough values. In this model all tokens are almost equally likely, so the
 * best token can be missing from it. That is right only if other tokens have higher rough values: one of the same
 * 32 (after the first 4096 tokens only the best of them stays), or as many as the list has. */
static bool rightly_missing(const muse_engine *e, uint32_t id) {
    const double mine = rough_value(e, e->pos - 1 - e->out_pos, id), rounding = 1e-4 * fabs(mine);
    if (id >= 4096) {
        double best = -INFINITY;
        for (uint32_t t = id / 256 * 256 + id % 8; t < id / 256 * 256 + 256 && t < VOCAB; t += 8) if (t != id) best = fmax(best, rough_value(e, e->pos - 1 - e->out_pos, t));
        if (best >= mine - rounding) return true;
    }
    uint32_t higher = 0;
    for (uint32_t t = 0; t < VOCAB; t++) higher += rough_value(e, e->pos - 1 - e->out_pos, t) >= mine - rounding;
    return higher > 2048;
}

static void test_ahead_short(void) {
    enum { START = 20, END = 32 };
    muse_engine *e = load_with_drafter(END + 2, 3), *plain = load_model(END + 2); /* no room for all guesses at the end */
    if (!e || !plain) { report("loading the drafter", 1, 0, "failed"); return; }
    int32_t start[START], a[END], b[END], c[END];
    for (int i = 0; i < START; i++) start[i] = a[i] = b[i] = c[i] = random_token();
    e->guess = known_guess;
    known.text = a; known.len = 0; known.every = 0; known.salt = 3;
    uint64_t drafted, accepted;
    bool ok = muse_engine_read(e, start, START) == 0 && write_on(e, a, START, END);
    muse_engine_drafted(e, &drafted, &accepted);
    report("only wrong guesses: none is taken", !ok || accepted != 0 || drafted == 0, 0, "wrong");

    known.len = END; known.every = 5;
    e->pos = 0;
    ok = muse_engine_read(e, start, START) == 0 && write_on(e, b, START, END);
    uint64_t accepted2;
    muse_engine_drafted(e, &drafted, &accepted2);
    int right = 0;
    for (uint32_t p = START + 1; p < END; p++) right += p % 5 != 0;
    report("right guesses are taken", !ok || accepted2 == 0 || (int)accepted2 > right, 0, "wrong");
    report("  the text is the same", memcmp(a, b, sizeof(a)) != 0, 0, "different");

    /* The engine without a drafter reads the same text token by token. Where it would have written another
     * token, the two must be almost equally likely. */
    int other = 0;
    double gap = 0, spread = 0, rough = 0;
    ok = muse_engine_read(plain, a, START) == 0;
    for (uint32_t p = START; p < END && ok; p++) {
        muse_candidate list[MUSE_MAX_CANDIDATES];
        const int n = muse_candidates(plain, list);
        int k = 0;
        while (k < n && list[k].id != a[p]) k++;
        rough = fmax(rough, rough_error(plain, plain->pos - 1 - plain->out_pos));
        ok = n > 100 && (k < n || rightly_missing(plain, (uint32_t)a[p]));
        if (!ok) break;
        other += k > 0;
        gap = fmax(gap, fabs(list[0].logit - (k < n ? list[k].logit : exact_logit(plain, a[p]))));
        spread += (list[0].logit - list[100].logit) / (END - START);
        ok = muse_engine_read(plain, a, p + 1) == (int)p;
    }
    report("rough values of all tokens", ok ? rough : INFINITY, 1e-4, "error / rms");
    report("every token is the most likely one", ok ? gap / spread : INFINITY, 0.1, "gap / gap to the 100th");
    printf("  %d of %d would be others without a drafter\n", other, END - START);

    /* With its own guesses and a temperature: the same number to start with gives the same text */
    e->guess = muse_guess;
    const muse_sampling warm = { .temperature = 1, .top_k = 64, .top_p = 0.95f, .repeat_penalty = 1.2f, .repeat_last = 10 };
    for (int pass = 0; pass < 2; pass++) {
        uint64_t random = 42;
        int32_t *text = pass ? c : b;
        e->pos = 0;
        ok = ok && muse_engine_read(e, start, START) == 0;
        for (uint32_t p = START; p < START + 4 && ok; p++) {
            text[p] = muse_engine_next(e, &warm, &random);
            ok = muse_engine_read(e, text, p + 1) == (int)p;
        }
    }
    report("a seed gives the same text again", !ok || memcmp(b, c, (START + 4) * sizeof(int32_t)) != 0, 0, "different");
    muse_engine_free(e);
    muse_engine_free(plain); /* not earlier: in the test on the CPU, all engines share their memory */
}

/* Two engines read the same text over the end of a page and of the ring, with different wrong guesses.
 * Afterwards the text must have left the same in both, but for the last bits: flash_attn_few_wmma gives hidden keys
 * the weight 0, but the card still rounds the sums a little differently if their values differ. */
static void test_ahead_no_trace(void) {
    enum { START = 4094, END = 4100 };
    muse_engine *e[2] = { load_with_drafter(6000, 3), load_with_drafter(6000, 3) };
    if (!e[0] || !e[1]) { report("loading the drafter", 1, 0, "failed"); return; }
    static int32_t text[2][6000], first[6000];
    bool ok = true;
    for (int i = 0; i < 6000; i++) first[i] = random_token();
    for (int pass = 0; pass < 3; pass++) { /* the first pass finds the text, with wrong guesses only */
        muse_engine *x = e[pass > 1];
        int32_t *t = pass ? text[pass - 1] : first;
        /* A start without calculation: nothing but zeros in memory */
        ok = ok && muse_reserve(x, START) == 0;
        memset(x->ring, 0, (size_t)x->n_window * MUSE_RING_LAYER);
        for (uint32_t p = 0; p < x->n_pages; p++) memset((void *)(uintptr_t)x->pages[p], 0, (size_t)x->n_global * MUSE_PAGE_LAYER);
        memset(x->drafter->ring, 0, (size_t)DRAFTER_N * DRAFTER_RING);
        if (pass) memcpy(t, first, START * sizeof(int32_t));
        memcpy(x->tokens, t, START * sizeof(int32_t));
        x->pos = START - 1;
        x->oldest = 0;
        x->guess = known_guess;
        known.text = first; known.len = pass ? END : 0; known.every = pass ? 3 : 0; known.salt = pass == 2 ? 1000 : 10;
        ok = ok && muse_engine_read(x, t, START) == START - 1 && write_on(x, t, START, END);
    }
    report("wrong guesses over the end of the ring", !ok || memcmp(text[0], text[1], sizeof(text[0]) / 6000 * END) != 0, 0, "different text");
    uint64_t drafted, accepted;
    muse_engine_drafted(e[1], &drafted, &accepted);
    report("  some were right, some wrong", accepted == 0 || accepted == drafted, 0, "not both");
    int differ = 0;
    for (int l = 0; l < LAYERS && ok; l++) {
        const muse_layer *L = &e[0]->layers[l];
        const size_t rows = L->window ? MUSE_RING : MUSE_PAGE;
        for (uint32_t p = START - 1; p < END; p++) {
            const uint8_t *b[2];
            for (int i = 0; i < 2; i++) b[i] = (L->window ? e[i]->ring + (size_t)L->slot * MUSE_RING_LAYER
                                               : (const uint8_t *)(uintptr_t)e[i]->pages[p / MUSE_PAGE] + (size_t)L->slot * MUSE_PAGE_LAYER);
            const size_t row = p % rows;
            for (size_t part = 0; part < 2; part++) {
                differ += memcmp(b[0] + (part * rows + row) * 256, b[1] + (part * rows + row) * 256, 256) != 0;
                differ += memcmp(b[0] + rows * 512 + (part * rows + row) * 16, b[1] + rows * 512 + (part * rows + row) * 16, 16) != 0;
            }
        }
    }
    /* they have 8 bits, so nearly all stay exactly the same */
    report("  keys and values of the text", ok ? (double)differ / (4 * LAYERS * (END - START + 1)) : INFINITY, 0.02, "share that differs");
    static float hidden[2][3 * WIDTH];
    for (int i = 0; i < 2; i++) { ok = ok && muse_guess(e[i], 5, 3) == 3; memcpy(hidden[i], e[i]->out, sizeof(hidden[i])); }
    double most = 0;
    for (int t = 0; t < 3; t++) most = fmax(most, difference(hidden[0] + t * WIDTH, hidden[1] + t * WIDTH, WIDTH));
    report("  what the drafter sees", ok ? most : INFINITY, 1e-5, "largest difference");

    /* The guesses at the end have overwritten the oldest tokens, whether they were right or not. A text that
     * goes back so far that it needs one of these is read from the start. */
    const uint32_t oldest = e[0]->oldest;
    report("  tokens that the ring has lost", oldest < END - MUSE_RING || oldest > END + 3 - MUSE_RING, 0, "wrong");
    known.len = 0;
    text[0][oldest + 2047] = (text[0][oldest + 2047] + 1) % VOCAB;
    report("  going back as far as the ring allows", muse_engine_read(e[0], text[0], oldest + 2049) != (int)oldest + 2047, 0, "wrong");
    muse_engine_free(e[0]);
    muse_engine_free(e[1]);
}

/* Drawing a guess from q and checking it must give the chances of p. Needs no graphics card. */
static void test_check_draft(void) {
    static const struct { const char *name; float p[5], q[5]; } cases[] = {
        { "guesses from other chances", { 0.4f, 0.3f, 0.2f, 0.1f, 0 }, { 0.1f, 0.5f, 0.1f, 0.1f, 0.2f } },
        { "guesses that p does not allow", { 0, 0, 0.7f, 0.3f, 0 }, { 0.6f, 0.4f, 0, 0, 0 } },
        { "always the same guess", { 0.4f, 0.3f, 0.2f, 0.1f, 0 }, { 0, 1, 0, 0, 0 } },
        { "guesses from the same chances", { 0.4f, 0.3f, 0.2f, 0.1f, 0 }, { 0.4f, 0.3f, 0.2f, 0.1f, 0 } } };
    enum { PICKS = 400000 };
    uint64_t random = 42, for_guesses = 4711;
    for (int k = 0; k < 4; k++) {
        int count[5] = { 0 }, taken = 0;
        double want = 0, worst = 0;
        for (int i = 0; i < PICKS; i++) {
            muse_candidate p[5], q[5];
            int n = 0, n_q = 0;
            for (int j = 0; j < 5; j++) {
                if (cases[k].p[j] > 0) p[n++] = (muse_candidate){ .id = j, .chance = cases[k].p[j] };
                if (cases[k].q[j] > 0) q[n_q++] = (muse_candidate){ .id = j, .chance = cases[k].q[j] };
            }
            int32_t d = muse_pick(q, n_q, &for_guesses), id = muse_check_draft(p, n, q, n_q, d, &random);
            count[id]++;
            taken += id == d;
        }
        for (int j = 0; j < 5; j++) {
            worst = fmax(worst, fabs((double)count[j] / PICKS - cases[k].p[j]));
            want += fmin(cases[k].p[j], cases[k].q[j]);
        }
        report(cases[k].name, worst, 0.003, "share of the picks");
        report("  as many are taken as possible", fabs((double)taken / PICKS - want), 0.003, "share");
    }
}

static void test_drafter(made_model *m, bool all) {
    make_drafter();
    write_model(m, 0);
    write_drafter(WIDTH, 3);
    test_check_draft();
    test_drafter_calculation(m);
    test_ahead_short();
    if (all) test_ahead_no_trace();
    write_drafter(WIDTH * 2, 3);
    muse_engine *e = load_with_drafter(0, 0);
    report("refused: drafter of another model", e != NULL, 0, "loaded anyway");
    muse_engine_free(e);
    write_drafter(WIDTH, LAYERS);
    e = load_with_drafter(0, 0);
    report("refused: drafter that needs more layers", e != NULL, 0, "loaded anyway");
    muse_engine_free(e);
    for (int i = 0; i < D_TENSORS; i++) free(dt[i].data);
    unlink(drafter_path);
}
