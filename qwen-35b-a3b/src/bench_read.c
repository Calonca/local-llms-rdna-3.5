/* Reading speed, and what the engine knows afterwards, to compare two builds.
 *   bench_read <model.q4f> <out dir or -> <repeats> <new tokens> <file:first byte:tokens> ...
 * With AB=<variable>[=<value>][,...], every second repeat runs with these environment variables set (to 1), and writes to <out dir>/b.
 * The environment is that of test_engine. For each prompt it prints the reading speed and writes to the out dir:
 * the scores of the next token, the recurrent state, the keys and values, and a greedy continuation.
 * SPLIT=<tokens> reads the prompt in two turns. STOP=<tokens> interrupts it, then reads the rest.
 * With SCORE=<tokens>, it then goes on with the text itself, 16 tokens at a time, and writes for each of these tokens
 * what the engine expected in its place (.expected: the token, the number of candidates, their ids and scores). */
#include "qwen4_engine_internal.h"

static void save(const char *dir, int i, const char *what, const void *p, size_t n) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%d.%s", dir, i, what);
    FILE *f = fopen(path, "ab");
    if (!f || fwrite(p, 1, n, f) != n) perror(path);
    if (f) fclose(f);
}

static void save_scores_of(const char *dir, int i, const char *what, const qwen4_engine *e, uint32_t t) {
    uint32_t n = e->buf_hist_cnt[t * 66u + 64u];
    if (n > Q4_MAX_CANDS) n = Q4_MAX_CANDS;
    save(dir, i, what, &n, 4);
    save(dir, i, what, e->buf_cand_ids + (size_t)t * Q4_MAX_CANDS, n * 4u);
    save(dir, i, what, e->buf_cand_exact + (size_t)t * Q4_MAX_CANDS, n * 4u);
}
static void save_scores(const char *dir, int i, const qwen4_engine *e) { save_scores_of(dir, i, "scores", e, 0); }

/* As a server does when the client has gone: stop once this many tokens are read */
static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec * 1e3 + (double)t.tv_nsec * 1e-6; }
static struct { uint32_t at; double t; } stop;
static int stop_cb(uint32_t done, uint32_t total, double ms, void *ud) {
    (void)total; (void)ms; (void)ud;
    if (stop.at == 0u || done < stop.at) return 0;
    if (stop.t == 0.0) stop.t = now_ms();
    return 1;
}

int main(int argc, char **argv) {
    if (argc < 6) return 1;
    const char *dir = strcmp(argv[2], "-") ? argv[2] : NULL;
    int reps = atoi(argv[3]), n_new = atoi(argv[4]);
    const char *hs = getenv("Q4_HSACO");
    qwen4_cfg cfg = { .q4f_path = argv[1], .shard1_gguf_path = getenv("Q4_SHARD1"), .ngram_gguf_path = getenv("Q4_NGRAM"),
                      .hsaco_path = hs ? hs : "build/qwen4_kernels.hsaco", .dflash_gguf_path = getenv("Q4_DFLASH"),
                      .max_ctx = getenv("CTX") ? (uint32_t)atoi(getenv("CTX")) : 16384u, .lm_mode = Q4_LM_2STAGE_Q1F };
    qwen4_engine *e = qwen4_create(&cfg);
    if (!e) return 1;
    if (mkdir(dir ? dir : ".", 0755) != 0) { /* exists */ }
    uint32_t cap = cfg.max_ctx + 64u;
    int32_t *seq = malloc(cap * 4u), *all = malloc((4u << 20) * 4u);
    char *text = malloc(4u << 20);
    const char *ab = getenv("AB");
    int n_score = getenv("SCORE") ? atoi(getenv("SCORE")) / 16 * 16 : 0;
    char dirb[400];
    snprintf(dirb, sizeof(dirb), "%s/b", argv[2]);
    if (ab && dir && mkdir(dirb, 0755) != 0) { /* exists */ }
    for (int r = 0; r < reps; r++) {
        if (ab) {
            char names[400];
            snprintf(names, sizeof(names), "%s", ab);
            for (char *v = strtok(names, ","); v; v = strtok(NULL, ",")) {
                char *val = strchr(v, '=');
                if (val) *val++ = 0;
                if (r & 1) setenv(v, val ? val : "1", 1); else unsetenv(v);
            }
        }
        if (ab && (r & 1) && dir) dir = dirb;
        bool keep = dir && r < (ab ? 2 : 1);
        for (int i = 0; i < argc - 5; i++) {
            char file[400]; long off = 0; int want = 0;
            if (sscanf(argv[5 + i], "%399[^:]:%ld:%d", file, &off, &want) != 3) return 1;
            FILE *f = fopen(file, "rb");
            if (!f) { perror(file); return 1; }
            fseek(f, off, SEEK_SET);
            size_t n = fread(text, 1, (size_t)want * 12u < (4u << 20) ? (size_t)want * 12u : (4u << 20), f);
            fclose(f);
            int nt = q4_tok_encode(qwen4_get_tokenizer(e), text, n, all, 4 << 20, false);
            if (nt < want + n_score + 1) { fprintf(stderr, "%s has only %d tokens\n", file, nt); return 1; }
            memcpy(seq, all, (size_t)(want + n_score + 1) * 4u);
            qwen4_reset_state(e);
            q4_sampler_cfg sc = { .temp = 0.0f, .top_k = 20, .top_p = 0.95f, .rng_state = 1 };
            q4_gen_stats st; memset(&st, 0, sizeof(st));
            st.lm_mode = Q4_LM_2STAGE_Q1F; st.use_ple_prefetch = 1;
            if (e->hsa.drm) drm_rt_print_times(&e->hsa, "other");
            uint32_t from = 0;
            if (getenv("SPLIT")) { /* the rest is a second turn */
                from = (uint32_t)atoi(getenv("SPLIT"));
                if (from >= (uint32_t)want || qwen4_prefill_and_sample_first(e, seq, 0, from, &sc, &st) < 0) return 1;
            } else if (getenv("STOP")) { /* stopped, then asked again */
                stop.at = (uint32_t)atoi(getenv("STOP")); stop.t = 0.0;
                qwen4_set_prefill_cb(e, stop_cb, NULL);
                int32_t t = qwen4_prefill_and_sample_first(e, seq, 0, (uint32_t)want, &sc, &st);
                double end = now_ms();
                qwen4_set_prefill_cb(e, NULL, NULL);
                from = e->cur_pos;
                printf("stop asked after %u tokens: token %d, stopped at %u, %.0f ms later\n", stop.at, t, from, end - stop.t);
                if (from >= (uint32_t)want) return 1;
            }
            int32_t first = qwen4_prefill_and_sample_first(e, seq, from, (uint32_t)want, &sc, &st);
            hsa_rt_sync(&e->hsa);
            char title[64]; snprintf(title, sizeof(title), "%d:%d", i, want);
            if (e->hsa.drm) drm_rt_print_times(&e->hsa, title);
            printf("read %d%s %s %d tokens %.1f ms %.1f tk/s ple %.1f ms\n", r, !ab ? "" : (r & 1) ? " set  " : " unset", argv[5 + i], want, st.t_prefill_ms,
                   want / (st.t_prefill_ms * 1e-3), st.t_ple_ms);
            fflush(stdout);
            if (keep) {
                save_scores(dir, i, e);
                for (int k = 0; k < 30; k++) {
                    save(dir, i, "ssm", e->ssm_state[k], 32u * 128u * 128u * (e->ssm_fp16 ? 2u : 4u));
                    save(dir, i, "conv", e->conv_state[k], 3u * 8192u * 4u);
                }
                uint32_t pages = ((uint32_t)want + Q4_KV_PAGE_TOKENS - 1u) / Q4_KV_PAGE_TOKENS;
                if (n_new >= 0) for (uint32_t p = 0; p < pages; p++) save(dir, i, "kv", e->kv_pages[p], Q4_KV_PAGE_BYTES);
            }
            for (int k = 0; keep && k < n_score; k += 16) {
                if (!q4e_forward_trunk_batch(e, seq, (uint32_t)(want + k), 16, 0, 1, 0, 0, 0, true, false, Q4_LM_2STAGE_Q1F, NULL)) return 1;
                for (uint32_t t = 0; t < 16u; t++) {
                    save(dir, i, "expected", &seq[(uint32_t)(want + k) + t + 1u], 4);
                    save_scores_of(dir, i, "expected", e, t);
                }
            }
            if (r < (ab ? 2 : 1) && n_new > 0 && n_score == 0) {
                /* one token at a time, so that the scores of every place can be compared */
                int32_t t = first;
                for (int k = 0; k < n_new; k++) {
                    seq[want + k] = t;
                    if (keep) save(dir, i, "tokens", &t, 4);
                    int32_t nx = qwen4_prefill_and_sample_first(e, seq, (uint32_t)(want + k), (uint32_t)(want + k + 1), &sc, &st);
                    if (keep) save_scores(dir, i, e);
                    t = nx;
                }
            }
        }
    }
    qwen4_destroy(e);
    return 0;
}
