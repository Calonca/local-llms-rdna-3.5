#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "qwen4_engine.h"

static int print_tok_cb(int32_t tok_id, void *ud) {
    const q4_tokenizer *tok = (const q4_tokenizer *)ud;
    char buf[256];
    size_t n = q4_tok_decode_id(tok, tok_id, buf, sizeof(buf));
    fwrite(buf, 1, n, stdout);
    fflush(stdout);
    return 0;
}

static int encode_qwen4_chat(const q4_tokenizer *tok, const char *user_msg, int32_t *out, int cap) {
    int n = 0;
    out[n++] = 248045; /* <|im_start|> */
    const char *s1 = "system\nReasoning effort is set to off.";
    n += q4_tok_encode(tok, s1, strlen(s1), out + n, cap - n, false);
    out[n++] = 248046; /* <|im_end|> */
    n += q4_tok_encode(tok, "\n", 1, out + n, cap - n, false);
    out[n++] = 248045; /* <|im_start|> */
    n += q4_tok_encode(tok, "user\n", 5, out + n, cap - n, false);
    n += q4_tok_encode(tok, user_msg, strlen(user_msg), out + n, cap - n, false);
    out[n++] = 248046; /* <|im_end|> */
    n += q4_tok_encode(tok, "\n", 1, out + n, cap - n, false);
    out[n++] = 248045; /* <|im_start|> */
    n += q4_tok_encode(tok, "assistant\n", 10, out + n, cap - n, false);
    out[n++] = 248068; /* <think> */
    out[n++] = 248069; /* </think> */
    return n;
}

int main(int argc, char **argv) {
    int n_draft = 0;
    int lm_mode = Q4_LM_2STAGE_Q1F;
    int max_tok = 160;
    const char *q4f_path = getenv("Q4_MODEL");
    int suite_mode = 0;
    int sweep_mode = 0;
    if (argc > 1) n_draft = atoi(argv[1]);
    if (argc > 2) lm_mode = atoi(argv[2]);
    if (argc > 3) max_tok = atoi(argv[3]);
    if (argc > 4 && strcmp(argv[4], "--suite") == 0) { suite_mode = 1; }
    else if (argc > 4 && strcmp(argv[4], "--sweep") == 0) { sweep_mode = 1; }
    else if (argc > 4) q4f_path = argv[4];
    if (argc > 5 && strcmp(argv[5], "--suite") == 0) suite_mode = 1;
    if (argc > 5 && strcmp(argv[5], "--sweep") == 0) sweep_mode = 1;

    const char *env_hsaco  = getenv("Q4_HSACO");
    const char *env_shard1 = getenv("Q4_SHARD1");
    const char *env_ngram  = getenv("Q4_NGRAM");
    const char *env_dflash = getenv("Q4_DFLASH");
    if (!q4f_path || !q4f_path[0] || !env_shard1 || !env_shard1[0] || !env_ngram || !env_ngram[0]) {
        fprintf(stderr, "Usage: Q4_SHARD1=<shard1.gguf> Q4_NGRAM=<ngram.gguf> [Q4_DFLASH=<dflash2.gguf>] %s <n_draft> <lm_mode> <max_tok> <model.q4f> [--suite|--sweep]\n", argv[0]);
        return 1;
    }
    qwen4_cfg cfg = {
        .q4f_path         = q4f_path,
        .shard1_gguf_path = env_shard1,
        .ngram_gguf_path  = env_ngram,
        .hsaco_path       = (env_hsaco && env_hsaco[0]) ? env_hsaco : "build/qwen4_kernels.hsaco",
        .dflash_gguf_path = (env_dflash && env_dflash[0]) ? env_dflash : NULL,
        .max_ctx          = 4096,
        .lm_mode          = lm_mode,
    };

    qwen4_engine *eng = qwen4_create(&cfg);
    if (!eng) return 1;

    const q4_tokenizer *tok = qwen4_get_tokenizer(eng);
    int32_t stops[2] = { q4_tok_eos_id(tok), 248044 };

    if (suite_mode || sweep_mode) {
        static const char *names[4] = { "C-LockFree", "Algo-Proof", "Linux-VM", "Bash-Diag" };
        static const char *prompts[4] = {
            "Explain how a lock-free SPSC ring buffer works in C11 using acquire/release memory ordering and cache-line padding, with a concise implementation.",
            "Compare Dijkstra's algorithm and A* search, prove why an admissible consistent heuristic guarantees optimality, and derive binary heap time complexity.",
            "Explain how x86-64 4-level page tables, TLB shootdowns across SMP cores, and transparent hugepages interact under heavy memory pressure in Linux.",
            "Write a clean Python 3 script that reads /proc/meminfo and /proc/<pid>/status to report the top 10 processes by RSS and swap usage in a formatted table."
        };
        typedef struct { const char *label; int K; const char *k2; const char *pmin; const char *early; const char *dv; const char *dq1; } sw_cfg;
        static const sw_cfg cfgs[] = {
            { "K0-single",           0, "0", "0.08", "0.0",  "65536", "1" },
            { "K3-lin-Q1-65K",       3, "0", "0.08", "0.0",  "65536", "1" },
            { "K3-t1-Q1-65K",        3, "1", "0.15", "0.0",  "65536", "1" },
            { "K4-e35-lin-Q1-65K",   4, "0", "0.08", "0.35", "65536", "1" },
            { "K4-e35-t1-Q1-65K",    4, "1", "0.15", "0.35", "65536", "1" },
            { "K4-lin-Q1-65K",       4, "0", "0.08", "0.0",  "65536", "1" },
            { "K5-e30-lin-Q1-65K",   5, "0", "0.08", "0.30", "65536", "1" },
            { "K4-e35-lin-Q1-98K",   4, "0", "0.08", "0.35", "98304", "1" },
        };
        int n_cfgs = sweep_mode ? (int)(sizeof(cfgs) / sizeof(cfgs[0])) : 1;
        int32_t seq[4096];
        /* Brief 16-token warmup so DPM clocks and caches are consistent across configs */
        {
            int n_wp = encode_qwen4_chat(tok, prompts[0], seq, 4096);
            qwen4_reset_state(eng);
            q4_sampler_cfg wcfg = { .temp = 0.0f, .top_k = 20, .top_p = 0.95f, .rng_state = 1 };
            q4_gen_stats ws; memset(&ws, 0, sizeof(ws));
            ws.n_draft = 4; ws.lm_mode = lm_mode; ws.use_ple_prefetch = 1;
            int32_t wf = qwen4_prefill_and_sample_first(eng, seq, 0, (uint32_t)n_wp, &wcfg, &ws);
            qwen4_generate(eng, seq, (uint32_t)n_wp, wf, 16, 4, (q4_lm_mode)lm_mode, stops, 2, &wcfg, NULL, NULL, &ws);
        }
        for (int ci = 0; ci < n_cfgs; ci++) {
            int cur_K = sweep_mode ? cfgs[ci].K : n_draft;
            if (sweep_mode) {
                setenv("Q4_TREE_K2", cfgs[ci].k2, 1);
                setenv("Q4_TREE_PMIN", cfgs[ci].pmin, 1);
                setenv("Q4_TREE_EARLY", cfgs[ci].early, 1);
                setenv("Q4_DRAFT_VOCAB", cfgs[ci].dv, 1);
                setenv("Q4_DRAFT_Q1F", cfgs[ci].dq1, 1);
                unsetenv("Q4_NO_TREE");
            }
            double tot_toks = 0, tot_ms = 0, tot_ver = 0, tot_dft = 0;
            int tot_steps = 0, tot_acc = 0, tot_gen = 0;
            for (int pi = 0; pi < 4; pi++) {
                int n_prompt = encode_qwen4_chat(tok, prompts[pi], seq, 4096);
                qwen4_reset_state(eng);
                q4_sampler_cfg scfg = { .temp = 0.0f, .top_k = 20, .top_p = 0.95f, .rng_state = 12345 + (uint64_t)pi };
                q4_gen_stats stats;
                memset(&stats, 0, sizeof(stats));
                stats.n_draft = cur_K; stats.lm_mode = lm_mode; stats.use_ple_prefetch = 1;
                int32_t first = qwen4_prefill_and_sample_first(eng, seq, 0, (uint32_t)n_prompt, &scfg, &stats);
                int n_gen = qwen4_generate(eng, seq, (uint32_t)n_prompt, first, max_tok, cur_K, (q4_lm_mode)lm_mode,
                                           stops, 2, &scfg, NULL, NULL, &stats);
                if (!sweep_mode) {
                    double dec_tps = (stats.t_decode_ms > 0.0 && n_gen > 1) ? ((double)(n_gen - 1) / (stats.t_decode_ms * 1e-3)) : 0.0;
                    fprintf(stderr, "[SUITE %-10s K=%d] %d tok %.1fms -> %6.2f tok/s | ver=%.2fms/st dft=%.2fms/tok | MTP %d/%d (%.1f%%) mean=%.2f\n",
                            names[pi], cur_K, n_gen, stats.t_decode_ms, dec_tps,
                            stats.n_verify_steps ? stats.t_verify_ms / stats.n_verify_steps : 0.0,
                            stats.n_draft_gen ? stats.t_draft_ms / stats.n_draft_gen : 0.0,
                            stats.n_draft_acc, stats.n_draft_gen,
                            stats.n_draft_gen ? 100.0 * stats.n_draft_acc / stats.n_draft_gen : 0.0,
                            stats.n_verify_steps ? (double)(n_gen - 1) / (double)stats.n_verify_steps : 0.0);
                }
                tot_toks += (n_gen > 1 ? n_gen - 1 : 0);
                tot_ms   += stats.t_decode_ms;
                tot_ver  += stats.t_verify_ms;
                tot_dft  += stats.t_draft_ms;
                tot_steps += stats.n_verify_steps;
                tot_acc  += stats.n_draft_acc;
                tot_gen  += stats.n_draft_gen;
            }
            fprintf(stderr, "=== %-18s: %.0f tok %.1fms -> %6.2f tok/s | ver=%5.2fms/st dft=%4.2fms/tok (tot=%5.2fms/st) | MTP %4.1f%% mean=%.2f ===\n",
                    sweep_mode ? cfgs[ci].label : "SUITE OVERALL",
                    tot_toks, tot_ms, tot_ms > 0 ? tot_toks / (tot_ms * 1e-3) : 0.0,
                    tot_steps ? tot_ver / tot_steps : 0.0,
                    tot_gen ? tot_dft / tot_gen : 0.0,
                    tot_steps ? tot_ms / tot_steps : 0.0,
                    tot_gen ? 100.0 * tot_acc / tot_gen : 0.0,
                    tot_steps ? tot_toks / (double)tot_steps : 0.0);
        }
        qwen4_destroy(eng);
        return 0;
    }

    const char *prompt =
        "Explain how a lock-free ring buffer works in C, including memory ordering semantics (acquire/release), "
        "false sharing mitigation with cache-line padding, and provide a concise implementation.";

    int32_t seq[4096];
    int n_prompt = encode_qwen4_chat(tok, prompt, seq, 4096);
    fprintf(stderr, "Encoded chat prompt: %d tokens (first 5: %d %d %d %d %d)\n",
            n_prompt, seq[0], seq[1], seq[2], seq[3], seq[4]);

    int ks[6];
    int n_runs = 1;
    if (n_draft == -2) {
        ks[0] = 0; ks[1] = (cfg.dflash_gguf_path != NULL) ? 7 : 4;
        n_runs = 2;
    } else if (n_draft < 0) {
        ks[0] = 0; ks[1] = 4; ks[2] = 5; ks[3] = 6; ks[4] = 7;
        n_runs = 5;
    } else {
        ks[0] = n_draft;
    }

    int32_t ref_toks[4096];
    int ref_n = 0;

    for (int r = 0; r < n_runs; r++) {
        int K = ks[r];
        qwen4_reset_state(eng);
        q4_sampler_cfg scfg = { .temp = 0.0f, .top_k = 20, .top_p = 0.95f, .rng_state = 12345 };
        q4_gen_stats stats;
        memset(&stats, 0, sizeof(stats));
        stats.n_draft = K;
        stats.lm_mode = lm_mode;
        stats.use_ple_prefetch = 1;

        int32_t first = qwen4_prefill_and_sample_first(eng, seq, 0, (uint32_t)n_prompt, &scfg, &stats);
        if (r == 0) printf("--- OUTPUT (n_draft=%d lm_mode=%d) ---\n", K, lm_mode);
        int n_gen = qwen4_generate(eng, seq, (uint32_t)n_prompt, first, max_tok, K, (q4_lm_mode)lm_mode,
                                   stops, 2, &scfg, (r == 0) ? print_tok_cb : NULL, (void *)tok, &stats);
        if (r == 0) {
            printf("\n--- END OUTPUT ---\n");
            memcpy(ref_toks, seq + n_prompt, (size_t)n_gen * sizeof(int32_t));
            ref_n = n_gen;
        } else {
            int mism = 0, first_mism = -1;
            int lim = n_gen < ref_n ? n_gen : ref_n;
            for (int i = 0; i < lim; i++) {
                if (seq[n_prompt + i] != ref_toks[i]) {
                    if (first_mism < 0) first_mism = i;
                    mism++;
                }
            }
            fprintf(stderr, "  [EXACTNESS vs K=%d] match=%d/%d (mism=%d, first_mism=%d)\n",
                    ks[0], lim - mism, lim, mism, first_mism);
            if (first_mism >= 0) {
                fprintf(stderr, "  [REF toks %d..%d]:", first_mism > 2 ? first_mism - 2 : 0, first_mism + 3 < lim ? first_mism + 3 : lim - 1);
                for (int i = (first_mism > 2 ? first_mism - 2 : 0); i < lim && i <= first_mism + 3; i++) fprintf(stderr, " %d", ref_toks[i]);
                fprintf(stderr, "\n  [MTP toks %d..%d]:", first_mism > 2 ? first_mism - 2 : 0, first_mism + 3 < lim ? first_mism + 3 : lim - 1);
                for (int i = (first_mism > 2 ? first_mism - 2 : 0); i < lim && i <= first_mism + 3; i++) fprintf(stderr, " %d", seq[n_prompt + i]);
                fprintf(stderr, "\n");
            }
        }
        double dec_tps = (stats.t_decode_ms > 0.0) ? ((double)(n_gen - 1) / (stats.t_decode_ms * 1e-3)) : 0.0;
        fprintf(stderr, "[K=%d] Prefill: %d tok %.1fms (%.1f t/s) | Decode: %d tok %.1fms -> %.2f tok/s (ver=%.1fms [%d steps, %.2fms/st], dft=%.1fms [%.2fms/tok], ple=%.1fms)",
                K, stats.n_prefill_tok, stats.t_prefill_ms, stats.n_prefill_tok / (stats.t_prefill_ms * 1e-3),
                n_gen, stats.t_decode_ms, dec_tps, stats.t_verify_ms, stats.n_verify_steps,
                stats.n_verify_steps ? stats.t_verify_ms / stats.n_verify_steps : 0.0,
                stats.t_draft_ms, stats.n_draft_gen ? stats.t_draft_ms / stats.n_draft_gen : 0.0,
                stats.t_ple_ms);
        if (stats.n_draft_gen > 0) {
            fprintf(stderr, " | MTP %d/%d (%.1f%%) mean=%.2f",
                    stats.n_draft_acc, stats.n_draft_gen,
                    100.0 * stats.n_draft_acc / stats.n_draft_gen,
                    (double)(n_gen - 1) / (double)stats.n_verify_steps);
        }
        fprintf(stderr, "\n");
    }

    qwen4_destroy(eng);
    return 0;
}
