/* Checks that need no graphics card and no model file: sizes that the engine must refuse, the token table
 * formats, and the chances of the sampler. */
#include "qwen4_engine_internal.h"

static int failed;
static void check(bool ok, const char *what) {
    printf("%-72s %s\n", what, ok ? "ok" : "WRONG");
    failed |= !ok;
}

int main(void) {
    qwen4_engine *e = calloc(1, sizeof(*e)); /* no buffers: a call that is not refused would crash */
    int32_t seq[64] = {0};
    q4_sampler_cfg greedy = { .top_k = 20 };
    e->max_ctx = 4096;
    e->lm_mode = Q4_LM_2STAGE_Q1F;
    e->hdr.n_vocab = 2;

    #define ERR(pos, B, rep, commit, all) q4e_batch_error(e, pos, B, rep, commit, all, Q4_LM_2STAGE_Q1F)
    check(!ERR(0, 1024, 0, 1, false) && !ERR(4080, 16, 16, 0, true), "the largest batches are allowed");
    check(ERR(0, 0, 0, 1, false) && ERR(0, 1025, 0, 1, false), "0 and 1025 tokens are refused");
    check(ERR(0, 17, 0, 1, true) != NULL, "scores for 17 tokens are refused");
    check(ERR(0, 17, 0, 0, false) != NULL, "17 tokens that wait for a decision are refused");
    check(ERR(0, 1, 17, 1, false) != NULL, "17 waiting tokens are refused");
    check(ERR(4090, 7, 0, 1, false) && ERR(UINT32_MAX, 2, 0, 1, false), "a batch past the end of the context is refused");
    check(!q4e_forward_trunk_batch(e, seq, 0, 512, 0, 1, 0, 0, 0, true, false, Q4_LM_2STAGE_Q1F, NULL),
          "the forward pass does nothing with 512 tokens and scores for each");

    q4_gen_stats st = { .lm_mode = Q4_LM_EXACT_FULL };
    check(qwen4_prefill_and_sample_first(e, seq, 0, 8, &greedy, &st) == -1, "a prompt with another lm_mode than the engine's is refused");
    check(qwen4_prefill_and_sample_first(e, seq, 0, 4097, &greedy, NULL) == -1, "a prompt longer than the context is refused");
    check(qwen4_generate(e, seq, 8, 1, 8, 7, Q4_LM_EXACT_FULL, NULL, 0, &greedy, NULL, NULL, NULL) == 0,
          "writing with another lm_mode than the engine's is refused");
    check(qwen4_generate(e, seq, 8, -1, 8, 7, Q4_LM_2STAGE_Q1F, NULL, 0, &greedy, NULL, NULL, NULL) == 0,
          "writing after a failed prompt is refused");
    qwen4_cfg cfg = { .lm_mode = 3 };
    check(qwen4_create(&cfg) == NULL, "an unknown lm_mode is refused");

    /* IQ4_NL: the low halves of the 16 bytes are weights 0 to 15, the high halves 16 to 31 */
    static uint8_t table[2 * 64 * 18];
    static float row[2048];
    for (int b = 0; b < 128; b++) {
        table[b * 18 + 1] = 0x3c; /* scale 1.0 */
        for (int i = 0; i < 16; i++) table[b * 18 + 2 + i] = (uint8_t)(i | ((15 - i) << 4));
    }
    e->tok_embd_raw = table;
    e->tok_embd_ggml_type = 20;
    q4e_dequant_tok_embd_row(e, 1, row);
    check(row[0] == -127 && row[1] == -104 && row[15] == 113 && row[16] == 113 && row[31] == -127, "a row of an IQ4_NL token table");

    /* Chances 0.5, 0.25, 0.15, 0.1 */
    cand_pair cp[4] = { {7, logf(0.5f)}, {8, logf(0.25f)}, {9, logf(0.15f)}, {10, logf(0.1f)} };
    cand_dist d;
    q4_sampler_cfg s = { .temp = 1, .top_k = 20, .top_p = 1, .min_p = 0.4f };
    q4e_truncate_dist(cp, 4, &s, &d);
    check(d.n == 2 && fabsf(d.p[0] - 2.0f / 3) < 1e-6f && d.id[1] == 8, "min_p 0.4 keeps the tokens with 0.4 times the best chance");
    s = (q4_sampler_cfg){ .temp = 1, .top_k = 3, .top_p = 0.8f };
    q4e_truncate_dist(cp, 4, &s, &d);
    check(d.n == 2, "top_p counts after top_k");

    /* Copies of the rows used last: more rows than there is space for, with repeats, in steps of the largest size */
    enum { ROWS = 24000, LEN = 1680, N = 16 * 512 };
    uint8_t *big = malloc((size_t)ROWS * LEN);
    for (uint32_t i = 0; i < ROWS; i++) for (uint32_t j = 0; j < LEN; j += 4) memcpy(big + (size_t)i * LEN + j, &i, 4);
    static uint32_t ids[N];
    static const uint8_t *ptrs[N];
    for (int keep = Q4E_ROWS_ALL; keep <= 1; keep++) {
        output_rows *r = output_rows_create(big, LEN, ROWS, keep);
        bool ok = r != NULL;
        srand(1);
        for (int k = 0; ok && k < 60; k++) {
            uint32_t n = (k % 3) ? 700 : N;
            for (uint32_t i = 0; i < n; i++) ids[i] = (uint32_t)rand() % ((k & 1) ? ROWS : 900);
            output_rows_get(r, ids, ptrs, n);
            for (uint32_t i = 0; i < n; i++) ok &= memcmp(ptrs[i], big + (size_t)ids[i] * LEN, LEN) == 0;
        }
        check(ok, keep < 0 ? "output rows, whole table kept" : keep ? "output rows, copies of the last ones" : "output rows, nothing kept");
        output_rows_destroy(r);
    }
    free(big);

    free(e);
    puts(failed ? "FAILED" : "all correct");
    return failed;
}
