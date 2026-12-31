/* Answers one prompt with a Muse Glimmer model */
#include "muse_chat.h"
#include "muse_engine.h"

#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

/* ---------------- Options ---------------- */

static void usage(const char *name) {
    fprintf(stderr,
        "Usage: %s [options] <model.gguf> <prompt>\n"
        "  --system TEXT     instructions for the model\n"
        "  --effort LEVEL    how much it reasons first: low (default), medium, high or xhigh\n"
        "  --reasoning       print the reasoning too\n"
        "  --max N           stop after N tokens (default 4096)\n"
        "  --ctx N           most tokens in the prompt and the answer together (default 16384)\n"
        "  --temp X          0: always the most likely token (default 1)\n"
        "  --top-k N         default 64\n"
        "  --top-p X         default 0.95\n"
        "  --min-p X         default 0, which is off\n"
        "  --repeat X        above 1: a penalty for tokens among the last 256 (default 1, off)\n"
        "  --seed N          the same number gives the same choices (default: the time)\n"
        "  --drafter FILE    a small model that guesses the next tokens, for faster writing\n"
        "  --draft N         the most tokens it guesses at once, 1 to 15 (default 15)\n"
        "  --kernels FILE    default build/muse_kernels.hsaco\n"
        "  --show-prompt     only print the tokens of the prompt, without loading the model\n", name);
    exit(1);
}

static double number(const char *name, const char *text) {
    char *end;
    double v = strtod(text, &end);
    if (end == text || *end || !(v >= 0 && v <= 1e9)) { fprintf(stderr, "%s: \"%s\" is not a number that fits\n", name, text); exit(1); }
    return v;
}

int main(int argc, char **argv) {
    const char *files[2], *system = "", *effort = "low", *kernels = "build/muse_kernels.hsaco", *drafter = NULL;
    int n_files = 0;
    bool show_prompt = false, reasoning = false;
    uint32_t max_tokens = 4096, ctx = 16384, draft = 15;
    uint64_t random = (uint64_t)time(NULL);
    muse_sampling s = { .temperature = 1, .top_k = 64, .top_p = 0.95f, .repeat_last = 256 }; /* the first three are from the model file */
    for (int i = 1; i < argc; i++) {
        const char *o = argv[i];
        if (strncmp(o, "--", 2) != 0) { if (n_files == 2) usage(argv[0]); files[n_files++] = o; continue; }
        if (!strcmp(o, "--reasoning")) { reasoning = true; continue; }
        if (!strcmp(o, "--show-prompt")) { show_prompt = true; continue; }
        const char *v = i + 1 < argc ? argv[++i] : NULL;
        if (!v) usage(argv[0]);
        if (!strcmp(o, "--system")) system = v;
        else if (!strcmp(o, "--effort")) effort = v;
        else if (!strcmp(o, "--kernels")) kernels = v;
        else if (!strcmp(o, "--drafter")) drafter = v;
        else if (!strcmp(o, "--draft")) draft = (uint32_t)number(o, v);
        else if (!strcmp(o, "--max")) max_tokens = (uint32_t)number(o, v);
        else if (!strcmp(o, "--ctx")) ctx = (uint32_t)number(o, v);
        else if (!strcmp(o, "--temp")) s.temperature = (float)number(o, v);
        else if (!strcmp(o, "--top-k")) s.top_k = (int)number(o, v);
        else if (!strcmp(o, "--top-p")) s.top_p = (float)number(o, v);
        else if (!strcmp(o, "--min-p")) s.min_p = (float)number(o, v);
        else if (!strcmp(o, "--repeat")) s.repeat_penalty = (float)number(o, v);
        else if (!strcmp(o, "--seed")) random = (uint64_t)number(o, v);
        else usage(argv[0]);
    }
    const int strength = muse_reasoning_strength(effort);
    if (n_files != 2 || !strength || !ctx || draft < 1 || draft > 15) usage(argv[0]);

    muse_tokenizer *tok = muse_tok_load_gguf(files[0]);
    if (!tok) return 1;
    muse_tokens text = { 0 };
    muse_message m[] = { { .role = MUSE_SYSTEM, .text = system }, { .role = MUSE_USER, .text = files[1] } };
    muse_chat_prompt(&text, tok, m, 2, NULL, strength, NULL);
    if (show_prompt) {
        for (uint32_t i = 0; i < text.n; i++) {
            char piece[512];
            muse_tok_decode_id(tok, text.id[i], piece, sizeof(piece));
            printf("%6d [%s]\n", text.id[i], piece);
        }
        return 0;
    }
    if (text.n >= ctx) { fprintf(stderr, "the prompt has %u tokens, and --ctx allows %u\n", text.n, ctx); return 1; }

    muse_engine *e = muse_engine_load(&(muse_load_opts){ .gguf_path = files[0], .hsaco_path = kernels, .max_ctx = ctx, .drafter_path = drafter, .n_draft = draft });
    if (!e) return 1;
    muse_reader reader = { .tok = tok };
    muse_part last = MUSE_NOTHING;
    sbuf piece;
    sb_init(&piece, 256);
    const uint32_t n_prompt = text.n;
    double start = seconds(), read = 0;
    bool more = true, ok = true;
    while (more && text.n < ctx && text.n - n_prompt < max_tokens) {
        ok = muse_engine_read(e, text.id, text.n) >= 0;
        if (text.n == n_prompt) read = seconds();
        int32_t id = ok ? muse_engine_next(e, &s, &random) : -1;
        if (id < 0) { ok = false; break; }
        muse_tokens_push(&text, id);
        sb_clear(&piece);
        muse_part part = muse_read_token(&reader, id, &piece);
        more = part != MUSE_END;
        if (part == MUSE_ANSWER || (part == MUSE_REASONING && reasoning)) {
            if (reasoning && part != last) printf(part == MUSE_ANSWER ? "\n\n[answer]\n" : "[reasoning]\n");
            last = part;
            fwrite(piece.data, 1, piece.len, stdout);
            fflush(stdout);
        }
    }
    printf("\n");
    fflush(stdout);
    if (ok && more) fprintf(stderr, "[stopped at the limit]\n");
    if (ok) {
        const uint32_t n_new = text.n - n_prompt;
        const double reading = read - start, writing = seconds() - read;
        fprintf(stderr, "[%u tokens read in %.1f s, %u written in %.1f s: %.1f and %.1f tokens per second]\n", n_prompt, reading, n_new, writing,
                n_prompt / fmax(reading, 1e-3), n_new / fmax(writing, 1e-3));
    }
    if (ok && drafter) {
        uint64_t drafted, accepted;
        muse_engine_drafted(e, &drafted, &accepted);
        fprintf(stderr, "[%llu of %llu guesses were right]\n", (unsigned long long)accepted, (unsigned long long)drafted);
    }
    muse_engine_free(e);
    muse_tok_free(tok);
    muse_tokens_free(&text);
    sb_free(&piece);
    return ok ? 0 : 1;
}
