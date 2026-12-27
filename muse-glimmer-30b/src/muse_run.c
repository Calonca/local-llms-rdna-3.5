/* Answers one prompt with a Muse Glimmer model */
#include "muse_engine.h"
#include "muse_tok.h"

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ---------------- The prompt ---------------- */

typedef struct { int32_t *id; uint32_t n, room; } token_list;

static void *or_stop(void *p) {
    if (!p) { fprintf(stderr, "out of memory\n"); exit(1); }
    return p;
}

static void make_room(token_list *l, uint32_t more) {
    if (l->n + more <= l->room) return;
    l->room = (l->n + more) * 2;
    l->id = or_stop(realloc(l->id, l->room * sizeof(int32_t)));
}

/* control: <|...|> in the text are control tokens. In text from outside they stay plain text. */
static void add_text(token_list *l, const muse_tokenizer *tok, const char *text, bool control) {
    int n = muse_tok_encode(tok, text, strlen(text), NULL, 0, control);
    make_room(l, (uint32_t)n);
    l->n += (uint32_t)muse_tok_encode(tok, text, strlen(text), l->id + l->n, n, control);
}

/* The conversation as the chat template in the model file writes it, without tools. The text between
 * two control tokens must go to the tokenizer in one piece. */
static void add_prompt(token_list *l, const muse_tokenizer *tok, const char *system, const char *prompt, int strength) {
    static const char *format =
        "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
        "Knowledge cutoff: 2026-02-28.\n\n"
        "Current date: %s.\n\n"
        "%s%s"
        "Reasoning strength: %d.\n\n"
        "Use the appropriate recipient for each message:\n\n"
        "- \"self\": private reasoning and tool planning.\n"
        "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n"
        "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
        "# Valid recipients: \"self\", \"commentary\", \"user\".";
    char date[16];
    time_t now = time(NULL);
    strftime(date, sizeof(date), "%Y-%m-%d", localtime(&now));
    size_t size = strlen(format) + strlen(system) + 64;
    char *text = or_stop(malloc(size));
    snprintf(text, size, format, date, system, *system ? "\n\n" : "", strength);
    add_text(l, tok, "<|begin_of_text|><|start|>system<|message|>", true);
    add_text(l, tok, text, false);
    add_text(l, tok, "<|eot|><|start|>user<|message|>", true);
    add_text(l, tok, prompt, false);
    add_text(l, tok, "<|eot|><|start|>assistant", true);
    free(text);
}

/* ---------------- The answer ---------------- */

/* The model writes messages: " to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>...<|eot|>".
 * Those to itself are its reasoning. */
typedef struct {
    const muse_tokenizer *tok;
    bool show_all;    /* also the reasoning */
    bool in_header, visible, something;
    char header[128];
} answer;

/* Prints the token if it belongs to the answer. Returns false after the last one. */
static bool print_token(answer *a, int32_t id) {
    char piece[512];
    if (id == muse_tok_eot_id(a->tok) || id == muse_tok_eos_id(a->tok)) return false;
    if (id == muse_tok_eom_id(a->tok) || id == muse_tok_start_id(a->tok)) {
        a->in_header = true;
        a->header[0] = 0;
    } else if (id == muse_tok_message_id(a->tok)) {
        a->in_header = false;
        a->visible = a->show_all || !strstr(a->header, "to=self");
        if (a->visible && a->something) printf("\n\n");
        if (a->visible && a->show_all) printf("[%s]\n", strstr(a->header, "to=") ? strstr(a->header, "to=") : "to=user");
    } else {
        size_t n = muse_tok_decode_id(a->tok, id, piece, sizeof(piece));
        if (a->in_header) {
            size_t len = strlen(a->header);
            if (len + n < sizeof(a->header)) { memcpy(a->header + len, piece, n); a->header[len + n] = 0; }
        } else if (a->visible) {
            fwrite(piece, 1, n, stdout);
            fflush(stdout);
            a->something = true;
        }
    }
    return true;
}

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
    static const struct { const char *name; int strength; } levels[] = { { "low", 8 }, { "medium", 32 }, { "high", 256 }, { "xhigh", 512 } };
    const char *files[2], *system = "", *effort = "low", *kernels = "build/muse_kernels.hsaco";
    int n_files = 0, strength = 0;
    bool show_prompt = false, reasoning = false;
    uint32_t max_tokens = 4096, ctx = 16384;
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
    for (int i = 0; i < 4; i++) if (!strcmp(effort, levels[i].name)) strength = levels[i].strength;
    if (n_files != 2 || !strength || !ctx) usage(argv[0]);

    muse_tokenizer *tok = muse_tok_load_gguf(files[0]);
    if (!tok) return 1;
    token_list text = { 0 };
    add_prompt(&text, tok, system, files[1], strength);
    if (show_prompt) {
        for (uint32_t i = 0; i < text.n; i++) {
            char piece[512];
            muse_tok_decode_id(tok, text.id[i], piece, sizeof(piece));
            printf("%6d [%s]\n", text.id[i], piece);
        }
        return 0;
    }
    if (text.n >= ctx) { fprintf(stderr, "the prompt has %u tokens, and --ctx allows %u\n", text.n, ctx); return 1; }

    muse_engine *e = muse_engine_load(&(muse_load_opts){ .gguf_path = files[0], .hsaco_path = kernels, .max_ctx = ctx });
    if (!e) return 1;
    answer a = { .tok = tok, .show_all = reasoning, .in_header = true };
    const uint32_t n_prompt = text.n;
    double start = seconds(), read = 0;
    bool more = true, ok = true;
    while (more && text.n < ctx && text.n - n_prompt < max_tokens) {
        ok = muse_engine_read(e, text.id, text.n) >= 0;
        if (text.n == n_prompt) read = seconds();
        int32_t id = ok ? muse_engine_next(e, &s, &random) : -1;
        if (id < 0) { ok = false; break; }
        make_room(&text, 1);
        text.id[text.n++] = id;
        more = print_token(&a, id);
    }
    printf("\n");
    fflush(stdout);
    if (ok && more) fprintf(stderr, "[stopped at the limit]\n");
    if (ok) fprintf(stderr, "[%u tokens read in %.1f s, %u written in %.1f s]\n", n_prompt, read - start, text.n - n_prompt, seconds() - read);
    muse_engine_free(e);
    muse_tok_free(tok);
    free(text.id);
    return ok ? 0 : 1;
}
