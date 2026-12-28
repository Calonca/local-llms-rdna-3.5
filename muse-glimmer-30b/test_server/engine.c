/* Stands in for the engine and the tokenizer, to test the server alone.
 *
 * A token is one byte, or one of the control tokens below. The "model" writes what stands between the last
 * SAY( and )SAY of the prompt. In it, [self], [user], [end] and [say] stand for the parts of an answer,
 * [to NAME] for the start of a call, and [wait] for a token that takes 50 ms. With a drafter, it says that
 * two guesses are made per token, and one of them is right. */
#include "muse_engine.h"
#include "muse_tok.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { FIRST = 256 };
static const char *control[] = { "<|begin_of_text|>", "<|end_of_text|>", "<|eot|>", "<|eom|>", "<|start|>", "<|message|>" };

struct muse_tokenizer { int unused; };
struct muse_engine {
    int32_t *text;
    uint32_t n, ctx;
    char     say[1 << 16];
    size_t   at;
    uint64_t guesses, per_token;
    bool   (*go_on)(void *arg, uint32_t done, uint32_t n);
    void    *arg;
};

muse_tokenizer *muse_tok_load_gguf(const char *path) { (void)path; return calloc(1, sizeof(muse_tokenizer)); }
void muse_tok_free(muse_tokenizer *t) { free(t); }
int muse_tok_encode(const muse_tokenizer *t, const char *s, size_t len, int32_t *out, int room, bool special) {
    (void)t;
    int n = 0;
    for (size_t i = 0; i < len; n++) {
        int32_t id = (unsigned char)s[i];
        size_t step = 1;
        for (int k = 0; special && k < 6; k++)
            if (len - i >= strlen(control[k]) && !memcmp(s + i, control[k], strlen(control[k]))) id = FIRST + k, step = strlen(control[k]);
        if (out && n < room) out[n] = id;
        i += step;
    }
    return n;
}
size_t muse_tok_decode_id(const muse_tokenizer *t, int32_t id, char *buf, size_t cap) {
    (void)t; (void)cap;
    if (id >= FIRST) return (size_t)sprintf(buf, "%s", control[id - FIRST]);
    buf[0] = (char)id;
    buf[1] = 0;
    return 1;
}
int32_t muse_tok_eos_id(const muse_tokenizer *t)     { (void)t; return FIRST + 1; }
int32_t muse_tok_eot_id(const muse_tokenizer *t)     { (void)t; return FIRST + 2; }
int32_t muse_tok_eom_id(const muse_tokenizer *t)     { (void)t; return FIRST + 3; }
int32_t muse_tok_start_id(const muse_tokenizer *t)   { (void)t; return FIRST + 4; }
int32_t muse_tok_message_id(const muse_tokenizer *t) { (void)t; return FIRST + 5; }

muse_engine *muse_engine_load(const muse_load_opts *o) {
    muse_engine *e = calloc(1, sizeof(*e));
    e->ctx = o->max_ctx;
    e->per_token = o->drafter_path ? 2 : 0;
    e->text = malloc(o->max_ctx * sizeof(int32_t));
    return e;
}
void muse_engine_free(muse_engine *e) { if (e) free(e->text); free(e); }
void muse_engine_while_reading(muse_engine *e, bool (*go_on)(void *arg, uint32_t done, uint32_t n), void *arg) { e->go_on = go_on; e->arg = arg; }

/* Replaces the short names by what the model would write */
static void script(muse_engine *e, const char *s, size_t n) {
    static const char *names[][2] = { { "[self]", " to=self<|message|>" }, { "[user]", " to=user<|message|>" }, { "[end]", "<|eot|>" },
                                      { "[next]", "<|eom|><|start|>assistant" }, { "[say]", " to=commentary<|message|>" } };
    size_t len = 0;
    for (size_t i = 0; i < n && len < sizeof(e->say) - 64;) {
        int k = 0, name = 0;
        if (sscanf(s + i, "[to %*[a-z_]]%n", &name) == 0 && name) {
            len += (size_t)sprintf(e->say + len, " to=%.*s<|message|>", name - 5, s + i + 4);
            i += (size_t)name;
            continue;
        }
        while (k < 5 && strncmp(s + i, names[k][0], strlen(names[k][0])) != 0) k++;
        if (k < 5) len += (size_t)sprintf(e->say + len, "%s", names[k][1]), i += strlen(names[k][0]);
        else e->say[len++] = s[i++];
    }
    e->say[len] = 0;
    e->at = 0;
}

int muse_engine_read(muse_engine *e, const int32_t *tokens, uint32_t n) {
    if (n == 0 || n > e->ctx) abort(); /* the server must not ask for this */
    uint32_t same = 0;
    while (same < e->n && same + 1 < n && e->text[same] == tokens[same]) same++;
    const bool prompt = n != e->n + 1 || same != e->n;
    for (e->n = same; e->n < n;) {
        uint32_t k = n - e->n < 256 ? n - e->n : 256;
        memcpy(e->text + e->n, tokens + e->n, k * sizeof(int32_t));
        e->n += k;
        if (prompt && n > 5000) usleep(50000); /* a long prompt takes a while */
        if (e->n < n && e->go_on && !e->go_on(e->arg, e->n, n)) return -2;
    }
    if (!prompt) return (int)same;
    static char all[1 << 20];
    size_t len = 0;
    for (uint32_t i = 0; i < n && len < sizeof(all) - 1; i++) all[len++] = tokens[i] < FIRST ? (char)tokens[i] : 1;
    all[len] = 0;
    const char *from = NULL, *to;
    for (const char *p = all; (p = strstr(p, "SAY(")); p++) from = p + 4;
    if (from && (to = strstr(from, ")SAY"))) script(e, from, (size_t)(to - from));
    else e->say[e->at = 0] = 0;
    return (int)same;
}

int32_t muse_engine_next(muse_engine *e, const muse_sampling *s, uint64_t *random) {
    if (e->n == 0) abort();
    e->guesses += e->per_token;
    if (!strncmp(e->say + e->at, "[sampling]", 10)) { /* writes what it was given */
        snprintf(e->say, sizeof(e->say), "%g %d %g %g %g %lld<|eot|>", s->temperature, s->top_k, s->min_p, s->top_p, s->repeat_penalty, (long long)*random);
        e->at = 0;
    }
    if (!strncmp(e->say + e->at, "[fail]", 6)) return -1;
    if (!strncmp(e->say + e->at, "[wait]", 6)) { e->at += 6; usleep(50000); return 'w'; }
    if (!e->say[e->at]) return FIRST + 2;
    int32_t id;
    muse_tok_encode(NULL, e->say + e->at, strlen(e->say + e->at), &id, 1, true);
    e->at += id >= FIRST ? strlen(control[id - FIRST]) : 1;
    return id;
}

void muse_engine_drafted(const muse_engine *e, uint64_t *drafted, uint64_t *accepted) { *drafted = e->guesses; *accepted = e->guesses / 2; }
