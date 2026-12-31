#ifndef MUSE_ENGINE_H
#define MUSE_ENGINE_H

#include <stdbool.h>
#include <stdint.h>

typedef struct muse_engine muse_engine;

typedef struct {
    const char *gguf_path;
    const char *q1f_path;   /* the 1-bit copy of the output matrix. NULL: gguf_path with ".q1f" added.
                             * It is written if it is missing or belongs to another model. */
    const char *hsaco_path; /* the compiled kernels */
    uint32_t    max_ctx;    /* most tokens in one conversation. 0: 131072 */
    const char *drafter_path; /* a small model that guesses the next tokens, for faster writing. NULL: none */
    uint32_t    n_draft;      /* the most it guesses at once, up to 15. 0: 15 */
    uint32_t    n_outputs;    /* for tests: how many tokens at once can have an output. 0: as many as needed */
} muse_load_opts;

/* Loads the model into graphics memory. Returns NULL, with a message, if that is not possible. */
muse_engine *muse_engine_load(const muse_load_opts *opts);
void         muse_engine_free(muse_engine *e);

/* Reads a text of n tokens. tokens is always the whole text: the start that is the same as last time
 * is not calculated again. Returns the number of tokens that were reused, or -1 with a message. */
int muse_engine_read(muse_engine *e, const int32_t *tokens, uint32_t n);

/* Lets the program look around during a long muse_engine_read: go_on is called after every 256 tokens or
 * less. If it returns false, muse_engine_read stops and returns -2. What was read is kept. NULL: off. */
void muse_engine_while_reading(muse_engine *e, bool (*go_on)(void *arg, uint32_t done, uint32_t n), void *arg);

/* How to pick a token. All zero: always the most likely one. */
typedef struct {
    float temperature;    /* 0: the most likely token. Higher: more variety. */
    int   top_k;          /* only the first k tokens. 0: no limit */
    float min_p;          /* only tokens with at least this part of the chance of the first one. 0: off */
    float top_p;          /* only the first tokens that together have this chance. 0 or 1: off */
    float repeat_penalty; /* above 1: tokens that are in the text already get less likely */
    int   repeat_last;    /* how many of the last tokens of the text count for that */
} muse_sampling;

/* Picks the token that comes after the text of the last muse_engine_read. random: any number to start
 * with, changed by each call. Only the tokens with the highest rough values take part, about 2048.
 * With a drafter, the tokens have the same chances, but the same number to start with gives another text.
 * Returns -1, with a message, if no text was read. */
int32_t muse_engine_next(muse_engine *e, const muse_sampling *s, uint64_t *random);

/* How many tokens the drafter guessed since the engine was loaded, and how many of them were right */
void muse_engine_drafted(const muse_engine *e, uint64_t *drafted, uint64_t *accepted);

#endif /* MUSE_ENGINE_H */
