#ifndef MUSE_ENGINE_H
#define MUSE_ENGINE_H

#include <stdint.h>

typedef struct muse_engine muse_engine;

typedef struct {
    const char *gguf_path;
    const char *q1f_path;   /* the 1-bit copy of the output matrix. NULL: gguf_path with ".q1f" added.
                             * It is written if it is missing or belongs to another model. */
    const char *hsaco_path; /* the compiled kernels */
    uint32_t    max_ctx;    /* most tokens in one conversation. 0: 131072 */
} muse_load_opts;

/* Loads the model into graphics memory. Returns NULL, with a message, if that is not possible. */
muse_engine *muse_engine_load(const muse_load_opts *opts);
void         muse_engine_free(muse_engine *e);

/* Reads a text of n tokens. tokens is always the whole text: the start that is the same as last time
 * is not calculated again. Returns the number of tokens that were reused, or -1 with a message. */
int muse_engine_read(muse_engine *e, const int32_t *tokens, uint32_t n);

#endif /* MUSE_ENGINE_H */
