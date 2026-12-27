#ifndef COMMON_BPE_TOKENIZER_H
#define COMMON_BPE_TOKENIZER_H

/* Turns text into token IDs and back, with the vocabulary and merges of a GGUF file.
 * Models differ in how they cut text into pieces before merging, so each model gives its own function. */

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

typedef struct bpe_tokenizer bpe_tokenizer;

typedef struct {
    /* Length in bytes of the first piece of the text (at least 1). */
    size_t (*split)(const uint8_t *text, size_t len);
    /* Use a piece that is a token by itself as it is, without merging (ignore_merges in tokenizer.json). */
    bool whole_pieces;
} bpe_options;

bpe_tokenizer *bpe_load_gguf(const char *gguf_path, bpe_options opts);
void           bpe_free(bpe_tokenizer *tok);

/* Encode UTF-8 text into token IDs; returns number of tokens written (or needed if out==NULL). */
int bpe_encode(const bpe_tokenizer *tok, const char *text, size_t len,
               int32_t *out, int max_out, bool allow_special);

/* Decode a single token ID into raw UTF-8 bytes; returns byte length (without NUL). */
size_t bpe_decode_id(const bpe_tokenizer *tok, int32_t id, char *buf, size_t cap);

int32_t  bpe_eos_id(const bpe_tokenizer *tok);                        /* -1 if the file has none */
int32_t  bpe_find_special(const bpe_tokenizer *tok, const char *str); /* -1 if not found */
uint32_t bpe_vocab_size(const bpe_tokenizer *tok);

#endif /* COMMON_BPE_TOKENIZER_H */
