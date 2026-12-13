#ifndef Q4F_TOKENIZER_H
#define Q4F_TOKENIZER_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

typedef struct q4_tokenizer q4_tokenizer;

q4_tokenizer *q4_tok_load_gguf(const char *gguf_path);
void          q4_tok_free(q4_tokenizer *tok);

/* Encode UTF-8 text into token IDs; returns number of tokens written (or needed if out==NULL). */
int q4_tok_encode(const q4_tokenizer *tok, const char *text, size_t len,
                  int32_t *out, int max_out, bool allow_special);

/* Decode a single token ID into raw UTF-8 bytes; returns byte length (without NUL). */
size_t q4_tok_decode_id(const q4_tokenizer *tok, int32_t id, char *buf, size_t cap);

/* Special token IDs */
int32_t q4_tok_eos_id(const q4_tokenizer *tok);
int32_t q4_tok_im_start_id(const q4_tokenizer *tok);
int32_t q4_tok_im_end_id(const q4_tokenizer *tok);
int32_t q4_tok_find_special(const q4_tokenizer *tok, const char *str);
uint32_t q4_tok_vocab_size(const q4_tokenizer *tok);

#endif /* Q4F_TOKENIZER_H */
