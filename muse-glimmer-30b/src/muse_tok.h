#ifndef MUSE_TOK_H
#define MUSE_TOK_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

typedef struct muse_tokenizer muse_tokenizer;

muse_tokenizer *muse_tok_load_gguf(const char *gguf_path);
void            muse_tok_free(muse_tokenizer *tok);

/* Encode UTF-8 text into token IDs; returns number of tokens written (or needed if out==NULL).
 * The begin-of-text token is not added. */
int muse_tok_encode(const muse_tokenizer *tok, const char *text, size_t len,
                    int32_t *out, int max_out, bool allow_special);

/* Decode a single token ID into raw UTF-8 bytes; returns byte length (without NUL). */
size_t muse_tok_decode_id(const muse_tokenizer *tok, int32_t id, char *buf, size_t cap);

/* Special token IDs, -1 if the file does not have them */
int32_t  muse_tok_bos_id(const muse_tokenizer *tok);     /* <|begin_of_text|> */
int32_t  muse_tok_eos_id(const muse_tokenizer *tok);     /* <|end_of_text|> */
int32_t  muse_tok_eot_id(const muse_tokenizer *tok);     /* <|eot|> */
int32_t  muse_tok_eom_id(const muse_tokenizer *tok);     /* <|eom|> */
int32_t  muse_tok_start_id(const muse_tokenizer *tok);   /* <|start|> */
int32_t  muse_tok_message_id(const muse_tokenizer *tok); /* <|message|> */
int32_t  muse_tok_find_special(const muse_tokenizer *tok, const char *str);
uint32_t muse_tok_vocab_size(const muse_tokenizer *tok);

#endif /* MUSE_TOK_H */
