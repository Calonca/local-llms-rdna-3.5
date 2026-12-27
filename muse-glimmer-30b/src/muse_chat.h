/* Turns a conversation into the tokens the model expects, and what it writes into reasoning and answer */
#ifndef MUSE_CHAT_H
#define MUSE_CHAT_H

#include "json.h"
#include "muse_tok.h"

typedef struct { int32_t *id; uint32_t n, room; } muse_tokens;

void muse_tokens_push(muse_tokens *t, int32_t id);
void muse_tokens_free(muse_tokens *t);

typedef enum { MUSE_SYSTEM, MUSE_DEVELOPER, MUSE_USER, MUSE_ASSISTANT } muse_role;

typedef struct {
    muse_role   role;
    const char *text;
    const char *reasoning; /* of the assistant. NULL or empty: none */
} muse_message;

/* 0 if there is no such level */
int muse_reasoning_strength(const char *effort);

/* Adds the conversation as the chat template in the model file writes it, up to where the model goes
 * on. date: "2026-01-31", or NULL for today. */
void muse_chat_prompt(muse_tokens *t, const muse_tokenizer *tok, const muse_message *m, int n, int strength, const char *date);

typedef enum { MUSE_NOTHING, MUSE_REASONING, MUSE_ANSWER, MUSE_END } muse_part;

/* Reads what the model writes after the prompt. Set tok, and everything else to 0. */
typedef struct {
    const muse_tokenizer *tok;
    bool      in_text;            /* after <|message|>. Before it, the text says who the message is for. */
    bool      reasoned, answered; /* there was such a message already */
    muse_part part;
    char      header[128], pending[4]; /* pending: the start of a character that is not complete yet */
    size_t    n_header, n_pending;
} muse_reader;

/* What the next token is. text gets what it adds to the reasoning or the answer: whole UTF-8 characters,
 * possibly none. */
muse_part muse_read_token(muse_reader *r, int32_t id, sbuf *text);

#endif /* MUSE_CHAT_H */
