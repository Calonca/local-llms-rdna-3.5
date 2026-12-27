/* Turns a conversation into the tokens the model expects, and what it writes into reasoning and answer */
#ifndef MUSE_CHAT_H
#define MUSE_CHAT_H

#include "json.h"
#include "muse_tok.h"

typedef struct { int32_t *id; uint32_t n, room; } muse_tokens;

void muse_tokens_push(muse_tokens *t, int32_t id);
void muse_tokens_free(muse_tokens *t);

typedef enum { MUSE_SYSTEM, MUSE_DEVELOPER, MUSE_USER, MUSE_ASSISTANT, MUSE_TOOL } muse_role;

typedef struct { const char *name; const jval *arguments; } muse_call; /* arguments: a JSON object */

typedef struct {
    muse_role   role;
    const char *text;
    const char *reasoning; /* of the assistant. NULL or empty: none */
    const muse_call *calls; /* of the assistant */
    int         n_calls;
    const char *tool;      /* the name of the tool whose result this is */
} muse_message;

/* 0 if there is no such level */
int muse_reasoning_strength(const char *effort);

/* Adds the conversation as the chat template in the model file writes it, up to where the model goes
 * on. tools: as in a request of the OpenAI chat API, or NULL. date: "2026-01-31", or NULL for today.
 * The names of tools must be muse_tool_name_ok. */
void muse_chat_prompt(muse_tokens *t, const muse_tokenizer *tok, const muse_message *m, int n, const jval *tools, int strength, const char *date);

typedef enum { MUSE_NOTHING, MUSE_REASONING, MUSE_ANSWER, MUSE_CALL, MUSE_END } muse_part;

/* Reads what the model writes after the prompt. Set tok and has_tools, and everything else to 0. */
typedef struct {
    const muse_tokenizer *tok;
    bool      has_tools;          /* else there are no calls, and messages to others are for the user */
    bool      after_start;        /* the header began with <|start|>, so it also says who writes */
    bool      in_text;            /* after <|message|>. Before it, the text says who the message is for. */
    bool      reasoned, answered; /* there was such a message already */
    muse_part part;
    char      header[128], pending[4]; /* pending: the start of a character that is not complete yet */
    size_t    n_header, n_pending;
} muse_reader;

/* What the next token is. text gets what it adds to the reasoning, the answer or the call: whole UTF-8
 * characters, possibly none. A call is complete when the next token is not MUSE_CALL. */
muse_part muse_read_token(muse_reader *r, int32_t id, sbuf *text);

#endif /* MUSE_CHAT_H */
