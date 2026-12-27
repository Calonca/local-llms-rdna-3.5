#include "muse_chat.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ---------------- Tokens ---------------- */

static void make_room(muse_tokens *t, uint32_t more) {
    if (t->n + more <= t->room) return;
    t->room = (t->n + more) * 2;
    t->id = realloc(t->id, t->room * sizeof(int32_t));
    if (!t->id) { fprintf(stderr, "out of memory\n"); exit(1); }
}

void muse_tokens_push(muse_tokens *t, int32_t id) {
    make_room(t, 1);
    t->id[t->n++] = id;
}

void muse_tokens_free(muse_tokens *t) {
    free(t->id);
    *t = (muse_tokens){ 0 };
}

/* control: <|...|> in the text are control tokens. In text from outside they stay plain text. */
static void add(muse_tokens *t, const muse_tokenizer *tok, const char *text, size_t len, bool control) {
    int n = muse_tok_encode(tok, text, len, NULL, 0, control);
    make_room(t, (uint32_t)n);
    t->n += (uint32_t)muse_tok_encode(tok, text, len, t->id + t->n, n, control);
}

static void add_control(muse_tokens *t, const muse_tokenizer *tok, const char *text) { add(t, tok, text, strlen(text), true); }

/* ---------------- The prompt ---------------- */

int muse_reasoning_strength(const char *effort) {
    static const struct { const char *name; int strength; } levels[] = { { "low", 8 }, { "medium", 32 }, { "high", 256 }, { "xhigh", 512 } };
    for (int i = 0; i < 4; i++) if (!strcmp(effort, levels[i].name)) return levels[i].strength;
    return 0;
}

/* Text from outside, changed where the template changes it, so that nothing in it looks like a control token */
static void add_escaped(sbuf *b, const char *s) {
    while (*s) {
        size_t n = strcspn(s, "<");
        sb_append(b, s, n);
        s += n;
        if (!*s) break;
        sb_putc(b, *s++);
        if (*s == '|' || !strncmp(s, "image>", 6) || !strncmp(s, "video>", 6)) sb_putc(b, ' ');
    }
}

/* The template says "strength" in the instructions where they say "effort" */
static void effort_to_strength(sbuf *b) {
    static const char *words[][2] = { { "Reasoning effort", "Reasoning strength" }, { "Reasoning Effort", "Reasoning Strength" },
                                      { "reasoning effort", "reasoning strength" }, { "REASONING EFFORT", "REASONING STRENGTH" } };
    sbuf out;
    sb_init(&out, b->len + 64);
    for (const char *s = b->data; *s;) {
        int w = 0;
        while (w < 4 && strncmp(s, words[w][0], 16) != 0) w++;
        if (w < 4) sb_puts(&out, words[w][1]), s += 16;
        else sb_putc(&out, *s++);
    }
    sb_free(b);
    *b = out;
}

static bool names_strength(const char *s) {
    static const char want[] = "reasoning strength:";
    for (; *s; s++) {
        size_t i = 0;
        while (want[i] && (s[i] >= 'A' && s[i] <= 'Z' ? s[i] + 32 : s[i]) == want[i]) i++;
        if (!want[i]) return true;
    }
    return false;
}

static void system_text(sbuf *b, const char *instructions, int strength, const char *date) {
    char today[16];
    time_t now = time(NULL);
    strftime(today, sizeof(today), "%Y-%m-%d", localtime(&now));
    sb_printf(b, "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
                 "Knowledge cutoff: 2026-02-28.\n\n"
                 "Current date: %s.\n\n", date ? date : today);
    sbuf own;
    sb_init(&own, 256);
    add_escaped(&own, instructions);
    effort_to_strength(&own);
    if (own.len) sb_printf(b, "%s\n\n", own.data);
    if (!names_strength(own.data)) sb_printf(b, "Reasoning strength: %d.\n\n", strength);
    sb_free(&own);
    sb_puts(b, "Use the appropriate recipient for each message:\n\n"
               "- \"self\": private reasoning and tool planning.\n"
               "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n"
               "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
               "# Valid recipients: \"self\", \"commentary\", \"user\".");
}

/* One message. The text between two control tokens must go to the tokenizer in one piece. */
static void add_message(muse_tokens *t, const muse_tokenizer *tok, const char *start, const char *text, const char *end) {
    sbuf b;
    sb_init(&b, 256);
    add_escaped(&b, text);
    add_control(t, tok, start);
    add(t, tok, b.data, b.len, false);
    add_control(t, tok, end);
    sb_free(&b);
}

void muse_chat_prompt(muse_tokens *t, const muse_tokenizer *tok, const muse_message *m, int n, int strength, const char *date) {
    int i = n > 0 && (m[0].role == MUSE_SYSTEM || m[0].role == MUSE_DEVELOPER) ? 1 : 0;
    sbuf b;
    sb_init(&b, 2048);
    system_text(&b, i ? m[0].text : "", strength, date);
    add_control(t, tok, "<|begin_of_text|><|start|>system<|message|>");
    add(t, tok, b.data, b.len, false);
    add_control(t, tok, "<|eot|>");
    sb_free(&b);
    for (; i < n; i++) {
        const char *reasoning = m[i].reasoning ? m[i].reasoning : "";
        switch (m[i].role) {
            case MUSE_SYSTEM:    add_message(t, tok, "<|start|>system<|message|>", m[i].text, "<|eot|>"); break;
            case MUSE_DEVELOPER: add_message(t, tok, "<|start|>developer<|message|>", m[i].text, "<|eot|>"); break;
            case MUSE_USER:      add_message(t, tok, "<|start|>user<|message|>", m[i].text, "<|eot|>"); break;
            case MUSE_ASSISTANT:
                if (*reasoning) add_message(t, tok, "<|start|>assistant to=self<|message|>", reasoning, "<|eom|>");
                if (*m[i].text || !*reasoning) add_message(t, tok, "<|start|>assistant to=user<|message|>", m[i].text, "<|eot|>");
                break;
        }
    }
    add_control(t, tok, "<|start|>assistant");
}

/* ---------------- What the model writes ----------------
 *
 * " to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>...<|eot|>". Messages to itself are
 * its reasoning. All others are for the user. */

/* Adds the whole characters of the pending bytes and the new ones. Bytes that are no UTF-8 become U+FFFD. */
static void add_characters(muse_reader *r, const char *bytes, size_t n, sbuf *text) {
    char all[520];
    memcpy(all, r->pending, r->n_pending);
    memcpy(all + r->n_pending, bytes, n);
    n += r->n_pending;
    size_t whole = utf8_complete_prefix((const unsigned char *)all, n);
    r->n_pending = n - whole;
    memcpy(r->pending, all + whole, r->n_pending);
    for (size_t i = 0; i < whole;) {
        unsigned char c = (unsigned char)all[i];
        size_t len = c < 0x80 ? 1 : c >= 0xC2 && c < 0xE0 ? 2 : c >= 0xE0 && c < 0xF0 ? 3 : c >= 0xF0 && c < 0xF5 ? 4 : 0;
        bool ok = len > 0 && i + len <= whole;
        for (size_t k = 1; ok && k < len; k++) ok = ((unsigned char)all[i + k] & 0xC0) == 0x80;
        if (ok) sb_append(text, all + i, len), i += len;
        else sb_puts(text, "\xEF\xBF\xBD"), i++;
    }
}

muse_part muse_read_token(muse_reader *r, int32_t id, sbuf *text) {
    const muse_tokenizer *tok = r->tok;
    if (id == muse_tok_eot_id(tok) || id == muse_tok_eos_id(tok)) return MUSE_END;
    if (id == muse_tok_eom_id(tok) || id == muse_tok_start_id(tok)) {
        r->in_text = false;
        r->n_header = r->n_pending = 0;
        return MUSE_NOTHING;
    }
    if (id == muse_tok_message_id(tok)) {
        r->header[r->n_header] = 0;
        r->in_text = true;
        r->part = strstr(r->header, "to=self") ? MUSE_REASONING : MUSE_ANSWER;
        /* A blank line between two messages of the same kind */
        bool *before = r->part == MUSE_ANSWER ? &r->answered : &r->reasoned;
        if (*before) sb_puts(text, "\n\n");
        *before = true;
        return r->part;
    }
    char piece[512];
    size_t n = muse_tok_decode_id(tok, id, piece, sizeof(piece));
    if (r->in_text) {
        add_characters(r, piece, n, text);
        return r->part;
    }
    if (r->n_header + n < sizeof(r->header)) {
        memcpy(r->header + r->n_header, piece, n);
        r->n_header += n;
    }
    return MUSE_NOTHING;
}
