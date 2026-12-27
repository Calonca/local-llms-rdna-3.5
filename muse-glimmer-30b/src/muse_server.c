/* An HTTP server for Muse Glimmer that understands the requests of the OpenAI chat API.
 *
 * It answers one request at a time, and only programs on the same computer. */
#include "http.h"
#include "muse_chat.h"
#include "muse_engine.h"

#include <arpa/inet.h>
#include <errno.h>
#include <math.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

static volatile sig_atomic_t stop_now;
static void on_signal(int s) { (void)s; stop_now = 1; }

typedef struct {
    muse_engine    *engine;
    muse_tokenizer *tok;
    const char     *name;     /* of the model, for the clients */
    uint32_t        ctx;
    muse_sampling   sampling; /* for requests that do not say it */
    uint64_t        requests;
} server;

/* The connection of one request */
typedef struct { int fd; const char *origin; } client; /* origin: the page that may read the answer, or NULL */

static double seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static void send_error(const client *c, int code, const char *status, const char *message) {
    sbuf b;
    sb_init(&b, 256);
    sb_puts(&b, "{\"error\":{\"message\":");
    sb_append_json_str(&b, message, strlen(message));
    sb_printf(&b, ",\"type\":\"%s\"}}", code < 500 ? "invalid_request_error" : "server_error");
    send_http_json(c->fd, c->origin, code, status, b.data, b.len);
    sb_free(&b);
}

/* ---------------- Reading the request ---------------- */

enum { MAX_STOPS = 8 };

typedef struct {
    muse_message *messages;
    char        **texts;      /* made from contents with several parts, to be freed */
    int           n, n_texts;
    bool          stream;
    uint32_t      max_tokens; /* 0: as many as there is room for */
    int           strength;
    muse_sampling sampling;
    uint64_t      random;
    const char   *stops[MAX_STOPS];
    int           n_stops;
} chat_request;

static void free_request(chat_request *r) {
    for (int i = 0; i < r->n_texts; i++) free(r->texts[i]);
    free(r->texts);
    free(r->messages);
}

/* Changes *out only if the request has the key. Returns false if the value does not fit. */
static bool number(const jval *req, const char *key, double least, double most, double *out) {
    const jval *v = jobj_get(req, key);
    if (!v || v->type == J_NULL) return true;
    if (v->type != J_NUM || !(v->nval >= least && v->nval <= most)) return false;
    *out = v->nval;
    return true;
}

/* A content is a text, or a list of parts. NULL, with a reason, if it has something else than text. */
static const char *content_text(chat_request *r, const jval *content, const char **why) {
    if (!content || content->type == J_NULL) return "";
    if (content->type == J_STR) return content->sval;
    if (content->type != J_ARR) { *why = "a content must be a text or a list of parts"; return NULL; }
    sbuf b;
    sb_init(&b, 256);
    for (size_t i = 0; i < content->count; i++) {
        const char *type = jstr_or(jobj_get(&content->items[i], "type"), "");
        const jval *text = jobj_get(&content->items[i], "text");
        if ((strcmp(type, "text") && strcmp(type, "input_text") && strcmp(type, "output_text")) || !text || text->type != J_STR) {
            *why = "only parts of the type \"text\" are supported";
            sb_free(&b);
            return NULL;
        }
        sb_puts(&b, text->sval);
    }
    return r->texts[r->n_texts++] = b.data;
}

static bool read_messages(chat_request *r, const jval *list, const char **why) {
    if (!list || list->type != J_ARR || list->count == 0) { *why = "\"messages\" is missing or empty"; return false; }
    r->messages = calloc(list->count, sizeof(*r->messages));
    r->texts = calloc(list->count, sizeof(*r->texts));
    if (!r->messages || !r->texts) { *why = "out of memory"; return false; }
    for (size_t i = 0; i < list->count; i++) {
        static const char *roles[] = { "system", "developer", "user", "assistant" }; /* in the order of muse_role */
        const jval *m = &list->items[i];
        const char *role = jstr_or(jobj_get(m, "role"), "");
        int k = 0;
        while (k < 4 && strcmp(role, roles[k]) != 0) k++;
        if (k == 4) { *why = "a message has a role that is not supported"; return false; }
        const jval *reasoning = jobj_get(m, "reasoning_content");
        if (!reasoning) reasoning = jobj_get(m, "reasoning");
        const char *text = content_text(r, jobj_get(m, "content"), why);
        if (!text) return false;
        r->messages[r->n++] = (muse_message){ .role = (muse_role)k, .text = text, .reasoning = jstr_or(reasoning, "") };
    }
    return true;
}

static bool is_list_with_items(const jval *v) { return v && v->type == J_ARR && v->count > 0; }

/* Returns false, with a reason, if the server cannot do what the request asks */
static bool read_request(const server *s, const jval *req, chat_request *r, const char **why) {
    *r = (chat_request){ .sampling = s->sampling, .random = (uint64_t)time(NULL) * 1000003u + s->requests };
    if (!read_messages(r, jobj_get(req, "messages"), why)) return false;
    if (is_list_with_items(jobj_get(req, "tools"))) { *why = "tools are not supported yet"; return false; }
    const char *format = jstr_or(jobj_get(jobj_get(req, "response_format"), "type"), "text");
    if (strcmp(format, "text") != 0) { *why = "only the response format \"text\" is supported"; return false; }

    double n = 1, max = 0, temperature = r->sampling.temperature, top_k = r->sampling.top_k, top_p = r->sampling.top_p,
           min_p = r->sampling.min_p, repeat = r->sampling.repeat_penalty, seed = (double)(r->random & 0xFFFFFFFFFFFFu);
    if (!number(req, "n", 1, 1, &n)) { *why = "\"n\" can only be 1"; return false; }
    if (!number(req, "max_tokens", 1, 1e9, &max) || !number(req, "max_completion_tokens", 1, 1e9, &max) ||
        !number(req, "temperature", 0, 100, &temperature) || !number(req, "top_k", -1, 1e9, &top_k) ||
        !number(req, "top_p", 0, 1, &top_p) || !number(req, "min_p", 0, 1, &min_p) ||
        !number(req, "repeat_penalty", 0, 100, &repeat) || !number(req, "seed", -1e15, 1e15, &seed)) {
        *why = "a number is missing or outside its range";
        return false;
    }
    r->max_tokens = (uint32_t)max;
    r->sampling.temperature = (float)temperature;
    r->sampling.top_k = top_k < 0 ? 0 : (int)top_k;
    r->sampling.top_p = (float)top_p;
    r->sampling.min_p = (float)min_p;
    r->sampling.repeat_penalty = (float)repeat;
    r->random = (uint64_t)(int64_t)seed;

    const jval *stream = jobj_get(req, "stream"), *stops = jobj_get(req, "stop");
    r->stream = stream && stream->type == J_BOOL && stream->bval;
    if (stops && stops->type == J_STR && *stops->sval) r->stops[r->n_stops++] = stops->sval;
    for (size_t i = 0; stops && stops->type == J_ARR && i < stops->count; i++) {
        if (r->n_stops == MAX_STOPS) { *why = "there are too many stop texts"; return false; }
        if (stops->items[i].type == J_STR && *stops->items[i].sval) r->stops[r->n_stops++] = stops->items[i].sval;
    }

    /* The model always reasons, so the levels below "low" are "low" too */
    const char *effort = jstr_or(jobj_get(req, "reasoning_effort"), "low");
    if (!strcmp(effort, "none") || !strcmp(effort, "off") || !strcmp(effort, "minimal")) effort = "low";
    r->strength = muse_reasoning_strength(effort);
    if (!r->strength) { *why = "\"reasoning_effort\" must be low, medium, high or xhigh"; return false; }
    return true;
}

/* ---------------- Sending the answer ---------------- */

typedef struct {
    const client *c;
    const char   *model;   /* as a JSON string */
    char          id[48];
    long          created;
    bool          stream, gone;
    double        last_sent;
    sbuf          reasoning, answer;
    size_t        n_sent;  /* bytes of the answer that the client has */
} reply;

static void send_chunk(reply *r, const char *text, size_t n) {
    if (r->gone) return;
    if (!send_all(r->c->fd, text, n)) r->gone = true;
    r->last_sent = seconds();
}

/* delta: what is new, as JSON. rest: what comes after it in the chunk. */
static void send_delta(reply *r, const char *delta, const char *rest) {
    sbuf b;
    sb_init(&b, strlen(delta) + 256);
    sb_printf(&b, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":%s,"
                  "\"choices\":[{\"index\":0,\"delta\":%s,\"finish_reason\":%s}\n\n", r->id, r->created, r->model, delta, rest);
    send_chunk(r, b.data, b.len);
    sb_free(&b);
}

static void send_text(reply *r, const char *field, const char *text, size_t n) {
    if (!r->stream || n == 0) return;
    sbuf b;
    sb_init(&b, n + 64);
    sb_printf(&b, "{\"%s\":", field);
    sb_append_json_str(&b, text, n);
    sb_putc(&b, '}');
    send_delta(r, b.data, "null}]");
    sb_free(&b);
}

/* How many bytes at the end of the answer may be the beginning of a stop text */
static size_t maybe_stop(const chat_request *q, const sbuf *answer) {
    size_t most = 0;
    for (int i = 0; i < q->n_stops; i++)
        for (size_t n = strlen(q->stops[i]) - 1; n > most; n--)
            if (n <= answer->len && !memcmp(answer->data + answer->len - n, q->stops[i], n)) most = n;
    return most;
}

/* Cuts the answer at the first stop text, if there is one. from: where new text begins. */
static bool cut_at_stop(const chat_request *q, sbuf *answer, size_t from) {
    const char *first = NULL;
    for (int i = 0; i < q->n_stops; i++) {
        size_t n = strlen(q->stops[i]), back = from < n - 1 ? from : n - 1;
        const char *at = strstr(answer->data + from - back, q->stops[i]);
        if (at && (!first || at < first)) first = at;
    }
    if (!first) return false;
    answer->len = (size_t)(first - answer->data);
    answer->data[answer->len] = 0;
    return true;
}

/* During a long prompt: stops when the client is gone, and sends a comment every few seconds, so that it
 * does not give up */
static bool while_reading(void *arg, uint32_t done, uint32_t n) {
    reply *r = arg;
    if (!r->gone && http_client_gone(r->c->fd)) r->gone = true;
    if (r->stream && !r->gone && seconds() - r->last_sent > 5) {
        char text[64];
        int len = snprintf(text, sizeof(text), ": read %u of %u tokens\n\n", done, n);
        send_chunk(r, text, (size_t)len);
    }
    return !r->gone && !stop_now;
}

static void send_start(reply *r) {
    sbuf b;
    sb_init(&b, 512);
    sb_puts(&b, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\n");
    put_cors_headers(&b, r->c->origin);
    sb_puts(&b, "Connection: close\r\n\r\n");
    send_chunk(r, b.data, b.len);
    sb_free(&b);
    send_delta(r, "{\"role\":\"assistant\"}", "null}]");
}

static void send_end(reply *r, const char *why, uint32_t n_prompt, uint32_t n_new, uint32_t n_same) {
    sbuf b;
    sb_init(&b, r->answer.len + r->reasoning.len + 1024);
    char usage[256];
    snprintf(usage, sizeof(usage), "\"%s\"}],\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u,"
             "\"prompt_tokens_details\":{\"cached_tokens\":%u}}}", why, n_prompt, n_new, n_prompt + n_new, n_same);
    if (r->stream) {
        send_text(r, "content", r->answer.data + r->n_sent, r->answer.len - r->n_sent);
        sb_printf(&b, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":%s,"
                      "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":%s\n\ndata: [DONE]\n\n", r->id, r->created, r->model, usage);
        send_chunk(r, b.data, b.len);
    } else {
        sb_printf(&b, "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%ld,\"model\":%s,"
                      "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":", r->id, r->created, r->model);
        sb_append_json_str(&b, r->answer.data, r->answer.len);
        if (r->reasoning.len) {
            sb_puts(&b, ",\"reasoning_content\":");
            sb_append_json_str(&b, r->reasoning.data, r->reasoning.len);
        }
        sb_printf(&b, "},\"finish_reason\":%s", usage);
        send_http_json(r->c->fd, r->c->origin, 200, "OK", b.data, b.len);
    }
    sb_free(&b);
}

/* ---------------- One conversation ---------------- */

/* Writes until the model ends its answer. Returns why it stopped, or NULL if the client is gone or the
 * engine failed. */
static const char *write_answer(server *s, chat_request *q, reply *r, muse_tokens *text, uint32_t limit) {
    muse_reader reader = { .tok = s->tok };
    sbuf piece;
    sb_init(&piece, 256);
    const char *why = "length";
    while (text->n < limit) {
        int32_t id = muse_engine_next(s->engine, &q->sampling, &q->random);
        if (id < 0) { why = NULL; break; }
        muse_tokens_push(text, id);
        sb_clear(&piece);
        muse_part part = muse_read_token(&reader, id, &piece);
        if (part == MUSE_END) { why = "stop"; break; }
        if (part == MUSE_REASONING) {
            sb_append(&r->reasoning, piece.data, piece.len);
            send_text(r, "reasoning_content", piece.data, piece.len);
        } else if (part == MUSE_ANSWER) {
            size_t from = r->answer.len;
            sb_append(&r->answer, piece.data, piece.len);
            if (cut_at_stop(q, &r->answer, from)) { why = "stop"; break; }
            size_t sure = r->answer.len - maybe_stop(q, &r->answer);
            if (sure > r->n_sent) {
                send_text(r, "content", r->answer.data + r->n_sent, sure - r->n_sent);
                r->n_sent = sure;
            }
        }
        if (r->gone || http_client_gone(r->c->fd) || stop_now) { r->gone = true; why = NULL; break; }
        if (text->n < limit && muse_engine_read(s->engine, text->id, text->n) < 0) { why = NULL; break; }
    }
    sb_free(&piece);
    return why;
}

static void chat(server *s, const client *c, const jval *req) {
    chat_request q;
    const char *why = NULL;
    if (!read_request(s, req, &q, &why)) {
        send_error(c, 400, "Bad Request", why);
        free_request(&q);
        return;
    }
    muse_tokens text = { 0 };
    muse_chat_prompt(&text, s->tok, q.messages, q.n, q.strength, NULL);
    const uint32_t n_prompt = text.n;
    if (n_prompt >= s->ctx) {
        char message[160];
        snprintf(message, sizeof(message), "the prompt has %u tokens, and the server has room for %u with the answer", n_prompt, s->ctx);
        send_error(c, 400, "Bad Request", message);
        muse_tokens_free(&text);
        free_request(&q);
        return;
    }
    const uint32_t limit = q.max_tokens && q.max_tokens < s->ctx - n_prompt ? n_prompt + q.max_tokens : s->ctx;

    sbuf name;
    sb_init(&name, 64);
    const char *model = jstr_or(jobj_get(req, "model"), s->name);
    sb_append_json_str(&name, model, strlen(model));
    reply r = { .c = c, .model = name.data, .created = (long)time(NULL), .stream = q.stream, .last_sent = seconds() };
    snprintf(r.id, sizeof(r.id), "chatcmpl-muse-%ld-%llu", r.created, (unsigned long long)s->requests);
    sb_init(&r.reasoning, 1024);
    sb_init(&r.answer, 1024);
    if (r.stream) send_start(&r);

    const double start = seconds();
    muse_engine_while_reading(s->engine, while_reading, &r);
    int same = r.gone ? -2 : muse_engine_read(s->engine, text.id, n_prompt);
    muse_engine_while_reading(s->engine, NULL, NULL);
    const double read = seconds();
    if (same >= 0) why = write_answer(s, &q, &r, &text, limit);
    const uint32_t n_new = text.n - n_prompt;
    if (why && !r.gone) send_end(&r, why, n_prompt, n_new, (uint32_t)same);
    else if (!r.gone && !r.stream) send_error(c, 500, "Internal Server Error", "the engine failed");
    else if (!r.gone) {
        static const char failed[] = "data: {\"error\":{\"message\":\"the engine failed\",\"type\":\"server_error\"}}\n\n";
        send_chunk(&r, failed, sizeof(failed) - 1);
    }
    fprintf(stderr, "[muse_server] prompt %u tokens, %d of them known, read in %.1f s; %u written in %.1f s; %s\n", n_prompt,
            same > 0 ? same : 0, read - start, n_new, seconds() - read, r.gone ? "the client is gone" : why ? why : "failed");
    sb_free(&r.reasoning);
    sb_free(&r.answer);
    sb_free(&name);
    muse_tokens_free(&text);
    free_request(&q);
}

/* ---------------- Connections ---------------- */

static void answer(server *s, int fd) {
    char method[16], path[256];
    http_from from;
    sbuf body;
    sb_init(&body, 8192);
    client c = { .fd = fd };
    if (!read_http_request(fd, method, sizeof(method), path, sizeof(path), &body, &from)) {
        send_error(&c, 400, "Bad Request", "the request is broken or too large");
        sb_free(&body);
        return;
    }
    const char *p = strncmp(path, "/v1/", 4) == 0 ? path + 3 : path;
    const bool get = !strcmp(method, "GET"), post = !strcmp(method, "POST");
    if (!http_is_allowed(&from, "127.0.0.1")) {
        send_error(&c, 403, "Forbidden", "only programs and pages on this computer may use this server");
        sb_free(&body);
        return;
    }
    c.origin = from.origin;
    if (!strcmp(method, "OPTIONS")) {
        send_http_json(fd, c.origin, 200, "OK", "", 0);
    } else if (get && !strcmp(path, "/health")) {
        send_http_json(fd, c.origin, 200, "OK", "{\"status\":\"ok\"}", 15);
    } else if (get && !strcmp(p, "/models")) {
        sbuf b;
        sb_init(&b, 256);
        sb_puts(&b, "{\"object\":\"list\",\"data\":[{\"id\":");
        sb_append_json_str(&b, s->name, strlen(s->name));
        sb_printf(&b, ",\"object\":\"model\",\"created\":%ld,\"owned_by\":\"muse_server\",\"context_length\":%u}]}", (long)time(NULL), s->ctx);
        send_http_json(fd, c.origin, 200, "OK", b.data, b.len);
        sb_free(&b);
    } else if (post && !strcmp(p, "/chat/completions")) {
        jparser parser = { body.data, body.len, 0 };
        jval req;
        bool ok = jparse_val(&parser, &req, 0);
        s->requests++;
        if (ok && req.type == J_OBJ) chat(s, &c, &req);
        else send_error(&c, 400, "Bad Request", "the body is not a JSON object");
        if (ok) jval_free(&req);
    } else {
        send_error(&c, 404, "Not Found", "there is nothing at this address");
    }
    sb_free(&body);
}

static int listen_on(int port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0), one = 1;
    struct sockaddr_in a = { .sin_family = AF_INET, .sin_port = htons((uint16_t)port), .sin_addr.s_addr = htonl(INADDR_LOOPBACK) };
    if (fd < 0) { perror("socket"); return -1; }
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    if (bind(fd, (struct sockaddr *)&a, sizeof(a)) != 0 || listen(fd, 16) != 0) {
        fprintf(stderr, "cannot listen on 127.0.0.1:%d: %s\n", port, strerror(errno));
        close(fd);
        return -1;
    }
    return fd;
}

static void serve(server *s, int listener) {
    while (!stop_now) {
        struct pollfd p = { .fd = listener, .events = POLLIN };
        if (poll(&p, 1, 1000) <= 0) continue;
        int fd = accept(listener, NULL, NULL), one = 1;
        if (fd < 0) continue;
        /* A client that sends or takes nothing must not keep the others waiting */
        struct timeval wait = { .tv_sec = 10 };
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &wait, sizeof(wait));
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &wait, sizeof(wait));
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        answer(s, fd);
        close(fd);
    }
}

/* ---------------- Options ---------------- */

static void usage(const char *name) {
    fprintf(stderr,
        "Usage: %s [options] <model.gguf>\n"
        "  --port N          default 9932. The server listens on 127.0.0.1 only.\n"
        "  --ctx N           most tokens in a conversation (default 32768, at most 131072)\n"
        "  --alias NAME      the name of the model for the clients (default muse-glimmer-1.5)\n"
        "  --kernels FILE    default build/muse_kernels.hsaco\n"
        "For requests that do not say it:\n"
        "  --temp X          0: always the most likely token (default 1)\n"
        "  --top-k N         default 64\n"
        "  --top-p X         default 0.95\n"
        "  --min-p X         default 0, which is off\n", name);
    exit(1);
}

static double option(const char *name, const char *text, double least, double most) {
    char *end;
    double v = strtod(text, &end);
    if (end == text || *end || !(v >= least && v <= most)) {
        fprintf(stderr, "%s must be a number from %g to %g\n", name, least, most);
        exit(1);
    }
    return v;
}

int main(int argc, char **argv) {
    const char *file = NULL, *kernels = "build/muse_kernels.hsaco";
    int port = 9932;
    server s = { .name = "muse-glimmer-1.5", .ctx = 32768,
                 .sampling = { .temperature = 1, .top_k = 64, .top_p = 0.95f, .repeat_last = 256 } }; /* from the model file */
    for (int i = 1; i < argc; i++) {
        const char *o = argv[i];
        if (strncmp(o, "--", 2) != 0) { if (file) usage(argv[0]); file = o; continue; }
        const char *v = i + 1 < argc ? argv[++i] : NULL;
        if (!v) usage(argv[0]);
        if (!strcmp(o, "--port")) port = (int)option(o, v, 1, 65535);
        else if (!strcmp(o, "--ctx")) s.ctx = (uint32_t)option(o, v, 256, 131072);
        else if (!strcmp(o, "--alias")) s.name = v;
        else if (!strcmp(o, "--kernels")) kernels = v;
        else if (!strcmp(o, "--temp")) s.sampling.temperature = (float)option(o, v, 0, 100);
        else if (!strcmp(o, "--top-k")) s.sampling.top_k = (int)option(o, v, 0, 1e9);
        else if (!strcmp(o, "--top-p")) s.sampling.top_p = (float)option(o, v, 0, 1);
        else if (!strcmp(o, "--min-p")) s.sampling.min_p = (float)option(o, v, 0, 1);
        else usage(argv[0]);
    }
    if (!file) usage(argv[0]);

    struct sigaction sa = { .sa_handler = on_signal };
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);

    int listener = listen_on(port); /* before loading, which takes a while */
    if (listener < 0) return 1;
    s.tok = muse_tok_load_gguf(file);
    s.engine = s.tok ? muse_engine_load(&(muse_load_opts){ .gguf_path = file, .hsaco_path = kernels, .max_ctx = s.ctx }) : NULL;
    const bool ok = s.engine != NULL;
    if (ok) {
        fprintf(stderr, "[muse_server] http://127.0.0.1:%d/v1, model %s, context %u tokens\n", port, s.name, s.ctx);
        serve(&s, listener);
    }
    close(listener);
    muse_engine_free(s.engine);
    muse_tok_free(s.tok);
    return ok ? 0 : 1;
}
