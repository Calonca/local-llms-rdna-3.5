/* Broken, oversized, cut-off and refused requests for http.c and json.c. Built with the address sanitizer. */
#include "http.h"

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

static int failed;
static void check(const char *name, bool ok) {
    if (!ok) failed++;
    printf("%-60s %s\n", name, ok ? "ok" : "FAILED");
}

/* ---------------- Requests ---------------- */

typedef struct { int fd; const char *data; size_t n, piece; } sender;

static void *send_pieces(void *arg) {
    const sender *s = arg;
    for (size_t at = 0; at < s->n;) {
        size_t k = s->n - at < s->piece ? s->n - at : s->piece;
        ssize_t sent = send(s->fd, s->data + at, k, MSG_NOSIGNAL);
        if (sent <= 0) break;
        at += (size_t)sent;
    }
    shutdown(s->fd, SHUT_WR);
    return NULL;
}

/* Sends the bytes in pieces and closes that side. body gets what the reader made of it. */
static bool request(const char *data, size_t n, size_t piece, char method[16], char path[256], sbuf *body, http_from *from) {
    int fd[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, fd) != 0) { perror("socketpair"); exit(1); }
    sender s = { fd[1], data, n, piece };
    pthread_t t;
    pthread_create(&t, NULL, send_pieces, &s);
    bool ok = read_http_request(fd[0], method, 16, path, 256, body, from);
    close(fd[0]);
    pthread_join(t, NULL);
    close(fd[1]);
    return ok;
}

/* want: the body, or NULL if the request must be refused. Sent at once, in pieces of 7 and byte by byte */
static void test_request(const char *name, const char *data, size_t n, const char *want, size_t want_n) {
    static const size_t pieces[] = { SIZE_MAX, 7, 1 };
    bool good = true;
    for (int i = 0; i < 3; i++) {
        if (n > 100000 && pieces[i] < 100) continue;
        char method[16] = "", path[256] = "";
        http_from from;
        sbuf body;
        sb_init(&body, 16);
        bool ok = request(data, n, pieces[i], method, path, &body, &from);
        good = good && ok == (want != NULL);
        if (ok && want) good = good && body.len == want_n && memcmp(body.data, want, want_n) == 0 && body.data[body.len] == 0;
        sb_free(&body);
    }
    check(name, good);
}

#define REQUEST(name, text, want) test_request(name, text, sizeof(text) - 1, want, want ? strlen(want) : 0)
#define POST "POST /v1/chat/completions?x=1 HTTP/1.1\r\nHost: a\r\n"

static void test_requests(void) {
    REQUEST("a request without a body", "GET /health HTTP/1.1\r\nHost: a\r\n\r\n", "");
    REQUEST("a body with its length", POST "Content-Length: 5\r\n\r\nhello", "hello");
    REQUEST("more than its length", POST "content-length: 5\r\n\r\nhello and more", "hello");
    REQUEST("a body in chunks", POST "Transfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n6;a=b\r\n world\r\n0\r\n\r\n", "hello world");
static const char zero[] = POST "Transfer-Encoding: chunked\r\n\r\n1\r\n\0\r\n1\r\na\r\n0\r\n\r\n";
    test_request("a body with a 0 byte in chunks", zero, sizeof(zero) - 1, "\0a", 2);
    REQUEST("nothing", "", NULL);
    REQUEST("half a header", "POST /v1/chat", NULL);
    REQUEST("no spaces in the first line", "GET\r\n\r\n", NULL);
    REQUEST("one space in the first line", "GET /health\r\n\r\n", NULL);
    REQUEST("a 0 byte in the header", "GET /\0 HTTP/1.1\r\n\r\n", NULL);
    REQUEST("a body that stops early", POST "Content-Length: 50\r\n\r\nhello", NULL);
    REQUEST("a length that is too large", POST "Content-Length: 99999999999\r\n\r\nhello", NULL);
    REQUEST("a length beyond 64 bits", POST "Content-Length: 99999999999999999999999\r\n\r\nhello", NULL);
    REQUEST("a negative length", POST "Content-Length: -5\r\n\r\nhello", NULL);
    REQUEST("chunks that stop early", POST "Transfer-Encoding: chunked\r\n\r\n5\r\nhel", NULL);
    REQUEST("chunks without an end", POST "Transfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n", NULL);
    REQUEST("a chunk size that is too large", POST "Transfer-Encoding: chunked\r\n\r\nfffffff0\r\nhello\r\n0\r\n\r\n", NULL);
    REQUEST("a chunk size that wraps around", POST "Transfer-Encoding: chunked\r\n\r\nfffffffffffffff0\r\nhello\r\n0\r\n\r\n", NULL);
    REQUEST("a chunk size that is no number", POST "Transfer-Encoding: chunked\r\n\r\nxyz\r\nhello\r\n0\r\n\r\n", NULL);
}

/* size bytes after `start`, in chunks of 1 MiB or without any end */
static void test_large(const char *name, const char *start, size_t size, bool chunks, bool accept) {
    sbuf r, body;
    sb_init(&r, size + 4096);
    sb_init(&body, 16);
    sb_puts(&r, start);
    for (size_t at = 0; at < size;) {
        size_t k = size - at < 1 << 20 ? size - at : 1 << 20;
        if (chunks) sb_printf(&r, "%zx\r\n", k);
        sb_reserve(&r, k);
        memset(r.data + r.len, 'a', k);
        r.len += k;
        r.data[r.len] = 0;
        if (chunks) sb_puts(&r, "\r\n");
        at += k;
    }
    if (chunks) sb_puts(&r, "0\r\n\r\n");
    char method[16], path[256];
    http_from from;
    bool ok = request(r.data, r.len, SIZE_MAX, method, path, &body, &from);
    check(name, ok == accept && (!ok || body.len == size));
    sb_free(&r);
    sb_free(&body);
}

static void test_path(void) {
    char method[16], path[256];
    http_from from;
    sbuf body, r;
    sb_init(&body, 16);
    sb_init(&r, 1024);
    bool ok = request("GET /v1/models?a=b HTTP/1.1\r\n\r\n", 32, 3, method, path, &body, &from);
    check("method and path", ok && !strcmp(method, "GET") && !strcmp(path, "/v1/models"));
    for (int i = 0; i < 300; i++) sb_puts(&r, "LONG");
    sb_puts(&r, " /");
    for (int i = 0; i < 300; i++) sb_puts(&r, "long");
    sb_puts(&r, " HTTP/1.1\r\n\r\n");
    ok = request(r.data, r.len, 100, method, path, &body, &from);
    check("a method and a path that are too long are cut", ok && strlen(method) == 15 && strlen(path) == 255);
    sb_free(&body);
    sb_free(&r);
}

/* ---------------- Who may use the server ---------------- */

/* headers: whole lines */
static bool allowed(const char *headers, const char *address) {
    char method[16], path[256];
    http_from from;
    sbuf body, r;
    sb_init(&body, 16);
    sb_init(&r, 1024);
    sb_printf(&r, "POST / HTTP/1.1\r\n%sContent-Length: 2\r\n\r\nhi", headers);
    bool ok = request(r.data, r.len, SIZE_MAX, method, path, &body, &from) && http_is_allowed(&from, address);
    sb_free(&body);
    sb_free(&r);
    return ok;
}

static void test_header(const char *header, const char *value, const char *address, bool want) {
    char lines[2048], name[128];
    snprintf(lines, sizeof(lines), "%s%s: %s\r\n", strcmp(header, "Host") ? "Host: localhost:9931\r\n" : "", header, value);
    snprintf(name, sizeof(name), "%s on %s: %s \"%.30s\"", want ? "allowed" : "refused", address, header, value);
    check(name, allowed(lines, address) == want);
}

static void test_allowed(void) {
    static const char *const good_origins[] = { "http://localhost", "http://localhost:3000", "https://127.0.0.1:8443", "http://[::1]:80", "HTTP://LOCALHOST:3000",
                                                "chrome-extension://abcdef", "app://notes.example" };
    static const char *const bad_origins[] = { "null", "NULL", "", "x", "://x", "*", "https://example.com", "HTTPS://EXAMPLE.COM", "http://localhost.evil.example", "http://127.0.0.1.evil.example:80",
                                               "http://localhost@evil.example", "http://localhost:1@evil.example", "http://localhost:80/x", "http://evil.example#localhost", "http://", "http://0.0.0.0",
                                               "http://192.168.1.5", "http://localhost https://evil.example", "app://x, https://evil.example", "app://x\ny", "http://[::1", "http://::1" };
    static const char *const good_hosts[] = { "localhost", "localhost:9931", "LocalHost:1", "127.0.0.1", "127.0.0.1:9931", "[::1]:9931" };
    static const char *const bad_hosts[] = { "", "evil.example", "evil.example:9931", "localhost.evil.example", "127.0.0.1.evil.example", "localhost@evil.example", "localhost:80:80", "192.168.1.5", "127.0.0.5" };
#define ALL(list, header, want) for (size_t i = 0; i < sizeof(list) / sizeof(*list); i++) test_header(header, list[i], "127.0.0.1", want)
    ALL(good_origins, "Origin", true);
    ALL(bad_origins, "Origin", false);
    ALL(good_hosts, "Host", true);
    ALL(bad_hosts, "Host", false);
    test_header("Host", "127.0.0.5:9931", "127.0.0.5", true);
    test_header("Host", "evil.example", "127.0.0.5", false);
    test_header("Host", "192.168.1.5:9931", "192.168.1.5", true);
    test_header("Host", "computer.example", "0.0.0.0", true);
    test_header("Origin", "http://192.168.1.5:3000", "192.168.1.5", true);
    test_header("Origin", "https://evil.example", "0.0.0.0", false);

#define HOST "Host: localhost\r\n"
    check("allowed: no Origin and no Host", allowed("", "127.0.0.1"));
    check("refused: two origins", !allowed(HOST "Origin: http://localhost\r\nOrigin: https://evil.example\r\n", "127.0.0.1"));
    check("refused: the same origin twice", !allowed(HOST "Origin: http://localhost\r\nOrigin: http://localhost\r\n", "127.0.0.1"));
    check("refused: an empty origin and another one", !allowed(HOST "Origin:\r\norigin: http://localhost\r\n", "127.0.0.1"));
    check("refused: two hosts", !allowed(HOST "Host: evil.example\r\n", "127.0.0.1"));
    check("allowed: spaces around the values", allowed("host:\t localhost \r\nORIGIN:http://localhost\t\r\n", "127.0.0.1"));
    char text[1200];
    for (size_t n = 254; n <= 1000; n += n < 257 ? 1 : 743) { /* 255 characters fit */
        memset(text, 'a', n);
        memcpy(text, "app://", 6);
        text[n] = 0;
        test_header("Origin", text, "127.0.0.1", n <= 255);
        memcpy(text, "localhost", 9);
        test_header("Host", text, "0.0.0.0", n <= 255);
    }
}

static void test_answer_header(void) {
    static const char *const origins[] = { NULL, "", "http://localhost:3000" };
    for (int i = 0; i < 3; i++) {
        int fd[2];
        char got[1024];
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, fd) != 0) { perror("socketpair"); exit(1); }
        bool ok = send_http_json(fd[0], origins[i], 200, "OK", "{}", 2);
        ssize_t n = read(fd[1], got, sizeof(got) - 1);
        got[n > 0 ? n : 0] = 0;
        close(fd[0]);
        close(fd[1]);
        ok = ok && strstr(got, "\r\nVary: Origin\r\n") && strstr(got, "\r\nContent-Length: 2\r\n") && strstr(got, "\r\n\r\n{}");
        ok = ok && (i == 2 ? strstr(got, "\r\nAccess-Control-Allow-Origin: http://localhost:3000\r\n") != NULL : !strstr(got, "Access-Control"));
        check(i == 2 ? "an answer names the origin" : "an answer without an origin", ok);
    }
}

/* ---------------- JSON ---------------- */

/* The text is copied to a buffer of exactly its size, so that the sanitizer sees any read after it */
static bool parses(const char *text, size_t n, jval *v) {
    char *copy = malloc(n + 1);
    memcpy(copy, text, n);
    copy[n] = 0;
    jparser p = { copy, n, 0 };
    bool ok = jparse_val(&p, v, 0);
    if (ok && p.pos > n) ok = false, check("read beyond the end", false);
    if (ok) jval_free(v);
    free(copy);
    return ok;
}

static void test_json(void) {
    static const char *good[] = { "{}", "[]", " [1, -2.5e3, true, false, null, \"a\\u00e9\\ud83d\\ude00\\n\"] ", "{\"a\":{\"b\":[{}]}}", "\"\"" };
    static const char *broken[] = { "", " ", "{", "[", "[1", "[1,", "[1,]", "{\"a\"", "{\"a\":", "{\"a\":1,", "{\"a\":1,}", "{a:1}", "{1:2}", "\"a", "\"a\\", "\"\\u12", "\"\\uzzzz\"",
                                    "tru", "nul", "-", "-inf", "-nan", "1e999", "]", "}", "[}", "{\"a\":[1,{\"b\":}]}" };
    jval v;
    bool ok = true;
    for (size_t i = 0; i < sizeof(good) / sizeof(*good); i++) ok = ok && parses(good[i], strlen(good[i]), &v);
    check("JSON: valid texts", ok);
    ok = true;
    for (size_t i = 0; i < sizeof(broken) / sizeof(*broken); i++) if (parses(broken[i], strlen(broken[i]), &v)) { ok = false; printf("accepted: %s\n", broken[i]); }
    check("JSON: broken texts", ok);

    char deep[400];
    memset(deep, '[', 200);
    memset(deep + 200, ']', 200);
    check("JSON: 60 levels", parses(deep + 140, 120, &v));
    check("JSON: 200 levels", !parses(deep, 400, &v));

    /* As Python's json.dumps writes it, which the chat templates use */
    static const char *written[][2] = {
        { "{\"a\":[1,2,{\"b\":null}],\"c\":true}", "{\"a\": [1, 2, {\"b\": null}], \"c\": true}" },
        { "{ \"a\" :\n[ 1 ,2 ] , \"\":{},\"d\":[ ] }", "{\"a\": [1, 2], \"\": {}, \"d\": []}" },
        { "[\"\\u00e9\\/\\u0001\\ud83d\\ude00\\t\\\\\",\"\x7f<&>\"]", "[\"é/\\u0001\xf0\x9f\x98\x80\\t\\\\\", \"\x7f<&>\"]" },
        { "[0,-0,-7,12345678901234567890,1.0,1.50,-0.0,0.1,1e3,2.5E-3]", "[0, 0, -7, 12345678901234567890, 1.0, 1.5, -0.0, 0.1, 1000.0, 0.0025]" },
        { "[1e15,1e16,1e+21,1e-4,1e-5,1e-7,123456.789,0.30000000000000004,5e-324]", "[1000000000000000.0, 1e+16, 1e+21, 0.0001, 1e-05, 1e-07, 123456.789, 0.30000000000000004, 5e-324]" },
    };
    ok = true;
    for (size_t i = 0; i < sizeof(written) / sizeof(*written); i++) {
        jparser p = { written[i][0], strlen(written[i][0]), 0 };
        sbuf b;
        sb_init(&b, 1);
        if (!jparse_val(&p, &v, 0)) { ok = false; sb_free(&b); continue; }
        sb_append_json(&b, &v);
        if (strcmp(b.data, written[i][1]) != 0) { ok = false; printf("is:     %s\nshould: %s\n", b.data, written[i][1]); }
        jval_free(&v);
        sb_free(&b);
    }
    check("JSON: written as the chat templates write it", ok);

    /* A request cut at every place, and with random bytes changed */
    static const char text[] = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"a\\\"\\u00e9\\ud83d\\ude00\"},{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"1\"}]}],\"stream\":true,\"temperature\":0.5}";
    const size_t n = sizeof(text) - 1;
    ok = parses(text, n, &v);
    for (size_t i = 0; i < n; i++) ok = ok && !parses(text, i, &v);
    check("JSON: a request that is cut off", ok);
    uint32_t random = 1;
    for (int i = 0; i < 200000; i++) {
        char copy[sizeof(text)];
        memcpy(copy, text, sizeof(text));
        for (int k = 0; k < 3; k++) {
            random = random * 1664525u + 1013904223u;
            copy[(random >> 8) % n] = (random >> 30) ? "\"\\{}[]:,u0-e "[(random >> 24) % 13] : (char)(random >> 16);
        }
        parses(copy, n, &v);
    }
    check("JSON: 200000 requests with changed bytes", true);
}

static void test_text(void) {
    sbuf b;
    sb_init(&b, 1);
    for (int i = 0; i < 1000; i++) sb_printf(&b, "%d,", i);
    bool ok = b.len == 3890 && strlen(b.data) == b.len;
    sb_clear(&b);
    sb_append_json_str(&b, "a\"\\\n\x01é", 7);
    check("text buffer", ok && !strcmp(b.data, "\"a\\\"\\\\\\n\\u0001é\""));
    sb_free(&b);
    check("whole UTF-8 characters", utf8_complete_prefix((const unsigned char *)"aé\xe6\x97", 5) == 3 && utf8_complete_prefix((const unsigned char *)"\xf0\x9f\x98\x80", 4) == 4);
}

int main(void) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    alarm(120); /* a reader that never ends is a mistake too */
    test_requests();
    test_path();
    test_allowed();
    test_answer_header();
    test_large("a body of 64 MiB in chunks", POST "Transfer-Encoding: chunked\r\n\r\n", 64 << 20, true, true);
    test_large("a body above 64 MiB in chunks", POST "Transfer-Encoding: chunked\r\n\r\n", (64 << 20) + 1, true, false);
    test_large("a chunk size without a line end", POST "Transfer-Encoding: chunked\r\n\r\n", 32 << 20, false, false);
    test_large("a header without an end", "GET / HTTP/1.1\r\n", 32 << 20, false, false);
    test_text();
    test_json();
    printf(failed ? "%d FAILED\n" : "all correct\n", failed);
    return failed != 0;
}
