#define _GNU_SOURCE /* strcasestr */
#include "http.h"

#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/types.h>

enum { MAX_BODY = 64 * 1024 * 1024, MAX_CHUNK_LINE = 8192 };

bool send_all(int fd, const char *buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, buf + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        sent += (size_t)n;
    }
    return true;
}

void put_cors_headers(sbuf *b, const char *origin) {
    sb_puts(b, "Vary: Origin\r\n");
    if (!origin || !*origin) return;
    sb_printf(b, "Access-Control-Allow-Origin: %s\r\n", origin);
    sb_puts(b, "Access-Control-Allow-Headers: *\r\n"
               "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n");
}

bool send_http_json(int fd, const char *origin, int code, const char *status, const char *body, size_t body_len) {
    sbuf hdr; sb_init(&hdr, 512);
    sb_printf(&hdr,
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json; charset=utf-8\r\n",
        code, status);
    put_cors_headers(&hdr, origin);
    sb_printf(&hdr,
        "Content-Length: %zu\r\n"
        "Connection: close\r\n\r\n",
        body_len);
    bool ok = send_all(fd, hdr.data, hdr.len) && send_all(fd, body, body_len);
    sb_free(&hdr);
    return ok;
}

/* Copies the value of a header, from after its colon to the end of its line. out must be empty: a header
 * that comes twice is not valid. */
static bool copy_value(const char *s, const char *end, char out[256]) {
    while (s < end && (*s == ' ' || *s == '\t')) s++;
    while (end > s && (end[-1] == ' ' || end[-1] == '\t')) end--;
    size_t n = (size_t)(end - s);
    if (out[0] || n == 0 || n >= 256) return false;
    memcpy(out, s, n);
    out[n] = '\0';
    return true;
}

/* "localhost", "127.0.0.1", "[::1]" or the address of the server, with or without a port */
static bool is_this_computer(const char *host, const char *address) {
    const char *names[] = { "localhost", "127.0.0.1", "[::1]", address };
    for (int i = 0; i < 4; i++) {
        size_t n = strlen(names[i]);
        if (strncasecmp(host, names[i], n) != 0) continue;
        const char *rest = host + n;
        if (*rest == '\0' || (*rest == ':' && rest[1 + strspn(rest + 1, "0123456789")] == '\0')) return true;
    }
    return false;
}

bool http_is_allowed(const http_from *from, const char *address) {
    if (!from->valid) return false;
    /* A browser always sends Host */
    if (strncmp(address, "127.", 4) == 0 && from->host[0] && !is_this_computer(from->host, address)) return false;
    const char *o = from->origin;
    if (!*o) return true;
    for (const char *c = o; *c; c++) if (*c <= ' ' || *c > '~') return false;
    if (strncasecmp(o, "http://", 7) == 0) return is_this_computer(o + 7, address);
    if (strncasecmp(o, "https://", 8) == 0) return is_this_computer(o + 8, address);
    /* Browser extensions and desktop apps have their own schemes. "null" can be any page. */
    const char *scheme_end = strstr(o, "://");
    return scheme_end && scheme_end != o;
}

bool read_http_request(int fd, char *method, size_t mcap, char *path, size_t pcap, sbuf *body, http_from *from) {
    *from = (http_from){ .valid = true };
    sbuf raw; sb_init(&raw, 8192);
    char tmp[8192];
    size_t hdr_end = 0;

    while (hdr_end == 0) {
        ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) { sb_free(&raw); return false; }
        sb_append(&raw, tmp, (size_t)n);
        char *p = strstr(raw.data, "\r\n\r\n");
        if (p) { hdr_end = (size_t)(p - raw.data) + 4; break; }
        if (raw.len > 256 * 1024) { sb_free(&raw); return false; }
    }

    /* Parse request line */
    char *line_end = strstr(raw.data, "\r\n");
    if (!line_end) { sb_free(&raw); return false; }
    char *sp1 = memchr(raw.data, ' ', (size_t)(line_end - raw.data));
    if (!sp1) { sb_free(&raw); return false; }
    char *sp2 = memchr(sp1 + 1, ' ', (size_t)(line_end - (sp1 + 1)));
    if (!sp2) { sb_free(&raw); return false; }

    size_t ml = (size_t)(sp1 - raw.data); if (ml >= mcap) ml = mcap - 1;
    memcpy(method, raw.data, ml); method[ml] = '\0';
    size_t pl = (size_t)(sp2 - (sp1 + 1)); if (pl >= pcap) pl = pcap - 1;
    memcpy(path, sp1 + 1, pl); path[pl] = '\0';
    char *qm = strchr(path, '?'); if (qm) *qm = '\0';

    /* Scan headers for Content-Length, Transfer-Encoding: chunked, Expect: 100-continue, Host, Origin */
    size_t content_len = 0;
    bool has_cl = false, is_chunked = false, expect_100 = false;
    char *h = line_end + 2;
    while (h < raw.data + hdr_end - 2) {
        char *he = strstr(h, "\r\n");
        if (!he || he == h) break;
        if (strncasecmp(h, "Content-Length:", 15) == 0) {
            content_len = (size_t)strtoull(h + 15, NULL, 10);
            has_cl = true;
        } else if (strncasecmp(h, "Transfer-Encoding:", 18) == 0) {
            if (strcasestr(h + 18, "chunked") && strcasestr(h + 18, "chunked") < he) is_chunked = true;
        } else if (strncasecmp(h, "Expect:", 7) == 0) {
            if (strcasestr(h + 7, "100-continue") && strcasestr(h + 7, "100-continue") < he) expect_100 = true;
        } else if (strncasecmp(h, "Host:", 5) == 0) {
            if (!copy_value(h + 5, he, from->host)) from->valid = false;
        } else if (strncasecmp(h, "Origin:", 7) == 0) {
            if (!copy_value(h + 7, he, from->origin)) from->valid = false;
        }
        h = he + 2;
    }

    if (expect_100) {
        send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n", 25);
    }

    sb_clear(body);
    if (is_chunked) {
        sbuf cbuf; sb_init(&cbuf, 8192);
        sb_append(&cbuf, raw.data + hdr_end, raw.len - hdr_end);
        size_t pos = 0;
        for (;;) {
            while (!strstr(cbuf.data + pos, "\r\n")) {
                ssize_t n = cbuf.len - pos > MAX_CHUNK_LINE ? 0 : recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) { sb_free(&cbuf); sb_free(&raw); return false; }
                sb_append(&cbuf, tmp, (size_t)n);
            }
            char *crlf = strstr(cbuf.data + pos, "\r\n");
            /* The size comes from the other side. strtoull would also take a sign or no number at all. */
            unsigned long long csz = isxdigit((unsigned char)cbuf.data[pos]) ? strtoull(cbuf.data + pos, NULL, 16) : MAX_BODY + 1ull;
            if (csz > MAX_BODY - body->len) { sb_free(&cbuf); sb_free(&raw); return false; }
            pos = (size_t)(crlf - cbuf.data) + 2;
            if (csz == 0) break;
            while (cbuf.len < pos + csz + 2) {
                ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) { sb_free(&cbuf); sb_free(&raw); return false; }
                sb_append(&cbuf, tmp, (size_t)n);
            }
            sb_append(body, cbuf.data + pos, csz);
            pos += csz + 2;
        }
        sb_free(&cbuf);
    } else if (has_cl && content_len > 0) {
        if (content_len > MAX_BODY) { sb_free(&raw); return false; }
        sb_reserve(body, content_len);
        size_t have = raw.len - hdr_end;
        if (have > content_len) have = content_len;
        sb_append(body, raw.data + hdr_end, have);
        while (body->len < content_len) {
            size_t want = content_len - body->len;
            if (want > sizeof(tmp)) want = sizeof(tmp);
            ssize_t n = recv(fd, tmp, want, 0);
            if (n <= 0) { sb_free(&raw); return false; }
            sb_append(body, tmp, (size_t)n);
        }
    }

    sb_free(&raw);
    return true;
}

bool http_client_gone(int fd) {
    char c;
    ssize_t n = recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
    return n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR);
}
