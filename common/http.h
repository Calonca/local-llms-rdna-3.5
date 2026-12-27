/* Reading an HTTP request and sending an answer, for the servers */
#ifndef HTTP_H
#define HTTP_H

#include "json.h"

bool send_all(int fd, const char *buf, size_t len);

/* The header lines that let pages from this origin read the answer. NULL or "": no page may. */
void put_cors_headers(sbuf *b, const char *origin);
bool send_http_json(int fd, const char *origin, int code, const char *status, const char *body, size_t body_len);

/* The headers Host and Origin, "" if the request does not have them. valid is false if one of them is empty,
 * too long or there twice. */
typedef struct { char host[256], origin[256]; bool valid; } http_from;

/* Read full HTTP request (headers + Content-Length or chunked body). Refuses a header above 256 KiB and
 * a body above 64 MiB. */
bool read_http_request(int fd, char *method, size_t mcap, char *path, size_t pcap, sbuf *body, http_from *from);

/* Any page that is open in a browser can send requests to this computer. This is true for programs, which
 * send no Origin or one that is not from the web, and for pages on this computer. If not, the server must
 * answer 403 before it does anything else. address: the one that the server listens on. If only this
 * computer can reach it, Host must name this computer too: another name can belong to a page that made its
 * name point here. */
bool http_is_allowed(const http_from *from, const char *address);

/* The other side has closed the connection. For the time between reading the request and the answer. */
bool http_client_gone(int fd);

#endif /* HTTP_H */
