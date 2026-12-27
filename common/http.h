/* Reading an HTTP request and sending an answer, for the servers */
#ifndef HTTP_H
#define HTTP_H

#include "json.h"

bool send_all(int fd, const char *buf, size_t len);
bool send_http_json(int fd, int code, const char *status, const char *body, size_t body_len);

/* Read full HTTP request (headers + Content-Length or chunked body). Refuses a header above 256 KiB and
 * a body above 64 MiB. */
bool read_http_request(int fd, char *method, size_t mcap, char *path, size_t pcap, sbuf *body);

#endif /* HTTP_H */
