/* A growing text buffer, and reading and writing JSON, for the servers */
#ifndef JSON_H
#define JSON_H

#include <stdbool.h>
#include <stddef.h>

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} sbuf;

void sb_init(sbuf *b, size_t cap);
void sb_free(sbuf *b);
void sb_clear(sbuf *b);
void sb_reserve(sbuf *b, size_t extra);
void sb_append(sbuf *b, const char *s, size_t n);
void sb_puts(sbuf *b, const char *s);
void sb_putc(sbuf *b, char c);
void sb_printf(sbuf *b, const char *format, ...) __attribute__((format(printf, 2, 3)));
void sb_append_json_str_body(sbuf *b, const char *s, size_t n); /* without the quotes */
void sb_append_json_str(sbuf *b, const char *s, size_t n);

typedef enum { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } jtype;

typedef struct jval jval;
struct jval {
    jtype       type;
    bool        bval;
    double      nval;
    char       *sval;
    size_t      slen;
    const char *raw;     /* slice into input JSON string */
    size_t      raw_len;
    jval       *items;   /* for ARR / OBJ values */
    char      **keys;    /* for OBJ keys */
    size_t      count;
};

/* Writes a value the way the chat templates of the models do (Python's json.dumps with ensure_ascii=False):
 * a space after each comma and colon, text without needless escapes, however the client wrote it */
void sb_append_json(sbuf *b, const jval *v);

typedef struct {
    const char *s;
    size_t      len;
    size_t      pos;
} jparser;

void jskip_ws(jparser *p); /* skips spaces and line ends */

/* Reads one value. The text must end with a 0 byte after its len bytes. depth: 0. If it returns false,
 * there is nothing to free. */
bool        jparse_val(jparser *p, jval *out, int depth);
void        jval_free(jval *v);
const jval *jobj_get(const jval *obj, const char *key); /* NULL if obj is no object or does not have it */
const char *jstr_or(const jval *v, const char *def);    /* def if v is no string */

/* Return how many leading bytes of buf[0..len-1] form complete UTF-8 sequences */
size_t utf8_complete_prefix(const unsigned char *s, size_t len);

#endif /* JSON_H */
