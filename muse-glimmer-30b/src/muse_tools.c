#include "muse_tools.h"

#include <ctype.h>
#include <string.h>

bool muse_tool_name_ok(const char *name) {
    size_t n = strlen(name);
    return n > 0 && n <= 128 && strspn(name, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.:/") == n;
}

const jval *muse_tool_function(const jval *tool) {
    const jval *f = jobj_get(tool, "function");
    return f ? f : tool;
}

/* ---------------- JSON ---------------- */

/* strtod reads more than JSON allows, such as 0x10 */
static bool is_json_number(const char *s, size_t n) {
    size_t i = n > 0 && s[0] == '-', from = i;
    while (i < n && isdigit((unsigned char)s[i])) i++;
    if (i == from || (s[from] == '0' && i > from + 1)) return false;
    if (i < n && s[i] == '.') {
        from = ++i;
        while (i < n && isdigit((unsigned char)s[i])) i++;
        if (i == from) return false;
    }
    if (i < n && (s[i] == 'e' || s[i] == 'E')) {
        if (++i < n && (s[i] == '+' || s[i] == '-')) i++;
        from = i;
        while (i < n && isdigit((unsigned char)s[i])) i++;
        if (i == from) return false;
    }
    return i == n;
}

/* With a space after each comma and colon, as in the template. Numbers stay as they were written. */
static void write_json(sbuf *b, const jval *v) {
    switch (v->type) {
        case J_NULL: sb_puts(b, "null"); break;
        case J_BOOL: sb_puts(b, v->bval ? "true" : "false"); break;
        case J_NUM:
            if (is_json_number(v->raw, v->raw_len)) sb_append(b, v->raw, v->raw_len);
            else sb_printf(b, "%.17g", v->nval);
            break;
        case J_STR: sb_append_json_str(b, v->sval, v->slen); break;
        case J_ARR: case J_OBJ:
            sb_putc(b, v->type == J_ARR ? '[' : '{');
            for (size_t i = 0; i < v->count; i++) {
                if (i) sb_puts(b, ", ");
                if (v->type == J_OBJ) {
                    sb_append_json_str(b, v->keys[i], strlen(v->keys[i]));
                    sb_puts(b, ": ");
                }
                write_json(b, &v->items[i]);
            }
            sb_putc(b, v->type == J_ARR ? ']' : '}');
            break;
    }
}

/* ---------------- For the prompt ---------------- */

void muse_tools_describe(sbuf *b, const jval *tools) {
    sb_puts(b, "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
               "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
               "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n"
               "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n"
               "Here are the functions available in JSONSchema format:\n"
               "// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas");
    for (size_t i = 0; i < tools->count; i++) {
        const jval *f = muse_tool_function(&tools->items[i]), *p = jobj_get(f, "parameters");
        const char *name = jstr_or(jobj_get(f, "name"), ""), *description = jstr_or(jobj_get(f, "description"), "");
        sb_puts(b, "\n{\"name\": ");
        sb_append_json_str(b, name, strlen(name));
        sb_puts(b, ", \"description\": ");
        sb_append_json_str(b, description, strlen(description));
        sb_puts(b, ", \"parameters\": ");
        if (!p || p->type != J_OBJ || p->count == 0) {
            sb_puts(b, "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}");
        } else {
            write_json(b, p);
            if (!jobj_get(p, "additionalProperties")) {
                b->len--; /* the last } */
                sb_puts(b, ", \"additionalProperties\": false}");
            }
        }
        sb_putc(b, '}');
    }
    sb_puts(b, "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n"
               "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n"
               "to=example_tool_name_1.example_function_name_1\n\n"
               "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
               "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
               "</atem:invoke>\n</atem:function_calls>\n\n"
               "to=example_tool_name_2.example_function_name_2\n\n"
               "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
               "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n"
               "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
               "</atem:invoke>\n</atem:function_calls>\n\n"
               "Tool Use Constraints:\n"
               "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.");
}

static const struct { const char *text, *code; } codes[] = { { "&", "&amp;" }, { "\"", "&quot;" }, { "'", "&#39;" }, { "<", "&lt;" }, { ">", "&gt;" } };

/* The name of a parameter comes from a client, so it can contain anything */
static void write_attribute(sbuf *b, const char *start) {
    for (const char *s = start; *s; s++) {
        int k = 0;
        while (k < 5 && *s != codes[k].text[0]) k++;
        /* The template breaks these up before it replaces < and > */
        if (s > start && s[-1] == '<' && (*s == '|' || !strncmp(s, "image>", 6) || !strncmp(s, "video>", 6))) sb_putc(b, ' ');
        if (k < 5) sb_puts(b, codes[k].code);
        else sb_putc(b, *s == '\n' || *s == '\r' ? ' ' : *s);
    }
}

void muse_tools_write_call(sbuf *b, const char *name, const jval *arguments) {
    sb_puts(b, "<atem:function_calls>\n<atem:invoke name=\"");
    sb_puts(b, name);
    sb_puts(b, "\">\n");
    for (size_t i = 0; i < arguments->count; i++) {
        const jval *v = &arguments->items[i];
        sb_puts(b, "<atem:parameter name=\"");
        write_attribute(b, arguments->keys[i]);
        sb_puts(b, "\">");
        if (v->type == J_STR) sb_puts(b, v->sval);
        else write_json(b, v);
        sb_puts(b, "</atem:parameter>\n");
    }
    sb_puts(b, "</atem:invoke>\n</atem:function_calls>");
}

/* ---------------- Reading a call ---------------- */

static void read_attribute(sbuf *b, const char *s, const char *end) {
    while (s < end) {
        int k = 0;
        while (k < 5 && strncmp(s, codes[k].code, strlen(codes[k].code)) != 0) k++;
        if (k < 5) sb_puts(b, codes[k].text), s += strlen(codes[k].code);
        else sb_putc(b, *s++);
    }
}

enum { STRING = 1, NOTHING = 2, OTHER = 4 };

/* The types that a JSON schema allows. 0 if it does not say. */
static int allowed_types(const jval *schema, int depth) {
    const jval *type = jobj_get(schema, "type");
    const jval *lists[] = { jobj_get(schema, "anyOf"), jobj_get(schema, "oneOf") };
    int types = 0;
    for (size_t i = 0; type && i < (type->type == J_ARR ? type->count : 1); i++) {
        const char *t = jstr_or(type->type == J_ARR ? &type->items[i] : type, "");
        types |= !strcmp(t, "string") ? STRING : !strcmp(t, "null") ? NOTHING : OTHER;
    }
    for (int k = 0; k < 2; k++)
        for (size_t i = 0; depth < 8 && lists[k] && lists[k]->type == J_ARR && i < lists[k]->count; i++)
            types |= allowed_types(&lists[k]->items[i], depth + 1);
    return types;
}

static const jval *schema_of(const jval *tools, const char *tool, const char *parameter) {
    for (size_t i = 0; tools && i < tools->count; i++) {
        const jval *f = muse_tool_function(&tools->items[i]);
        if (!strcmp(jstr_or(jobj_get(f, "name"), ""), tool)) return jobj_get(jobj_get(jobj_get(f, "parameters"), "properties"), parameter);
    }
    return NULL;
}

/* The model writes a text as it is and everything else as JSON, so only the schema tells them apart */
static void write_value(sbuf *b, const char *s, size_t n, int types) {
    sbuf text;
    sb_init(&text, n + 1);
    sb_append(&text, s, n);
    const bool as_json = !(types & STRING) || ((types & NOTHING) && !strcmp(text.data, "null"));
    jparser p = { text.data, text.len, 0 };
    jval v;
    bool whole = false;
    if (as_json && jparse_val(&p, &v, 0)) {
        jskip_ws(&p);
        whole = p.pos == p.len;
        if (whole) write_json(b, &v);
        jval_free(&v);
    }
    if (whole) ;
    else if (as_json && !strcmp(text.data, "True")) sb_puts(b, "true");
    else if (as_json && !strcmp(text.data, "False")) sb_puts(b, "false");
    else sb_append_json_str(b, text.data, text.len);
    sb_free(&text);
}

static const char invoke[] = "<atem:invoke name=\"", invoke_end[] = "</atem:invoke>", param[] = "<atem:parameter name=\"", param_end[] = "</atem:parameter>";

static bool starts(const char *s, const char *with) { return strncmp(s, with, strlen(with)) == 0; }

/* The value can contain the closing tag as text, for example in a file about this format. The real one is
 * followed by the next parameter or the end of the call. */
static const char *end_of_value(const char *s) {
    while ((s = strstr(s, param_end))) {
        const char *next = s + strlen(param_end);
        next += strspn(next, " \t\r\n");
        if (!*next || starts(next, param) || starts(next, invoke_end)) return s;
        s++;
    }
    return NULL;
}

const char *muse_tools_read_call(const char *text, const jval *tools, sbuf *name, sbuf *arguments) {
    const char *s = strstr(text, invoke), *end;
    if (!s || !(end = strstr(s += strlen(invoke), "\">"))) return NULL;
    sb_clear(name);
    sb_clear(arguments);
    read_attribute(name, s, end);
    if (!name->len) return NULL;
    sb_putc(arguments, '{');
    sbuf key;
    sb_init(&key, 64);
    int n = 0;
    for (s = end + 2;; s = end + strlen(param_end)) {
        s += strspn(s, " \t\r\n");
        if (!starts(s, param)) break;
        const char *key_end = strstr(s += strlen(param), "\">");
        if (!key_end || !(end = end_of_value(key_end + 2))) { sb_free(&key); return NULL; }
        sb_clear(&key);
        read_attribute(&key, s, key_end);
        if (n++) sb_puts(arguments, ", ");
        sb_append_json_str(arguments, key.data, key.len);
        sb_puts(arguments, ": ");
        write_value(arguments, key_end + 2, (size_t)(end - key_end - 2), allowed_types(schema_of(tools, name->data, key.data), 0));
    }
    sb_free(&key);
    sb_putc(arguments, '}');
    if (starts(s, invoke_end)) return s + strlen(invoke_end);
    return n && !*s ? s : NULL; /* only the end is missing */
}
