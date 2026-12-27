/* Tools: how they are described to the model, and how it writes a call. Both follow the chat template in
 * the model file. */
#ifndef MUSE_TOOLS_H
#define MUSE_TOOLS_H

#include "json.h"

/* Letters, digits and _ - . : / only, so that a name can stand anywhere in the prompt */
bool muse_tool_name_ok(const char *name);

/* The part of a tool that has "name", "description" and "parameters" */
const jval *muse_tool_function(const jval *tool);

/* The text about the tools for the start of the prompt. tools: as in a request of the OpenAI chat API. */
void muse_tools_describe(sbuf *b, const jval *tools);

/* A call as the model writes it. arguments: a JSON object. */
void muse_tools_write_call(sbuf *b, const char *name, const jval *arguments);

/* Reads the first call in the text. arguments gets a JSON object, with the types that the tool asks for.
 * Returns where the text goes on, or NULL if there is no whole call. */
const char *muse_tools_read_call(const char *text, const jval *tools, sbuf *name, sbuf *arguments);

#endif /* MUSE_TOOLS_H */
