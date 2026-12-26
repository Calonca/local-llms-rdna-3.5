/* Prints what a Muse Glimmer GGUF contains: the model's shape and the weight types per part.
 * With a text, prints the tokens of that text instead. */
#include "muse_gguf.h"
#include "muse_tok.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* "blk.12.ffn_gate.weight" -> "ffn_gate.weight"; other names stay as they are */
static const char *part_of(const char *name) {
    if (strncmp(name, "blk.", 4) != 0) return name;
    const char *dot = strchr(name + 4, '.');
    return dot ? dot + 1 : name;
}

static int print_tokens(const char *path, const char *text) {
    muse_tokenizer *tok = muse_tok_load_gguf(path);
    if (!tok) return 1;
    int n = muse_tok_encode(tok, text, strlen(text), NULL, 0, true);
    int32_t *ids = malloc(((size_t)n + 1) * sizeof(*ids));
    if (!ids) return 1;
    muse_tok_encode(tok, text, strlen(text), ids, n, true);
    for (int i = 0; i < n; i++) {
        char piece[512];
        muse_tok_decode_id(tok, ids[i], piece, sizeof(piece));
        printf("%6d [%s]\n", ids[i], piece);
    }
    free(ids);
    muse_tok_free(tok);
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 2 && argc != 3) {
        fprintf(stderr, "Usage: %s <model.gguf> [text]\n", argv[0]);
        return 1;
    }
    if (argc == 3) return print_tokens(argv[1], argv[2]);
    muse_gguf g;
    if (muse_gguf_open(&g, argv[1]) != 0) return 1;

    uint32_t n_window = 0;
    for (uint32_t i = 0; i < g.n_layer && i < 128; i++) n_window += g.is_swa[i];
    printf("%u layers, width %u, feed-forward %u, %u heads (%u for keys and values), %u tokens in the vocabulary\n",
           g.n_layer, g.n_embd, g.n_ff, g.n_head, g.n_head_kv, g.n_vocab);
    printf("%u layers see the last %u tokens, %u see all\n\n", n_window, g.swa_window, g.n_layer - n_window);

    printf("%-28s %-8s %7s %10s\n", "part", "type", "tensors", "MiB");
    uint64_t total = 0;
    for (uint32_t i = 0; i < g.n_tensors; i++) {
        const char *part = part_of(g.tensors[i].name);
        bool seen = false;
        for (uint32_t j = 0; j < i && !seen; j++) seen = strcmp(part_of(g.tensors[j].name), part) == 0;
        if (seen) continue;
        for (uint32_t type = 0; type < 64; type++) {
            uint32_t count = 0;
            uint64_t bytes = 0;
            for (uint32_t j = i; j < g.n_tensors; j++) {
                if (g.tensors[j].type != type || strcmp(part_of(g.tensors[j].name), part) != 0) continue;
                count++;
                bytes += g.tensors[j].nbytes;
            }
            if (count == 0) continue;
            printf("%-28s %-8s %7u %10.1f\n", part, muse_ggml_type_name(type), count, (double)bytes / 1048576.0);
            total += bytes;
        }
    }
    printf("%-28s %-8s %7u %10.1f\n", "total", "", g.n_tensors, (double)total / 1048576.0);
    muse_gguf_close(&g);
    return 0;
}
