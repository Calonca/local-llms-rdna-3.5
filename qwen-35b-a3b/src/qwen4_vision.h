#ifndef Q4F_VISION_H
#define Q4F_VISION_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

typedef struct q4_vision_ctx q4_vision_ctx;

typedef struct {
    float   *embd;     /* [n_tokens, 2048] FP32 visual embeddings */
    uint32_t n_tokens; /* grid_h * grid_w */
    uint32_t grid_h;   /* merged grid height (H / 32) */
    uint32_t grid_w;   /* merged grid width  (W / 32) */
    uint32_t img_w;    /* resized pixel width */
    uint32_t img_h;    /* resized pixel height */
    double   enc_ms;   /* encode latency in ms */
} q4_vision_out;

/* Opens and indexes mmproj-Qwen4-35B-A3B-BF16.gguf lazily (0 MiB weights faulted in at startup). */
q4_vision_ctx *q4_vision_create(const char *mmproj_gguf_path);
void           q4_vision_destroy(q4_vision_ctx *v);

/* Decodes raw PNG/JPEG/BMP/GIF image bytes and runs the 27-layer Qwen4 ViT + qwen3vl_merger.
 * Drops resident mmproj pages via madvise(MADV_DONTNEED) on completion to keep idle RAM ~0 MiB. */
bool q4_vision_encode_bytes(q4_vision_ctx *v, const uint8_t *img_bytes, size_t len, q4_vision_out *out);
void q4_vision_out_free(q4_vision_out *out);

#endif /* Q4F_VISION_H */
