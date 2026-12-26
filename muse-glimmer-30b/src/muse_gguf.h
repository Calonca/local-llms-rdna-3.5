#ifndef MUSE_GGUF_H
#define MUSE_GGUF_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

/* Standard GGML quantization type IDs */
enum muse_ggml_type {
    MUSE_T_F32     = 0,
    MUSE_T_F16     = 1,
    MUSE_T_Q8_0    = 8,
    MUSE_T_Q2_K    = 10,
    MUSE_T_Q3_K    = 11,
    MUSE_T_Q4_K    = 12,
    MUSE_T_Q5_K    = 13,
    MUSE_T_Q6_K    = 14,
    MUSE_T_IQ2_XXS = 16,
    MUSE_T_IQ2_XS  = 17,
    MUSE_T_IQ3_XXS = 18,
    MUSE_T_IQ1_S   = 19,
    MUSE_T_IQ3_S   = 21,
    MUSE_T_IQ2_S   = 22,
    MUSE_T_IQ4_XS  = 23,
    MUSE_T_IQ1_M   = 29,
    MUSE_T_BF16    = 30,
    MUSE_T_Q2_0    = 42,
};

typedef struct {
    char     name[80];
    uint32_t type;
    uint32_t ndims;
    uint64_t dims[4];
    uint64_t offset; /* relative to data_offset */
    uint64_t nbytes;
} muse_gguf_tensor;

typedef struct {
    int       fd;
    uint64_t  file_size;
    uint64_t  data_offset;

    /* Muse Glimmer 1.5 architecture hyperparameters */
    uint32_t  n_layer;
    uint32_t  n_embd;
    uint32_t  n_ff;
    uint32_t  n_head;
    uint32_t  n_head_kv;
    uint32_t  head_dim;
    uint32_t  n_vocab;
    uint32_t  swa_window;
    float     rms_eps;
    float     post_norm_eps;
    float     rope_freq_base;
    float     logit_scale;
    float     final_logit_softcap;
    uint8_t   is_swa[128];

    int32_t   bos_id;
    int32_t   eos_id;
    int32_t   eot_id;
    int32_t   eom_id;
    int32_t   start_id;
    int32_t   message_id;

    uint32_t          n_tensors;
    muse_gguf_tensor *tensors;
} muse_gguf;

size_t muse_ggml_block_elems(uint32_t type);
size_t muse_ggml_block_bytes(uint32_t type);
size_t muse_ggml_row_bytes(uint32_t type, uint64_t k);
const char *muse_ggml_type_name(uint32_t type);

/* Read the header. Returns -1, with a message, for other models and damaged files. */
int  muse_gguf_open(muse_gguf *g, const char *path);
void muse_gguf_close(muse_gguf *g);
const muse_gguf_tensor *muse_gguf_find(const muse_gguf *g, const char *name);

/* Stream tensor bytes directly from disk to dst in bounded chunks (low host RSS) */
int  muse_gguf_read_tensor(const muse_gguf *g, const muse_gguf_tensor *t, void *dst);

/* Turn one row of k weights into floats, on the CPU */
void muse_dequant_row(uint32_t ggml_type, const void *src, float *dst, int64_t k);

float muse_fp16_to_f32(uint16_t h);

#endif /* MUSE_GGUF_H */
