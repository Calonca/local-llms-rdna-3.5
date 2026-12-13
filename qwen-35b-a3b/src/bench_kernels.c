#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>

#include "q4f_format.h"
#include "hsa_rt.h"

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static const q4f_tensor_desc *find_t(const q4f_tensor_desc *d, uint32_t n, const char *name) {
    for (uint32_t i = 0; i < n; i++) if (strcmp(d[i].name, name) == 0) return &d[i];
    return NULL;
}

int main(int argc, char **argv) {
    const char *q4f_path   = (argc > 1) ? argv[1] : getenv("Q4_MODEL");
    const char *hsaco_path = (argc > 2) ? argv[2] : getenv("Q4_HSACO");
    if (!hsaco_path || !hsaco_path[0]) hsaco_path = "build/qwen4_kernels.hsaco";
    if (!q4f_path || !q4f_path[0]) {
        fprintf(stderr, "Usage: %s <model.q4f> [qwen4_kernels.hsaco]\n", argv[0]);
        return 1;
    }

    hsa_ctx hsa;
    if (hsa_rt_init(&hsa) != 0) return 1;
    int nk = hsa_rt_load_hsaco(&hsa, hsaco_path);
    printf("Loaded %d gfx1150 kernels!\n", nk);

    int k_quant   = hsa_rt_find_kernel(&hsa, "quant_x_q8");
    int k_q4f     = hsa_rt_find_kernel(&hsa, "gemm_q4f_k2048");
    int k_q1f     = hsa_rt_find_kernel(&hsa, "lm_head_q1f_screen");
    int k_q2f     = hsa_rt_find_kernel(&hsa, "lm_head_q2f_screen");
    int k_q5k     = hsa_rt_find_kernel(&hsa, "lm_head_q5k_exact");
    int k_moe_gu  = hsa_rt_find_kernel(&hsa, "moe_gu_iq2xxs");
    int k_moe_dn  = hsa_rt_find_kernel(&hsa, "moe_dn_iq3s");

    int fd = open(q4f_path, O_RDONLY);
    if (fd < 0) { perror("open q4f"); return 1; }
    struct stat st; fstat(fd, &st);
    const uint8_t *mf = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    const q4f_header *hdr = (const q4f_header *)mf;
    const q4f_tensor_desc *descs = (const q4f_tensor_desc *)(mf + sizeof(q4f_header));
    const uint8_t *base = mf + hdr->data_offset;

    /* Allocate activation buffers in COARSE device memory (L1/L2 CACHED on gfx1150) */
    float *X = hsa_rt_alloc_device(&hsa, 8 * 2048 * sizeof(float), true);
    void  *X_q8 = hsa_rt_alloc_device(&hsa, 8 * 32 * 72, true);
    float *Y = hsa_rt_alloc_device(&hsa, 8 * 248320 * sizeof(float), true);
    for (int i = 0; i < 8 * 2048; i++) X[i] = sinf((float)i * 0.137f) * 0.5f;

    /* Quantize X */
    struct __attribute__((packed)) { void *x; void *out; uint32_t K; uint32_t B; } qa = { X, X_q8, 2048, 8 };
    hsa_rt_dispatch(&hsa, k_quant, 32 * 32, 8, 1, 32, 1, 1, 0, &qa, sizeof(qa), true);
    hsa_rt_sync(&hsa);

    /* 1. Benchmark Q4F GEMM on a big matrix (12288 x 2048 -> repeat x 8 = 113 MB to flush L2) */
    const q4f_tensor_desc *t_qkv = find_t(descs, hdr->n_tensors, "blk.0.attn_qkv_gate.weight");
    void *W_q4 = hsa_rt_alloc_device(&hsa, t_qkv->nbytes * 8, false);
    for (int r = 0; r < 8; r++) memcpy((uint8_t*)W_q4 + r * t_qkv->nbytes, base + t_qkv->offset, t_qkv->nbytes);

    for (int bi = 0; bi < 2; bi++) {
        uint32_t B = (bi == 0) ? 1 : 6;
        double best = 1e9;
        for (int rep = 0; rep < 10; rep++) {
            double t0 = now_s();
            for (int r = 0; r < 8; r++) {
                struct __attribute__((packed)) {
                    void *W; void *X; void *Y; void *inj;
                    uint32_t N; uint32_t K; uint32_t B; uint32_t mode; uint32_t ys;
                } args = { (uint8_t*)W_q4 + r * t_qkv->nbytes, X_q8, Y, NULL, 12288, 2048, B, 0, 12288 };
                hsa_rt_dispatch(&hsa, k_q4f, (12288/4)*128, 1, 1, 128, 1, 1, 0, &args, sizeof(args), false);
            }
            hsa_rt_sync(&hsa);
            double dt = now_s() - t0;
            if (dt < best) best = dt;
        }
        double bytes = (double)t_qkv->nbytes * 8.0;
        printf("gemm_q4f_k2048 (B=%u, 113 MB): %.3f ms -> %.2f GB/s (Y[0]=%.4f)\n", B, best*1e3, bytes/best/1e9, Y[0]);
    }
    hsa_rt_free(&hsa, W_q4);

    /* 2. Benchmark LM Head Q1F (79.5 MB), Q2F (159 MB), Q5_K full (350 MB) */
    const q4f_tensor_desc *t_q1 = find_t(descs, hdr->n_tensors, "output.q1f");
    const q4f_tensor_desc *t_q2 = find_t(descs, hdr->n_tensors, "output.q2f");
    const q4f_tensor_desc *t_q5 = find_t(descs, hdr->n_tensors, "output.weight");
    void *W_q1 = hsa_rt_alloc_device(&hsa, t_q1->nbytes, false);
    memcpy(W_q1, base + t_q1->offset, t_q1->nbytes);
    void *W_q2 = hsa_rt_alloc_device(&hsa, t_q2->nbytes, false);
    memcpy(W_q2, base + t_q2->offset, t_q2->nbytes);
    void *W_q5 = hsa_rt_alloc_device(&hsa, t_q5->nbytes, false);
    memcpy(W_q5, base + t_q5->offset, t_q5->nbytes);

    for (int bi = 0; bi < 2; bi++) {
        uint32_t B = (bi == 0) ? 1 : 6;
        uint32_t gx = ((hdr->n_vocab + 3) / 4) * 128;
        struct __attribute__((packed)) { void *W; void *X; void *Y; uint32_t N; uint32_t B; } a1 = { W_q1, X_q8, Y, hdr->n_vocab, B };
        double best = 1e9;
        for (int r = 0; r < 6; r++) {
            double t0 = now_s();
            hsa_rt_dispatch(&hsa, k_q1f, gx, 1, 1, 128, 1, 1, 0, &a1, sizeof(a1), true);
            hsa_rt_sync(&hsa);
            double dt = now_s() - t0; if (dt < best) best = dt;
        }
        printf("lm_head_q1f_screen (B=%u, 79.5 MB): %.3f ms -> %.2f GB/s\n", B, best*1e3, t_q1->nbytes/best/1e9);

        struct __attribute__((packed)) { void *W; void *X; void *Y; uint32_t N; uint32_t B; } a2 = { W_q2, X_q8, Y, hdr->n_vocab, B };
        best = 1e9;
        for (int r = 0; r < 6; r++) {
            double t0 = now_s();
            hsa_rt_dispatch(&hsa, k_q2f, gx, 1, 1, 128, 1, 1, 0, &a2, sizeof(a2), true);
            hsa_rt_sync(&hsa);
            double dt = now_s() - t0; if (dt < best) best = dt;
        }
        printf("lm_head_q2f_screen (B=%u, 159 MB):  %.3f ms -> %.2f GB/s\n", B, best*1e3, t_q2->nbytes/best/1e9);
    }

    /* Full Q5_K benchmark */
    {
        uint32_t gx = ((hdr->n_vocab + 3) / 4) * 128;
        struct __attribute__((packed)) { void *W; void *X; void *cands; void *Y; uint32_t M; uint32_t B; } a5 = { W_q5, X, NULL, Y, hdr->n_vocab, 1 };
        double best = 1e9;
        for (int r = 0; r < 4; r++) {
            double t0 = now_s();
            hsa_rt_dispatch(&hsa, k_q5k, gx, 1, 1, 128, 1, 1, 0, &a5, sizeof(a5), true);
            hsa_rt_sync(&hsa);
            double dt = now_s() - t0; if (dt < best) best = dt;
        }
        printf("lm_head_q5k_exact  (B=1, 350 MB):  %.3f ms -> %.2f GB/s\n", best*1e3, t_q5->nbytes/best/1e9);
    }
    hsa_rt_free(&hsa, W_q1); hsa_rt_free(&hsa, W_q2); hsa_rt_free(&hsa, W_q5);

    /* 3. Benchmark MoE native IQ2_XXS & IQ3_S grouped kernels */
    const q4f_tensor_desc *t_mg = find_t(descs, hdr->n_tensors, "blk.3.ffn_gate_exps.weight"); /* IQ2_XXS */
    const q4f_tensor_desc *t_mu = find_t(descs, hdr->n_tensors, "blk.3.ffn_up_exps.weight");
    const q4f_tensor_desc *t_md = find_t(descs, hdr->n_tensors, "blk.3.ffn_down_exps.weight"); /* IQ3_S */
    void *W_mg = hsa_rt_alloc_device(&hsa, t_mg->nbytes, false); memcpy(W_mg, base + t_mg->offset, t_mg->nbytes);
    void *W_mu = hsa_rt_alloc_device(&hsa, t_mu->nbytes, false); memcpy(W_mu, base + t_mu->offset, t_mu->nbytes);
    void *W_md = hsa_rt_alloc_device(&hsa, t_md->nbytes, false); memcpy(W_md, base + t_md->offset, t_md->nbytes);

    uint32_t *n_uniq = hsa_rt_alloc_device(&hsa, 256, true);
    uint32_t *u_eid  = hsa_rt_alloc_device(&hsa, 256 * 4, true);
    uint32_t *u_cnt  = hsa_rt_alloc_device(&hsa, 256 * 4, true);
    uint32_t *u_tidx = hsa_rt_alloc_device(&hsa, 256 * 16 * 4, true);
    uint32_t *u_slot = hsa_rt_alloc_device(&hsa, 256 * 16 * 4, true);
    float    *u_w    = hsa_rt_alloc_device(&hsa, 256 * 16 * 4, true);
    float    *m_hid  = hsa_rt_alloc_device(&hsa, 64 * 512 * 4, true);
    void     *m_hq8  = hsa_rt_alloc_device(&hsa, 64 * 8 * 72, true);
    float    *m_part = hsa_rt_alloc_device(&hsa, 64 * 2048 * 4, true);

    /* Simulate 32 unique experts (e.g. B=6 with ~1.5x overlap = 48 token-expert pairs across 32 experts) */
    n_uniq[0] = 32;
    for (uint32_t u = 0; u < 32; u++) {
        uint32_t e = u * 7;
        u_eid[u] = e;
        u_cnt[u] = (u < 16) ? 2 : 1; /* 16 experts shared by 2 tokens, 16 by 1 = 48 pairs */
        for (uint32_t c = 0; c < u_cnt[u]; c++) {
            u_tidx[e*16 + c] = (u + c) % 6;
            u_slot[e*16 + c] = (u * 2 + c) % 48;
            u_w[e*16 + c] = 0.125f;
        }
    }
    {
        uint32_t bb_g = (uint32_t)q4f_type_block_bytes(t_mg->type);
        uint32_t bb_d = (uint32_t)q4f_type_block_bytes(t_md->type);
        double best_gu = 1e9, best_dn = 1e9;
        for (int r = 0; r < 10; r++) {
            struct __attribute__((packed)) {
                void *Wg; void *Wu; void *Xq8; void *nu; void *ue; void *uc; void *ut; void *us; void *mh;
            } agu = { W_mg, W_mu, X_q8, n_uniq, u_eid, u_cnt, u_tidx, u_slot, m_hid };
            double t0 = now_s();
            hsa_rt_dispatch(&hsa, k_moe_gu, 128 * 128, 32, 1, 128, 1, 1, 0, &agu, sizeof(agu), true);
            hsa_rt_sync(&hsa);
            double dt = now_s() - t0; if (dt < best_gu) best_gu = dt;

            struct __attribute__((packed)) { void *x; void *out; uint32_t K; uint32_t B; } qm = { m_hid, m_hq8, 512, 48 };
            hsa_rt_dispatch(&hsa, k_quant, 8 * 32, 48, 1, 32, 1, 1, 0, &qm, sizeof(qm), true);
            hsa_rt_sync(&hsa);

            struct __attribute__((packed)) {
                void *Wd; void *mhq8; void *nu; void *ue; void *uc; void *us; void *uw; void *mp;
            } adn = { W_md, m_hq8, n_uniq, u_eid, u_cnt, u_slot, u_w, m_part };
            t0 = now_s();
            hsa_rt_dispatch(&hsa, k_moe_dn, 128 * 128, 32, 1, 128, 1, 1, 0, &adn, sizeof(adn), true);
            hsa_rt_sync(&hsa);
            dt = now_s() - t0; if (dt < best_dn) best_dn = dt;
        }
        double bytes_gu = 2.0 * 32.0 * 512.0 * 8.0 * bb_g;
        double bytes_dn = 32.0 * 2048.0 * 2.0 * bb_d;
        printf("moe_gu_iq2xxs (v_dot4, 32 exps / 48 pairs, %.2f MB): %.3f ms -> %.2f GB/s\n", bytes_gu/1e6, best_gu*1e3, bytes_gu/best_gu/1e9);
        printf("moe_dn_iq3s   (v_dot4, 32 exps / 48 pairs, %.2f MB): %.3f ms -> %.2f GB/s\n", bytes_dn/1e6, best_dn*1e3, bytes_dn/best_dn/1e9);
    }

    hsa_rt_shutdown(&hsa);
    return 0;
}
