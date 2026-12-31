/* CPU helpers: AVX2 streaming GPU->RAM copy, host memory query, GGUF tensor
 * lookup, token embedding dequantization, and AVX2/OpenMP Stage-2 LM head scoring. */

#include "qwen4_engine_internal.h"
#include "iq_tables.h"
#ifdef __AVX2__
#include <immintrin.h>
#endif

/* Fast GPU->RAM copy using AVX2 non-temporal streaming loads (vmovntdqa) for WC VRAM reads */
void q4e_fast_copy_from_gpu(void *dst, const void *src, size_t n) {
#ifdef __AVX2__
    if ((((uintptr_t)src) & 31u) == 0u && n >= 64u) {
        const __m256i *s = (const __m256i *)src;
        uint8_t *d = (uint8_t *)dst;
        size_t vecs = n >> 5;
        size_t i = 0;
        for (; i + 4u <= vecs; i += 4u) {
            __m256i v0 = _mm256_stream_load_si256(s + i + 0u);
            __m256i v1 = _mm256_stream_load_si256(s + i + 1u);
            __m256i v2 = _mm256_stream_load_si256(s + i + 2u);
            __m256i v3 = _mm256_stream_load_si256(s + i + 3u);
            _mm256_storeu_si256((__m256i *)(d + (i + 0u) * 32u), v0);
            _mm256_storeu_si256((__m256i *)(d + (i + 1u) * 32u), v1);
            _mm256_storeu_si256((__m256i *)(d + (i + 2u) * 32u), v2);
            _mm256_storeu_si256((__m256i *)(d + (i + 3u) * 32u), v3);
        }
        for (; i < vecs; i++) {
            __m256i v = _mm256_stream_load_si256(s + i);
            _mm256_storeu_si256((__m256i *)(d + i * 32u), v);
        }
        size_t done = vecs << 5;
        if (done < n) memcpy(d + done, (const uint8_t *)src + done, n - done);
        return;
    }
#endif
    memcpy(dst, src, n);
}

size_t q4e_read_mem_available_bytes(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return (size_t)4ULL << 30;
    char line[256];
    size_t kb = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "MemAvailable:", 13) == 0) {
            sscanf(line + 13, "%zu", &kb);
            break;
        }
    }
    fclose(f);
    return kb * 1024ULL;
}

/* Exact CPU AVX2 + Flattened-OpenMP Stage-2 Q5_K dot product over B*nc candidate rows */
static void cpu_score_q5k_cands(output_rows *rows, const float *x_batch,
                                const uint32_t *cand_ids, const uint32_t *hist_cnt,
                                float *out_exact, uint32_t B)
{
    uint32_t offs[17];
    uint32_t tot = 0u;
    if (B > 16u) B = 16u;
    for (uint32_t t = 0; t < B; t++) {
        uint32_t nc = hist_cnt[(size_t)t * 66u + 64u];
        if (nc > Q4_MAX_CANDS) nc = Q4_MAX_CANDS;
        offs[t] = tot;
        tot    += nc;
    }
    offs[B] = tot;
    if (tot == 0u) return;
    static uint32_t       ids[Q4_MAX_BATCH * Q4_MAX_CANDS];
    static const uint8_t *ptrs[Q4_MAX_BATCH * Q4_MAX_CANDS];
    for (uint32_t t = 0; t < B; t++)
        memcpy(ids + offs[t], cand_ids + (size_t)t * Q4_MAX_CANDS, (size_t)(offs[t + 1u] - offs[t]) * 4u);
    output_rows_get(rows, ids, ptrs, tot);

    #pragma omp parallel for schedule(static) num_threads(6) if(tot >= 24)
    for (uint32_t idx = 0; idx < tot; idx++) {
        uint32_t t = 0u;
        while (t + 1u < B && idx >= offs[t + 1u]) t++;
        uint32_t ci  = idx - offs[t];
        const float    *xt  = x_batch   + (size_t)t * 2048u;
        const uint8_t  *rp  = ptrs[idx];
        float sum = 0.0f;
#ifdef __AVX2__
        const __m256i m_lo = _mm256_set1_epi32(0x0F);
        const __m256i m_16 = _mm256_set1_epi32(16);
        const __m256i m_z  = _mm256_setzero_si256();
#endif
        for (int bi = 0; bi < 8; bi++) {
            const uint8_t *blk = rp + bi * 176;
            uint16_t d16, m16; memcpy(&d16, blk, 2); memcpy(&m16, blk + 2, 2);
            float d = fp16_to_f32_cpu(d16), mn = fp16_to_f32_cpu(m16);
            const uint8_t *sc = blk + 4, *qh = blk + 16, *ql = blk + 48;
            const float *xp = xt + bi * 256;
            uint8_t u1 = 1, u2 = 2;
            for (int p = 0; p < 4; p++) {
                uint8_t s1, mm1, s2, mm2;
                get_sc_min_k4_cpu(p * 2 + 0, sc, &s1, &mm1);
                get_sc_min_k4_cpu(p * 2 + 1, sc, &s2, &mm2);
                float d1 = d * (float)s1, b1 = mn * (float)mm1;
                float d2 = d * (float)s2, b2 = mn * (float)mm2;
                const uint8_t *q = ql + p * 32;
                const float *x0 = xp + p * 64, *x1 = x0 + 32;
#ifdef __AVX2__
                __m256 vp0 = _mm256_setzero_ps(), vp1 = _mm256_setzero_ps();
                __m256 vs0 = _mm256_setzero_ps(), vs1 = _mm256_setzero_ps();
                __m256i vu1 = _mm256_set1_epi32((int)u1);
                __m256i vu2 = _mm256_set1_epi32((int)u2);
                for (int l = 0; l < 32; l += 8) {
                    __m128i q8 = _mm_loadl_epi64((const __m128i *)(q + l));
                    __m128i h8 = _mm_loadl_epi64((const __m128i *)(qh + l));
                    __m256i qi = _mm256_cvtepu8_epi32(q8);
                    __m256i hi = _mm256_cvtepu8_epi32(h8);
                    __m256i lo = _mm256_and_si256(qi, m_lo);
                    __m256i up = _mm256_srli_epi32(qi, 4);
                    __m256i h1 = _mm256_and_si256(_mm256_cmpgt_epi32(_mm256_and_si256(hi, vu1), m_z), m_16);
                    __m256i h2 = _mm256_and_si256(_mm256_cmpgt_epi32(_mm256_and_si256(hi, vu2), m_z), m_16);
                    __m256 w1  = _mm256_cvtepi32_ps(_mm256_or_si256(lo, h1));
                    __m256 w2  = _mm256_cvtepi32_ps(_mm256_or_si256(up, h2));
                    __m256 vx0 = _mm256_loadu_ps(x0 + l);
                    __m256 vx1 = _mm256_loadu_ps(x1 + l);
                    vp0 = _mm256_fmadd_ps(w1, vx0, vp0);
                    vs0 = _mm256_add_ps(vs0, vx0);
                    vp1 = _mm256_fmadd_ps(w2, vx1, vp1);
                    vs1 = _mm256_add_ps(vs1, vx1);
                }
                __m256 vtot = _mm256_add_ps(
                    _mm256_fmsub_ps(_mm256_set1_ps(d1), vp0, _mm256_mul_ps(_mm256_set1_ps(b1), vs0)),
                    _mm256_fmsub_ps(_mm256_set1_ps(d2), vp1, _mm256_mul_ps(_mm256_set1_ps(b2), vs1)));
                __m128 hi4 = _mm256_extractf128_ps(vtot, 1);
                __m128 lo4 = _mm256_castps256_ps128(vtot);
                __m128 s4  = _mm_add_ps(lo4, hi4);
                s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
                s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
                sum += _mm_cvtss_f32(s4);
#else
                float p0 = 0.0f, p1 = 0.0f, sx0 = 0.0f, sx1 = 0.0f;
                for (int l = 0; l < 32; l++) {
                    uint8_t qv = q[l], hv = qh[l];
                    float w1 = (float)((qv & 0xFu) + ((hv & u1) ? 16u : 0u));
                    float w2 = (float)((qv >> 4)   + ((hv & u2) ? 16u : 0u));
                    p0 += w1 * x0[l]; sx0 += x0[l];
                    p1 += w2 * x1[l]; sx1 += x1[l];
                }
                sum += d1 * p0 - b1 * sx0 + d2 * p1 - b2 * sx1;
#endif
                u1 <<= 2; u2 <<= 2;
            }
        }
        out_exact[(size_t)t * Q4_MAX_CANDS + ci] = sum;
    }
}

/* Exact CPU Flattened-OpenMP Stage-2 Q6_K dot product over B*nc candidate rows */
static void cpu_score_q6k_cands(output_rows *rows, const float *x_batch,
                                const uint32_t *cand_ids, const uint32_t *hist_cnt,
                                float *out_exact, uint32_t B)
{
    uint32_t offs[17];
    uint32_t tot = 0u;
    if (B > 16u) B = 16u;
    for (uint32_t t = 0; t < B; t++) {
        uint32_t nc = hist_cnt[(size_t)t * 66u + 64u];
        if (nc > Q4_MAX_CANDS) nc = Q4_MAX_CANDS;
        offs[t] = tot;
        tot    += nc;
    }
    offs[B] = tot;
    if (tot == 0u) return;
    static uint32_t       ids[Q4_MAX_BATCH * Q4_MAX_CANDS];
    static const uint8_t *ptrs[Q4_MAX_BATCH * Q4_MAX_CANDS];
    for (uint32_t t = 0; t < B; t++)
        memcpy(ids + offs[t], cand_ids + (size_t)t * Q4_MAX_CANDS, (size_t)(offs[t + 1u] - offs[t]) * 4u);
    output_rows_get(rows, ids, ptrs, tot);

    #pragma omp parallel for schedule(static) num_threads(6) if(tot >= 24)
    for (uint32_t idx = 0; idx < tot; idx++) {
        uint32_t t = 0u;
        while (t + 1u < B && idx >= offs[t + 1u]) t++;
        uint32_t ci  = idx - offs[t];
        const float    *xt  = x_batch   + (size_t)t * 2048u;
        const uint8_t  *rp  = ptrs[idx];
        float sum = 0.0f;
        for (int bi = 0; bi < 8; bi++) {
            const uint8_t *blk = rp + bi * 210;
            const uint8_t *ql  = blk;
            const uint8_t *qh  = blk + 128;
            const int8_t  *sc  = (const int8_t *)(blk + 192);
            uint16_t d16; memcpy(&d16, blk + 208, 2);
            float d = fp16_to_f32_cpu(d16);
            const float *xp = xt + bi * 256;
#ifdef __AVX2__
            const __m256i m4 = _mm256_set1_epi8(0x0F), m2 = _mm256_set1_epi8(0x30), off = _mm256_set1_epi8(32);
            __m256 acc = _mm256_setzero_ps();
            for (int n = 0; n < 2; n++) {
                __m256i l0 = _mm256_loadu_si256((const __m256i *)ql), l1 = _mm256_loadu_si256((const __m256i *)(ql + 32));
                __m256i h  = _mm256_loadu_si256((const __m256i *)qh);
                __m256i q[4] = { /* 32 weights each: 4 low bits from ql, 2 high bits from qh */
                    _mm256_or_si256(_mm256_and_si256(l0, m4), _mm256_and_si256(_mm256_slli_epi16(h, 4), m2)),
                    _mm256_or_si256(_mm256_and_si256(l1, m4), _mm256_and_si256(_mm256_slli_epi16(h, 2), m2)),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 4), m4), _mm256_and_si256(h, m2)),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), m4), _mm256_and_si256(_mm256_srli_epi16(h, 2), m2)),
                };
                for (int g = 0; g < 4; g++) {
                    __m256i w = _mm256_sub_epi8(q[g], off);
                    __m128i half[2] = { _mm256_castsi256_si128(w), _mm256_extracti128_si256(w, 1) };
                    for (int k = 0; k < 2; k++, xp += 16) {
                        __m256 s = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(half[k])), _mm256_loadu_ps(xp));
                        s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(half[k], 8))), _mm256_loadu_ps(xp + 8), s);
                        acc = _mm256_fmadd_ps(_mm256_set1_ps((float)sc[g * 2 + k]), s, acc);
                    }
                }
                ql += 64; qh += 32; sc += 8;
            }
            __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
            s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
            sum += d * _mm_cvtss_f32(_mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1)));
#else
            for (int n = 0; n < 256; n += 128) {
                float acc = 0.0f;
                for (int l = 0; l < 32; l++) {
                    int is = l >> 4;
                    int q1 = (int)((ql[l +  0] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                    int q2 = (int)((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                    int q3 = (int)((ql[l +  0] >>   4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                    int q4 = (int)((ql[l + 32] >>   4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                    acc += (float)(sc[is + 0] * q1) * xp[l +  0]
                         + (float)(sc[is + 2] * q2) * xp[l + 32]
                         + (float)(sc[is + 4] * q3) * xp[l + 64]
                         + (float)(sc[is + 6] * q4) * xp[l + 96];
                }
                sum += d * acc;
                ql += 64; qh += 32; sc += 8; xp += 128;
            }
#endif
        }
        out_exact[(size_t)t * Q4_MAX_CANDS + ci] = sum;
    }
}

/* Find a tensor in a GGUF file: its ggml type, and where its data starts in the file */
bool q4e_gguf_find_tensor(const uint8_t *m, size_t sz, const char *target_name, uint32_t *type, uint64_t *file_off) {
    if (!m || sz < 24u || memcmp(m, "GGUF", 4) != 0) return false;
    size_t pos = 8u;
    uint64_t nt = 0, nkv = 0, rel = 0, align = 32;
    bool found = false;
    memcpy(&nt,  m + pos, 8); pos += 8u;
    memcpy(&nkv, m + pos, 8); pos += 8u;
    for (uint64_t k = 0; k < nkv && pos + 12u <= sz; k++) {
        uint64_t sl = 0; memcpy(&sl, m + pos, 8); pos += 8u;
        const char *key = (const char *)(m + pos); pos += (size_t)sl;
        if (pos + 12u > sz) return false;
        uint32_t vt = 0; memcpy(&vt, m + pos, 4); pos += 4u;
        if (sl == 17u && memcmp(key, "general.alignment", 17) == 0 && vt == 4u) {
            uint32_t v = 0; memcpy(&v, m + pos, 4);
            if (v > 0u) align = v;
        }
        /* Skip KV value */
        static const uint8_t ssz[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
        if (vt == 8u) { /* string */
            uint64_t l = 0; memcpy(&l, m + pos, 8); pos += 8u + (size_t)l;
        } else if (vt == 9u) { /* array */
            uint32_t at = 0; uint64_t al = 0;
            memcpy(&at, m + pos, 4); pos += 4u;
            memcpy(&al, m + pos, 8); pos += 8u;
            if (at == 8u) {
                for (uint64_t j = 0; j < al && pos + 8u <= sz; j++) {
                    uint64_t l = 0; memcpy(&l, m + pos, 8); pos += 8u + (size_t)l;
                }
            } else if (at < 13u) {
                pos += (size_t)al * ssz[at];
            } else return false;
        } else if (vt < 13u) {
            pos += ssz[vt];
        } else return false;
    }
    for (uint64_t i = 0; i < nt; i++) {
        if (pos + 24u > sz) return false;
        uint64_t sl = 0; memcpy(&sl, m + pos, 8); pos += 8u;
        const char *nm = (const char *)(m + pos); pos += (size_t)sl;
        if (pos + 16u > sz) return false;
        uint32_t nd = 0; memcpy(&nd, m + pos, 4); pos += 4u;
        pos += (size_t)nd * 8u;
        if (pos + 12u > sz) return false;
        if (sl == strlen(target_name) && memcmp(nm, target_name, (size_t)sl) == 0) {
            memcpy(type, m + pos, 4);
            memcpy(&rel, m + pos + 4u, 8);
            found = true;
        }
        pos += 12u;
    }
    *file_off = (pos + align - 1u) / align * align + rel;
    return found;
}

bool q4e_ngram_table_ok(const char *path, const q4f_header *hdr) {
    int fd = open(path, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0) { perror(path); if (fd >= 0) close(fd); return false; }
    size_t sz = (size_t)st.st_size;
    void *map = mmap(NULL, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    uint32_t type = 0;
    uint64_t off = 0;
    bool found = map != MAP_FAILED && q4e_gguf_find_tensor(map, sz, "per_layer_token_embd.weight", &type, &off);
    if (map != MAP_FAILED) munmap(map, sz);
    if (!found) fprintf(stderr, "[qwen4] FATAL: %s has no n-gram table (per_layer_token_embd.weight)\n", path);
    else if (type != 8u)
        fprintf(stderr, "[qwen4] FATAL: the n-gram table in %s is %s (ggml type %u), but the engine reads only Q8_0 (type 8)\n",
                path, ggml_type_name(type), type);
    else if (off != hdr->ple_table_gguf_off || off > sz || (sz - off) / 136u < hdr->ple_table_rows) /* 128 values in Q8_0 */
        fprintf(stderr, "[qwen4] FATAL: the n-gram table in %s is cut short, or not the one that the .q4f file was packed with\n", path);
    else return true;
    return false;
}

void q4e_dequant_tok_embd_row(const qwen4_engine *e, int32_t id, float *dst2048) {
    if (id < 0 || (uint32_t)id >= e->hdr.n_vocab) id = 0;
    const uint8_t *raw = e->tok_embd_raw;
    switch (e->tok_embd_ggml_type) {
    case 30u: { /* BF16 */
        const uint16_t *src = (const uint16_t *)raw + (size_t)id * 2048u;
        for (uint32_t i = 0; i < 2048u; i++) dst2048[i] = bf16_to_f32(src[i]);
        return;
    }
    case 13u: { /* Q5_K (8 x 176 B = 1408 B/row) */
        const uint8_t *rp = raw + (size_t)id * (8u * 176u);
        for (int bi = 0; bi < 8; bi++) {
            const uint8_t *blk = rp + bi * 176;
            uint16_t d16, m16; memcpy(&d16, blk, 2); memcpy(&m16, blk + 2, 2);
            float d = fp16_to_f32_cpu(d16), mn = fp16_to_f32_cpu(m16);
            const uint8_t *sc = blk + 4, *qh = blk + 16, *ql = blk + 48;
            float *y = dst2048 + bi * 256;
            uint8_t u1 = 1, u2 = 2;
            for (int p = 0; p < 4; p++) {
                uint8_t s1, mm1, s2, mm2;
                get_sc_min_k4_cpu(p * 2 + 0, sc, &s1, &mm1);
                get_sc_min_k4_cpu(p * 2 + 1, sc, &s2, &mm2);
                float d1 = d * (float)s1, b1 = mn * (float)mm1;
                float d2 = d * (float)s2, b2 = mn * (float)mm2;
                const uint8_t *q = ql + p * 32;
                for (int l = 0; l < 32; l++) {
                    y[p * 64 + l +  0] = d1 * (float)((q[l] & 0xFu) + ((qh[l] & u1) ? 16u : 0u)) - b1;
                    y[p * 64 + l + 32] = d2 * (float)((q[l] >>   4) + ((qh[l] & u2) ? 16u : 0u)) - b2;
                }
                u1 <<= 2; u2 <<= 2;
            }
        }
        return;
    }
    case 14u: { /* Q6_K (8 x 210 B = 1680 B/row) */
        const uint8_t *rp = raw + (size_t)id * (8u * 210u);
        for (int bi = 0; bi < 8; bi++) {
            const uint8_t *blk = rp + bi * 210;
            const uint8_t *ql = blk, *qh = blk + 128;
            const int8_t  *sc = (const int8_t *)(blk + 192);
            uint16_t d16; memcpy(&d16, blk + 208, 2);
            float d = fp16_to_f32_cpu(d16);
            float *y = dst2048 + bi * 256;
            for (int n = 0; n < 256; n += 128) {
                for (int l = 0; l < 32; l++) {
                    int is = l >> 4;
                    int q1 = (int)((ql[l +  0] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                    int q2 = (int)((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                    int q3 = (int)((ql[l +  0] >>   4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                    int q4 = (int)((ql[l + 32] >>   4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                    y[l +  0] = d * (float)(sc[is + 0] * q1);
                    y[l + 32] = d * (float)(sc[is + 2] * q2);
                    y[l + 64] = d * (float)(sc[is + 4] * q3);
                    y[l + 96] = d * (float)(sc[is + 6] * q4);
                }
                ql += 64; qh += 32; sc += 8; y += 128;
            }
        }
        return;
    }
    case 8u: { /* Q8_0 (64 x 34 B = 2176 B/row) */
        const uint8_t *rp = raw + (size_t)id * (64u * 34u);
        for (int bi = 0; bi < 64; bi++) {
            const uint8_t *blk = rp + bi * 34;
            uint16_t d16; memcpy(&d16, blk, 2);
            float d = fp16_to_f32_cpu(d16);
            const int8_t *qs = (const int8_t *)(blk + 2);
            for (int l = 0; l < 32; l++) dst2048[bi * 32 + l] = d * (float)qs[l];
        }
        return;
    }
    case 20u: { /* IQ4_NL (64 x 18 B = 1152 B/row) */
        const uint8_t *rp = raw + (size_t)id * (64u * 18u);
        for (int bi = 0; bi < 64; bi++) {
            const uint8_t *blk = rp + bi * 18;
            uint16_t d16; memcpy(&d16, blk, 2);
            float d = fp16_to_f32_cpu(d16);
            for (int l = 0; l < 16; l++) {
                dst2048[bi * 32 + l]      = d * (float)kvalues_iq4nl[blk[2 + l] & 0xFu];
                dst2048[bi * 32 + l + 16] = d * (float)kvalues_iq4nl[blk[2 + l] >>   4];
            }
        }
        return;
    }
    default: { /* F32 (qwen4_create refuses other types) */
        memcpy(dst2048, raw + (size_t)id * 2048u * 4u, 2048u * 4u);
        return;
    }
    }
}

void q4e_cpu_score_lm_cands(const qwen4_engine *e, const float *x_batch, uint32_t B) {
    if (e->output_is_q6k) {
        cpu_score_q6k_cands(e->out_rows, x_batch, e->buf_cand_ids, e->buf_hist_cnt, e->buf_cand_exact, B);
    } else {
        cpu_score_q5k_cands(e->out_rows, x_batch, e->buf_cand_ids, e->buf_hist_cnt, e->buf_cand_exact, B);
    }
}
