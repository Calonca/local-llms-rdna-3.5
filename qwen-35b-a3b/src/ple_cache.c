#define _GNU_SOURCE
#include "ple_cache.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>

/* 128 floats in Q8_0 = 4 blocks x 34 bytes = 136 bytes per row */
#define PLE_ROW_BYTES 136u
/* Cache: 65536 sets x 4 ways = 262,144 cached rows (~38 MB RAM, 0 swap pressure) */
#define PLE_N_SETS    65536u
#define PLE_SET_MASK  (PLE_N_SETS - 1u)
#define PLE_WAYS      4u

typedef struct {
    uint32_t row_id; /* UINT32_MAX = empty */
    uint8_t  data[PLE_ROW_BYTES];
} ple_entry;

typedef struct {
    ple_entry ways[PLE_WAYS];
    uint8_t   rr;
    pthread_spinlock_t lock;
} ple_set;

#define PREFETCH_Q_SZ 32768u
#define PLE_N_WORKERS 8

struct ple_cache {
    int       fd;
    uint64_t  table_off;
    uint64_t  n_rows;
    uint32_t  ngram_size;
    uint32_t  heads_per_ngram;
    uint32_t  n_heads;
    uint32_t  eos_id;
    uint64_t  mult[4];
    uint32_t  head_off[16];
    uint32_t  head_vocab[16];

    ple_set  *sets;
    _Atomic uint64_t hits;
    _Atomic uint64_t misses;

    /* Async prefetcher thread pool (8 threads for parallel NVMe QD8 lookahead during prefill & decode) */
    pthread_t        workers[PLE_N_WORKERS];
    pthread_mutex_t  q_mtx;
    pthread_cond_t   q_cv;
    uint32_t         q_buf[PREFETCH_Q_SZ];
    uint32_t         q_head, q_tail;
    int              stop;
};

static inline float fp16_to_fp32_u16(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else { e = 113; while (!(m & 0x400u)) { m <<= 1; e--; } f = s | (e << 23) | ((m & 0x3FFu) << 13); }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112) << 23) | (m << 13);
    }
    float out; memcpy(&out, &f, 4); return out;
}

static inline uint32_t set_hash(uint32_t row_id) {
    uint32_t h = row_id * 2654435761u;
    return (h ^ (h >> 16)) & PLE_SET_MASK;
}

static int ple_cache_has(ple_cache *pc, uint32_t row_id) {
    ple_set *st = &pc->sets[set_hash(row_id)];
    pthread_spin_lock(&st->lock);
    for (uint32_t w = 0; w < PLE_WAYS; w++) {
        if (st->ways[w].row_id == row_id) {
            pthread_spin_unlock(&st->lock);
            return 1;
        }
    }
    pthread_spin_unlock(&st->lock);
    return 0;
}

static int ple_cache_lookup(ple_cache *pc, uint32_t row_id, uint8_t out_raw[PLE_ROW_BYTES]) {
    ple_set *st = &pc->sets[set_hash(row_id)];
    pthread_spin_lock(&st->lock);
    for (uint32_t w = 0; w < PLE_WAYS; w++) {
        if (st->ways[w].row_id == row_id) {
            if (out_raw) memcpy(out_raw, st->ways[w].data, PLE_ROW_BYTES);
            pthread_spin_unlock(&st->lock);
            atomic_fetch_add_explicit(&pc->hits, 1, memory_order_relaxed);
            return 1;
        }
    }
    pthread_spin_unlock(&st->lock);
    return 0;
}

static void ple_cache_insert(ple_cache *pc, uint32_t row_id, const uint8_t raw[PLE_ROW_BYTES]) {
    ple_set *st = &pc->sets[set_hash(row_id)];
    pthread_spin_lock(&st->lock);
    for (uint32_t w = 0; w < PLE_WAYS; w++) {
        if (st->ways[w].row_id == row_id) {
            pthread_spin_unlock(&st->lock);
            return;
        }
    }
    uint32_t victim = st->rr & (PLE_WAYS - 1u);
    st->rr++;
    st->ways[victim].row_id = row_id;
    memcpy(st->ways[victim].data, raw, PLE_ROW_BYTES);
    pthread_spin_unlock(&st->lock);
}

static void ple_fetch_one(ple_cache *pc, uint32_t row_id, uint8_t out_raw[PLE_ROW_BYTES]) {
    if (ple_cache_lookup(pc, row_id, out_raw)) return;
    atomic_fetch_add_explicit(&pc->misses, 1, memory_order_relaxed);
    uint8_t tmp[PLE_ROW_BYTES];
    uint64_t off = pc->table_off + (uint64_t)row_id * PLE_ROW_BYTES;
    uint64_t off_a = off & ~4095ULL;
    uint64_t delta = off - off_a;
    size_t   rd_sz = (delta + PLE_ROW_BYTES <= 4096u) ? 4096u : 8192u;
    uint8_t  buf[8192] __attribute__((aligned(4096)));
    ssize_t  n = pread(pc->fd, buf, rd_sz, (off_t)off_a);
    if (n >= (ssize_t)(delta + PLE_ROW_BYTES)) {
        memcpy(tmp, buf + delta, PLE_ROW_BYTES);
    } else {
        memset(tmp, 0, PLE_ROW_BYTES);
    }
    ple_cache_insert(pc, row_id, tmp);
    if (out_raw) memcpy(out_raw, tmp, PLE_ROW_BYTES);
}

static void *prefetch_worker(void *arg) {
    ple_cache *pc = (ple_cache *)arg;
    for (;;) {
        pthread_mutex_lock(&pc->q_mtx);
        while (!pc->stop && pc->q_head == pc->q_tail) {
            pthread_cond_wait(&pc->q_cv, &pc->q_mtx);
        }
        if (pc->stop) { pthread_mutex_unlock(&pc->q_mtx); break; }
        uint32_t row_id = pc->q_buf[pc->q_head & (PREFETCH_Q_SZ - 1u)];
        pc->q_head++;
        pthread_mutex_unlock(&pc->q_mtx);
        ple_fetch_one(pc, row_id, NULL);
    }
    return NULL;
}

ple_cache *ple_cache_create(const char *ngram_gguf_path, const q4f_header *hdr) {
    ple_cache *pc = calloc(1, sizeof(ple_cache));
    pc->fd = open(ngram_gguf_path, O_RDONLY | O_DIRECT);
    if (pc->fd < 0) pc->fd = open(ngram_gguf_path, O_RDONLY);
    if (pc->fd < 0) { perror("ple_cache open ngram gguf"); free(pc); return NULL; }
    posix_fadvise(pc->fd, 0, 0, POSIX_FADV_RANDOM);
    pc->table_off       = hdr->ple_table_gguf_off;
    pc->n_rows          = hdr->ple_table_rows;
    pc->ngram_size      = hdr->ple_ngram_size;
    pc->heads_per_ngram = hdr->ple_heads_per_ngram;
    pc->n_heads         = hdr->ple_n_heads;
    pc->eos_id          = hdr->ple_eos_token_id;
    memcpy(pc->mult, hdr->ple_multipliers, sizeof(pc->mult));
    memcpy(pc->head_off, hdr->ple_head_offsets, sizeof(pc->head_off));
    memcpy(pc->head_vocab, hdr->ple_head_vocab_sizes, sizeof(pc->head_vocab));

    pc->sets = calloc(PLE_N_SETS, sizeof(ple_set));
    for (uint32_t s = 0; s < PLE_N_SETS; s++) {
        pthread_spin_init(&pc->sets[s].lock, PTHREAD_PROCESS_PRIVATE);
        for (uint32_t w = 0; w < PLE_WAYS; w++) pc->sets[s].ways[w].row_id = UINT32_MAX;
    }

    pthread_mutex_init(&pc->q_mtx, NULL);
    pthread_cond_init(&pc->q_cv, NULL);
    for (int i = 0; i < PLE_N_WORKERS; i++) pthread_create(&pc->workers[i], NULL, prefetch_worker, pc);
    return pc;
}

void ple_cache_destroy(ple_cache *pc) {
    if (!pc) return;
    pthread_mutex_lock(&pc->q_mtx);
    pc->stop = 1;
    pthread_cond_broadcast(&pc->q_cv);
    pthread_mutex_unlock(&pc->q_mtx);
    for (int i = 0; i < PLE_N_WORKERS; i++) pthread_join(pc->workers[i], NULL);
    pthread_mutex_destroy(&pc->q_mtx);
    pthread_cond_destroy(&pc->q_cv);
    for (uint32_t s = 0; s < PLE_N_SETS; s++) pthread_spin_destroy(&pc->sets[s].lock);
    free(pc->sets);
    close(pc->fd);
    free(pc);
}

void ple_compute_row_ids(const ple_cache *pc, int32_t tok, int32_t prev1, int32_t prev2, uint32_t out_rows[16]) {
    /* Exact match to qwen4exp.cpp lines 1461-1486 */
    int64_t ctx[3];
    ctx[0] = (int64_t)tok;
    bool cut = (prev1 < 0 || (uint32_t)prev1 == pc->eos_id);
    ctx[1] = cut ? (int64_t)pc->eos_id : (int64_t)prev1;
    cut = cut || (prev2 < 0 || (uint32_t)prev2 == pc->eos_id);
    ctx[2] = cut ? (int64_t)pc->eos_id : (int64_t)prev2;

    uint64_t m2 = ((uint64_t)ctx[0] * pc->mult[0]) ^ ((uint64_t)ctx[1] * pc->mult[1]);
    uint64_t m3 = m2 ^ ((uint64_t)ctx[2] * pc->mult[2]);

    for (uint32_t g = 0; g < 8u; g++) {
        out_rows[0u + g] = (uint32_t)(m2 % pc->head_vocab[0u + g]) + pc->head_off[0u + g];
        out_rows[8u + g] = (uint32_t)(m3 % pc->head_vocab[8u + g]) + pc->head_off[8u + g];
    }
}

void ple_cache_prefetch_async(ple_cache *pc, int32_t tok, int32_t prev1, int32_t prev2) {
    uint32_t rows[16];
    ple_compute_row_ids(pc, tok, prev1, prev2, rows);
    pthread_mutex_lock(&pc->q_mtx);
    for (int i = 0; i < 16; i++) {
        if ((pc->q_tail - pc->q_head) < PREFETCH_Q_SZ - 1u) {
            pc->q_buf[pc->q_tail & (PREFETCH_Q_SZ - 1u)] = rows[i];
            pc->q_tail++;
        }
    }
    pthread_cond_broadcast(&pc->q_cv);
    pthread_mutex_unlock(&pc->q_mtx);
}

void ple_cache_prefetch_range(ple_cache *pc, const int32_t *seq_tokens, uint32_t pos0, uint32_t count) {
    if (!pc || !seq_tokens || count == 0u) return;
    if (count > 1024u) count = 1024u;
    uint32_t miss_rows[16384];
    uint32_t n_miss = 0u;
    for (uint32_t t = 0; t < count; t++) {
        uint32_t p = pos0 + t;
        int32_t tok = seq_tokens[p];
        int32_t p1  = (p >= 1u) ? seq_tokens[p - 1u] : -1;
        int32_t p2  = (p >= 2u) ? seq_tokens[p - 2u] : -1;
        uint32_t rows[16];
        ple_compute_row_ids(pc, tok, p1, p2, rows);
        for (int i = 0; i < 16; i++) {
            if (!ple_cache_has(pc, rows[i]) && n_miss < 16384u) {
                miss_rows[n_miss++] = rows[i];
            }
        }
    }
    if (n_miss == 0u) return;
    pthread_mutex_lock(&pc->q_mtx);
    for (uint32_t i = 0; i < n_miss; i++) {
        if ((pc->q_tail - pc->q_head) >= PREFETCH_Q_SZ - 1u) break;
        pc->q_buf[pc->q_tail & (PREFETCH_Q_SZ - 1u)] = miss_rows[i];
        pc->q_tail++;
    }
    pthread_cond_broadcast(&pc->q_cv);
    pthread_mutex_unlock(&pc->q_mtx);
}

static inline void dequant_ple_row(const uint8_t raw[PLE_ROW_BYTES], float out[128]) {
    for (int b = 0; b < 4; b++) {
        const uint8_t *p = raw + b * 34;
        uint16_t d16; memcpy(&d16, p, 2);
        float d = fp16_to_fp32_u16(d16);
        const int8_t *qs = (const int8_t *)(p + 2);
        for (int j = 0; j < 32; j++) out[b * 32 + j] = d * (float)qs[j];
    }
}

void ple_cache_gather_tree(ple_cache *pc, const int32_t *seq_tokens, uint32_t pos0, uint32_t B,
                           uint32_t k_split, uint32_t branch_split, float *out_emb)
{
    uint32_t total = B * 16u;
    uint32_t *row_ids = (total <= 256u) ? __builtin_alloca(total * 4u) : malloc(total * 4u);

    for (uint32_t t = 0; t < B; t++) {
        int32_t tok = seq_tokens[pos0 + t];
        int32_t p1 = -1, p2 = -1;
        if (branch_split == 0u || t < branch_split) {
            uint32_t p = pos0 + t;
            p1 = (p >= 1u) ? seq_tokens[p - 1u] : -1;
            p2 = (p >= 2u) ? seq_tokens[p - 2u] : -1;
        } else if (t == branch_split) {
            uint32_t par = pos0 + k_split;
            p1 = seq_tokens[par];
            p2 = (par >= 1u) ? seq_tokens[par - 1u] : -1;
        } else if (t == branch_split + 1u) {
            p1 = seq_tokens[pos0 + branch_split];
            p2 = seq_tokens[pos0 + k_split];
        } else {
            p1 = seq_tokens[pos0 + t - 1u];
            p2 = seq_tokens[pos0 + t - 2u];
        }
        ple_compute_row_ids(pc, tok, p1, p2, row_ids + t * 16u);
    }

    /* Parallel gather + dequant across OpenMP threads (parallel NVMe reads on misses) */
    #pragma omp parallel for schedule(dynamic, 2) num_threads(8) if(total >= 16)
    for (uint32_t idx = 0; idx < total; idx++) {
        uint8_t raw[PLE_ROW_BYTES];
        ple_fetch_one(pc, row_ids[idx], raw);
        dequant_ple_row(raw, out_emb + (size_t)idx * 128u);
    }

    if (total > 256u) free(row_ids);
}

void ple_cache_gather_batch(ple_cache *pc, const int32_t *seq_tokens, uint32_t pos0, uint32_t B, float *out_emb) {
    ple_cache_gather_tree(pc, seq_tokens, pos0, B, 0u, 0u, out_emb);
}

void ple_cache_stats(const ple_cache *pc, uint64_t *hits, uint64_t *misses) {
    if (hits)   *hits   = atomic_load_explicit(&pc->hits, memory_order_relaxed);
    if (misses) *misses = atomic_load_explicit(&pc->misses, memory_order_relaxed);
}
