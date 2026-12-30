#define _GNU_SOURCE
#include "output_rows.h"

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#define PAGE 4096u
#define MAX_ROWS (16u * 512u)

struct output_rows {
    const uint8_t *table;
    size_t    row_bytes;
    uint32_t  n_rows;
    bool      locked;       /* the whole table is in memory: nothing to ask for */
    uint32_t  call;         /* number of this call, for asked[] and used[] */
    uint32_t *asked;        /* per page of the table: the last call that asked for it */
    uintptr_t page0;
    uint32_t  n_wanted;
    uint32_t  wanted[2u * MAX_ROWS]; /* pages to read in this call */

    /* Copies of the rows used last. Clock replacement: a row that was used since the hand passed stays. */
    uint8_t  *copies;
    size_t    copies_sz;
    uint32_t  n_slots, hand;
    uint32_t *slot_of;      /* per row: slot + 1, or 0 */
    uint32_t *row_in;       /* per slot: row + 1, or 0 */
    uint32_t *used;         /* per slot: the last call that used it */
    uint8_t  *again;        /* per slot: used since the hand passed */
    uint32_t  fresh[MAX_ROWS]; /* slots to fill in this call */
};

static size_t table_span(const output_rows *r) {
    return (uintptr_t)r->table + r->row_bytes * r->n_rows - r->page0;
}

output_rows *output_rows_create(const uint8_t *table, size_t row_bytes, uint32_t n_rows, int keep_mb) {
    output_rows *r = calloc(1, sizeof *r);
    if (!r) return NULL;
    r->table = table; r->row_bytes = row_bytes; r->n_rows = n_rows;
    r->page0 = (uintptr_t)table & ~(uintptr_t)(PAGE - 1u);
    r->asked = calloc(table_span(r) / PAGE + 2u, sizeof *r->asked);
    if (!r->asked) { output_rows_destroy(r); return NULL; }

    if (keep_mb > 0) {
        if (keep_mb < Q4E_ROWS_MIN_MB) keep_mb = Q4E_ROWS_MIN_MB;
        size_t slots = ((size_t)keep_mb << 20) / row_bytes;
        r->n_slots   = slots < n_rows ? (uint32_t)slots : n_rows;
        r->copies_sz = r->n_slots * row_bytes;
        r->copies    = mmap(NULL, r->copies_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (r->copies == MAP_FAILED) r->copies = NULL;
        r->slot_of = calloc(n_rows, sizeof *r->slot_of);
        r->row_in  = calloc(r->n_slots, sizeof *r->row_in);
        r->used    = calloc(r->n_slots, sizeof *r->used);
        r->again   = calloc(r->n_slots, 1);
        if (!r->copies || !r->slot_of || !r->row_in || !r->used || !r->again) { output_rows_destroy(r); return NULL; }
        /* Memory is taken as rows come in, and is not swapped out */
        if (mlock2(r->copies, r->copies_sz, MLOCK_ONFAULT) != 0) perror("[qwen4] the output rows can be swapped out: mlock2");
        return r;
    }
    if (keep_mb == Q4E_ROWS_ALL) {
        madvise((void *)r->page0, table_span(r), MADV_WILLNEED);
        r->locked = mlock((void *)r->page0, table_span(r)) == 0;
        if (!r->locked) perror("[qwen4] the output table is not kept in memory: mlock");
    }
    if (!r->locked) { /* read it once: it stays in memory while there is space */
        madvise((void *)r->page0, table_span(r), MADV_WILLNEED);
        volatile uint8_t sink = 0;
        for (size_t off = 0; off < row_bytes * n_rows; off += PAGE) sink ^= table[off];
        (void)sink;
    }
    return r;
}

void output_rows_destroy(output_rows *r) {
    if (!r) return;
    if (r->locked) munlock((void *)r->page0, table_span(r));
    if (r->copies) munmap(r->copies, r->copies_sz);
    free(r->slot_of); free(r->row_in); free(r->used); free(r->again); free(r->asked);
    free(r);
}

static void want(output_rows *r, uint32_t row) {
    uintptr_t a = (uintptr_t)r->table + r->row_bytes * row - r->page0;
    for (uint32_t p = (uint32_t)(a / PAGE); p <= (uint32_t)((a + r->row_bytes - 1u) / PAGE); p++) {
        if (r->asked[p] == r->call) continue;
        r->asked[p] = r->call;
        r->wanted[r->n_wanted++] = p;
    }
}

/* Ask for all pages before one is touched. The disk reads them side by side. A page in memory costs one short call. */
static void read_wanted(output_rows *r) {
    #pragma omp parallel for schedule(static) num_threads(6) if(r->n_wanted >= 24)
    for (uint32_t i = 0; i < r->n_wanted; i++) madvise((void *)(r->page0 + (size_t)r->wanted[i] * PAGE), PAGE, MADV_WILLNEED);
}

void output_rows_get(output_rows *r, const uint32_t *ids, const uint8_t **ptrs, uint32_t n) {
    if (n > MAX_ROWS) n = MAX_ROWS;
    if (++r->call == 0u) r->call = 1u;
    r->n_wanted = 0u;
    if (!r->copies) {
        for (uint32_t i = 0; i < n; i++) {
            ptrs[i] = r->table + r->row_bytes * ids[i];
            if (!r->locked) want(r, ids[i]);
        }
        read_wanted(r);
        return;
    }

    /* Mark the rows that are there first, so that a new row does not take the place of one */
    for (uint32_t i = 0; i < n; i++) {
        uint32_t s = r->slot_of[ids[i]];
        if (s) { r->used[s - 1u] = r->call; r->again[s - 1u] = 1u; }
    }
    uint32_t n_fresh = 0u;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t s = r->slot_of[ids[i]];
        if (!s) {
            while (r->used[r->hand] == r->call || r->again[r->hand]) {
                r->again[r->hand] = 0u;
                r->hand = (r->hand + 1u) % r->n_slots;
            }
            s = r->hand + 1u;
            r->hand = (r->hand + 1u) % r->n_slots;
            if (r->row_in[s - 1u]) r->slot_of[r->row_in[s - 1u] - 1u] = 0u;
            r->row_in[s - 1u] = ids[i] + 1u;
            r->slot_of[ids[i]] = s;
            r->used[s - 1u] = r->call;
            r->fresh[n_fresh++] = s - 1u;
            want(r, ids[i]);
        }
        ptrs[i] = r->copies + r->row_bytes * (s - 1u);
    }
    read_wanted(r);
    #pragma omp parallel for schedule(static) num_threads(6) if(n_fresh >= 24)
    for (uint32_t i = 0; i < n_fresh; i++) {
        uint32_t s = r->fresh[i];
        memcpy(r->copies + r->row_bytes * s, r->table + r->row_bytes * (r->row_in[s] - 1u), r->row_bytes);
    }
}
