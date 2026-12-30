#pragma once
#include <stddef.h>
#include <stdint.h>

/* The rows of output.weight for the exact scoring. The table (up to 400 MB) stays in the .q4f file, which the system
 * drops from memory when other programs need the space. Rows that are missing then come from the disk, all of a step
 * at once. Memory can be reserved to avoid that. */

#define Q4E_ROWS_ALL     (-1) /* keep the whole table in memory */
#define Q4E_ROWS_MIN_MB  16   /* more than the rows of one step: 16 tokens with 512 candidates each */

typedef struct output_rows output_rows;

/* keep_mb: 0 reserves nothing, a size keeps copies of the rows used last, Q4E_ROWS_ALL keeps the table */
output_rows *output_rows_create(const uint8_t *table, size_t row_bytes, uint32_t n_rows, int keep_mb);
void         output_rows_destroy(output_rows *r);

/* Finds the n rows with these numbers (at most 16 x 512). The pointers are valid until the next call. */
void output_rows_get(output_rows *r, const uint32_t *ids, const uint8_t **ptrs, uint32_t n);
