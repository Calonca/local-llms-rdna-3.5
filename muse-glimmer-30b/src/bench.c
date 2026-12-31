/* Measures reading and writing, and keeps what the model expects at each place of a text, to compare two builds.
 *   bench [options] <model.gguf> <job> ...
 * A job is <file>:<first byte>:<tokens>[:<number>]. It reads that many tokens of the file as a new text. The number
 * is how many tokens to write after it (--write is the default for it), or with --score how many more tokens of the
 * file to read, a block at a time, while keeping the likely next tokens at every place.
 *   --kernels FILE  --drafter FILE  --draft N  --ctx N
 *   --repeat N      do every job N times
 *   --other FILE    a second file with kernels of the same names. Every second repeat uses it.
 *   --block N       most tokens at once when reading, up to 256
 *   --places N      most tokens at once while --score keeps the values, up to 256
 *   --least N  --limit P   the drafter stops after N or more guesses, when the chance that all are right is under P
 *   --guesses       prints how sure the drafter was of its guesses, and how many were right
 *   --temperature T for writing, 0 without it: always the most likely token
 *   --score DIR     writes DIR/<job>.expected: for each place the token that comes next, the number of likely
 *                   tokens, their numbers and their values
 *   --text          prints what the model writes
 * With DRM_GPU_TIMES=1 it also prints the time per kernel. */
#include "muse_engine_int.h"
#include "muse_tok.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static void fail(const char *what) { fprintf(stderr, "%s\n", what); exit(1); }

/* n tokens of the file from byte `first` on */
static int32_t *text_of(const muse_tokenizer *tok, const char *path, long first, uint32_t n) {
    FILE *f = fopen(path, "rb");
    if (!f || fseek(f, first, SEEK_SET) != 0) { perror(path); exit(1); }
    const size_t most = (size_t)n * 12 + 64; /* bytes: more than n tokens need */
    char *text = malloc(most);
    int32_t *t = malloc((most + 1) * sizeof(int32_t));
    if (!text || !t) fail("out of memory");
    size_t len = fread(text, 1, most, f);
    fclose(f);
    t[0] = muse_tok_bos_id(tok);
    int got = muse_tok_encode(tok, text, len, t + 1, (int)most, false);
    free(text);
    if (got < 0 || (uint32_t)got + 1 < n) fail("the file is too short for this job");
    return t;
}

static void score(muse_engine *e, const int32_t *t, uint32_t n, uint32_t places, uint32_t block, const char *path) {
    static muse_candidate c[MUSE_MAX_CANDIDATES];
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); exit(1); }
    for (uint32_t p = n; p < n + places; p += block) {
        const uint32_t m = n + places - p < block ? n + places - p : block;
        if (muse_forward(e, t + p, m, p, m) != 0) exit(1);
        muse_find_candidates(e, m);
        for (uint32_t i = 0; i < m; i++) {
            const uint32_t k = (uint32_t)muse_list_candidates(e, i, c, false);
            fwrite(&t[p + i + 1], 4, 1, f);
            fwrite(&k, 4, 1, f);
            for (uint32_t j = 0; j < k; j++) fwrite(&c[j].id, 4, 1, f);
            for (uint32_t j = 0; j < k; j++) fwrite(&c[j].logit, 4, 1, f);
        }
    }
    if (fclose(f) != 0) { perror(path); exit(1); }
}

/* Fills `to` with the kernels of another file, in the order of `from`, so that the engine finds them */
static void load_other(muse_engine *e, const char *path, const hsa_kernel_info *from, hsa_kernel_info *to) {
    const int n = e->rt.n_kernels;
    if (drm_rt_load_hsaco(&e->rt, path) <= 0) exit(1);
    for (int k = 0; k < n; k++) {
        int j = hsa_rt_find_kernel(&e->rt, from[k].name);
        if (j >= 0) to[k] = e->rt.kernels[j];
        else fprintf(stderr, "%s has no kernel %s\n", path, from[k].name);
    }
    e->rt.n_kernels = n;
}

int main(int argc, char **argv) {
    muse_load_opts opts = { .hsaco_path = "build/muse_kernels.hsaco", .max_ctx = 16384 };
    const char *score_dir = NULL, *other = NULL;
    uint32_t repeat = 1, block = MUSE_MAX_BATCH, places = MUSE_MAX_BATCH, write_n = 0;
    bool print = false, guesses = false;
    float temperature = 0, limit = -1;
    int least = -1;
    int i = 1;
    for (; i < argc && !strncmp(argv[i], "--", 2); i++) {
        const char *o = argv[i] + 2;
        if (!strcmp(o, "text")) { print = true; continue; }
        if (!strcmp(o, "guesses")) { guesses = true; continue; }
        if (i + 1 >= argc) fail("a value is missing");
        const char *v = argv[++i];
        if (!strcmp(o, "kernels")) opts.hsaco_path = v;
        else if (!strcmp(o, "other")) other = v;
        else if (!strcmp(o, "drafter")) opts.drafter_path = v;
        else if (!strcmp(o, "draft")) opts.n_draft = (uint32_t)atoi(v);
        else if (!strcmp(o, "least")) least = atoi(v);
        else if (!strcmp(o, "limit")) limit = (float)atof(v);
        else if (!strcmp(o, "ctx")) opts.max_ctx = (uint32_t)atoi(v);
        else if (!strcmp(o, "repeat")) repeat = (uint32_t)atoi(v);
        else if (!strcmp(o, "block")) block = (uint32_t)atoi(v);
        else if (!strcmp(o, "places")) places = (uint32_t)atoi(v);
        else if (!strcmp(o, "write")) write_n = (uint32_t)atoi(v);
        else if (!strcmp(o, "temperature")) temperature = (float)atof(v);
        else if (!strcmp(o, "score")) score_dir = v;
        else fail("unknown option");
    }
    if (i + 1 >= argc) fail("bench [options] <model.gguf> <file:first byte:tokens[:number]> ...");
    if (block == 0 || block > MUSE_MAX_BATCH || places == 0 || places > MUSE_MAX_BATCH) fail("--block and --places go from 1 to 256");
    opts.gguf_path = argv[i++];
    if (score_dir) opts.n_outputs = places;

    muse_tokenizer *tok = muse_tok_load_gguf(opts.gguf_path);
    muse_engine *e = tok ? muse_engine_load(&opts) : NULL;
    if (!e) return 1;
    const uint32_t all = e->max_batch;
    if (least >= 0) e->least_draft = (uint32_t)least;
    if (limit >= 0) e->draft_limit = limit;
    static hsa_kernel_info sets[2][HSA_MAX_KERNELS];
    memcpy(sets[0], e->rt.kernels, sizeof(sets[0]));
    memcpy(sets[1], e->rt.kernels, sizeof(sets[1]));
    if (other) load_other(e, other, sets[0], sets[1]);
    drm_rt_print_times(&e->rt, "loading");

    for (int job = 0; i + job < argc; job++) {
        char path[1024];
        long first;
        unsigned n, more = score_dir ? 1024 : write_n;
        if (sscanf(argv[i + job], "%1023[^:]:%ld:%u:%u", path, &first, &n, &more) < 3 || n == 0) fail("a job is file:first byte:tokens[:number]");
        int32_t *t = text_of(tok, path, first, n + (score_dir ? more + 1 : 0));
        t = realloc(t, (size_t)(n + more + 1) * sizeof(int32_t));
        for (uint32_t r = 0; r < repeat; r++) {
            const char *set = other ? r & 1 ? "other " : "first " : "";
            char title[64];
            memcpy(e->rt.kernels, sets[other ? r & 1 : 0], sizeof(sets[0]));
            e->pos = 0; /* forget the text */
            e->n_ahead = e->n_out = 0;
            e->max_batch = block < all ? block : all;
            double t0 = seconds();
            if (muse_engine_read(e, t, n) < 0) return 1;
            double t1 = seconds();
            printf("%sread job %d: %u tokens, %.1f tk/s\n", set, job, n, n / (t1 - t0));
            snprintf(title, sizeof(title), "%sread %u", set, n);
            drm_rt_print_times(&e->rt, title);
            if (score_dir) {
                char out[1200];
                e->max_batch = all;
                snprintf(out, sizeof(out), "%s/%d%s.expected", score_dir, job, r & 1 ? "b" : "");
                score(e, t, n, more, places, out);
            } else if (more) {
                const muse_sampling sampling = { .temperature = temperature };
                uint64_t random = 1, d0, a0, d1, a1;
                muse_engine_drafted(e, &d0, &a0);
                uint64_t seen = d0, right = a0;
                t0 = seconds();
                for (uint32_t w = 0; w < more; w++) {
                    int32_t next = muse_engine_next(e, &sampling, &random);
                    char piece[256];
                    if (next < 0) return 1;
                    if (print) fwrite(piece, 1, muse_tok_decode_id(tok, next, piece, sizeof(piece)), stdout);
                    t[n + w] = next;
                    if (muse_engine_read(e, t, n + w + 1) < 0) return 1;
                    muse_engine_drafted(e, &d1, &a1);
                    if (guesses && d1 != seen) { /* how many of the last guesses were right, then how sure the drafter is of the new ones */
                        printf("%llu right\nguesses", (unsigned long long)(a1 - right));
                        for (uint32_t g = 0; g < e->n_ahead; g++) printf(" %.3f", e->draft[g].sure);
                        printf(" : ");
                        seen = d1, right = a1;
                    }
                }
                t1 = seconds();
                muse_engine_drafted(e, &d1, &a1);
                const unsigned long long steps = more - (a1 - a0);
                printf("%s%swrite job %d: after %u tokens %u tokens, %.2f tk/s, %llu steps of %.1f ms, %llu of %llu guesses right\n", print ? "\n" : "", set,
                       job, n, more, more / (t1 - t0), steps, 1e3 * (t1 - t0) / (double)steps, (unsigned long long)(a1 - a0), (unsigned long long)(d1 - d0));
                snprintf(title, sizeof(title), "%swrite %u", set, n);
                drm_rt_print_times(&e->rt, title);
            }
            fflush(stdout);
        }
        free(t);
    }
    muse_engine_free(e);
    muse_tok_free(tok);
    return 0;
}
