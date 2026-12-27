/* Runs the kernels on the CPU instead of the graphics card, to find mistakes in them safely.
 *
 * It has the functions of ../common/drm_rt.c that the engine and the tests use. The kernels are the
 * real ones: kernels_to_cpu.py turns them into CPU code. Each work item has its own stack. 32 of them
 * are a wave, and the instructions that exchange values between the lanes of a wave are done here.
 *   - Every buffer is a malloc of exactly its size, so AddressSanitizer reports an access outside of it.
 *   - A wave runs until it waits at a barrier, then the next one. The order changes from group to
 *     group. So one wave can be far ahead of another, as on the card, and a kernel that lacks a
 *     barrier gives a wrong result.
 * It says nothing about the time a kernel takes on the card, and it does not notice when a kernel
 * should have waited for an earlier one. It runs on x86-64 only. */
#include "hsa_rt.h"
#include "cpu_rt.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

enum { LANES = 32, MAX_ITEMS = 512, STACK = 65536 };
enum { RUNNING, EXCHANGE, BARRIER, DONE };
enum { BALLOT, PERMUTE, FIRST, READ_LANE, DPP, WMMA_I8, WMMA_F16 };

typedef struct {
    void       *stack;        /* the stack pointer while the item does not run */
    int         state, op;
    const void *place;        /* where in the kernel the item waits */
    const void *a, *b;        /* matrix instructions */
    void       *c;
    uint32_t    in[4], out;
} item;

/* One group runs at a time: clang makes the local arrays of a kernel global variables */
static item it[MAX_ITEMS];
static int cur;
static void *group_stack;
static char *stacks;
static uint32_t wg[3];
static const char *cur_args;
static const cpu_kernel *kernel;

static void stop(const char *why) {
    fprintf(stderr, "[cpu_rt] %s: kernel %s, group %u %u %u\n", why, kernel->name, wg[0], wg[1], wg[2]);
    abort();
}

/* ---------------- Work items ---------------- */

/* Saves the registers that a function must keep, and goes on with another stack */
void cpu_switch(void **save, void *to);
__asm__(".text\n"
        "cpu_switch:\n"
        "    push %rbp\n    push %rbx\n    push %r12\n    push %r13\n    push %r14\n    push %r15\n"
        "    mov %rsp, (%rdi)\n"
        "    mov %rsi, %rsp\n"
        "    pop %r15\n    pop %r14\n    pop %r13\n    pop %r12\n    pop %rbx\n    pop %rbp\n"
        "    ret\n");

static void wait_here(int state) {
    it[cur].state = state;
    cpu_switch(&it[cur].stack, group_stack);
}

static void item_main(void) {
    kernel->call(cur_args);
    wait_here(DONE);
}

static void start_item(int i) {
    void **s = (void **)(stacks + (size_t)(i + 1) * STACK) - 2;
    *s = (void *)item_main;
    s -= 6; /* the six registers */
    memset(s, 0, 6 * sizeof(void *));
    it[i].stack = s;
    it[i].state = RUNNING;
}

/* ---------------- What the kernels call ---------------- */

uint32_t cpu_group_x(void) { return wg[0]; }
uint32_t cpu_group_y(void) { return wg[1]; }
uint32_t cpu_group_z(void) { return wg[2]; }
uint32_t cpu_item(void) { return (uint32_t)cur; }
void cpu_barrier(void) { wait_here(BARRIER); }

/* The return address tells the places in a kernel apart, because all its functions are inlined */
#define EXCHANGE_AT(OP) item *t = &it[cur]; t->op = (OP); t->place = __builtin_return_address(0)

uint32_t cpu_ballot(_Bool x) { EXCHANGE_AT(BALLOT); t->in[0] = x; wait_here(EXCHANGE); return t->out; }
uint32_t cpu_readfirstlane(uint32_t x) { EXCHANGE_AT(FIRST); t->in[0] = x; wait_here(EXCHANGE); return t->out; }
uint32_t cpu_readlane(uint32_t x, uint32_t lane) {
    EXCHANGE_AT(READ_LANE); t->in[0] = x; t->in[1] = lane; wait_here(EXCHANGE); return t->out;
}
int cpu_permlanex16(int old, int x, uint32_t lo, uint32_t hi, _Bool fi, _Bool bc) {
    (void)fi; (void)bc;
    EXCHANGE_AT(PERMUTE); t->in[0] = (uint32_t)x; t->in[1] = (uint32_t)old; t->in[2] = lo; t->in[3] = hi;
    wait_here(EXCHANGE); return (int)t->out;
}
int cpu_dpp(int old, int x, uint32_t how, uint32_t rows, uint32_t banks, _Bool bc) {
    (void)old; (void)rows; (void)banks; (void)bc;
    EXCHANGE_AT(DPP); t->in[0] = (uint32_t)x; t->in[1] = how; wait_here(EXCHANGE); return (int)t->out;
}
void cpu_wmma_i8(int a_signed, const void *a, int b_signed, const void *b, void *c) {
    EXCHANGE_AT(WMMA_I8); t->in[0] = (uint32_t)a_signed; t->in[1] = (uint32_t)b_signed; t->a = a; t->b = b; t->c = c;
    wait_here(EXCHANGE);
}
void cpu_wmma_f16(const void *a, const void *b, void *c) {
    EXCHANGE_AT(WMMA_F16); t->a = a; t->b = b; t->c = c; wait_here(EXCHANGE);
}

/* ---------------- Exchange between the lanes of a wave ---------------- */

/* The lane whose value DPP gives to a lane: any order within 4 lanes, or 8 or 16 lanes mirrored */
static int dpp_source(uint32_t how, int lane) {
    if (how < 0x100) return (lane & ~3) + (int)((how >> (2 * (lane & 3))) & 3);
    if (how == 0x141) return lane ^ 7;
    if (how == 0x140) return lane ^ 15;
    stop("DPP mode not known here");
    return 0;
}

/* 16x16 result: lane l has column l % 16, and of the rows the even (l < 16) or the odd ones. Row r of
 * A is in lane r, column c of B in lane c. */
static void matrix_i8(const item *w, item *t, int lane) {
    int32_t *c = t->c;
    const uint8_t *b = w[lane & 15].b;
    for (int i = 0; i < 8; i++) {
        const uint8_t *a = w[2 * i + (lane >> 4)].a;
        for (int k = 0; k < 16; k++)
            c[i] += (t->in[0] ? (int8_t)a[k] : a[k]) * (t->in[1] ? (int8_t)b[k] : b[k]);
    }
}

static void matrix_f16(float (*a)[16], float (*b)[16], item *t, int lane) {
    float *c = t->c;
    for (int i = 0; i < 8; i++) {
        float sum = 0;
        for (int k = 0; k < 16; k++) sum += a[2 * i + (lane >> 4)][k] * b[lane & 15][k];
        c[i] += sum;
    }
}

/* Lanes can wait at different places, after an if. Those at the first place do their operation. */
static void exchange(item *w) {
    const void *place = NULL;
    int op = 0, first = -1;
    bool on[LANES];
    uint32_t mask = 0;
    for (int l = 0; l < LANES; l++)
        if (w[l].state == EXCHANGE && (!place || w[l].place < place)) { place = w[l].place; op = w[l].op; }
    for (int l = 0; l < LANES; l++) {
        on[l] = w[l].state == EXCHANGE && w[l].place == place;
        if (on[l] && first < 0) first = l;
        if (on[l] && w[l].in[0]) mask |= 1u << l;
    }
    float a[16][16], b[16][16];
    if (op == WMMA_I8 || op == WMMA_F16)
        for (int l = 0; l < 16; l++) if (!on[l]) stop("matrix instruction without all lanes");
    if (op == WMMA_F16)
        for (int l = 0; l < 16; l++) for (int k = 0; k < 16; k++) {
            _Float16 x, y;
            memcpy(&x, (const char *)w[l].a + 2 * k, 2); memcpy(&y, (const char *)w[l].b + 2 * k, 2);
            a[l][k] = x; b[l][k] = y;
        }
    for (int l = 0; l < LANES; l++) {
        if (!on[l]) continue;
        item *t = &w[l];
        int from;
        switch (op) {
        case BALLOT: t->out = mask; break;
        case FIRST:  t->out = w[first].in[0]; break;
        case READ_LANE:
            if (t->in[1] >= LANES) stop("lane that does not exist");
            t->out = w[t->in[1]].in[0]; break;
        case DPP:
            from = dpp_source(t->in[1], l);
            t->out = on[from] ? w[from].in[0] : 0; break;
        case PERMUTE: /* from the other half of the wave */
            from = (int)(t->in[(l & 15) < 8 ? 2 : 3] >> (4 * (l & 7)) & 15) + (l < 16 ? 16 : 0);
            t->out = on[from] ? w[from].in[0] : t->in[1]; break;
        case WMMA_I8:  matrix_i8(w, t, l); break;
        case WMMA_F16: matrix_f16(a, b, t, l); break;
        }
    }
    for (int l = 0; l < LANES; l++) if (on[l]) w[l].state = RUNNING;
}

/* ---------------- Groups ---------------- */

static void run_wave(item *w) {
    for (bool again = true; again; ) {
        for (int l = 0; l < LANES; l++)
            if (w[l].state == RUNNING) { cur = (int)(w - it) + l; cpu_switch(&group_stack, w[l].stack); }
        again = false;
        for (int l = 0; l < LANES; l++) again |= w[l].state == EXCHANGE;
        if (again) exchange(w);
    }
}

/* Every third group starts with its first wave, every third with its last, the others mix them */
static void run_group(int n_items, uint32_t number) {
    int waves = n_items / LANES;
    uint32_t seed = number * 2654435761u + 1;
    for (int i = 0; i < n_items; i++) start_item(i);
    for (;;) {
        seed = seed * 1664525u + 1013904223u;
        for (int i = 0; i < waves; i++) {
            int w = i;
            if (number % 3 == 1) w = waves - 1 - i;
            if (number % 3 == 2) w = (int)(((seed >> 16 | 1u) * (uint32_t)i + (seed >> 8)) % (uint32_t)waves); /* waves is a power of 2 */
            run_wave(it + LANES * w);
        }
        int done = 0;
        for (int i = 0; i < n_items; i++) done += it[i].state == DONE;
        if (done == n_items) return;
        for (int i = 0; i < n_items; i++) if (it[i].state == BARRIER) it[i].state = RUNNING;
    }
}

/* ---------------- The functions of drm_rt.c ---------------- */

int drm_rt_init(hsa_ctx *ctx) {
    memset(ctx, 0, sizeof(*ctx));
    ctx->drm = (void *)&kernel; /* only a sign that it is open */
    ctx->vram_cap = 4ull << 30;
    return 0;
}

int drm_rt_load_hsaco(hsa_ctx *ctx, const char *path) {
    (void)path;
    for (ctx->n_kernels = 0; ctx->n_kernels < cpu_n_kernels; ctx->n_kernels++)
        snprintf(ctx->kernels[ctx->n_kernels].name, sizeof(ctx->kernels[0].name), "%s", cpu_kernels[ctx->n_kernels].name);
    return ctx->n_kernels;
}

int hsa_rt_find_kernel(const hsa_ctx *ctx, const char *name) {
    for (int i = 0; i < ctx->n_kernels; i++) if (!strcmp(ctx->kernels[i].name, name)) return i;
    return -1;
}

static void *buffers[4096];

/* Filled with something, because a kernel must not count on zeros */
void *drm_rt_alloc_fine(hsa_ctx *ctx, size_t bytes) {
    (void)ctx;
    int i = 0;
    while (buffers[i]) if (++i == sizeof(buffers) / sizeof(buffers[0])) return NULL;
    buffers[i] = malloc(bytes ? bytes : 1);
    if (buffers[i]) memset(buffers[i], 0x7f, bytes);
    return buffers[i];
}
void *drm_rt_alloc_device(hsa_ctx *ctx, size_t bytes, bool host_visible) { (void)host_visible; return drm_rt_alloc_fine(ctx, bytes); }
void drm_rt_free(hsa_ctx *ctx, void *ptr) {
    (void)ctx;
    for (size_t i = 0; i < sizeof(buffers) / sizeof(buffers[0]); i++) if (buffers[i] == ptr) buffers[i] = NULL;
    free(ptr);
}
void drm_rt_sync(hsa_ctx *ctx) { (void)ctx; }
void drm_rt_shutdown(hsa_ctx *ctx) {
    for (size_t i = 0; i < sizeof(buffers) / sizeof(buffers[0]); i++) { free(buffers[i]); buffers[i] = NULL; }
    memset(ctx, 0, sizeof(*ctx));
}

void drm_rt_dispatch(hsa_ctx *ctx, int k, uint32_t gx, uint32_t gy, uint32_t gz, uint16_t wx, uint16_t wy, uint16_t wz,
                     uint32_t lds, const void *args, size_t bytes, bool barrier) {
    (void)ctx; (void)lds; (void)barrier;
    kernel = &cpu_kernels[k];
    if (wy != 1 || wz != 1 || gx % wx || wx % LANES || wx > MAX_ITEMS || (wx & (wx - 1))) stop("size of the grid");
    if (bytes < (size_t)kernel->arg_bytes || bytes > ((size_t)kernel->arg_bytes + 7) / 8 * 8) stop("size of the arguments");
    uint32_t nx = gx / wx, n = nx * gy * gz;
    for (uint32_t i = 0; i < n; i++) {
        if (!stacks) stacks = mmap(NULL, (size_t)MAX_ITEMS * STACK, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (stacks == MAP_FAILED) stop("no memory");
        wg[0] = i % nx; wg[1] = i / nx % gy; wg[2] = i / nx / gy;
        cur_args = args;
        run_group(wx, i);
    }
}
