#define _GNU_SOURCE
#include "hsa_rt.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>

typedef struct { uint64_t handle; } hsa_h;

typedef struct {
    uint32_t type;
    uint32_t features;
    void    *base_address;
    hsa_h    doorbell_signal;
    uint32_t size;
    uint32_t reserved1;
    uint64_t id;
} raw_hsa_queue_t;

typedef struct {
    uint16_t header;
    uint16_t setup;
    uint16_t workgroup_size_x;
    uint16_t workgroup_size_y;
    uint16_t workgroup_size_z;
    uint16_t reserved0;
    uint32_t grid_size_x;
    uint32_t grid_size_y;
    uint32_t grid_size_z;
    uint32_t private_segment_size;
    uint32_t group_segment_size;
    uint64_t kernel_object;
    void    *kernarg_address;
    uint64_t reserved2;
    hsa_h    completion_signal;
} raw_kernel_pkt_t;

typedef struct {
    uint16_t header;
    uint16_t reserved0;
    uint32_t reserved1;
    hsa_h    dep_signal[5];
    uint64_t reserved2;
    hsa_h    completion_signal;
} raw_barrier_pkt_t;

/* HSA function pointers */
static int      (*fn_init)(void);
static int      (*fn_shut)(void);
static int      (*fn_agent_info)(hsa_h, int, void *);
static int      (*fn_iter_agents)(int (*)(hsa_h, void *), void *);
static int      (*fn_iter_pools)(hsa_h, int (*)(hsa_h, void *), void *);
static int      (*fn_pool_info)(hsa_h, int, void *);
static int      (*fn_pool_alloc)(hsa_h, size_t, uint32_t, void **);
static int      (*fn_pool_free)(void *);
static int      (*fn_allow_access)(uint32_t, const hsa_h *, const uint32_t *, const void *);
static int      (*fn_mem_lock)(void *, size_t, hsa_h *, int, void **);
static int      (*fn_mem_unlock)(void *);
static int      (*fn_queue_create)(hsa_h, uint32_t, int, void *, void *, uint32_t, uint32_t, raw_hsa_queue_t **);
static int      (*fn_queue_destroy)(raw_hsa_queue_t *);
static uint64_t (*fn_queue_add_write)(const raw_hsa_queue_t *, uint64_t);
static uint64_t (*fn_queue_load_read)(const raw_hsa_queue_t *);
static int      (*fn_sig_create)(int64_t, uint32_t, const hsa_h *, hsa_h *);
static int      (*fn_sig_destroy)(hsa_h);
static void     (*fn_sig_store_rel)(hsa_h, int64_t);
static void     (*fn_sig_store_scr)(hsa_h, int64_t);
static int64_t  (*fn_sig_wait_sca)(hsa_h, int, int64_t, uint64_t, int);
static int      (*fn_reader_create)(const void *, size_t, hsa_h *);
static int      (*fn_reader_destroy)(hsa_h);
static int      (*fn_exec_create)(int, int, const char *, hsa_h *);
static int      (*fn_exec_destroy)(hsa_h);
static int      (*fn_exec_load)(hsa_h, hsa_h, hsa_h, const char *, void *);
static int      (*fn_exec_freeze)(hsa_h, const char *);
static int      (*fn_exec_iter_syms)(hsa_h, hsa_h, int (*)(hsa_h, hsa_h, hsa_h, void *), void *);
static int      (*fn_sym_info)(hsa_h, int, void *);

static int cb_agent(hsa_h a, void *ud) {
    hsa_ctx *c = (hsa_ctx *)ud;
    uint32_t dev = 99;
    fn_agent_info(a, 17, &dev);
    if (dev == 0 && !c->cpu_agent) c->cpu_agent = a.handle;
    if (dev == 1 && !c->gpu_agent) c->gpu_agent = a.handle;
    return 0;
}

typedef struct { hsa_ctx *c; int is_gpu; } pool_ud;

static int cb_pool(hsa_h pool, void *ud) {
    pool_ud *p = (pool_ud *)ud;
    int seg = -1; uint32_t flags = 0; size_t sz = 0;
    fn_pool_info(pool, 0, &seg);
    fn_pool_info(pool, 1, &flags);
    fn_pool_info(pool, 2, &sz);
    if (seg != 0 || sz == 0) return 0;
    if (!p->is_gpu) {
        if ((flags & 1) && !p->c->kernarg_pool) p->c->kernarg_pool = pool.handle;
        if ((flags == 2) && !p->c->fine_pool) p->c->fine_pool = pool.handle;
        if ((flags & 4) && !p->c->sys_coarse_pool) p->c->sys_coarse_pool = pool.handle;
    } else {
        if ((flags & 4) && !p->c->gpu_coarse_pool) p->c->gpu_coarse_pool = pool.handle;
    }
    return 0;
}

static int cb_sym(hsa_h exec, hsa_h agent, hsa_h sym, void *ud) {
    (void)exec; (void)agent;
    hsa_ctx *c = (hsa_ctx *)ud;
    uint32_t stype = 0;
    fn_sym_info(sym, 0, &stype); /* HSA_EXECUTABLE_SYMBOL_INFO_TYPE = 0, KERNEL = 1 */
    if (stype != 1) return 0;
    if (c->n_kernels >= HSA_MAX_KERNELS) return 0;

    uint32_t nlen = 0;
    fn_sym_info(sym, 1, &nlen); /* NAME_LENGTH = 1 */
    char name[128] = {0};
    if (nlen >= sizeof(name)) return 0;
    fn_sym_info(sym, 2, name);  /* NAME = 2 */
    /* strip trailing ".kd" */
    size_t sl = strlen(name);
    if (sl > 3 && strcmp(name + sl - 3, ".kd") == 0) name[sl - 3] = 0;

    hsa_kernel_info *ki = &c->kernels[c->n_kernels++];
    snprintf(ki->name, sizeof(ki->name), "%s", name);
    fn_sym_info(sym, 22, &ki->kobj);    /* HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT */
    fn_sym_info(sym, 11, &ki->karg_sz); /* HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE */
    fn_sym_info(sym, 13, &ki->grp_sz);  /* HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE */
    fn_sym_info(sym, 14, &ki->prv_sz);  /* HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE */
    return 0;
}

int hsa_rt_init(hsa_ctx *ctx) {
    memset(ctx, 0, sizeof(*ctx));
    const char *be = getenv("Q4_BACKEND");
    if (!be || strcmp(be, "hsa") != 0) {
        if (drm_rt_init(ctx) == 0) return 0;
        if (be && strcmp(be, "drm") == 0) {
            fprintf(stderr, "hsa_rt: Q4_BACKEND=drm requested but drm_rt_init failed\n");
            return -1;
        }
        memset(ctx, 0, sizeof(*ctx));
    }
    ctx->vram_cap = (uint64_t)(4.6 * 1024.0 * 1024.0 * 1024.0); /* 4.6 GiB safe VRAM budget (leaves headroom for desktop) */

    const char *hsa_lib = getenv("Q4_HSA_LIB");
    if (hsa_lib && hsa_lib[0]) {
        ctx->dl = dlopen(hsa_lib, RTLD_NOW);
    } else {
        static const char *cands[] = {
            "libhsa-runtime64.so.1",
            "/usr/lib64/libhsa-runtime64.so.1",
            "/opt/rocm/lib/libhsa-runtime64.so.1",
        };
        for (size_t i = 0; i < sizeof(cands) / sizeof(cands[0]) && !ctx->dl; i++) {
            ctx->dl = dlopen(cands[i], RTLD_NOW);
        }
    }
    if (!ctx->dl) { fprintf(stderr, "hsa_rt: dlopen failed: %s\n", dlerror()); return -1; }

    #define LD(v, n) do { v = dlsym(ctx->dl, n); if (!v) { fprintf(stderr, "hsa_rt: missing %s\n", n); return -1; } } while (0)
    LD(fn_init,           "hsa_init");
    LD(fn_shut,           "hsa_shut_down");
    LD(fn_agent_info,     "hsa_agent_get_info");
    LD(fn_iter_agents,    "hsa_iterate_agents");
    LD(fn_iter_pools,     "hsa_amd_agent_iterate_memory_pools");
    LD(fn_pool_info,      "hsa_amd_memory_pool_get_info");
    LD(fn_pool_alloc,     "hsa_amd_memory_pool_allocate");
    LD(fn_pool_free,      "hsa_amd_memory_pool_free");
    LD(fn_allow_access,   "hsa_amd_agents_allow_access");
    LD(fn_mem_lock,       "hsa_amd_memory_lock");
    LD(fn_mem_unlock,     "hsa_amd_memory_unlock");
    LD(fn_queue_create,   "hsa_queue_create");
    LD(fn_queue_destroy,  "hsa_queue_destroy");
    LD(fn_queue_add_write,"hsa_queue_add_write_index_relaxed");
    LD(fn_queue_load_read,"hsa_queue_load_read_index_scacquire");
    LD(fn_sig_create,     "hsa_signal_create");
    LD(fn_sig_destroy,    "hsa_signal_destroy");
    LD(fn_sig_store_rel,  "hsa_signal_store_relaxed");
    LD(fn_sig_store_scr,  "hsa_signal_store_screlease");
    LD(fn_sig_wait_sca,   "hsa_signal_wait_scacquire");
    LD(fn_reader_create,  "hsa_code_object_reader_create_from_memory");
    LD(fn_reader_destroy, "hsa_code_object_reader_destroy");
    LD(fn_exec_create,    "hsa_executable_create_alt");
    LD(fn_exec_destroy,   "hsa_executable_destroy");
    LD(fn_exec_load,      "hsa_executable_load_agent_code_object");
    LD(fn_exec_freeze,    "hsa_executable_freeze");
    LD(fn_exec_iter_syms, "hsa_executable_iterate_agent_symbols");
    LD(fn_sym_info,       "hsa_executable_symbol_get_info");
    #undef LD

    if (fn_init() != 0) { fprintf(stderr, "hsa_rt: hsa_init failed\n"); return -1; }
    fn_iter_agents(cb_agent, ctx);
    if (!ctx->cpu_agent || !ctx->gpu_agent) {
        fprintf(stderr, "hsa_rt: missing CPU/GPU agent\n");
        return -1;
    }

    pool_ud pu0 = { ctx, 0 }, pu1 = { ctx, 1 };
    fn_iter_pools((hsa_h){ctx->cpu_agent}, cb_pool, &pu0);
    fn_iter_pools((hsa_h){ctx->gpu_agent}, cb_pool, &pu1);

    raw_hsa_queue_t *q = NULL;
    if (fn_queue_create((hsa_h){ctx->gpu_agent}, HSA_QUEUE_SIZE, 1, NULL, NULL, UINT32_MAX, UINT32_MAX, &q) != 0) {
        fprintf(stderr, "hsa_rt: queue_create failed\n");
        return -1;
    }
    ctx->queue = q;

    hsa_h sig;
    if (fn_sig_create(1, 0, NULL, &sig) != 0) { fprintf(stderr, "hsa_rt: signal_create failed\n"); return -1; }
    ctx->signal = sig.handle;

    void *kr = NULL;
    if (fn_pool_alloc((hsa_h){ctx->kernarg_pool}, (size_t)HSA_QUEUE_SIZE * HSA_KARG_STRIDE, 0, &kr) != 0) {
        fprintf(stderr, "hsa_rt: kernarg alloc failed\n");
        return -1;
    }
    hsa_h ga = { ctx->gpu_agent };
    fn_allow_access(1, &ga, NULL, kr);
    ctx->karg_ring = (uint8_t *)kr;
    ctx->last_doorbell = UINT64_MAX;
    ctx->need_sys_acq = true;
    return 0;
}

void hsa_rt_shutdown(hsa_ctx *ctx) {
    if (!ctx) return;
    if (ctx->drm) { drm_rt_shutdown(ctx); return; }
    if (!ctx->dl) return;
    if (ctx->karg_ring) fn_pool_free(ctx->karg_ring);
    if (ctx->exec_handle) fn_exec_destroy((hsa_h){ctx->exec_handle});
    if (ctx->signal) fn_sig_destroy((hsa_h){ctx->signal});
    if (ctx->queue) fn_queue_destroy((raw_hsa_queue_t *)ctx->queue);
    fn_shut();
    dlclose(ctx->dl);
    memset(ctx, 0, sizeof(*ctx));
}

int hsa_rt_load_hsaco(hsa_ctx *ctx, const char *path) {
    if (ctx->drm) return drm_rt_load_hsaco(ctx, path);
    FILE *f = fopen(path, "rb");
    if (!f) { perror("hsa_rt_load_hsaco"); return -1; }
    fseek(f, 0, SEEK_END); size_t fsz = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
    void *buf = malloc(fsz);
    if (fread(buf, 1, fsz, f) != fsz) { free(buf); fclose(f); return -1; }
    fclose(f);

    hsa_h reader, exec;
    int rc = fn_reader_create(buf, fsz, &reader);
    if (rc != 0) { fprintf(stderr, "hsa_rt: reader_create=%d\n", rc); free(buf); return -1; }
    rc = fn_exec_create(1, 0, NULL, &exec);
    if (rc != 0) { fprintf(stderr, "hsa_rt: exec_create=%d\n", rc); free(buf); return -1; }
    rc = fn_exec_load(exec, (hsa_h){ctx->gpu_agent}, reader, NULL, NULL);
    if (rc != 0) { fprintf(stderr, "hsa_rt: exec_load=%d\n", rc); free(buf); return -1; }
    rc = fn_exec_freeze(exec, NULL);
    if (rc != 0) { fprintf(stderr, "hsa_rt: exec_freeze=%d\n", rc); free(buf); return -1; }

    ctx->exec_handle = exec.handle;
    ctx->n_kernels = 0;
    fn_exec_iter_syms(exec, (hsa_h){ctx->gpu_agent}, cb_sym, ctx);
    fn_reader_destroy(reader);
    free(buf);
    return ctx->n_kernels;
}

int hsa_rt_find_kernel(const hsa_ctx *ctx, const char *name) {
    for (int i = 0; i < ctx->n_kernels; i++) {
        if (strcmp(ctx->kernels[i].name, name) == 0) return i;
    }
    fprintf(stderr, "hsa_rt: kernel '%s' not found!\n", name);
    return -1;
}

void *hsa_rt_alloc_device(hsa_ctx *ctx, size_t nbytes, bool prefer_vram) {
    if (ctx->drm) return drm_rt_alloc_device(ctx, nbytes, prefer_vram);
    if (nbytes == 0) nbytes = 256;
    nbytes = (nbytes + 255) & ~255ULL;
    void *ptr = NULL;
    hsa_h agents[2] = { {ctx->cpu_agent}, {ctx->gpu_agent} };

    if (prefer_vram && ctx->gpu_coarse_pool && (ctx->vram_used + nbytes <= ctx->vram_cap)) {
        if (fn_pool_alloc((hsa_h){ctx->gpu_coarse_pool}, nbytes, 0, &ptr) == 0) {
            fn_allow_access(2, agents, NULL, ptr);
            ctx->vram_used += nbytes;
            return ptr;
        }
    }
    if (fn_pool_alloc((hsa_h){ctx->sys_coarse_pool}, nbytes, 0, &ptr) == 0) {
        fn_allow_access(2, agents, NULL, ptr);
        ctx->sys_used += nbytes;
        return ptr;
    }
    if (fn_pool_alloc((hsa_h){ctx->fine_pool}, nbytes, 0, &ptr) == 0) {
        fn_allow_access(2, agents, NULL, ptr);
        ctx->sys_used += nbytes;
        return ptr;
    }
    fprintf(stderr, "hsa_rt: alloc_device(%zu) failed\n", nbytes);
    return NULL;
}

void *hsa_rt_alloc_fine(hsa_ctx *ctx, size_t nbytes) {
    if (ctx->drm) return drm_rt_alloc_fine(ctx, nbytes);
    if (nbytes == 0) nbytes = 256;
    nbytes = (nbytes + 255) & ~255ULL;
    void *ptr = NULL;
    hsa_h agents[2] = { {ctx->cpu_agent}, {ctx->gpu_agent} };
    if (fn_pool_alloc((hsa_h){ctx->fine_pool}, nbytes, 0, &ptr) != 0) {
        fprintf(stderr, "hsa_rt: alloc_fine(%zu) failed\n", nbytes);
        return NULL;
    }
    fn_allow_access(2, agents, NULL, ptr);
    return ptr;
}

void hsa_rt_free(hsa_ctx *ctx, void *ptr) {
    if (ctx && ctx->drm) { drm_rt_free(ctx, ptr); return; }
    (void)ctx;
    if (ptr) fn_pool_free(ptr);
}

void *hsa_rt_lock_host(hsa_ctx *ctx, void *host_ptr, size_t nbytes) {
    void *dev_ptr = NULL;
    hsa_h ga = { ctx->gpu_agent };
    if (fn_mem_lock(host_ptr, nbytes, &ga, 1, &dev_ptr) != 0) return NULL;
    return dev_ptr;
}

void hsa_rt_unlock_host(hsa_ctx *ctx, void *host_ptr) {
    (void)ctx;
    if (host_ptr) fn_mem_unlock(host_ptr);
}

void hsa_rt_dispatch(hsa_ctx *ctx, int kid,
                     uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                     uint16_t wg_x,   uint16_t wg_y,   uint16_t wg_z,
                     uint32_t lds_bytes,
                     const void *args, size_t args_sz,
                     bool barrier) {
    if (ctx->drm) {
        drm_rt_dispatch(ctx, kid, grid_x, grid_y, grid_z, wg_x, wg_y, wg_z, lds_bytes, args, args_sz, barrier);
        return;
    }
    raw_hsa_queue_t *q = (raw_hsa_queue_t *)ctx->queue;
    const hsa_kernel_info *ki = &ctx->kernels[kid];

    /* Wait BEFORE reserving a slot if the ring is almost full, so flush never exposes an unwritten packet */
    while (fn_queue_add_write(q, 0) - fn_queue_load_read(q) >= (uint64_t)(q->size - 16)) {
        hsa_rt_flush(ctx);
    }
    uint64_t idx = fn_queue_add_write(q, 1);

    uint64_t slot = idx & (q->size - 1);
    void *karg_ptr = ctx->karg_ring + slot * HSA_KARG_STRIDE;
    if (args_sz > 0) memcpy(karg_ptr, args, args_sz);

    raw_kernel_pkt_t *pkt = &((raw_kernel_pkt_t *)q->base_address)[slot];
    uint16_t dims = (grid_z > 1) ? 3 : ((grid_y > 1) ? 2 : 1);
    pkt->setup = dims;
    pkt->workgroup_size_x = wg_x;
    pkt->workgroup_size_y = wg_y;
    pkt->workgroup_size_z = wg_z;
    pkt->reserved0 = 0;
    pkt->grid_size_x = grid_x;
    pkt->grid_size_y = grid_y;
    pkt->grid_size_z = grid_z;
    pkt->private_segment_size = ki->prv_sz;
    pkt->group_segment_size = lds_bytes > ki->grp_sz ? lds_bytes : ki->grp_sz;
    pkt->kernel_object = ki->kobj;
    pkt->kernarg_address = karg_ptr;
    pkt->reserved2 = 0;
    pkt->completion_signal.handle = 0;

    /* Packet type=2 (KERNEL_DISPATCH), barrier bit 8, acquire=(SYSTEM on first after sync, else AGENT), release=AGENT(1) */
    uint16_t acq = ctx->need_sys_acq ? 2u : 1u;
    if (ctx->need_sys_acq) {
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        ctx->need_sys_acq = false;
    }
    uint16_t hdr = (uint16_t)(2u | (barrier ? (1u << 8) : 0u) | (acq << 9) | (1u << 11));
    __atomic_store_n(&pkt->header, hdr, __ATOMIC_RELEASE);

    /* Overlap GPU execution while CPU keeps queueing */
    if ((idx & 31ULL) == 31ULL) {
        fn_sig_store_scr(q->doorbell_signal, (int64_t)idx);
        ctx->last_doorbell = idx;
    }
}

void hsa_rt_flush(hsa_ctx *ctx) {
    if (ctx->drm) { drm_rt_flush(ctx); return; }
    raw_hsa_queue_t *q = (raw_hsa_queue_t *)ctx->queue;
    uint64_t w = fn_queue_add_write(q, 0);
    if (w > 0 && (w - 1) != ctx->last_doorbell) {
        fn_sig_store_scr(q->doorbell_signal, (int64_t)(w - 1));
        ctx->last_doorbell = w - 1;
    }
}

uint64_t hsa_rt_flush_handle(hsa_ctx *ctx) {
    if (ctx->drm) return drm_rt_flush_handle(ctx);
    hsa_rt_flush(ctx);
    return 0ULL;
}

void hsa_rt_wait_handle(hsa_ctx *ctx, uint64_t handle) {
    if (ctx->drm && handle) drm_rt_wait_handle(ctx, handle);
}

void hsa_rt_sync(hsa_ctx *ctx) {
    if (ctx->drm) { drm_rt_sync(ctx); return; }
    raw_hsa_queue_t *q = (raw_hsa_queue_t *)ctx->queue;
    hsa_h sig = { ctx->signal };
    fn_sig_store_rel(sig, 1);

    while (fn_queue_add_write(q, 0) - fn_queue_load_read(q) >= (uint64_t)(q->size - 16)) {
        hsa_rt_flush(ctx);
    }
    uint64_t idx = fn_queue_add_write(q, 1);
    uint64_t slot = idx & (q->size - 1);
    raw_barrier_pkt_t *pkt = &((raw_barrier_pkt_t *)q->base_address)[slot];
    memset(pkt, 0, sizeof(*pkt));
    pkt->completion_signal = sig;

    /* Packet type=3 (BARRIER_AND), barrier=1, acquire=SYSTEM(2), release=SYSTEM(2) */
    uint16_t hdr = (uint16_t)(3u | (1u << 8) | (2u << 9) | (2u << 11));
    __atomic_store_n(&pkt->header, hdr, __ATOMIC_RELEASE);

    fn_sig_store_scr(q->doorbell_signal, (int64_t)idx);
    ctx->last_doorbell = idx;
    fn_sig_wait_sca(sig, 2, 1, UINT64_MAX, 1); /* LT 1, ACTIVE spin wait */
    ctx->need_sys_acq = true;
}
