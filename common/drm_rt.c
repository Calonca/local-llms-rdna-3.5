#define _GNU_SOURCE
#include "hsa_rt.h"

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <elf.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <drm/drm.h>
#include <drm/amdgpu_drm.h>

/* ============================================================================
 * Bare-Metal Linux DRM PM4 Compute Runtime for AMD RDNA 3.5 (GFX1150)
 *
 * Uses standard /dev/dri/renderD128 AMDGPU ioctls (identical to Mesa RADV) to:
 *   1. Unlock the ~4.2+ GiB unused BIOS UMA VRAM carveout (AMDGPU_GEM_DOMAIN_VRAM)
 *      without consuming Linux system RAM
 *   2. Map every BO 1:1 (gpu_va == (uint64_t)cpu_ptr) so qwen4_engine.c and
 *      compiled AMDHSA kernels in qwen4_kernels.hsaco run directly
 * ============================================================================ */

#define DRM_MAX_BOS      1024
#define DRM_IB_BYTES     (1024u * 1024u)       /* 1 MiB IB ring = 262,144 dwords (>8000 dispatches/CS) */
#define DRM_IB_DWORDS    (DRM_IB_BYTES / 4u)
#define DRM_KARG_BYTES   (2048u * 1024u)       /* 2 MiB kernarg ring = 16,384 x 128B slots */

typedef struct {
    uint32_t handle;
    uint64_t size;
    uint64_t va;
    void    *cpu;
    bool     is_vram;
} drm_bo_t;

typedef struct drm_rt_state {
    int       rfd;
    uint32_t  ctx_id;

    drm_bo_t  bo_pre;
    drm_bo_t  bo_ib;
    drm_bo_t  bo_karg;
    drm_bo_t  bo_fence;
    drm_bo_t  bo_code;

    uint32_t *ib_ptr;
    volatile uint64_t *fence_ptr;
    uint64_t  fence_seq;
    uint32_t  ib_start;       /* start dword of current unsubmitted batch */
    uint32_t  ib_pos;         /* current write cursor in dwords */
    uint32_t  karg_pos;       /* byte offset into bo_karg */
    int       ib_last_kid;
    uint16_t  ib_last_wgx, ib_last_wgy, ib_last_wgz;
    uint32_t  ib_last_lds;
    uint64_t  last_fence;
    bool      has_pending_fence;
    bool      full_l2_barrier; /* Q4_DRM_L2_BARRIER=1 forces L2 WB+INV on every GPU barrier */

    /* DRM_GPU_TIMES=1: the end time of every dispatch, without extra waits */
    drm_bo_t  bo_ts;
    uint32_t  ts_n;
    struct { int kid; uint32_t gx, n, k; } *ts_what;    /* kid -1: start of a submission */
    struct { int kid; uint32_t gx, n, k, count; uint64_t ticks; } *ts_sum;
    int       ts_n_sum;

    /* All active BOs (user + internal) tracked for clean shutdown & free */
    drm_bo_t  bos[DRM_MAX_BOS];
    int       n_bos;
} drm_rt_state;

/* Exact RADV GFX1150 (gfx1150 / Strix Point) compute preamble (56 dwords) */
static const uint32_t k_gfx1150_preamble[56] = {
    0xc0027900u, 0x00000380u, 0x00000000u, 0x00000000u,
    0xc0017600u, 0x0000020du, 0x00000080u,
    0xc0027600u, 0x00000216u, 0xffffffffu, 0x00000000u,
    0xc0027600u, 0x00000219u, 0x00000000u, 0x00000000u,
    0xc0047600u, 0x00000224u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0xc0057600u, 0x0000022bu, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000040u,
    0xc0017600u, 0x0000027du, 0x00000000u,
    0xc0037600u, 0x00000204u, 0x00000000u, 0x00000000u, 0x00000000u,
    0xc0017600u, 0x0000020au, 0x00000001u,
    0xc0065800u, 0x00000000u, 0xffffffffu, 0x000000ffu, 0x00000000u, 0x00000000u, 0x0000000au, 0x0000c3b1u,
    0xc0031000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0xc0021000u, 0x00000000u, 0x00000000u, 0x00000000u,
};

/* PM4 packet builders */
#define PKT3(op, n_pay)    ((3u << 30) | (((uint32_t)(n_pay) - 1u) << 16) | ((uint32_t)(op) << 8))
#define PKT3_CS(op, n_pay) (PKT3(op, n_pay) | 2u)
#define SH_REG(byte_off)   (((byte_off) - 0xB000u) >> 2)

static inline void emit_sh_reg(uint32_t *ib, uint32_t *p, uint32_t reg_byte, uint32_t val) {
    ib[(*p)++] = PKT3(0x76, 2);
    ib[(*p)++] = SH_REG(reg_byte);
    ib[(*p)++] = val;
}

static inline void emit_sh_regs(uint32_t *ib, uint32_t *p, uint32_t reg_byte, const uint32_t *vals, uint32_t n) {
    ib[(*p)++] = PKT3(0x76, n + 1u);
    ib[(*p)++] = SH_REG(reg_byte);
    for (uint32_t i = 0; i < n; i++) ib[(*p)++] = vals[i];
}

static inline void emit_acquire_mem(uint32_t *ib, uint32_t *p, uint32_t gcr_cntl) {
    ib[(*p)++] = PKT3(0x58, 7);
    ib[(*p)++] = 0u;
    ib[(*p)++] = 0xFFFFFFFFu;
    ib[(*p)++] = 0x000000FFu;
    ib[(*p)++] = 0u;
    ib[(*p)++] = 0u;
    ib[(*p)++] = 0x0000000Au;
    ib[(*p)++] = gcr_cntl;
}

static inline void emit_cs_barrier(uint32_t *ib, uint32_t *p, uint32_t gcr_cntl) {
    ib[(*p)++] = PKT3(0x46, 1); /* EVENT_WRITE CS_PARTIAL_FLUSH */
    ib[(*p)++] = 0x00000407u;
    emit_acquire_mem(ib, p, gcr_cntl);
}

static inline void emit_write_fence64(uint32_t *ib, uint32_t *p, uint64_t dst_va, uint64_t val) {
    /* Exact RADV GFX1150 PKT3_WRITE_DATA (DST_SEL=5 MEMORY_SYNC | WR_CONFIRM=1 -> 0x00100500) */
    ib[(*p)++] = PKT3(0x37, 5);
    ib[(*p)++] = 0x00100500u;
    ib[(*p)++] = (uint32_t)(dst_va & 0xFFFFFFFFu);
    ib[(*p)++] = (uint32_t)(dst_va >> 32);
    ib[(*p)++] = (uint32_t)(val & 0xFFFFFFFFu);
    ib[(*p)++] = (uint32_t)(val >> 32);
}

/* Writes the 100 MHz GPU clock once all earlier dispatches have ended (RELEASE_MEM, BOTTOM_OF_PIPE_TS, as Mesa does) */
#define DRM_TS_SLOTS 32768u
#define DRM_TS_SUMS  512
static void emit_timestamp(drm_rt_state *d, int kid, uint32_t gx, uint32_t n, uint32_t k) {
    if (!d->ts_what || d->ts_n >= DRM_TS_SLOTS) return;
    uint32_t *ib = d->ib_ptr, *p = &d->ib_pos;
    uint64_t va = d->bo_ts.va + 8ULL * d->ts_n;
    d->ts_what[d->ts_n].kid = kid; d->ts_what[d->ts_n].gx = gx;
    d->ts_what[d->ts_n].n = n;     d->ts_what[d->ts_n].k = k;
    d->ts_n++;
    ib[(*p)++] = PKT3(0x49, 7);
    ib[(*p)++] = 0x28u | (5u << 8);
    ib[(*p)++] = (3u << 29) | (3u << 24);
    ib[(*p)++] = (uint32_t)va;
    ib[(*p)++] = (uint32_t)(va >> 32);
    ib[(*p)++] = 0u; ib[(*p)++] = 0u; ib[(*p)++] = 0u;
}

/* Called when the GPU is idle. A dispatch gets the time from the end of the one before it to its own end. */
static void collect_timestamps(drm_rt_state *d) {
    const volatile uint64_t *ts = (const volatile uint64_t *)d->bo_ts.cpu;
    for (uint32_t i = 1; i < d->ts_n; i++) {
        if (d->ts_what[i].kid < 0 || ts[i] < ts[i - 1]) continue;
        int j = 0;
        while (j < d->ts_n_sum && (d->ts_sum[j].kid != d->ts_what[i].kid || d->ts_sum[j].gx != d->ts_what[i].gx ||
                                   d->ts_sum[j].n != d->ts_what[i].n || d->ts_sum[j].k != d->ts_what[i].k)) j++;
        if (j == DRM_TS_SUMS) continue;
        if (j == d->ts_n_sum) {
            d->ts_sum[j].kid = d->ts_what[i].kid; d->ts_sum[j].gx = d->ts_what[i].gx;
            d->ts_sum[j].n = d->ts_what[i].n;     d->ts_sum[j].k = d->ts_what[i].k;
            d->ts_n_sum++;
        }
        d->ts_sum[j].count++;
        d->ts_sum[j].ticks += ts[i] - ts[i - 1];
    }
    d->ts_n = 0;
}

void drm_rt_print_times(hsa_ctx *ctx, const char *title) {
    drm_rt_state *d = (drm_rt_state *)ctx->drm;
    if (!d || !d->ts_what) return;
    for (int j = 0; j < d->ts_n_sum; j++)
        fprintf(stderr, "[gpu-time] %s\t%s\t%u\t%u\t%u\t%u\t%.3f\n", title, ctx->kernels[d->ts_sum[j].kid].name,
                d->ts_sum[j].gx, d->ts_sum[j].n, d->ts_sum[j].k, d->ts_sum[j].count, d->ts_sum[j].ticks * 1e-5);
    d->ts_n_sum = 0;
    memset(d->ts_sum, 0, DRM_TS_SUMS * sizeof(*d->ts_sum));
}

static inline void emit_nop_pad8(uint32_t *ib, uint32_t *p) {
    uint32_t rem = (8u - (*p & 7u)) & 7u;
    if (rem == 0u) return;
    if (rem == 1u) rem = 9u;
    ib[(*p)++] = PKT3(0x10, rem - 1u);
    for (uint32_t i = 1; i < rem; i++) ib[(*p)++] = 0u;
}

/* Allocate a GEM BO, mmap it (2 MiB aligned for >= 2 MiB buffers), and map GPU VA == cpu_ptr */
static int bo_alloc_1to1(int rfd, uint64_t size, uint64_t domain, uint64_t domain_flags,
                         uint32_t vm_flags, drm_bo_t *out)
{
    memset(out, 0, sizeof(*out));
    if (size == 0) size = 4096;
    size = (size + 4095ULL) & ~4095ULL;
    uint64_t align = (size >= (2ULL << 20)) ? (2ULL << 20) : 4096ULL;

    union drm_amdgpu_gem_create gc;
    memset(&gc, 0, sizeof(gc));
    gc.in.bo_size      = size;
    gc.in.alignment    = align;
    gc.in.domains      = domain;
    gc.in.domain_flags = domain_flags;
    if (ioctl(rfd, DRM_IOCTL_AMDGPU_GEM_CREATE, &gc) != 0) {
        return -1;
    }
    uint32_t handle = gc.out.handle;

    union drm_amdgpu_gem_mmap gm;
    memset(&gm, 0, sizeof(gm));
    gm.in.handle = handle;
    if (ioctl(rfd, DRM_IOCTL_AMDGPU_GEM_MMAP, &gm) != 0) {
        struct drm_gem_close cl = { .handle = handle };
        ioctl(rfd, DRM_IOCTL_GEM_CLOSE, &cl);
        return -1;
    }

    void *cpu = MAP_FAILED;
    if (size >= (2ULL << 20)) {
        /* Try 2 MiB aligned virtual address so GPU page tables use 2 MiB huge pages */
        size_t res_sz = (size_t)size + (2ULL << 20);
        void *res = mmap(NULL, res_sz, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (res != MAP_FAILED) {
            uintptr_t aligned = ((uintptr_t)res + (2ULL << 20) - 1u) & ~((uintptr_t)(2ULL << 20) - 1u);
            munmap(res, res_sz);
            cpu = mmap((void *)aligned, (size_t)size, PROT_READ | PROT_WRITE,
                       MAP_SHARED | MAP_FIXED_NOREPLACE, rfd, (off_t)gm.out.addr_ptr);
        }
    }
    if (cpu == MAP_FAILED) {
        cpu = mmap(NULL, (size_t)size, PROT_READ | PROT_WRITE, MAP_SHARED, rfd, (off_t)gm.out.addr_ptr);
    }
    if (cpu == MAP_FAILED) {
        struct drm_gem_close cl = { .handle = handle };
        ioctl(rfd, DRM_IOCTL_GEM_CLOSE, &cl);
        return -1;
    }

    uint64_t va = (uint64_t)(uintptr_t)cpu;
    struct drm_amdgpu_gem_va gva;
    memset(&gva, 0, sizeof(gva));
    gva.handle     = handle;
    gva.operation  = AMDGPU_VA_OP_MAP;
    gva.flags      = vm_flags;
    gva.va_address = va;
    gva.map_size   = size;
    if (ioctl(rfd, DRM_IOCTL_AMDGPU_GEM_VA, &gva) != 0) {
        munmap(cpu, (size_t)size);
        struct drm_gem_close cl = { .handle = handle };
        ioctl(rfd, DRM_IOCTL_GEM_CLOSE, &cl);
        return -1;
    }

    out->handle  = handle;
    out->size    = size;
    out->va      = va;
    out->cpu     = cpu;
    out->is_vram = (domain == AMDGPU_GEM_DOMAIN_VRAM);
    return 0;
}

static void bo_free_one(int rfd, drm_bo_t *b) {
    if (!b || !b->handle) return;
    struct drm_amdgpu_gem_va gva;
    memset(&gva, 0, sizeof(gva));
    gva.handle     = b->handle;
    gva.operation  = AMDGPU_VA_OP_UNMAP;
    gva.va_address = b->va;
    gva.map_size   = b->size;
    ioctl(rfd, DRM_IOCTL_AMDGPU_GEM_VA, &gva);
    if (b->cpu) munmap(b->cpu, (size_t)b->size);
    struct drm_gem_close cl = { .handle = b->handle };
    ioctl(rfd, DRM_IOCTL_GEM_CLOSE, &cl);
    memset(b, 0, sizeof(*b));
}

static int submit_ib_range(drm_rt_state *d, uint32_t start_dw, uint32_t end_dw) {
    if (end_dw <= start_dw) return 0;

    /* All BOs use AMDGPU_GEM_CREATE_VM_ALWAYS_VALID -> no per-CS BO_HANDLES list needed */
    struct drm_amdgpu_cs_chunk_ib ib0, ib1;
    memset(&ib0, 0, sizeof(ib0));
    ib0.va_start = d->bo_pre.va;
    ib0.ib_bytes = (uint32_t)sizeof(k_gfx1150_preamble);
    ib0.ip_type  = AMDGPU_HW_IP_COMPUTE;

    memset(&ib1, 0, sizeof(ib1));
    ib1.va_start = d->bo_ib.va + (uint64_t)start_dw * 4ULL;
    ib1.ib_bytes = (end_dw - start_dw) * 4u;
    ib1.ip_type  = AMDGPU_HW_IP_COMPUTE;

    struct drm_amdgpu_cs_chunk chunks[2] = {
        { .chunk_id = AMDGPU_CHUNK_ID_IB, .length_dw = sizeof(ib0) / 4u, .chunk_data = (uint64_t)(uintptr_t)&ib0 },
        { .chunk_id = AMDGPU_CHUNK_ID_IB, .length_dw = sizeof(ib1) / 4u, .chunk_data = (uint64_t)(uintptr_t)&ib1 },
    };
    uint64_t chp[2] = {
        (uint64_t)(uintptr_t)&chunks[0],
        (uint64_t)(uintptr_t)&chunks[1],
    };

    union drm_amdgpu_cs cs;
    memset(&cs, 0, sizeof(cs));
    cs.in.ctx_id     = d->ctx_id;
    cs.in.num_chunks = 2u;
    cs.in.chunks     = (uint64_t)(uintptr_t)chp;

    if (ioctl(d->rfd, DRM_IOCTL_AMDGPU_CS, &cs) != 0) {
        perror("drm_rt: AMDGPU_CS failed");
        return -1;
    }
    d->last_fence = cs.out.handle;
    d->has_pending_fence = true;
    return 0;
}

static void wait_last_fence(drm_rt_state *d, uint64_t target_seq) {
    if (!d->has_pending_fence) return;
    /* Fast active spin-poll on GPU WRITE_DATA fence for sub-microsecond MTP draft wakeup (up to ~15ms),
     * then yield to kernel WAIT_CS for long prefill batches so CPU stays cool */
    if (target_seq > 0 && d->fence_ptr) {
        for (int spin = 0; spin < 200000; spin++) {
            if (__atomic_load_n(d->fence_ptr, __ATOMIC_ACQUIRE) >= target_seq) {
                d->has_pending_fence = false;
                return;
            }
            __builtin_ia32_pause();
        }
    }
    struct timespec tsn;
    clock_gettime(CLOCK_MONOTONIC, &tsn);
    uint64_t deadline = (uint64_t)tsn.tv_sec * 1000000000ULL + (uint64_t)tsn.tv_nsec + 30000000000ULL; /* 30s */

    union drm_amdgpu_wait_cs wc;
    memset(&wc, 0, sizeof(wc));
    wc.in.handle  = d->last_fence;
    wc.in.timeout = deadline;
    wc.in.ip_type = AMDGPU_HW_IP_COMPUTE;
    wc.in.ctx_id  = d->ctx_id;

    int rc = ioctl(d->rfd, DRM_IOCTL_AMDGPU_WAIT_CS, &wc);
    if (rc != 0 || wc.out.status != 0) {
        fprintf(stderr, "drm_rt: WAIT_CS failed rc=%d errno=%d status=%llu\n",
                rc, errno, (unsigned long long)wc.out.status);
    }
    d->has_pending_fence = false;
}

/* ---------------- Public DRM Backend Entry Points ---------------- */

int drm_rt_init(hsa_ctx *ctx) {
    const char *drm_dev = getenv("Q4_DRM_DEVICE");
    if (!drm_dev || !drm_dev[0]) drm_dev = "/dev/dri/renderD128";
    int rfd = open(drm_dev, O_RDWR | O_CLOEXEC);
    if (rfd < 0) return -1;

    union drm_amdgpu_ctx c;
    memset(&c, 0, sizeof(c));
    c.in.op = AMDGPU_CTX_OP_ALLOC_CTX;
    if (ioctl(rfd, DRM_IOCTL_AMDGPU_CTX, &c) != 0) {
        close(rfd);
        return -1;
    }

    drm_rt_state *d = calloc(1, sizeof(drm_rt_state));
    if (!d) { close(rfd); return -1; }
    d->rfd    = rfd;
    d->ctx_id = c.out.alloc.ctx_id;
    d->ib_last_kid = -1;
    const char *env_l2 = getenv("Q4_DRM_L2_BARRIER");
    d->full_l2_barrier = (env_l2 && atoi(env_l2) > 0);

    /* Query live BIOS UMA VRAM headroom via standard AMDGPU_INFO_MEMORY ioctl */
    struct drm_amdgpu_memory_info mem_info;
    memset(&mem_info, 0, sizeof(mem_info));
    struct drm_amdgpu_info inf;
    memset(&inf, 0, sizeof(inf));
    inf.return_pointer = (uint64_t)(uintptr_t)&mem_info;
    inf.return_size    = sizeof(mem_info);
    inf.query          = AMDGPU_INFO_MEMORY;
    uint64_t vram_cap  = 0;
    if (ioctl(rfd, DRM_IOCTL_AMDGPU_INFO, &inf) == 0) {
        uint64_t usable = mem_info.vram.usable_heap_size;
        uint64_t used   = mem_info.vram.heap_usage;
        uint64_t free_v = (usable > used) ? (usable - used) : 0ULL;
        uint64_t reserve_mb = 512ULL; /* Always leave >= 512 MiB VRAM headroom for desktop compositor */
        const char *env_res = getenv("Q4_VRAM_RESERVE_MB");
        if (env_res && atoi(env_res) >= 128) reserve_mb = (uint64_t)atoi(env_res);
        uint64_t reserve = reserve_mb << 20;
        if (free_v > reserve) vram_cap = free_v - reserve;
        /* Optional explicit cap in MB via Q4_VRAM_CAP_MB */
        const char *env_cap = getenv("Q4_VRAM_CAP_MB");
        if (env_cap && atoi(env_cap) >= 0) {
            uint64_t cap_b = (uint64_t)atoi(env_cap) << 20;
            if (cap_b < vram_cap) vram_cap = cap_b;
        }
    }
    ctx->vram_cap = vram_cap;
    fprintf(stderr, "[drm-rt] GFX1150 DRM compute ready (VRAM usable=%.2f GiB, used=%.2f GiB -> cap=%.2f GiB, l2_bar=%d)\n",
            mem_info.vram.usable_heap_size / (1024.0*1024.0*1024.0),
            mem_info.vram.heap_usage / (1024.0*1024.0*1024.0),
            vram_cap / (1024.0*1024.0*1024.0), (int)d->full_l2_barrier);

    /* Allocate internal preamble, IB ring, kernarg ring, and user-space fence BOs (VM_ALWAYS_VALID) */
    uint64_t fl_ib = AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | AMDGPU_GEM_CREATE_CPU_GTT_USWC
                   | AMDGPU_GEM_CREATE_VM_ALWAYS_VALID | AMDGPU_GEM_CREATE_EXPLICIT_SYNC;
    uint32_t vm_ib = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_EXECUTABLE | AMDGPU_VM_MTYPE_UC;
    uint64_t fl_ka = AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED
                   | AMDGPU_GEM_CREATE_VM_ALWAYS_VALID | AMDGPU_GEM_CREATE_EXPLICIT_SYNC;
    uint32_t vm_ka = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE | AMDGPU_VM_PAGE_EXECUTABLE;

    if (bo_alloc_1to1(rfd, 0x10000, AMDGPU_GEM_DOMAIN_GTT, fl_ib, vm_ib, &d->bo_pre) != 0 ||
        bo_alloc_1to1(rfd, DRM_IB_BYTES, AMDGPU_GEM_DOMAIN_GTT, fl_ib, vm_ib, &d->bo_ib) != 0 ||
        bo_alloc_1to1(rfd, DRM_KARG_BYTES, AMDGPU_GEM_DOMAIN_GTT, fl_ka, vm_ka, &d->bo_karg) != 0 ||
        bo_alloc_1to1(rfd, 4096, AMDGPU_GEM_DOMAIN_GTT, fl_ka, vm_ka, &d->bo_fence) != 0) {
        bo_free_one(rfd, &d->bo_pre);
        bo_free_one(rfd, &d->bo_ib);
        bo_free_one(rfd, &d->bo_karg);
        bo_free_one(rfd, &d->bo_fence);
        free(d);
        close(rfd);
        return -1;
    }
    memcpy(d->bo_pre.cpu, k_gfx1150_preamble, sizeof(k_gfx1150_preamble));
    d->ib_ptr    = (uint32_t *)d->bo_ib.cpu;
    d->fence_ptr = (volatile uint64_t *)d->bo_fence.cpu;
    *d->fence_ptr = 0ULL;
    d->fence_seq  = 0ULL;

    if (getenv("DRM_GPU_TIMES") && bo_alloc_1to1(rfd, 8u * DRM_TS_SLOTS, AMDGPU_GEM_DOMAIN_GTT, fl_ka, vm_ka, &d->bo_ts) == 0) {
        d->ts_what = calloc(DRM_TS_SLOTS, sizeof(*d->ts_what));
        d->ts_sum  = calloc(DRM_TS_SUMS, sizeof(*d->ts_sum));
    }

    ctx->drm = d;
    ctx->need_sys_acq = true;
    return 0;
}

void drm_rt_shutdown(hsa_ctx *ctx) {
    drm_rt_state *d = (drm_rt_state *)ctx->drm;
    if (!d) return;
    wait_last_fence(d, 0ULL);
    for (int i = 0; i < d->n_bos; i++) bo_free_one(d->rfd, &d->bos[i]);
    bo_free_one(d->rfd, &d->bo_code);
    bo_free_one(d->rfd, &d->bo_ts);
    free(d->ts_what);
    free(d->ts_sum);
    bo_free_one(d->rfd, &d->bo_fence);
    bo_free_one(d->rfd, &d->bo_karg);
    bo_free_one(d->rfd, &d->bo_ib);
    bo_free_one(d->rfd, &d->bo_pre);

    union drm_amdgpu_ctx c;
    memset(&c, 0, sizeof(c));
    c.in.op = AMDGPU_CTX_OP_FREE_CTX;
    c.in.ctx_id = d->ctx_id;
    ioctl(d->rfd, DRM_IOCTL_AMDGPU_CTX, &c);
    close(d->rfd);
    free(d);
    memset(ctx, 0, sizeof(*ctx));
}

int drm_rt_load_hsaco(hsa_ctx *ctx, const char *path) {
    drm_rt_state *d = (drm_rt_state *)ctx->drm;
    FILE *f = fopen(path, "rb");
    if (!f) { perror("drm_rt_load_hsaco"); return -1; }
    fseek(f, 0, SEEK_END); size_t esz = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *elf = malloc(esz);
    if (!elf || fread(elf, 1, esz, f) != esz) { free(elf); fclose(f); return -1; }
    fclose(f);

    Elf64_Ehdr *eh = (Elf64_Ehdr *)elf;
    Elf64_Phdr *ph = (Elf64_Phdr *)(elf + eh->e_phoff);
    Elf64_Shdr *sh = (Elf64_Shdr *)(elf + eh->e_shoff);
    const char *shstr = (const char *)(elf + sh[eh->e_shstrndx].sh_offset);
    Elf64_Shdr *s_ro = NULL, *s_sym = NULL, *s_str = NULL;
    for (int i = 0; i < eh->e_shnum; i++) {
        const char *nm = shstr + sh[i].sh_name;
        if (strcmp(nm, ".rodata") == 0) s_ro = &sh[i];
        else if (sh[i].sh_type == SHT_SYMTAB) { s_sym = &sh[i]; s_str = &sh[sh[i].sh_link]; }
    }
    if (!s_ro || !s_sym || !s_str || eh->e_phnum == 0) {
        fprintf(stderr, "drm_rt: missing ELF sections/phdrs in %s\n", path);
        free(elf);
        return -1;
    }

    /* Load ALL PT_LOAD segments at exact relative virtual addresses so PC-relative .rodata
     * lookup tables (iq1s_grid, iq2xxs_grid, iq2s_grid, iq3s_grid, etc.) resolve identically */
    uint64_t min_va = UINT64_MAX, max_va = 0;
    for (int i = 0; i < eh->e_phnum; i++) {
        if (ph[i].p_type != PT_LOAD) continue;
        if (ph[i].p_vaddr < min_va) min_va = ph[i].p_vaddr;
        uint64_t end = ph[i].p_vaddr + ph[i].p_memsz;
        if (end > max_va) max_va = end;
    }
    min_va &= ~4095ULL;
    size_t img_sz = (size_t)(max_va - min_va);

    /* Upload full ELF image (.rodata + .text) into BIOS UMA VRAM (fallback GTT if VRAM full) */
    uint64_t fl_v = AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | AMDGPU_GEM_CREATE_VM_ALWAYS_VALID | AMDGPU_GEM_CREATE_EXPLICIT_SYNC;
    uint32_t vm_x = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_EXECUTABLE;
    if (bo_alloc_1to1(d->rfd, img_sz, AMDGPU_GEM_DOMAIN_VRAM, fl_v, vm_x, &d->bo_code) != 0) {
        if (bo_alloc_1to1(d->rfd, img_sz, AMDGPU_GEM_DOMAIN_GTT, fl_v, vm_x, &d->bo_code) != 0) {
            fprintf(stderr, "drm_rt: failed allocating code BO (%zu bytes)\n", img_sz);
            free(elf);
            return -1;
        }
    }
    memset(d->bo_code.cpu, 0, d->bo_code.size);
    for (int i = 0; i < eh->e_phnum; i++) {
        if (ph[i].p_type != PT_LOAD || ph[i].p_filesz == 0) continue;
        memcpy((uint8_t *)d->bo_code.cpu + (ph[i].p_vaddr - min_va),
               elf + ph[i].p_offset, (size_t)ph[i].p_filesz);
    }

    ctx->n_kernels = 0;
    Elf64_Sym *syms = (Elf64_Sym *)(elf + s_sym->sh_offset);
    const char *strs = (const char *)(elf + s_str->sh_offset);
    size_t n_syms = s_sym->sh_size / sizeof(Elf64_Sym);

    for (size_t i = 0; i < n_syms; i++) {
        const char *nm = strs + syms[i].st_name;
        size_t sl = strlen(nm);
        if (sl <= 3 || strcmp(nm + sl - 3, ".kd") != 0) continue;
        if (ctx->n_kernels >= HSA_MAX_KERNELS) break;

        uint64_t kd_va = syms[i].st_value;
        if (kd_va < s_ro->sh_addr || kd_va + 64u > s_ro->sh_addr + s_ro->sh_size) continue;
        const uint8_t *kd = elf + s_ro->sh_offset + (kd_va - s_ro->sh_addr);

        uint32_t gsz, psz, ksz, rsrc3, rsrc1, rsrc2;
        int64_t entry_off;
        memcpy(&gsz,       kd + 0,  4);
        memcpy(&psz,       kd + 4,  4);
        memcpy(&ksz,       kd + 8,  4);
        memcpy(&entry_off, kd + 16, 8);
        memcpy(&rsrc3,     kd + 44, 4);
        memcpy(&rsrc1,     kd + 48, 4);
        memcpy(&rsrc2,     kd + 52, 4);

        uint64_t entry_elf_va = (uint64_t)((int64_t)kd_va + entry_off);
        if (entry_elf_va < min_va || entry_elf_va >= max_va) continue;

        hsa_kernel_info *ki = &ctx->kernels[ctx->n_kernels++];
        memset(ki, 0, sizeof(*ki));
        size_t cl = sl - 3;
        if (cl >= sizeof(ki->name)) cl = sizeof(ki->name) - 1;
        memcpy(ki->name, nm, cl);
        ki->kobj    = d->bo_code.va + (entry_elf_va - min_va);
        ki->karg_sz = ksz;
        ki->grp_sz  = gsz;
        ki->prv_sz  = psz;
        ki->rsrc1   = rsrc1;
        ki->rsrc2   = rsrc2 & ~(0x1FFu << 15); /* LDS_SIZE populated dynamically on dispatch */
        ki->rsrc3   = rsrc3;
    }

    free(elf);
    return ctx->n_kernels;
}

void *drm_rt_alloc_device(hsa_ctx *ctx, size_t nbytes, bool prefer_vram) {
    drm_rt_state *d = (drm_rt_state *)ctx->drm;
    if (d->n_bos >= DRM_MAX_BOS) {
        fprintf(stderr, "drm_rt: exceeded DRM_MAX_BOS (%d)\n", DRM_MAX_BOS);
        return NULL;
    }
    if (nbytes == 0) nbytes = 4096;
    size_t sz = (nbytes + 4095ULL) & ~4095ULL;

    uint64_t fl = AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | AMDGPU_GEM_CREATE_VM_ALWAYS_VALID | AMDGPU_GEM_CREATE_EXPLICIT_SYNC;
    uint32_t vm = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE | AMDGPU_VM_PAGE_EXECUTABLE;

    drm_bo_t bo;
    if (prefer_vram && (ctx->vram_used + sz <= ctx->vram_cap)) {
        if (bo_alloc_1to1(d->rfd, sz, AMDGPU_GEM_DOMAIN_VRAM, fl, vm, &bo) == 0) {
            d->bos[d->n_bos++] = bo;
            ctx->vram_used += bo.size;
            return bo.cpu;
        }
    }
    if (bo_alloc_1to1(d->rfd, sz, AMDGPU_GEM_DOMAIN_GTT, fl, vm, &bo) == 0) {
        d->bos[d->n_bos++] = bo;
        ctx->sys_used += bo.size;
        return bo.cpu;
    }
    fprintf(stderr, "drm_rt: alloc_device(%zu, prefer_vram=%d) failed\n", nbytes, (int)prefer_vram);
    return NULL;
}

void *drm_rt_alloc_fine(hsa_ctx *ctx, size_t nbytes) {
    /* Cached GTT on Strix Point APU is hardware-coherent with GL2 WB+INV at sync */
    return drm_rt_alloc_device(ctx, nbytes, false);
}

void drm_rt_free(hsa_ctx *ctx, void *ptr) {
    drm_rt_state *d = (drm_rt_state *)ctx->drm;
    if (!d || !ptr) return;
    if (d->has_pending_fence) wait_last_fence(d, 0ULL);
    for (int i = 0; i < d->n_bos; i++) {
        if (d->bos[i].cpu == ptr) {
            if (d->bos[i].is_vram) {
                if (ctx->vram_used >= d->bos[i].size) ctx->vram_used -= d->bos[i].size;
            } else {
                if (ctx->sys_used >= d->bos[i].size) ctx->sys_used -= d->bos[i].size;
            }
            bo_free_one(d->rfd, &d->bos[i]);
            d->bos[i] = d->bos[--d->n_bos];
            return;
        }
    }
}

void drm_rt_flush(hsa_ctx *ctx) {
    drm_rt_state *d = (drm_rt_state *)ctx->drm;
    if (!d || d->ib_pos <= d->ib_start) return;
    uint32_t gcr = d->full_l2_barrier ? 0x0000C3B0u : 0x000003B0u;
    emit_cs_barrier(d->ib_ptr, &d->ib_pos, gcr);
    emit_nop_pad8(d->ib_ptr, &d->ib_pos);
    submit_ib_range(d, d->ib_start, d->ib_pos);
    d->ib_start    = d->ib_pos;
    d->ib_last_kid = -1; /* Next IB starts fresh after RADV preamble */
    d->ib_last_wgx = d->ib_last_wgy = d->ib_last_wgz = 0;
}

uint64_t drm_rt_flush_handle(hsa_ctx *ctx) {
    drm_rt_state *d = (drm_rt_state *)ctx->drm;
    if (!d || d->ib_pos <= d->ib_start) return 0ULL;
    drm_rt_flush(ctx);
    return d->has_pending_fence ? d->last_fence : 0ULL;
}

void drm_rt_wait_handle(hsa_ctx *ctx, uint64_t handle) {
    drm_rt_state *d = (drm_rt_state *)ctx->drm;
    if (!d || !handle) return;
    struct timespec tsn;
    clock_gettime(CLOCK_MONOTONIC, &tsn);
    uint64_t deadline = (uint64_t)tsn.tv_sec * 1000000000ULL + (uint64_t)tsn.tv_nsec + 30000000000ULL;
    union drm_amdgpu_wait_cs wc;
    memset(&wc, 0, sizeof(wc));
    wc.in.handle  = handle;
    wc.in.timeout = deadline;
    wc.in.ip_type = AMDGPU_HW_IP_COMPUTE;
    wc.in.ctx_id  = d->ctx_id;
    (void)ioctl(d->rfd, DRM_IOCTL_AMDGPU_WAIT_CS, &wc);
}

void drm_rt_sync(hsa_ctx *ctx) {
    drm_rt_state *d = (drm_rt_state *)ctx->drm;
    if (!d) return;
    uint64_t target_seq = 0ULL;
    if (d->ib_pos > d->ib_start) {
        /* System-scope drain + L2 WB+INV + WRITE_DATA fence so CPU immediately sees all GPU writes */
        emit_cs_barrier(d->ib_ptr, &d->ib_pos, 0x0000C3B1u);
        target_seq = ++d->fence_seq;
        emit_write_fence64(d->ib_ptr, &d->ib_pos, d->bo_fence.va, target_seq);
        emit_nop_pad8(d->ib_ptr, &d->ib_pos);
        submit_ib_range(d, d->ib_start, d->ib_pos);
    }
    wait_last_fence(d, target_seq);
    if (d->ts_n) collect_timestamps(d);
    /* The GPU may still read the padding after the fence, so a short submission must not be written over at once */
    if (d->ib_pos > DRM_IB_DWORDS / 16u) d->ib_pos = 0;
    d->ib_start    = d->ib_pos;
    d->karg_pos    = 0;
    d->ib_last_kid = -1;
    d->ib_last_wgx = d->ib_last_wgy = d->ib_last_wgz = 0;
    ctx->need_sys_acq = true;
}

void drm_rt_dispatch(hsa_ctx *ctx, int kid,
                     uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                     uint16_t wg_x,   uint16_t wg_y,   uint16_t wg_z,
                     uint32_t lds_bytes,
                     const void *args, size_t args_sz,
                     bool barrier)
{
    drm_rt_state *d = (drm_rt_state *)ctx->drm;
    const hsa_kernel_info *ki = &ctx->kernels[kid];

    /* Guard IB / kernarg ring overflow (rare — ring holds >8000 dispatches) */
    if (d->ib_pos + 96u >= DRM_IB_DWORDS || d->karg_pos + HSA_KARG_STRIDE > DRM_KARG_BYTES) {
        drm_rt_sync(ctx);
    }

    uint32_t *ib = d->ib_ptr;
    uint32_t *p  = &d->ib_pos;
    bool ts_first = d->ts_what && d->ib_pos == d->ib_start;

    /* 1. Optional barrier BEFORE dispatch */
    if (barrier || ctx->need_sys_acq) {
        if (ctx->need_sys_acq) {
            /* CPU just wrote GTT buffers -> invalidate L2/L1/L0 (ib0 preamble already does this at ib_start) */
            if (d->ib_pos > d->ib_start) emit_cs_barrier(ib, p, 0x0000C3B1u);
            ctx->need_sys_acq = false;
        } else if (d->ib_pos > d->ib_start) {
            /* GPU-to-GPU barrier: keep intermediate activations hot in L2 (0x03B0 = GL1/GLV/GLK/GLM) */
            uint32_t gcr = d->full_l2_barrier ? 0x0000C3B0u : 0x000003B0u;
            emit_cs_barrier(ib, p, gcr);
        }
    }

    if (ts_first) emit_timestamp(d, -1, 0, 0, 0);

    /* 2. Copy kernargs into ring slot (128-byte aligned) */
    uint8_t *ka_cpu = (uint8_t *)d->bo_karg.cpu + d->karg_pos;
    uint64_t ka_va  = d->bo_karg.va + d->karg_pos;
    d->karg_pos += HSA_KARG_STRIDE;
    if (args_sz > 0) memcpy(ka_cpu, args, args_sz);

    /* 3. Program shader state (skip redundant regs if same kernel & dims as previous dispatch) */
    uint32_t lds_tot = (lds_bytes > ki->grp_sz) ? lds_bytes : ki->grp_sz;
    bool fresh_ib = (d->ib_last_kid < 0);
    if (kid != d->ib_last_kid || lds_tot != d->ib_last_lds) {
        uint32_t pgm[2] = { (uint32_t)(ki->kobj >> 8), (uint32_t)(ki->kobj >> 40) };
        emit_sh_regs(ib, p, 0xB830u, pgm, 2);
        uint32_t r12[2] = { ki->rsrc1, ki->rsrc2 | (((lds_tot + 511u) >> 9) << 15) };
        emit_sh_regs(ib, p, 0xB848u, r12, 2);
        emit_sh_reg (ib, p, 0xB8A0u, ki->rsrc3);
        if (fresh_ib) emit_sh_reg(ib, p, 0xB854u, 0u);
        d->ib_last_kid = kid;
        d->ib_last_lds = lds_tot;
    }
    if (fresh_ib || wg_x != d->ib_last_wgx || wg_y != d->ib_last_wgy || wg_z != d->ib_last_wgz) {
        uint32_t nt[3] = { (uint32_t)wg_x, (uint32_t)wg_y, (uint32_t)wg_z };
        emit_sh_regs(ib, p, 0xB81Cu, nt, 3);
        d->ib_last_wgx = wg_x; d->ib_last_wgy = wg_y; d->ib_last_wgz = wg_z;
    }

    uint32_t ud[2] = { (uint32_t)(ka_va & 0xFFFFFFFFu), (uint32_t)(ka_va >> 32) };
    emit_sh_regs(ib, p, 0xB900u, ud, 2);

    /* 4. Launch Wave32 compute grid (DISPATCH_DIRECT takes workgroup counts) */
    uint32_t gx = (grid_x + (uint32_t)wg_x - 1u) / (uint32_t)wg_x;
    uint32_t gy = (grid_y + (uint32_t)wg_y - 1u) / (uint32_t)wg_y;
    uint32_t gz = (grid_z + (uint32_t)wg_z - 1u) / (uint32_t)wg_z;
    ib[(*p)++] = PKT3_CS(0x15, 4);
    ib[(*p)++] = gx;
    ib[(*p)++] = gy;
    ib[(*p)++] = gz;
    ib[(*p)++] = 0x0000a045u; /* Exact RADV GFX1150 Wave32 COMPUTE_DISPATCH_INITIATOR */

    if (d->ts_what) {
        uint32_t nk[2] = { 0u, 0u };
        if (strncmp(ki->name, "gemm_", 5) == 0 && args_sz >= 40u) memcpy(nk, (const uint8_t *)args + 32, 8);
        emit_timestamp(d, kid, gx, nk[0], nk[1]);
    }
}
