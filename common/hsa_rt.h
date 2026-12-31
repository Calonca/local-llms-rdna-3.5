#ifndef Q4F_HSA_RT_H
#define Q4F_HSA_RT_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#define HSA_MAX_KERNELS  256
#define HSA_QUEUE_SIZE   4096
#define HSA_KARG_STRIDE  128

typedef struct {
    char     name[64];
    uint64_t kobj;
    uint32_t karg_sz;
    uint32_t grp_sz;
    uint32_t prv_sz;
    uint32_t rsrc1;
    uint32_t rsrc2;
    uint32_t rsrc3;
} hsa_kernel_info;

typedef struct {
    void     *drm;            /* non-NULL when using bare-metal DRM PM4 compute backend */
    void     *dl;
    uint64_t  cpu_agent;
    uint64_t  gpu_agent;
    uint64_t  kernarg_pool;
    uint64_t  fine_pool;
    uint64_t  sys_coarse_pool;
    uint64_t  gpu_coarse_pool;
    void     *queue;          /* hsa_queue_t* */
    uint64_t  signal;         /* hsa_signal_t */
    uint8_t  *karg_ring;      /* HSA_QUEUE_SIZE * HSA_KARG_STRIDE */
    uint64_t  karg_pos;
    uint64_t  last_doorbell;
    bool      need_sys_acq;
    uint64_t  vram_used;
    uint64_t  vram_cap;       /* default ~5.0 GiB */
    uint64_t  sys_used;
    uint64_t  exec_handle;
    int       n_kernels;
    hsa_kernel_info kernels[HSA_MAX_KERNELS];
} hsa_ctx;

int   hsa_rt_init(hsa_ctx *ctx);
void  hsa_rt_shutdown(hsa_ctx *ctx);

int   hsa_rt_load_hsaco(hsa_ctx *ctx, const char *path);
int   hsa_rt_find_kernel(const hsa_ctx *ctx, const char *name);

/* Memory allocation:
 *   hsa_alloc_device: GPU-fast coarse memory (VRAM up to vram_cap, else SYS_RAM_COARSE @ 104.6 GB/s)
 *   hsa_alloc_fine:   coherent fine-grain system RAM (CPU+GPU zero-copy @ 101.5 GB/s)
 */
void *hsa_rt_alloc_device(hsa_ctx *ctx, size_t nbytes, bool prefer_vram);
void *hsa_rt_alloc_fine(hsa_ctx *ctx, size_t nbytes);
void  hsa_rt_free(hsa_ctx *ctx, void *ptr);

/* Lock an existing host pointer (e.g., mmap) for GPU access */
void *hsa_rt_lock_host(hsa_ctx *ctx, void *host_ptr, size_t nbytes);
void  hsa_rt_unlock_host(hsa_ctx *ctx, void *host_ptr);

/* Enqueue AQL kernel dispatch (does NOT block; rings doorbell every 64 packets for overlap) */
void  hsa_rt_dispatch(hsa_ctx *ctx, int kid,
                      uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                      uint16_t wg_x,   uint16_t wg_y,   uint16_t wg_z,
                      uint32_t lds_bytes,
                      const void *args, size_t args_sz,
                      bool barrier);

/* Ring doorbell for all queued packets without blocking */
void  hsa_rt_flush(hsa_ctx *ctx);
uint64_t hsa_rt_flush_handle(hsa_ctx *ctx);
void  hsa_rt_wait_handle(hsa_ctx *ctx, uint64_t handle);

/* Insert a barrier packet with SYSTEM release fence + signal, ring doorbell, and spin-wait */
void  hsa_rt_sync(hsa_ctx *ctx);

/* Bare-metal Linux DRM PM4 compute backend (implemented in drm_rt.c) */
int   drm_rt_init(hsa_ctx *ctx);
void  drm_rt_shutdown(hsa_ctx *ctx);
int   drm_rt_load_hsaco(hsa_ctx *ctx, const char *path);
void *drm_rt_alloc_device(hsa_ctx *ctx, size_t nbytes, bool prefer_vram);
void *drm_rt_alloc_fine(hsa_ctx *ctx, size_t nbytes);
void  drm_rt_free(hsa_ctx *ctx, void *ptr);
void  drm_rt_dispatch(hsa_ctx *ctx, int kid,
                      uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                      uint16_t wg_x,   uint16_t wg_y,   uint16_t wg_z,
                      uint32_t lds_bytes,
                      const void *args, size_t args_sz,
                      bool barrier);
void  drm_rt_flush(hsa_ctx *ctx);
uint64_t drm_rt_flush_handle(hsa_ctx *ctx);
void  drm_rt_wait_handle(hsa_ctx *ctx, uint64_t handle);
void  drm_rt_sync(hsa_ctx *ctx);
/* With DRM_GPU_TIMES=1: prints and clears the GPU time per kernel (title, kernel, groups, N, K, calls, ms) */
void  drm_rt_print_times(hsa_ctx *ctx, const char *title);

#endif /* Q4F_HSA_RT_H */
