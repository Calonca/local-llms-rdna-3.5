/* Entry point for the Qwen4-35B-A3B RDNA 3.5 (gfx1150) OpenCL kernel suite.
 * Compiled into a single HSACO code object so all kernels share common helpers
 * and constant IQ lookup tables without changing generated code or spill behavior. */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#include "k_common.cl"
#include "k_gemm_q4f.cl"
#include "k_gemm_q8f.cl"
#include "k_gemm_q3f_q2lm.cl"
#include "k_gdn.cl"
#include "k_attention.cl"
#include "k_attention_wmma.cl"
#include "k_gdn_wmma.cl"
#include "k_gemm_prompt.cl"
#include "k_moe_router.cl"
#include "k_moe_iq.cl"
#include "k_moe_wmma_indirect.cl"
#include "k_moe_prompt.cl"
#include "k_lm_head.cl"
#include "k_dflash2.cl"
