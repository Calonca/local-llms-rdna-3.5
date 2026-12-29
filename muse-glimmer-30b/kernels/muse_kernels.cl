/* All Muse Glimmer kernels, compiled as one file */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#include "common.cl"
#include "norms.cl"
#include "gemv_decode.cl"
#include "more_types.cl"
#include "gemm_wmma128.cl"
#include "gemm_wmma256.cl"
#include "ffn_wmma256.cl"
#include "q4k_few.cl"
#include "attention.cl"
#include "attention_few.cl"
#include "attention_wmma.cl"
#include "check.cl"
#include "lm_head.cl"
#include "drafter.cl"
