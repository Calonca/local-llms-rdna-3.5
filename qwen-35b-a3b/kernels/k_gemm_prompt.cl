/* Dense products for prompts: Y[B, N] = X[B, K] W[N, K]^T, 128 rows times 128 tokens per group
 *
 * gemm_q4f_wmma and gemm_q8f_wmma do the same with 64 x 64, so they read the weights and the inputs twice as
 * often, and they wait for the inputs of every step. Here the next step loads during the products. */

/* Where the scale of token t is: the 8 tokens that a lane needs together are neighbours */
#define XS_AT128(t) (((t) & ~15u) | (((t) & 1u) << 3) | (((t) & 15u) >> 1))

#define GEMM_NAME gemm_prompt_q4f
#define GEMM_BLK  blk_q4f
#define IS_Q4     1
#define IS_MIX    0
#include "k_gemm_prompt.inc"

#define GEMM_NAME gemm_prompt_q8f
#define GEMM_BLK  blk_q8f
#define IS_Q4     0
#define IS_MIX    0
#include "k_gemm_prompt.inc"

#define GEMM_NAME hc_up_prompt_q4f
#define GEMM_BLK  blk_q4f
#define IS_Q4     1
#define IS_MIX    1
#include "k_gemm_prompt.inc"

#define GEMM_NAME hc_up_prompt_q8f
#define GEMM_BLK  blk_q8f
#define IS_Q4     0
#define IS_MIX    1
#include "k_gemm_prompt.inc"
