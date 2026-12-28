// MMA kernel instances that dequantize q5_1/q8_0 K/V rows while loading them (GGML_CUDA_FATTN_MMA_DIRECT), see fattn.cu.
// Not part of the GGML_CUDA_FA_QUANTS combinations: the kernel choice per K/V type stays as it is.

#include "fattn-mma-f16.cuh"
#include "fattn-mma-direct.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
DECL_FATTN_MMA_F16_CASE(128, 128, 1, 8, GGML_TYPE_Q5_1, GGML_TYPE_Q5_1);
DECL_FATTN_MMA_F16_CASE(128, 128, 2, 8, GGML_TYPE_Q5_1, GGML_TYPE_Q5_1);
DECL_FATTN_MMA_F16_CASE(128, 128, 4, 8, GGML_TYPE_Q5_1, GGML_TYPE_Q5_1);
DECL_FATTN_MMA_F16_CASE(128, 128, 8, 8, GGML_TYPE_Q5_1, GGML_TYPE_Q5_1);

DECL_FATTN_MMA_F16_CASE(128, 128, 1, 8, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
DECL_FATTN_MMA_F16_CASE(128, 128, 2, 8, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
DECL_FATTN_MMA_F16_CASE(128, 128, 4, 8, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
DECL_FATTN_MMA_F16_CASE(128, 128, 8, 8, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
