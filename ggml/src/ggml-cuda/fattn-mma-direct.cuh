#pragma once

// K/V rows dequantized while the MMA kernel loads its tiles (GGML_CUDA_FATTN_MMA_DIRECT), included by fattn-mma-direct.cu only.
// The f16 values are the same as those of the conversion to an f16 copy of the rows.

#include "fattn-common.cuh"

#ifndef GGML_CUDA_FATTN_DIRECT_G
#define GGML_CUDA_FATTN_DIRECT_G 1 // rows per thread whose global loads are issued before any of them is dequantized (4: slower, 2026-12-27)
#endif

// the bytes of 8 values of a row
struct fattn_kv_raw_q5_1 { uint32_t q[2]; uint32_t qh; half2 dm; };
struct fattn_kv_raw_q8_0 { int8_t qs[8]; half d; };

static __device__ __forceinline__ void fattn_kv_load_raw(const block_q5_1 * GGML_CUDA_RESTRICT x, const int i0, fattn_kv_raw_q5_1 & r) {
    const int ib  = i0 /  QK5_1;
    const int iqs = i0 % (QK5_1/2);
    ggml_cuda_memcpy_1<8>(r.q, x[ib].qs + iqs);
    ggml_cuda_memcpy_1<4>(&r.qh, x[ib].qh);
    ggml_cuda_memcpy_1<4>(&r.dm, &x[ib].dm);
}

// float multiply-add, then rounded to f16
static __device__ __forceinline__ void fattn_kv_decode(const fattn_kv_raw_q5_1 & r, const int i0, half2 * GGML_CUDA_RESTRICT y) {
    const int idq   =  i0 % QK5_1; // a multiple of 8
    const int shift = idq / (QK5_1/2);
    const float2 dm = __half22float2(r.dm);
#pragma unroll
    for (int l = 0; l < 8; l += 2) {
        const uint32_t w = r.q[l/4] >> (8*(l%4) + 4*shift);
        float2 v;
        v.x = (( w       & 0x0F) | (((r.qh >> (idq + l + 0)) << 4) & 0x10));
        v.y = (((w >> 8) & 0x0F) | (((r.qh >> (idq + l + 1)) << 4) & 0x10));
        v.x = (v.x * dm.x) + dm.y;
        v.y = (v.y * dm.x) + dm.y;
        y[l/2] = make_half2(ggml_cuda_cast<half>(v.x), ggml_cuda_cast<half>(v.y));
    }
}

static __device__ __forceinline__ void fattn_kv_load_raw(const block_q8_0 * GGML_CUDA_RESTRICT x, const int i0, fattn_kv_raw_q8_0 & r) {
    const int ib  = i0 / QK8_0;
    const int iqs = i0 % QK8_0;
    ggml_cuda_memcpy_1<8, 2>(r.qs, x[ib].qs + iqs);
    r.d = x[ib].d;
}

// f16 multiply
static __device__ __forceinline__ void fattn_kv_decode(const fattn_kv_raw_q8_0 & r, const int i0, half2 * GGML_CUDA_RESTRICT y) {
    GGML_UNUSED(i0);
    const half2 d = __half2half2(r.d);
#pragma unroll
    for (int l = 0; l < 8; l += 2) {
        y[l/2] = d * make_half2(r.qs[l + 0], r.qs[l + 1]);
    }
}

// As flash_attn_load_tile_dequant, for the multi-stage MMA kernel: the tile can be swizzled, the load is synchronous.
template <int warp_size, int nwarps, int I, int J, int stride_tile, bool oob_check, bool KV_indirection, bool use_swizzle,
          typename T_src, typename T_raw>
struct flash_attn_load_tile_dequant_h8 {
    static __device__ __forceinline__ void load(
            const T_src * const __restrict__ KV, half2 * const __restrict__ tile_KV, const int D2, const int stride_KV,
            const int k_VKQ_0, const int i_sup, const int32_t * const __restrict__ indices) {
        constexpr int cpy_nb = 16;
        constexpr int cpy_ne = cpy_nb / 4; // half2 per copy
        constexpr int cpy_nv = 2*cpy_ne;   // values per copy
        constexpr int G      = GGML_CUDA_FATTN_DIRECT_G;

        static_assert(J % 8 == 0, "bad J");
        GGML_UNUSED(indices);

        // K/V data is loaded with decreasing granularity for D for better memory bandwidth.
        const int chunks_per_row = 2*D2 / cpy_nv;

        auto load_step = [&] __device__ (const int n) {
            const int stride_k = warp_size >> n;
            if (stride_k == 0) {
                return;
            }

            const int k0_start = stride_k == warp_size ? 0 : chunks_per_row - chunks_per_row % (2*stride_k);
            const int k0_stop  =                             chunks_per_row - chunks_per_row % (1*stride_k);
            const int stride_i = warp_size / stride_k;

            if (k0_start == k0_stop) {
                return;
            }

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += G*nwarps*stride_i) {
#pragma unroll
                for (int k0 = k0_start; k0 < k0_stop; k0 += stride_k) {
                    const int k = k0 + (stride_k == warp_size ? threadIdx.x : threadIdx.x % stride_k);

                    T_raw raw[G];
#pragma unroll
                    for (int g = 0; g < G; ++g) {
                        const int i = i0 + g*nwarps*stride_i + threadIdx.y*stride_i + (stride_k == warp_size ? 0 : threadIdx.x / stride_k);
                        // false at compile time unless the last group of rows is incomplete
                        const bool tail = i0 + (g + 1)*nwarps*stride_i > I;
                        if ((!tail || i < I) && (!oob_check || i < i_sup)) {
                            int64_t i_KV = k_VKQ_0 + i;
                            if constexpr (KV_indirection) {
                                if (indices) {
                                    i_KV = max(indices[k_VKQ_0 + i], 0);
                                }
                            }
                            fattn_kv_load_raw(KV + i_KV*stride_KV, k*cpy_nv, raw[g]);
                        }
                    }

#pragma unroll
                    for (int g = 0; g < G; ++g) {
                        const int i = i0 + g*nwarps*stride_i + threadIdx.y*stride_i + (stride_k == warp_size ? 0 : threadIdx.x / stride_k);
                        const bool tail = i0 + (g + 1)*nwarps*stride_i > I;
                        if (!tail || i < I) {
                            __align__(16) half2 tmp[cpy_ne] = {};
                            if (!oob_check || i < i_sup) {
                                fattn_kv_decode(raw[g], k*cpy_nv, tmp);
                            }

                            half2 * dst;
                            if constexpr (use_swizzle) {
                                dst = ggml_cuda_mma::swizzle<stride_tile>(tile_KV, i*stride_tile + k*cpy_ne, i);
                            } else {
                                dst = tile_KV + i*stride_tile + k*cpy_ne;
                            }
                            ggml_cuda_memcpy_1<cpy_nb>(dst, tmp);
                        }
                    }
                }
            }
        };
        ggml_cuda_unroll<7>{}(load_step);
    }
};

template <int warp_size, int nwarps, int I, int J, int stride_tile, bool use_cp_async, bool oob_check, bool KV_indirection, bool use_swizzle>
struct flash_attn_load_tile_impl<warp_size, nwarps, I, J, stride_tile, use_cp_async, oob_check, false, KV_indirection, use_swizzle, block_q5_1, half2> :
    flash_attn_load_tile_dequant_h8<warp_size, nwarps, I, J, stride_tile, oob_check, KV_indirection, use_swizzle, block_q5_1, fattn_kv_raw_q5_1> {};

template <int warp_size, int nwarps, int I, int J, int stride_tile, bool oob_check, bool KV_indirection, bool use_swizzle>
struct flash_attn_load_tile_impl<warp_size, nwarps, I, J, stride_tile, true, oob_check, false, KV_indirection, use_swizzle, block_q8_0, half2> :
    flash_attn_load_tile_dequant_h8<warp_size, nwarps, I, J, stride_tile, oob_check, KV_indirection, use_swizzle, block_q8_0, fattn_kv_raw_q8_0> {};
