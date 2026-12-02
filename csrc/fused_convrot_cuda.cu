// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 comfyui-h3-seamkit contributors
//
// SM89 high-throughput fused ConvRot-256 + row-wise INT8 quantization kernels.
//
// Exports two ctypes-friendly C entry points (no PyTorch C++ ABI coupling):
//
// 1. `h3_rms_adaln_gather_convrot256_int8`
//    Single-pass fused:
//        Gather(x[gather_rows[r]]) -> RMSNorm(eps) -> AdaLN(1 + eff_scale[mod_row], shift[mod_row])
//        -> ConvRot-256 (H_256 = H_4^{x4} / 16) -> row-wise symmetric INT8 quantize
//    Eliminates intermediate `[M, K]` BF16 HBM roundtrips (norm1 -> qkv_proj, norm2 -> fc1)
//    and fuses Track A2 phase-phi Morton gathering directly into `norm1` quantization.
//
// 2. `h3_gather_convrot256_int8`
//    Single-pass fused:
//        Gather(x[gather_rows[r]]) -> ConvRot-256 (H_256 = H_4^{x4} / 16) -> row-wise INT8 quantize
//    Fuses Track A2 inverse Morton permutation directly into streaming `out_proj` quantization,
//    eliminating `_permute_nhd_span_inplace` on phases 1, 2, 3.
//
// Architecture (tuned for SM89 Ada Lovelace, >=180 GB/s effective bandwidth):
// - 1 CTA per output row; adaptive warp count (2/4/8/16 warps = 64..512 threads).
// - Vectorized 128-bit (`uint4`, 8x BF16) coalesced loads and 64-bit (`uint2`, 8x INT8) stores.
// - Each warp owns one or more 256-element ConvRot groups (8 floats per lane) and executes all
//   4 radix-4 Hadamard stages (`stride = 1, 4, 16, 64`) ENTIRELY in registers + `__shfl_xor_sync`
//   with zero shared-memory traffic, zero bank conflicts, zero divergent branches, and zero
//   CTA barriers during the transform.
// - For K <= 8192 (covering H3 hidden=5376 and all out_proj widths 512..7168), the entire row
//   lives in registers across the 1-2 CTA reductions (0 bytes dynamic SMEM, max SM occupancy).
// - For 8192 < K <= max_k (up to 16384+ on SM89 opt-in SMEM), spills only the row buffer into
//   dynamic shared memory while keeping the exact same warp-shuffle ConvRot-256 engine.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

#ifdef _WIN32
#define H3_FUSED_CR_EXPORT extern "C" __declspec(dllexport)
#else
#define H3_FUSED_CR_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

// ---------------------------------------------------------------------------
// Vectorized BF16 load / INT8 pack-store helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ void load_bf16x8(const __nv_bfloat16* __restrict__ ptr, float out[8]) {
    const uint4 raw = *reinterpret_cast<const uint4*>(ptr);
    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(pairs[i]);
        out[2 * i]     = f.x;
        out[2 * i + 1] = f.y;
    }
}

__device__ __forceinline__ void apply_rms_adaln_bf16x8(
    float r[8],
    const __nv_bfloat16* __restrict__ sc_ptr,
    const __nv_bfloat16* __restrict__ sh_ptr,
    float inv_rms
) {
    const uint4 raw_sc = *reinterpret_cast<const uint4*>(sc_ptr);
    const uint4 raw_sh = *reinterpret_cast<const uint4*>(sh_ptr);
    const __nv_bfloat162* sc_p = reinterpret_cast<const __nv_bfloat162*>(&raw_sc);
    const __nv_bfloat162* sh_p = reinterpret_cast<const __nv_bfloat162*>(&raw_sh);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 sf = __bfloat1622float2(sc_p[i]);
        const float2 hf = __bfloat1622float2(sh_p[i]);
        r[2 * i]     = fmaf(r[2 * i] * inv_rms, 1.0f + sf.x, hf.x);
        r[2 * i + 1] = fmaf(r[2 * i + 1] * inv_rms, 1.0f + sf.y, hf.y);
    }
}

__device__ __forceinline__ uint32_t pack_i8x4(
    float a, float b, float c, float d, float inv_scale
) {
    float xa = fminf(127.0f, fmaxf(-127.0f, rintf(a * inv_scale)));
    float xb = fminf(127.0f, fmaxf(-127.0f, rintf(b * inv_scale)));
    float xc = fminf(127.0f, fmaxf(-127.0f, rintf(c * inv_scale)));
    float xd = fminf(127.0f, fmaxf(-127.0f, rintf(d * inv_scale)));
    const uint32_t ba = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(xa))));
    const uint32_t bb = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(xb))));
    const uint32_t bc = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(xc))));
    const uint32_t bd = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(xd))));
    return ba | (bb << 8) | (bc << 16) | (bd << 24);
}

__device__ __forceinline__ void store_i8x8(
    int8_t* __restrict__ ptr, const float in[8], float inv_scale
) {
    uint2 packed;
    packed.x = pack_i8x4(in[0], in[1], in[2], in[3], inv_scale);
    packed.y = pack_i8x4(in[4], in[5], in[6], in[7], inv_scale);
    *reinterpret_cast<uint2*>(ptr) = packed;
}

// ---------------------------------------------------------------------------
// Zero-SMEM, branch-free, warp-local ConvRot-256 (`H_256 = H_4^{x4} / 16`)
//
// Each lane `l in [0..31]` holds 8 contiguous elements `idx = 8*l + {0..7}`:
//   - Stage 0 (stride = 1):  register-local H_4 on (0,1,2,3) and (4,5,6,7)
//   - Stage 1 (stride = 4):  1-shuffle/elem H_4 across (r[j], r[j+4]) x (lane ^ 1)
//   - Stage 2 (stride = 16): 3-shuffle/elem H_4 across lane bits (1, 2) -> masks (2, 4)
//   - Stage 3 (stride = 64): 3-shuffle/elem H_4 across lane bits (3, 4) -> masks (8, 16) + * 1/16
// ---------------------------------------------------------------------------

__device__ __forceinline__ void h4_reg(float& a, float& b, float& c, float& d) {
    const float s = a + b + c + d;
    const float na = s - 2.0f * d;
    const float nb = s - 2.0f * c;
    const float nc = s - 2.0f * b;
    const float nd = s - 2.0f * a;
    a = na;
    b = nb;
    c = nc;
    d = nd;
}

__device__ __forceinline__ float h4_shfl(float x, int m0, int m1) {
    const float x_opp = __shfl_xor_sync(0xffffffffu, x, m0 | m1);
    float s = x + __shfl_xor_sync(0xffffffffu, x, m0);
    s += __shfl_xor_sync(0xffffffffu, s, m1);
    return s - 2.0f * x_opp;
}

__device__ __forceinline__ float convrot256_warp(float r[8]) {
    // Stage 0: stride = 1 (in-register)
    h4_reg(r[0], r[1], r[2], r[3]);
    h4_reg(r[4], r[5], r[6], r[7]);

    // Stage 1: stride = 4 (branch-free across lane ^ 1)
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float p0 = r[j];
        const float p1 = r[j + 4];
        const float o0 = __shfl_xor_sync(0xffffffffu, p0, 1);
        const float o1 = __shfl_xor_sync(0xffffffffu, p1, 1);
        const float s = p0 + p1 + o0 + o1;
        r[j]     = s - 2.0f * o1;
        r[j + 4] = s - 2.0f * o0;
    }

    // Stage 2: stride = 16 (lane bits 1, 2 -> XOR masks 2, 4)
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        r[j] = h4_shfl(r[j], 2, 4);
    }

    // Stage 3: stride = 64 (lane bits 3, 4 -> XOR masks 8, 16) + 1/16 normalization
    float local_amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float v = h4_shfl(r[j], 8, 16) * 0.0625f;
        r[j] = v;
        local_amax = fmaxf(local_amax, fabsf(v));
    }
    return local_amax;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

// ---------------------------------------------------------------------------
// Kernel 1A: Register-resident RMSNorm + AdaLN + Gather + ConvRot-256 + INT8
// Handles up to `kMaxGroupsPerWarp * kWarps * 256` (e.g. K <= 8192 with 16 warps, 2 groups/warp).
// Uses ONLY `kWarps * 4` bytes of static SMEM and 2 `__syncthreads()`.
// ---------------------------------------------------------------------------

template <int kWarps, int kMaxGroupsPerWarp>
__global__ void __launch_bounds__(kWarps * 32)
rms_adaln_gather_convrot256_int8_reg_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ eff_scale,
    const __nv_bfloat16* __restrict__ shift,
    const int32_t* __restrict__ mod_row_idx,
    int uniform_mod_row,
    const int64_t* __restrict__ gather_rows,
    int8_t* __restrict__ xq,
    float* __restrict__ sx,
    int M_out,
    int K,
    float eps
) {
    const int row = blockIdx.x;
    if (row >= M_out) return;

    __shared__ float red[kWarps];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int groups = K >> 8;

    const int64_t src_row = (gather_rows != nullptr) ? gather_rows[row] : static_cast<int64_t>(row);
    const int mod_row = (mod_row_idx != nullptr) ? static_cast<int>(mod_row_idx[row]) : uniform_mod_row;

    const __nv_bfloat16* x_row  = x + src_row * static_cast<int64_t>(K);
    const __nv_bfloat16* sc_row = eff_scale + static_cast<int64_t>(mod_row) * K;
    const __nv_bfloat16* sh_row = shift + static_cast<int64_t>(mod_row) * K;
    int8_t* dst_row = xq + static_cast<int64_t>(row) * K;

    float reg_x[kMaxGroupsPerWarp][8];
    float sum_sq = 0.0f;

    // Pass 1: single coalesced HBM read of x into registers + RMS sum-of-squares
    #pragma unroll
    for (int iter = 0; iter < kMaxGroupsPerWarp; ++iter) {
        const int g = wid + iter * kWarps;
        if (g < groups) {
            const int col = (g << 8) + (lane << 3);
            load_bf16x8(x_row + col, reg_x[iter]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                sum_sq = fmaf(reg_x[iter][j], reg_x[iter][j], sum_sq);
            }
        }
    }

    const float w_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) red[wid] = w_sq;
    __syncthreads();

    float total_sq = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        total_sq += red[w];
    }
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(K) + eps);

    // Pass 2: AdaLN + zero-SMEM register-shuffle ConvRot-256 + row amax
    float local_amax = 0.0f;
    #pragma unroll
    for (int iter = 0; iter < kMaxGroupsPerWarp; ++iter) {
        const int g = wid + iter * kWarps;
        if (g < groups) {
            const int col = (g << 8) + (lane << 3);
            apply_rms_adaln_bf16x8(reg_x[iter], sc_row + col, sh_row + col, inv_rms);
            local_amax = fmaxf(local_amax, convrot256_warp(reg_x[iter]));
        }
    }

    const float w_amax = warp_reduce_max(local_amax);
    if (lane == 0) red[wid] = w_amax;
    __syncthreads();

    float row_amax = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        row_amax = fmaxf(row_amax, red[w]);
    }
    const float scale = fmaxf(row_amax / 127.0f, 1e-8f);
    if (tid == 0) sx[row] = scale;
    const float inv_scale = 1.0f / scale;

    // Pass 3: quantize from registers + coalesced 64-bit INT8 store
    #pragma unroll
    for (int iter = 0; iter < kMaxGroupsPerWarp; ++iter) {
        const int g = wid + iter * kWarps;
        if (g < groups) {
            const int col = (g << 8) + (lane << 3);
            store_i8x8(dst_row + col, reg_x[iter], inv_scale);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 1B: Dynamic-SMEM fallback for large K (8192 < K <= max_k, e.g. 16384)
// ---------------------------------------------------------------------------

template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32)
rms_adaln_gather_convrot256_int8_smem_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ eff_scale,
    const __nv_bfloat16* __restrict__ shift,
    const int32_t* __restrict__ mod_row_idx,
    int uniform_mod_row,
    const int64_t* __restrict__ gather_rows,
    int8_t* __restrict__ xq,
    float* __restrict__ sx,
    int M_out,
    int K,
    float eps
) {
    extern __shared__ float smem[];  // [K] float buffer + [kWarps] reduction scratch
    float* red = smem + K;

    const int row = blockIdx.x;
    if (row >= M_out) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int groups = K >> 8;

    const int64_t src_row = (gather_rows != nullptr) ? gather_rows[row] : static_cast<int64_t>(row);
    const int mod_row = (mod_row_idx != nullptr) ? static_cast<int>(mod_row_idx[row]) : uniform_mod_row;

    const __nv_bfloat16* x_row  = x + src_row * static_cast<int64_t>(K);
    const __nv_bfloat16* sc_row = eff_scale + static_cast<int64_t>(mod_row) * K;
    const __nv_bfloat16* sh_row = shift + static_cast<int64_t>(mod_row) * K;
    int8_t* dst_row = xq + static_cast<int64_t>(row) * K;

    float sum_sq = 0.0f;
    for (int g = wid; g < groups; g += kWarps) {
        const int col = (g << 8) + (lane << 3);
        float xv[8];
        load_bf16x8(x_row + col, xv);
        *reinterpret_cast<float4*>(smem + col)     = make_float4(xv[0], xv[1], xv[2], xv[3]);
        *reinterpret_cast<float4*>(smem + col + 4) = make_float4(xv[4], xv[5], xv[6], xv[7]);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sum_sq = fmaf(xv[j], xv[j], sum_sq);
        }
    }

    const float w_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) red[wid] = w_sq;
    __syncthreads();

    float total_sq = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        total_sq += red[w];
    }
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(K) + eps);

    float local_amax = 0.0f;
    for (int g = wid; g < groups; g += kWarps) {
        const int col = (g << 8) + (lane << 3);
        const float4 f0 = *reinterpret_cast<const float4*>(smem + col);
        const float4 f1 = *reinterpret_cast<const float4*>(smem + col + 4);
        float r[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
        apply_rms_adaln_bf16x8(r, sc_row + col, sh_row + col, inv_rms);
        local_amax = fmaxf(local_amax, convrot256_warp(r));
        *reinterpret_cast<float4*>(smem + col)     = make_float4(r[0], r[1], r[2], r[3]);
        *reinterpret_cast<float4*>(smem + col + 4) = make_float4(r[4], r[5], r[6], r[7]);
    }

    const float w_amax = warp_reduce_max(local_amax);
    if (lane == 0) red[wid] = w_amax;
    __syncthreads();

    float row_amax = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        row_amax = fmaxf(row_amax, red[w]);
    }
    const float scale = fmaxf(row_amax / 127.0f, 1e-8f);
    if (tid == 0) sx[row] = scale;
    const float inv_scale = 1.0f / scale;

    for (int g = wid; g < groups; g += kWarps) {
        const int col = (g << 8) + (lane << 3);
        const float4 f0 = *reinterpret_cast<const float4*>(smem + col);
        const float4 f1 = *reinterpret_cast<const float4*>(smem + col + 4);
        const float r[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
        store_i8x8(dst_row + col, r, inv_scale);
    }
}

// ---------------------------------------------------------------------------
// Kernel 2A: Register-resident Gather + ConvRot-256 + INT8 (1 __syncthreads())
// ---------------------------------------------------------------------------

template <int kWarps, int kMaxGroupsPerWarp>
__global__ void __launch_bounds__(kWarps * 32)
gather_convrot256_int8_reg_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int64_t* __restrict__ gather_rows,
    int8_t* __restrict__ xq,
    float* __restrict__ sx,
    int M_out,
    int K
) {
    const int row = blockIdx.x;
    if (row >= M_out) return;

    __shared__ float red[kWarps];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int groups = K >> 8;

    const int64_t src_row = (gather_rows != nullptr) ? gather_rows[row] : static_cast<int64_t>(row);
    const __nv_bfloat16* x_row = x + src_row * static_cast<int64_t>(K);
    int8_t* dst_row = xq + static_cast<int64_t>(row) * K;

    float reg_x[kMaxGroupsPerWarp][8];
    float local_amax = 0.0f;

    #pragma unroll
    for (int iter = 0; iter < kMaxGroupsPerWarp; ++iter) {
        const int g = wid + iter * kWarps;
        if (g < groups) {
            const int col = (g << 8) + (lane << 3);
            load_bf16x8(x_row + col, reg_x[iter]);
            local_amax = fmaxf(local_amax, convrot256_warp(reg_x[iter]));
        }
    }

    const float w_amax = warp_reduce_max(local_amax);
    if (lane == 0) red[wid] = w_amax;
    __syncthreads();

    float row_amax = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        row_amax = fmaxf(row_amax, red[w]);
    }
    const float scale = fmaxf(row_amax / 127.0f, 1e-8f);
    if (tid == 0) sx[row] = scale;
    const float inv_scale = 1.0f / scale;

    #pragma unroll
    for (int iter = 0; iter < kMaxGroupsPerWarp; ++iter) {
        const int g = wid + iter * kWarps;
        if (g < groups) {
            const int col = (g << 8) + (lane << 3);
            store_i8x8(dst_row + col, reg_x[iter], inv_scale);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2B: Dynamic-SMEM fallback for large K (8192 < K <= max_k)
// ---------------------------------------------------------------------------

template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32)
gather_convrot256_int8_smem_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int64_t* __restrict__ gather_rows,
    int8_t* __restrict__ xq,
    float* __restrict__ sx,
    int M_out,
    int K
) {
    extern __shared__ float smem[];  // [K] float buffer + [kWarps] reduction scratch
    float* red = smem + K;

    const int row = blockIdx.x;
    if (row >= M_out) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int groups = K >> 8;

    const int64_t src_row = (gather_rows != nullptr) ? gather_rows[row] : static_cast<int64_t>(row);
    const __nv_bfloat16* x_row = x + src_row * static_cast<int64_t>(K);
    int8_t* dst_row = xq + static_cast<int64_t>(row) * K;

    float local_amax = 0.0f;
    for (int g = wid; g < groups; g += kWarps) {
        const int col = (g << 8) + (lane << 3);
        float r[8];
        load_bf16x8(x_row + col, r);
        local_amax = fmaxf(local_amax, convrot256_warp(r));
        *reinterpret_cast<float4*>(smem + col)     = make_float4(r[0], r[1], r[2], r[3]);
        *reinterpret_cast<float4*>(smem + col + 4) = make_float4(r[4], r[5], r[6], r[7]);
    }

    const float w_amax = warp_reduce_max(local_amax);
    if (lane == 0) red[wid] = w_amax;
    __syncthreads();

    float row_amax = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        row_amax = fmaxf(row_amax, red[w]);
    }
    const float scale = fmaxf(row_amax / 127.0f, 1e-8f);
    if (tid == 0) sx[row] = scale;
    const float inv_scale = 1.0f / scale;

    for (int g = wid; g < groups; g += kWarps) {
        const int col = (g << 8) + (lane << 3);
        const float4 f0 = *reinterpret_cast<const float4*>(smem + col);
        const float4 f1 = *reinterpret_cast<const float4*>(smem + col + 4);
        const float r[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
        store_i8x8(dst_row + col, r, inv_scale);
    }
}

int query_max_smem() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return 0;
    return static_cast<int>(prop.sharedMemPerBlockOptin);
}

int ensure_smem_attr(const void* fn, int needed_bytes) {
    const int optin = query_max_smem();
    if (optin <= 0 || needed_bytes > optin) return -2;
    if (needed_bytes > 48 * 1024) {
        const cudaError_t rc = cudaFuncSetAttribute(
            fn, cudaFuncAttributeMaxDynamicSharedMemorySize, needed_bytes
        );
        if (rc != cudaSuccess) {
            cudaGetLastError();
            return -2;
        }
    }
    return 0;
}

}  // namespace

H3_FUSED_CR_EXPORT int h3_fused_convrot256_max_k(void) {
    const int optin = query_max_smem();
    if (optin <= 0) return 8192;  // register path always works up to 8192
    const int smem_k = ((optin - 16 * static_cast<int>(sizeof(float))) / static_cast<int>(sizeof(float))) & ~255;
    return (smem_k > 8192) ? smem_k : 8192;
}

H3_FUSED_CR_EXPORT int h3_rms_adaln_gather_convrot256_int8(
    const void* x,
    const void* eff_scale,
    const void* shift,
    const void* mod_row_idx,
    int uniform_mod_row,
    const void* gather_rows,
    void* xq,
    void* sx,
    int M_out,
    int K,
    float eps,
    void* stream
) {
    if (x == nullptr || eff_scale == nullptr || shift == nullptr || xq == nullptr || sx == nullptr) {
        return -1;
    }
    if (M_out == 0) return 0;
    if (M_out < 0 || K <= 0 || (K & 255) != 0) return -1;
    if ((reinterpret_cast<uintptr_t>(x) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(eff_scale) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(shift) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(xq) & 7u) != 0) {
        return -3;
    }

    const auto* x_p  = reinterpret_cast<const __nv_bfloat16*>(x);
    const auto* sc_p = reinterpret_cast<const __nv_bfloat16*>(eff_scale);
    const auto* sh_p = reinterpret_cast<const __nv_bfloat16*>(shift);
    const auto* mr_p = reinterpret_cast<const int32_t*>(mod_row_idx);
    const auto* gr_p = reinterpret_cast<const int64_t*>(gather_rows);
    auto* xq_p = reinterpret_cast<int8_t*>(xq);
    auto* sx_p = reinterpret_cast<float*>(sx);
    const cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);

    const int groups = K >> 8;
    if (groups <= 2) {
        rms_adaln_gather_convrot256_int8_reg_kernel<2, 1><<<M_out, 64, 0, cs>>>(
            x_p, sc_p, sh_p, mr_p, uniform_mod_row, gr_p, xq_p, sx_p, M_out, K, eps);
    } else if (groups <= 4) {
        rms_adaln_gather_convrot256_int8_reg_kernel<4, 1><<<M_out, 128, 0, cs>>>(
            x_p, sc_p, sh_p, mr_p, uniform_mod_row, gr_p, xq_p, sx_p, M_out, K, eps);
    } else if (groups <= 8) {
        rms_adaln_gather_convrot256_int8_reg_kernel<8, 1><<<M_out, 256, 0, cs>>>(
            x_p, sc_p, sh_p, mr_p, uniform_mod_row, gr_p, xq_p, sx_p, M_out, K, eps);
    } else if (groups <= 16) {
        rms_adaln_gather_convrot256_int8_reg_kernel<16, 1><<<M_out, 512, 0, cs>>>(
            x_p, sc_p, sh_p, mr_p, uniform_mod_row, gr_p, xq_p, sx_p, M_out, K, eps);
    } else if (groups <= 32) {
        rms_adaln_gather_convrot256_int8_reg_kernel<16, 2><<<M_out, 512, 0, cs>>>(
            x_p, sc_p, sh_p, mr_p, uniform_mod_row, gr_p, xq_p, sx_p, M_out, K, eps);
    } else {
        const size_t smem = static_cast<size_t>(K + 16) * sizeof(float);
        const int ok = ensure_smem_attr(
            reinterpret_cast<const void*>(&rms_adaln_gather_convrot256_int8_smem_kernel<16>),
            static_cast<int>(smem)
        );
        if (ok != 0) return ok;
        rms_adaln_gather_convrot256_int8_smem_kernel<16><<<M_out, 512, smem, cs>>>(
            x_p, sc_p, sh_p, mr_p, uniform_mod_row, gr_p, xq_p, sx_p, M_out, K, eps);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -4;
}

H3_FUSED_CR_EXPORT int h3_gather_convrot256_int8(
    const void* x,
    const void* gather_rows,
    void* xq,
    void* sx,
    int M_out,
    int K,
    void* stream
) {
    if (x == nullptr || xq == nullptr || sx == nullptr) return -1;
    if (M_out == 0) return 0;
    if (M_out < 0 || K <= 0 || (K & 255) != 0) return -1;
    if ((reinterpret_cast<uintptr_t>(x) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(xq) & 7u) != 0) {
        return -3;
    }

    const auto* x_p  = reinterpret_cast<const __nv_bfloat16*>(x);
    const auto* gr_p = reinterpret_cast<const int64_t*>(gather_rows);
    auto* xq_p = reinterpret_cast<int8_t*>(xq);
    auto* sx_p = reinterpret_cast<float*>(sx);
    const cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);

    const int groups = K >> 8;
    if (groups <= 2) {
        gather_convrot256_int8_reg_kernel<2, 1><<<M_out, 64, 0, cs>>>(
            x_p, gr_p, xq_p, sx_p, M_out, K);
    } else if (groups <= 4) {
        gather_convrot256_int8_reg_kernel<4, 1><<<M_out, 128, 0, cs>>>(
            x_p, gr_p, xq_p, sx_p, M_out, K);
    } else if (groups <= 8) {
        gather_convrot256_int8_reg_kernel<8, 1><<<M_out, 256, 0, cs>>>(
            x_p, gr_p, xq_p, sx_p, M_out, K);
    } else if (groups <= 16) {
        gather_convrot256_int8_reg_kernel<16, 1><<<M_out, 512, 0, cs>>>(
            x_p, gr_p, xq_p, sx_p, M_out, K);
    } else if (groups <= 32) {
        gather_convrot256_int8_reg_kernel<16, 2><<<M_out, 512, 0, cs>>>(
            x_p, gr_p, xq_p, sx_p, M_out, K);
    } else {
        const size_t smem = static_cast<size_t>(K + 16) * sizeof(float);
        const int ok = ensure_smem_attr(
            reinterpret_cast<const void*>(&gather_convrot256_int8_smem_kernel<16>),
            static_cast<int>(smem)
        );
        if (ok != 0) return ok;
        gather_convrot256_int8_smem_kernel<16><<<M_out, 512, smem, cs>>>(
            x_p, gr_p, xq_p, sx_p, M_out, K);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -4;
}
