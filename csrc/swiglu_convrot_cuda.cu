// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 comfyui-h3-seamkit contributors
//
// Track E5a: fused SwiGLU + ConvRot-256 + row-wise INT8 quantisation.
// Architecture spec: docs/V3_EXTREME_8GB_EXPLORATION_ROADMAP.md §3 Track E5a.
//
// Replaces the two-pass PyTorch chain
//     y    = silu(g) * u                     (writes [M, K] bf16 to HBM)
//     yrot = convrot_hadamard(y)             (reads + writes [M, K] bf16 again)
//     xq,s = quantize_int8_rowwise(yrot)     (reads [M, K] bf16, writes int8)
// with one kernel that keeps the whole rotated row in shared memory.
//
// Math (per row, K = 14336 = 56 x 256):
//   y_k    = SiLU(g_k) * u_k = g_k / (1 + e^{-g_k}) * u_k
//   yrot   = y @ H_256,  H_256 = (H_4)^{x4} / 16,  H_4 = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]] / 2
//            radix-4 butterfly: y_j = (sum of the 4 lanes) - 2 * x_{3-j}
//   s      = max(max_k |yrot_k| / 127, 1e-8)
//   xq_k   = clamp(round(yrot_k / s), -127, 127)
//
// One CTA per row, 256 threads. The row lives in dynamic shared memory
// (K * 4 B = 57 KB at K = 14336, opt-in limit on sm_89 is 99 KB), so the kernel
// needs only 6 __syncthreads() in total regardless of K:
//   load+activate (no sync) | 4 butterfly stages (1 sync each) | reduce | quantise
//
// Exported ABI (ctypes, no PyTorch/C++ ABI coupling):
//   int h3_swiglu_convrot256_int8_quant(const void* fc1, void* xq, void* sx,
//                                       int M, int K, void* stream)
//     0 = ok, -1 = bad args, -2 = K exceeds this GPU's dynamic shared memory
//   int h3_swiglu_convrot256_max_k(void)

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

#ifdef _WIN32
#define H3_SWIGLU_EXPORT extern "C" __declspec(dllexport)
#else
#define H3_SWIGLU_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

constexpr int kThreads = 256;

// H_4 radix-4 butterfly: y_j = sum - 2 * x_{3-j}
__device__ __forceinline__ void h4(float& a, float& b, float& c, float& d) {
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

__device__ __forceinline__ float silu_mul(float g, float u) {
    return (g / (1.0f + __expf(-g))) * u;
}

__global__ void __launch_bounds__(kThreads)
swiglu_convrot256_int8_quant_kernel(const __nv_bfloat16* __restrict__ fc1,
                                    int8_t* __restrict__ xq,
                                    float* __restrict__ sx,
                                    int M, int K) {
    extern __shared__ float smem[];  // [K] rotated row + [8] reduce scratch
    const int row = blockIdx.x;
    if (row >= M) return;

    const int tid = threadIdx.x;
    const int groups = K >> 8;              // 56 for K = 14336
    const int quads = K >> 2;               // H_4 groups across the whole row
    float* red = smem + K;

    const __nv_bfloat16* base = fc1 + static_cast<int64_t>(row) * (2 * K);
    const __nv_bfloat16* gsrc = base;
    const __nv_bfloat16* usrc = base + K;

    // --- 1. activate into shared memory (no sync needed) -------------------
    for (int off = tid; off < K; off += kThreads) {
        const float g = __bfloat162float(gsrc[off]);
        const float u = __bfloat162float(usrc[off]);
        smem[off] = silu_mul(g, u);
    }
    __syncthreads();

    // --- 2. ConvRot-256: 4 radix-4 stages over the whole row ---------------
    // stride 1, 4, 16, 64 stays inside each 256-wide group, so `idx` can be
    // computed globally over K without tracking group boundaries.
    #pragma unroll
    for (int stride = 1; stride <= 64; stride <<= 2) {
        for (int q = tid; q < quads; q += kThreads) {
            const int idx = (q / stride) * (4 * stride) + (q % stride);
            float a = smem[idx];
            float b = smem[idx + stride];
            float c = smem[idx + 2 * stride];
            float d = smem[idx + 3 * stride];
            h4(a, b, c, d);
            smem[idx] = a;
            smem[idx + stride] = b;
            smem[idx + 2 * stride] = c;
            smem[idx + 3 * stride] = d;
        }
        __syncthreads();
    }

    // --- 3. row absmax -> scale -------------------------------------------
    float amax = 0.0f;
    for (int off = tid; off < K; off += kThreads) {
        amax = fmaxf(amax, fabsf(smem[off] * 0.0625f));  // 4 stages of 1/2 => 1/16
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, off));
    }
    if ((tid & 31) == 0) red[tid >> 5] = amax;
    __syncthreads();
    if (tid == 0) {
        float m = red[0];
        #pragma unroll
        for (int i = 1; i < kThreads / 32; ++i) m = fmaxf(m, red[i]);
        red[0] = fmaxf(m / 127.0f, 1e-8f);
        sx[row] = red[0];
    }
    __syncthreads();
    const float scale = red[0];

    // --- 4. quantise -------------------------------------------------------
    // The 1/16 normalisation is folded into the division instead of writing
    // back a scaled row, so smem stays in the butterfly's natural units.
    const float inv = 1.0f / (scale * 16.0f);
    int8_t* dst = xq + static_cast<int64_t>(row) * K;
    for (int off = tid; off < K; off += kThreads) {
        float v = rintf(smem[off] * inv);
        v = fminf(127.0f, fmaxf(-127.0f, v));
        dst[off] = static_cast<int8_t>(v);
    }
    (void)groups;
}

int query_max_smem() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return 0;
    return static_cast<int>(prop.sharedMemPerBlockOptin);
}

}  // namespace

H3_SWIGLU_EXPORT int h3_swiglu_convrot256_max_k(void) {
    const int optin = query_max_smem();
    if (optin <= 0) return 0;
    return (optin - 8 * static_cast<int>(sizeof(float))) / static_cast<int>(sizeof(float));
}

H3_SWIGLU_EXPORT int h3_swiglu_convrot256_int8_quant(const void* fc1,
                                                     void* xq,
                                                     void* sx,
                                                     int M,
                                                     int K,
                                                     void* stream) {
    if (fc1 == nullptr || xq == nullptr || sx == nullptr) return -1;
    if (M <= 0 || K <= 0 || (K & 255) != 0) return -1;

    const size_t smem = static_cast<size_t>(K) * sizeof(float) + 8 * sizeof(float);
    static int s_max_smem = -1;
    if (s_max_smem < 0) {
        s_max_smem = query_max_smem();
        if (s_max_smem <= 0) return -2;
        const cudaError_t rc = cudaFuncSetAttribute(
            reinterpret_cast<const void*>(&swiglu_convrot256_int8_quant_kernel),
            cudaFuncAttributeMaxDynamicSharedMemorySize, s_max_smem);
        if (rc != cudaSuccess) {
            cudaGetLastError();
            return -2;
        }
    }
    if (static_cast<int>(smem) > s_max_smem) return -2;

    swiglu_convrot256_int8_quant_kernel<<<M, kThreads, smem, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(fc1),
        reinterpret_cast<int8_t*>(xq),
        reinterpret_cast<float*>(sx),
        M, K);
    return 0;
}
