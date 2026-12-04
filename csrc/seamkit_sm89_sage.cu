// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 comfyui-h3-seamkit contributors
//
// Self-contained SM89 Ada Lovelace SageAttention2++ & Block-Sparse FP8-PV CUDA kernels.
// Zero PyTorch C++ ABI dependency, zero CUTLASS, zero Triton JIT — exports plain C symbols
// for ctypes DLL loading via `seamkit_ext/sm89_sage_ops.py`.
//
// Hardcoded for RTX 4060 SM89 + MiniMax H3: B=1, D=128, non-causal, NHD output (BF16).
//
// Exported C entry points:
//   1. `sm89_dense_qk_smooth_quant` : Fused k_mean + k_sub + per-token Q INT8 + per-thread K INT8
//   2. `sm89_dense_v_fp8_notmp`     : Zero-temp-VRAM 2-pass per-channel FP8 V (scale_max=2.25, 16-row perm)
//   3. `sm89_dense_fp8_pv_p5`       : Dense SM89 Q64xK128 W16 3-CTA/SM (<=168 regs, 0 spill, ~95+ TOPS)
//   4. `sm89_sparse_fp8_pv_p3`      : Block-Sparse Q64xK64 W16 2-stage DB 3-CTA/SM (<=168 regs, 0 spill)
//   5. `sm89_sparse_fp8_pv_p5`      : Block-Sparse Q64xK128 W16 paired-block 3-CTA/SM (<=168 regs, 0 spill)

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#if defined(_WIN32)
#define SM89_SAGE_EXPORT extern "C" __declspec(dllexport)
#else
#define SM89_SAGE_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace seamkit_sm89_sage {

constexpr uint32_t HEAD_DIM = 128;
constexpr float LOG2E = 1.44269504088896340736f;
constexpr float LOG2_255 = 7.994353436858858f;   // log2(255.0f) for sol_route tail handover
constexpr float S_FP8_OFFSET_64  = 8.807f;       // 2^8.807 = 447.89; 64 * 448 * 2.25 = 64512 < 65504
constexpr float S_FP8_OFFSET_128 = 7.807f;       // 2^7.807 = 223.95; 128 * 224 * 2.25 = 64512 < 65504
constexpr float NEG_SCORE = -5000000.0f;

using b128_t = uint4;

enum class SwizzleMode { k64B, k128B };
enum class MMAMode { kInit = 0, kInplaceUpdate = 1 };

// =========================================================================
// Low-level SM89 PTX primitives
// =========================================================================

__device__ __forceinline__ float ptx_exp2(float x) {
    float y;
    asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_rcp(float x) {
    float y;
    asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ int8_t float_to_int8_rn(float x) {
    uint32_t dst;
    asm volatile("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(dst) : "f"(x));
    return static_cast<int8_t>(dst & 0xFFu);
}

__device__ __forceinline__ uint32_t pack_i8x4_rn(float a, float b, float c, float d) {
    uint32_t ba = static_cast<uint8_t>(float_to_int8_rn(a));
    uint32_t bb = static_cast<uint8_t>(float_to_int8_rn(b));
    uint32_t bc = static_cast<uint8_t>(float_to_int8_rn(c));
    uint32_t bd = static_cast<uint8_t>(float_to_int8_rn(d));
    return ba | (bb << 8) | (bc << 16) | (bd << 24);
}

__device__ __forceinline__ void floatx4_to_e4m3x4(uint32_t* dst, const float* s0, const float* s1) {
    asm volatile(
        "{\n"
        ".reg .b16 lo, hi;\n"
        "cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n"
        "cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
        "mov.b32 %0, {lo, hi};\n"
        "}\n"
        : "=r"(dst[0])
        : "f"(s0[0]), "f"(s0[1]), "f"(s1[0]), "f"(s1[1]));
}

__device__ __forceinline__ uint32_t float4_to_e4m3x4_val(float a, float b, float c, float d) {
    uint32_t out;
    asm volatile(
        "{\n"
        ".reg .b16 lo, hi;\n"
        "cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n"
        "cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
        "mov.b32 %0, {lo, hi};\n"
        "}\n"
        : "=r"(out)
        : "f"(a), "f"(b), "f"(c), "f"(d));
    return out;
}

__device__ __forceinline__ void unpack_half2_to_float(float* dst, uint32_t src) {
    uint16_t h0 = static_cast<uint16_t>(src & 0xFFFFu);
    uint16_t h1 = static_cast<uint16_t>((src >> 16) & 0xFFFFu);
    asm("cvt.f32.f16 %0, %1;" : "=f"(dst[0]) : "h"(h0));
    asm("cvt.f32.f16 %0, %1;" : "=f"(dst[1]) : "h"(h1));
}

__device__ __forceinline__ uint32_t perm_v16(uint32_t t) {
    const uint32_t m = t & 15u;
    return (t & ~15u) + ((m >> 3) * 2u) + (((m >> 1) & 3u) * 4u) + (m & 1u);
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ void cp_load128(void* smem_ptr, const void* gmem_ptr) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, 16;\n" ::"r"(s), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_pred_load128_nofill(void* smem_ptr, const void* gmem_ptr, bool pred) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "{\n"
        " .reg .pred p;\n"
        " setp.ne.b32 p, %0, 0;\n"
        " @p cp.async.cg.shared.global.L2::128B [%1], [%2], 16;\n"
        "}\n" ::"r"(static_cast<int>(pred)), "r"(s), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_pred_load128_zero(void* smem_ptr, const void* gmem_ptr, bool pred) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                 :: "r"(s), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t* R, const void* smem_ptr) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(R[0]), "=r"(R[1]), "=r"(R[2]), "=r"(R[3])
                 : "r"(s));
}

template <MMAMode mode>
__device__ __forceinline__ void mma_s8_m16n16k32(int32_t* C, const uint32_t* A, const uint32_t* B) {
    if constexpr (mode == MMAMode::kInit) {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};\n"
            : "=r"(C[0]), "=r"(C[1]), "=r"(C[2]), "=r"(C[3])
            : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[0]), "r"(B[1]), "r"(0), "r"(0), "r"(0), "r"(0));
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};\n"
            : "=r"(C[4]), "=r"(C[5]), "=r"(C[6]), "=r"(C[7])
            : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[2]), "r"(B[3]), "r"(0), "r"(0), "r"(0), "r"(0));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};\n"
            : "=r"(C[0]), "=r"(C[1]), "=r"(C[2]), "=r"(C[3])
            : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[0]), "r"(B[1]), "r"(C[0]), "r"(C[1]), "r"(C[2]), "r"(C[3]));
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};\n"
            : "=r"(C[4]), "=r"(C[5]), "=r"(C[6]), "=r"(C[7])
            : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[2]), "r"(B[3]), "r"(C[4]), "r"(C[5]), "r"(C[6]), "r"(C[7]));
    }
}

template <MMAMode mode>
__device__ __forceinline__ void mma_f8f16_m16n16k32(uint32_t* C, const uint32_t* A, const uint32_t* B) {
    if constexpr (mode == MMAMode::kInit) {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%8,%9};\n"
            : "=r"(C[0]), "=r"(C[1])
            : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[0]), "r"(B[1]), "r"(0), "r"(0));
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%8,%9};\n"
            : "=r"(C[2]), "=r"(C[3])
            : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[2]), "r"(B[3]), "r"(0), "r"(0));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%8,%9};\n"
            : "=r"(C[0]), "=r"(C[1])
            : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[0]), "r"(B[1]), "r"(C[0]), "r"(C[1]));
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%8,%9};\n"
            : "=r"(C[2]), "=r"(C[3])
            : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[2]), "r"(B[3]), "r"(C[2]), "r"(C[3]));
    }
}

template <SwizzleMode swz, uint32_t stride>
struct Smem {
    b128_t* base;
    __device__ __forceinline__ explicit Smem(void* p) : base(reinterpret_cast<b128_t*>(p)) {}

    static __device__ __forceinline__ uint32_t offset(uint32_t i, uint32_t j) {
        if constexpr (swz == SwizzleMode::k128B) return i * stride + (j ^ (i & 7u));
        else return i * stride + (j ^ ((i >> 1) & 3u));
    }
    template <uint32_t step>
    static __device__ __forceinline__ uint32_t adv_col(uint32_t off, uint32_t idx) {
        if constexpr (swz == SwizzleMode::k128B) {
            return (off ^ (0x2u + (0x4u * ((idx & 1u) == 1u)))) + ((idx & 3u) == 3u) * 8u;
        } else {
            return (off ^ 0x2u) + ((idx & 1u) == 1u) * 4u;
        }
    }
    template <uint32_t step>
    static __device__ __forceinline__ uint32_t adv_row(uint32_t off) {
        if constexpr (step == 4) {
            if constexpr (swz == SwizzleMode::k128B) return (off ^ 0x4u) + 4u * stride;
            else return (off ^ 0x2u) + 4u * stride;
        } else {
            return off + step * stride;
        }
    }
};

// =========================================================================
// 1. Dense Frontend: Fused k_mean + per-token Q INT8 + smoothed per-thread K INT8
//    Q_in / K_in: [1, S, H, 128] BF16 NHD
//    Q_out:       [1, S, H, 128] int8 NHD
//    Q_scale:     [1, S, H]      fp32 NHD (per-token amax / 127)
//    K_out:       [H, Tp, 128]   int8 HND (padded to Tp, dead rows zeroed)
//    K_scale:     [H, NTB, 4]    fp32     (4 subgroups/64-block: g = (t&7)>>1)
//    K_mean_buf:  [H, 128]       fp32     (accumulated in-place if compute_kmean!=0)
// =========================================================================

__global__ void __launch_bounds__(256)
k_mean_accumulate_nhd_bf16_kernel(
    const __nv_bfloat16* __restrict__ K,
    float* __restrict__ k_mean,
    uint32_t seq_len,
    uint32_t num_heads)
{
    // 256 threads = 16 tokens x 16 lanes/token (each lane reads 8 BF16s = 128b coalesced)
    const uint32_t tid = threadIdx.x;
    const uint32_t lane_d = tid & 15u;
    const uint32_t tok_in_cta = tid >> 4; // 0..15
    const uint32_t head_id = blockIdx.y;
    const uint32_t split_id = blockIdx.x;
    const uint32_t num_splits = gridDim.x;

    const uint32_t chunk = (seq_len + num_splits - 1u) / num_splits;
    const uint32_t t0 = split_id * chunk;
    const uint32_t t1 = min(t0 + chunk, seq_len);
    const size_t stride_seq = static_cast<size_t>(num_heads) * HEAD_DIM;
    const __nv_bfloat16* k_head = K + static_cast<size_t>(head_id) * HEAD_DIM + lane_d * 8u;

    float sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (uint32_t t = t0 + tok_in_cta; t < t1; t += 16u) {
        const uint4 raw = *reinterpret_cast<const uint4*>(k_head + static_cast<size_t>(t) * stride_seq);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(p[i]);
            sum[2 * i + 0] += f.x;
            sum[2 * i + 1] += f.y;
        }
    }

    __shared__ float s_sum[16][128];
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_sum[tok_in_cta][lane_d * 8u + i] = sum[i];
    __syncthreads();

    if (tid < HEAD_DIM) {
        float acc = 0.f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) acc += s_sum[r][tid];
        atomicAdd(k_mean + static_cast<size_t>(head_id) * HEAD_DIM + tid, acc / static_cast<float>(seq_len));
    }
}

__global__ void __launch_bounds__(256)
dense_q_quant_per_token_nhd_kernel(
    const __nv_bfloat16* __restrict__ Q,
    int8_t* __restrict__ Q_out,
    float* __restrict__ Q_scale,
    uint32_t seq_len,
    uint32_t num_heads)
{
    // 16 lanes per token -> 16 tokens per CTA, 0 SMEM, 0 CTA barriers!
    const uint32_t tid = threadIdx.x;
    const uint32_t lane_d = tid & 15u;
    const uint32_t tok_in_cta = tid >> 4;
    const uint32_t t = blockIdx.x * 16u + tok_in_cta;
    const uint32_t head_id = blockIdx.y;
    if (t >= seq_len) return;

    const size_t base = (static_cast<size_t>(t) * num_heads + head_id) * HEAD_DIM + lane_d * 8u;
    const uint4 raw = *reinterpret_cast<const uint4*>(Q + base);
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);

    float vals[8];
    float amax = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(p[i]);
        vals[2 * i + 0] = f.x;
        vals[2 * i + 1] = f.y;
        amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    #pragma unroll
    for (int mask = 8; mask >= 1; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask, 16));
    }
    const float sc = fmaxf(amax / 127.0f, 1e-8f);
    if (lane_d == 0u) {
        Q_scale[static_cast<size_t>(t) * num_heads + head_id] = sc;
    }
    const float inv = 1.0f / sc;
    uint2 out_pack;
    out_pack.x = pack_i8x4_rn(vals[0] * inv, vals[1] * inv, vals[2] * inv, vals[3] * inv);
    out_pack.y = pack_i8x4_rn(vals[4] * inv, vals[5] * inv, vals[6] * inv, vals[7] * inv);
    *reinterpret_cast<uint2*>(Q_out + base) = out_pack;
}

__global__ void __launch_bounds__(256)
dense_k_smooth_quant_per_thread_hnd_kernel(
    const __nv_bfloat16* __restrict__ K,
    const float* __restrict__ k_mean,
    int8_t* __restrict__ K_out,
    float* __restrict__ K_scale,
    uint32_t seq_len,
    uint32_t tp,
    uint32_t num_heads,
    uint32_t ntb64)
{
    // 1 CTA per (64-key block kb, head h). 256 threads = 16 tokens x 16 lanes/token x 4 iters = 64 tokens.
    const uint32_t tid = threadIdx.x;
    const uint32_t lane_d = tid & 15u;
    const uint32_t tok_in_cta = tid >> 4; // 0..15
    const uint32_t kb = blockIdx.x;
    const uint32_t head_id = blockIdx.y;
    const uint32_t t_base = kb * 64u;

    const size_t stride_seq = static_cast<size_t>(num_heads) * HEAD_DIM;
    const __nv_bfloat16* k_head = K + static_cast<size_t>(head_id) * HEAD_DIM + lane_d * 8u;
    int8_t* k_out_head = K_out + (static_cast<size_t>(head_id) * tp + t_base) * HEAD_DIM + lane_d * 8u;

    // Handle extra zero-pad blocks (between ceil(S/64) and Tp/64 when Tp is 128-aligned)
    if (t_base >= seq_len) {
        const uint2 zero2 = make_uint2(0u, 0u);
        #pragma unroll
        for (uint32_t it = 0; it < 4u; ++it) {
            const uint32_t row = it * 16u + tok_in_cta;
            if (t_base + row < tp) {
                *reinterpret_cast<uint2*>(k_out_head + static_cast<size_t>(row) * HEAD_DIM) = zero2;
            }
        }
        return;
    }

    float km[8];
    if (k_mean != nullptr) {
        const float* km_ptr = k_mean + static_cast<size_t>(head_id) * HEAD_DIM + lane_d * 8u;
        const float4 m0 = *reinterpret_cast<const float4*>(km_ptr);
        const float4 m1 = *reinterpret_cast<const float4*>(km_ptr + 4u);
        km[0] = m0.x; km[1] = m0.y; km[2] = m0.z; km[3] = m0.w;
        km[4] = m1.x; km[5] = m1.y; km[6] = m1.z; km[7] = m1.w;
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) km[i] = 0.f;
    }

    float kf[4][8];
    float local_amax = 0.f;
    #pragma unroll
    for (uint32_t it = 0; it < 4u; ++it) {
        const uint32_t t = t_base + it * 16u + tok_in_cta;
        if (t < seq_len) {
            const uint4 raw = *reinterpret_cast<const uint4*>(k_head + static_cast<size_t>(t) * stride_seq);
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(p[i]);
                float v0 = f.x - km[2 * i + 0];
                float v1 = f.y - km[2 * i + 1];
                kf[it][2 * i + 0] = v0;
                kf[it][2 * i + 1] = v1;
                local_amax = fmaxf(local_amax, fmaxf(fabsf(v0), fabsf(v1)));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) kf[it][i] = 0.f;
        }
    }

    // Reduce amax across the 16 lanes of this token stream
    #pragma unroll
    for (int mask = 8; mask >= 1; mask >>= 1) {
        local_amax = fmaxf(local_amax, __shfl_xor_sync(0xffffffffu, local_amax, mask, 16));
    }

    // Group g = (t & 7) >> 1 is constant across it = 0..3 because stride is 16 (multiple of 8)!
    // 4 values of tok_in_cta share the same group g: {2g, 2g+1, 8+2g, 8+2g+1}
    __shared__ float s_tok_amax[16];
    if (lane_d == 0u) s_tok_amax[tok_in_cta] = local_amax;
    __syncthreads();

    const uint32_t g = (tok_in_cta & 7u) >> 1; // 0..3
    float grp_amax = fmaxf(
        fmaxf(s_tok_amax[2u * g], s_tok_amax[2u * g + 1u]),
        fmaxf(s_tok_amax[8u + 2u * g], s_tok_amax[8u + 2u * g + 1u]));
    const float sc = fmaxf(grp_amax / 127.0f, 1e-8f);
    if (tid < 4u && kb < ntb64) {
        float ga = fmaxf(
            fmaxf(s_tok_amax[2u * tid], s_tok_amax[2u * tid + 1u]),
            fmaxf(s_tok_amax[8u + 2u * tid], s_tok_amax[8u + 2u * tid + 1u]));
        K_scale[(static_cast<size_t>(head_id) * ntb64 + kb) * 4u + tid] = fmaxf(ga / 127.0f, 1e-8f);
    }

    const float inv = 1.0f / sc;
    #pragma unroll
    for (uint32_t it = 0; it < 4u; ++it) {
        const uint32_t row = it * 16u + tok_in_cta;
        uint2 out_pack;
        out_pack.x = pack_i8x4_rn(kf[it][0] * inv, kf[it][1] * inv, kf[it][2] * inv, kf[it][3] * inv);
        out_pack.y = pack_i8x4_rn(kf[it][4] * inv, kf[it][5] * inv, kf[it][6] * inv, kf[it][7] * inv);
        *reinterpret_cast<uint2*>(k_out_head + static_cast<size_t>(row) * HEAD_DIM) = out_pack;
    }
}

// =========================================================================
// 2. Dense V Frontend: Zero-Temp-VRAM 2-pass Per-Channel FP8 (scale_max=2.25)
//    V_in:    [1, S, H, 128] BF16 NHD
//    V_fp8:   [H, 128, Tp]   fp8_e4m3 (16-row permuted per 64-key block)
//    V_scale: [H, 128]       fp32 (= fmaxf(amax, 1e-8f) / scale_max)
// =========================================================================

__global__ void __launch_bounds__(256)
v_amax_nhd_bf16_kernel(
    const __nv_bfloat16* __restrict__ V,
    float* __restrict__ v_amax,
    uint32_t seq_len,
    uint32_t num_heads)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t lane_d = tid & 15u;
    const uint32_t tok_in_cta = tid >> 4;
    const uint32_t head_id = blockIdx.y;
    const uint32_t split_id = blockIdx.x;
    const uint32_t num_splits = gridDim.x;

    const uint32_t chunk = (seq_len + num_splits - 1u) / num_splits;
    const uint32_t t0 = split_id * chunk;
    const uint32_t t1 = min(t0 + chunk, seq_len);
    const size_t stride_seq = static_cast<size_t>(num_heads) * HEAD_DIM;
    const __nv_bfloat16* v_head = V + static_cast<size_t>(head_id) * HEAD_DIM + lane_d * 8u;

    float amax[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (uint32_t t = t0 + tok_in_cta; t < t1; t += 16u) {
        const uint4 raw = *reinterpret_cast<const uint4*>(v_head + static_cast<size_t>(t) * stride_seq);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(p[i]);
            amax[2 * i + 0] = fmaxf(amax[2 * i + 0], fabsf(f.x));
            amax[2 * i + 1] = fmaxf(amax[2 * i + 1], fabsf(f.y));
        }
    }

    __shared__ float s_amax[16][128];
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_amax[tok_in_cta][lane_d * 8u + i] = amax[i];
    __syncthreads();

    if (tid < HEAD_DIM) {
        float m = 0.f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) m = fmaxf(m, s_amax[r][tid]);
        // Non-negative float IEEE-754 order matches uint32 order!
        atomicMax(reinterpret_cast<unsigned int*>(v_amax + static_cast<size_t>(head_id) * HEAD_DIM + tid),
                  __float_as_uint(m));
    }
}

__global__ void __launch_bounds__(128)
v_amax_to_scale_kernel(float* __restrict__ v_scale, uint32_t num_heads, float scale_max) {
    const uint32_t d = threadIdx.x;
    const uint32_t h = blockIdx.x;
    if (h < num_heads && d < HEAD_DIM) {
        float* ptr = v_scale + static_cast<size_t>(h) * HEAD_DIM + d;
        *ptr = fmaxf(*ptr, 1e-8f) / scale_max;
    }
}

__global__ void __launch_bounds__(256)
v_transpose_permute_fp8_kernel(
    const __nv_bfloat16* __restrict__ V,
    const float* __restrict__ v_scale,
    int8_t* __restrict__ V_fp8,
    uint32_t seq_len,
    uint32_t tp,
    uint32_t num_heads)
{
    // 1 CTA per (64-token block kb, head h). 8.7 KB SMEM, 0 temp BF16 VRAM!
    // Stores quantized FP8 bytes directly into padded [128][68] SMEM (bank-conflict free),
    // then streams out coalesced 128-bit (16B) stores to V_fp8[h, d, kb*64..+63].
    __shared__ __align__(16) uint8_t sV[HEAD_DIM][68];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane_d = tid & 15u;
    const uint32_t tok_in_cta = tid >> 4;
    const uint32_t kb = blockIdx.x;
    const uint32_t head_id = blockIdx.y;
    const uint32_t t_base = kb * 64u;

    int8_t* v_out_head = V_fp8 + static_cast<size_t>(head_id) * HEAD_DIM * tp + t_base;
    if (t_base >= seq_len) {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        // 256 threads store 128 rows x 4 uint4 = 512 uint4s (2 per thread)
        for (uint32_t idx = tid; idx < HEAD_DIM * 4u; idx += 256u) {
            const uint32_t d = idx >> 2;
            const uint32_t c16 = (idx & 3u) * 16u;
            if (t_base + c16 < tp) {
                *reinterpret_cast<uint4*>(v_out_head + static_cast<size_t>(d) * tp + c16) = z4;
            }
        }
        return;
    }

    const float* vs_ptr = v_scale + static_cast<size_t>(head_id) * HEAD_DIM + lane_d * 8u;
    const float4 s0 = *reinterpret_cast<const float4*>(vs_ptr);
    const float4 s1 = *reinterpret_cast<const float4*>(vs_ptr + 4u);
    const float inv[8] = {
        ptx_rcp(s0.x), ptx_rcp(s0.y), ptx_rcp(s0.z), ptx_rcp(s0.w),
        ptx_rcp(s1.x), ptx_rcp(s1.y), ptx_rcp(s1.z), ptx_rcp(s1.w)
    };

    const size_t stride_seq = static_cast<size_t>(num_heads) * HEAD_DIM;
    const __nv_bfloat16* v_head = V + static_cast<size_t>(head_id) * HEAD_DIM + lane_d * 8u;
    const uint32_t d0 = lane_d * 8u;

    #pragma unroll
    for (uint32_t it = 0; it < 4u; ++it) {
        const uint32_t local_t = it * 16u + tok_in_cta;
        const uint32_t dst_col = perm_v16(local_t);
        const uint32_t t = t_base + local_t;
        if (t < seq_len) {
            const uint4 raw = *reinterpret_cast<const uint4*>(v_head + static_cast<size_t>(t) * stride_seq);
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
            float2 f0 = __bfloat1622float2(p[0]);
            float2 f1 = __bfloat1622float2(p[1]);
            float2 f2 = __bfloat1622float2(p[2]);
            float2 f3 = __bfloat1622float2(p[3]);
            uint32_t b0 = float4_to_e4m3x4_val(f0.x * inv[0], f0.y * inv[1], f1.x * inv[2], f1.y * inv[3]);
            uint32_t b1 = float4_to_e4m3x4_val(f2.x * inv[4], f2.y * inv[5], f3.x * inv[6], f3.y * inv[7]);
            sV[d0 + 0u][dst_col] = static_cast<uint8_t>(b0 & 0xFFu);
            sV[d0 + 1u][dst_col] = static_cast<uint8_t>((b0 >> 8) & 0xFFu);
            sV[d0 + 2u][dst_col] = static_cast<uint8_t>((b0 >> 16) & 0xFFu);
            sV[d0 + 3u][dst_col] = static_cast<uint8_t>((b0 >> 24) & 0xFFu);
            sV[d0 + 4u][dst_col] = static_cast<uint8_t>(b1 & 0xFFu);
            sV[d0 + 5u][dst_col] = static_cast<uint8_t>((b1 >> 8) & 0xFFu);
            sV[d0 + 6u][dst_col] = static_cast<uint8_t>((b1 >> 16) & 0xFFu);
            sV[d0 + 7u][dst_col] = static_cast<uint8_t>((b1 >> 24) & 0xFFu);
        } else {
            #pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) sV[d0 + j][dst_col] = 0u;
        }
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t step = 0; step < 2u; ++step) {
        const uint32_t idx = tid + step * 256u;
        const uint32_t d = idx >> 2;
        const uint32_t c16 = (idx & 3u) * 16u;
        // Row stride is 68 bytes (4-byte aligned, not 16-byte aligned), so read 4x u32 -> 1x coalesced u4 store.
        const uint32_t* sp = reinterpret_cast<const uint32_t*>(&sV[d][c16]);
        *reinterpret_cast<uint4*>(v_out_head + static_cast<size_t>(d) * tp + c16) =
            make_uint4(sp[0], sp[1], sp[2], sp[3]);
    }
}

// =========================================================================
// Shared Epilogue Helper: Normalize d + V_scale + Swizzled BF16 Store (BQ=64, 4w)
// =========================================================================

__device__ __forceinline__ void store_o_q64_bf16(
    int8_t* smem,
    float (&RO)[8][8],
    float (&d_val)[2],
    const float* __restrict__ V_scale,
    nv_bfloat16* __restrict__ O,
    uint32_t bx,
    uint32_t head_id,
    uint32_t seq_len,
    uint32_t num_heads,
    uint32_t warp_id,
    uint32_t lane_id)
{
    #pragma unroll
    for (uint32_t k = 0; k < 2; ++k) {
        d_val[k] += __shfl_xor_sync(0xffffffffu, d_val[k], 1);
        d_val[k] += __shfl_xor_sync(0xffffffffu, d_val[k], 2);
    }
    const float d_rcp0 = (d_val[0] > 1e-30f) ? ptx_rcp(d_val[0]) : 0.0f;
    const float d_rcp1 = (d_val[1] > 1e-30f) ? ptx_rcp(d_val[1]) : 0.0f;

    const float* vs_ptr = V_scale + static_cast<size_t>(head_id) * HEAD_DIM + (lane_id & 3u) * 2u;
    #pragma unroll
    for (uint32_t fv = 0; fv < 8; ++fv) {
        const float2 vs0 = *reinterpret_cast<const float2*>(vs_ptr + fv * 16u);
        const float2 vs1 = *reinterpret_cast<const float2*>(vs_ptr + fv * 16u + 8u);
        RO[fv][0] *= d_rcp0 * vs0.x;
        RO[fv][1] *= d_rcp0 * vs0.y;
        RO[fv][2] *= d_rcp1 * vs0.x;
        RO[fv][3] *= d_rcp1 * vs0.y;
        RO[fv][4] *= d_rcp0 * vs1.x;
        RO[fv][5] *= d_rcp0 * vs1.y;
        RO[fv][6] *= d_rcp1 * vs1.x;
        RO[fv][7] *= d_rcp1 * vs1.y;
    }

    __syncthreads(); // Ensure K/V smem is completely free before reusing as smem_O (16KB)
    Smem<SwizzleMode::k128B, 16> smem_O(smem);
    const uint32_t smem_o_row = warp_id * 16u + (lane_id >> 2);
    #pragma unroll
    for (uint32_t fv = 0; fv < 8; ++fv) {
        uint32_t ro_bf[4];
        #pragma unroll
        for (uint32_t k = 0; k < 4; ++k) {
            reinterpret_cast<nv_bfloat162*>(ro_bf)[k] =
                __float22bfloat162_rn(reinterpret_cast<float2*>(RO[fv])[k]);
        }
        uint32_t off0 = smem_O.offset(smem_o_row, fv * 2u);
        reinterpret_cast<uint32_t*>(smem_O.base + off0)[lane_id & 3u] = ro_bf[0];
        reinterpret_cast<uint32_t*>(smem_O.base + off0 + 8u * 16u)[lane_id & 3u] = ro_bf[1];
        uint32_t off1 = smem_O.offset(smem_o_row, fv * 2u + 1u);
        reinterpret_cast<uint32_t*>(smem_O.base + off1)[lane_id & 3u] = ro_bf[2];
        reinterpret_cast<uint32_t*>(smem_O.base + off1 + 8u * 16u)[lane_id & 3u] = ro_bf[3];
    }
    __syncwarp();

    const size_t stride_seq = static_cast<size_t>(num_heads) * HEAD_DIM;
    uint32_t o_row = bx * 64u + warp_id * 16u + (lane_id >> 3);
    nv_bfloat16* o_ptr = O + static_cast<size_t>(head_id) * HEAD_DIM + static_cast<size_t>(o_row) * stride_seq + (lane_id & 7u) * 8u;
    uint32_t off_o = smem_O.offset(warp_id * 16u + (lane_id >> 3), lane_id & 7u);
    #pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
        if (o_row < seq_len) {
            *reinterpret_cast<b128_t*>(o_ptr) = *(smem_O.base + off_o);
            *reinterpret_cast<b128_t*>(o_ptr + 64u) = *(smem_O.base + off_o + 8u);
        }
        off_o = smem_O.adv_row<4>(off_o);
        o_ptr += static_cast<size_t>(4u) * stride_seq;
        o_row += 4u;
    }
}

// =========================================================================
// Shared Prologue Helper: Load Q (64x128) into registers RQ[4][4] + qsc[2]
// =========================================================================

__device__ __forceinline__ void load_q_q64_to_regs(
    int8_t* smem,
    const int8_t* __restrict__ Q,
    const float* __restrict__ Q_scale,
    uint32_t (&RQ)[4][4],
    float (&qsc)[2],
    uint32_t bx,
    uint32_t head_id,
    uint32_t seq_len,
    uint32_t num_heads,
    uint32_t warp_id,
    uint32_t lane_id,
    float orig_sm_scale)
{
    Smem<SwizzleMode::k128B, 8> smem_Q(smem);
    const size_t stride_seq = static_cast<size_t>(num_heads) * HEAD_DIM;
    uint32_t q_row = bx * 64u + warp_id * 16u + (lane_id >> 3);
    const int8_t* q_ptr = Q + static_cast<size_t>(head_id) * HEAD_DIM + static_cast<size_t>(q_row) * stride_seq + (lane_id & 7u) * 16u;
    uint32_t q_off = smem_Q.offset(warp_id * 16u + (lane_id >> 3), lane_id & 7u);
    #pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
        cp_pred_load128_zero(smem_Q.base + q_off, q_ptr, q_row < seq_len);
        q_ptr += static_cast<size_t>(4u) * stride_seq;
        q_off = smem_Q.adv_row<4>(q_off);
        q_row += 4u;
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();

    uint32_t q_mma_off = smem_Q.offset(warp_id * 16u + (lane_id & 15u), lane_id >> 4);
    #pragma unroll
    for (uint32_t ki = 0; ki < 4; ++ki) {
        ldmatrix_x4(RQ[ki], smem_Q.base + q_mma_off);
        q_mma_off = smem_Q.adv_col<2>(q_mma_off, ki);
    }
    __syncthreads(); // smem is now completely free for K/V!

    const uint32_t r0 = min(bx * 64u + warp_id * 16u + (lane_id >> 2), seq_len - 1u);
    const uint32_t r1 = min(bx * 64u + warp_id * 16u + (lane_id >> 2) + 8u, seq_len - 1u);
    qsc[0] = Q_scale[static_cast<size_t>(r0) * num_heads + head_id] * orig_sm_scale;
    qsc[1] = Q_scale[static_cast<size_t>(r1) * num_heads + head_id] * orig_sm_scale;
}

// =========================================================================
// Shared Tail Handover Helper: Init (RO, m_val, d_val) from sol_route
// =========================================================================

__device__ __forceinline__ void init_from_sol_tail(
    float (&RO)[8][8],
    float (&m_val)[2],
    float (&d_val)[2],
    const __nv_bfloat16* __restrict__ o_part,
    const float* __restrict__ m_part,
    const float* __restrict__ l_part,
    size_t qb_slot,
    uint32_t lane_id)
{
    bool has_tail = false;
    float mp = NEG_SCORE;
    float lp = 0.0f;
    if (o_part != nullptr && m_part != nullptr && l_part != nullptr) {
        mp = m_part[qb_slot];
        lp = l_part[qb_slot];
        has_tail = (mp > -1.0e30f && lp > 0.0f);
    }
    if (has_tail) {
        m_val[0] = mp - LOG2_255;
        m_val[1] = mp - LOG2_255;
        d_val[0] = lp * 0.25f;
        d_val[1] = lp * 0.25f;
        const __nv_bfloat16* orow = o_part + qb_slot * HEAD_DIM + (lane_id & 3u) * 2u;
        #pragma unroll
        for (uint32_t fv = 0; fv < 8; ++fv) {
            const float v0 = __bfloat162float(orow[fv * 16u + 0u]);
            const float v1 = __bfloat162float(orow[fv * 16u + 1u]);
            const float v2 = __bfloat162float(orow[fv * 16u + 8u]);
            const float v3 = __bfloat162float(orow[fv * 16u + 9u]);
            RO[fv][0] = v0; RO[fv][1] = v1;
            RO[fv][2] = v0; RO[fv][3] = v1;
            RO[fv][4] = v2; RO[fv][5] = v3;
            RO[fv][6] = v2; RO[fv][7] = v3;
        }
    } else {
        m_val[0] = NEG_SCORE;
        m_val[1] = NEG_SCORE;
        d_val[0] = 0.0f;
        d_val[1] = 0.0f;
        #pragma unroll
        for (uint32_t fv = 0; fv < 8; ++fv) {
            #pragma unroll
            for (uint32_t k = 0; k < 8; ++k) RO[fv][k] = 0.0f;
        }
    }
}

// =========================================================================
// Shared Token Augmentation Epilogue (64-token gathered tiles, FP8-PV)
// Uses SMEM layout: [0..8KB) sK (k128B), [8KB..16KB) sV (k64B), [16KB..16.25KB) sKsc
// =========================================================================

__device__ __forceinline__ void run_token_aug_tiles(
    int8_t* smem,
    const uint32_t (&RQ)[4][4],
    const float (&qsc)[2],
    float (&RO)[8][8],
    float (&m_val)[2],
    float (&d_val)[2],
    const int8_t* __restrict__ K_hnd,      // [H, Tp, 128]
    const float* __restrict__ K_scale,     // [H, NTB, 4]
    const int8_t* __restrict__ vRow_fp8,   // [H, Tp, 128] row-major fp8_e4m3
    const uint32_t* __restrict__ tok_idx,  // [H, NG, n_tok]
    const int32_t* __restrict__ tok_cnt,   // [H, NG]
    uint32_t n_tok,
    uint32_t bx,
    uint32_t head_id,
    uint32_t tp,
    uint32_t nq,
    uint32_t ntb,
    uint32_t warp_id,
    uint32_t lane_id)
{
    if (n_tok == 0u || tok_idx == nullptr || tok_cnt == nullptr || vRow_fp8 == nullptr) return;
    const uint32_t ng = (nq + 1u) >> 1;
    const size_t qs_tok = static_cast<size_t>(head_id) * ng + (bx >> 1);
    const uint32_t n_sel = min(static_cast<uint32_t>(max(0, tok_cnt[qs_tok])), n_tok);
    if (n_sel == 0u) return;

    __syncthreads();
    const uint32_t tid = warp_id * 32u + lane_id;
    const uint32_t* my_tok = tok_idx + qs_tok * n_tok;
    const int8_t* k_head = K_hnd + static_cast<size_t>(head_id) * tp * HEAD_DIM;
    const float* ks_head = K_scale + static_cast<size_t>(head_id) * ntb * 4u;
    const int8_t* vrow_head = vRow_fp8 + static_cast<size_t>(head_id) * tp * HEAD_DIM;

    Smem<SwizzleMode::k128B, 8> sK(smem);
    Smem<SwizzleMode::k64B,  4> sV(smem + 8192);
    float* sKsc = reinterpret_cast<float*>(smem + 16384);

    const uint32_t k_mma_off_base = sK.offset((lane_id & 7u) + ((lane_id >> 4) * 8u), (lane_id >> 3) & 1u);
    const uint32_t v_row_base = (lane_id & 7u) + ((lane_id >> 4) * 8u);
    const uint32_t v_col_base = (lane_id >> 3) & 1u;

    const uint32_t n_tiles = (n_sel + 63u) >> 6;
    for (uint32_t ti = 0; ti < n_tiles; ++ti) {
        const uint32_t nvalid = min(64u, n_sel - ti * 64u);

        // Gather K into sK (128 threads x 4 iters = 512 uint4 loads)
        for (uint32_t idx = tid; idx < 64u * 8u; idx += 128u) {
            const uint32_t j = idx >> 3;
            const uint32_t c16 = idx & 7u;
            b128_t* dst = sK.base + sK.offset(j, c16);
            if (j < nvalid) {
                const uint32_t t = my_tok[ti * 64u + j];
                cp_load128(dst, k_head + static_cast<size_t>(t) * HEAD_DIM + c16 * 16u);
            } else {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 64u) {
            if (tid < nvalid) {
                const uint32_t t = my_tok[ti * 64u + tid];
                sKsc[tid] = ks_head[(t >> 6) * 4u + ((t & 7u) >> 1)];
            } else {
                sKsc[tid] = 0.0f;
            }
        }
        // Gather vRow_fp8 into swizzled & 16-row permuted sV (128 threads x 4 iters)
        for (uint32_t idx = tid; idx < 64u * 8u; idx += 128u) {
            const uint32_t j = idx >> 3;
            const uint32_t c16 = idx & 7u;
            const uint32_t dst_col = perm_v16(j);
            uint4 raw = make_uint4(0u, 0u, 0u, 0u);
            if (j < nvalid) {
                const uint32_t t = my_tok[ti * 64u + j];
                raw = *reinterpret_cast<const uint4*>(vrow_head + static_cast<size_t>(t) * HEAD_DIM + c16 * 16u);
            }
            const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
            #pragma unroll
            for (uint32_t i = 0; i < 16u; ++i) {
                const uint32_t d = c16 * 16u + i;
                const uint32_t voff = sV.offset(d, dst_col >> 4);
                reinterpret_cast<uint8_t*>(sV.base + voff)[dst_col & 15u] = bytes[i];
            }
        }
        cp_commit();
        cp_wait<0>();
        __syncthreads();

        // QK^T
        int32_t RS[4][8];
        {
            uint32_t koff = k_mma_off_base;
            uint32_t RK[4];
            #pragma unroll
            for (uint32_t fk = 0; fk < 4u; ++fk) {
                ldmatrix_x4(RK, sK.base + koff);
                koff = sK.adv_row<16>(koff);
                mma_s8_m16n16k32<MMAMode::kInit>(RS[fk], RQ[0], RK);
            }
            koff = sK.adv_col<2>(koff - (4u * 16u * 8u), 0);
            #pragma unroll
            for (uint32_t ki = 1u; ki < 4u; ++ki) {
                #pragma unroll
                for (uint32_t fk = 0; fk < 4u; ++fk) {
                    ldmatrix_x4(RK, sK.base + koff);
                    koff = sK.adv_row<16>(koff);
                    mma_s8_m16n16k32<MMAMode::kInplaceUpdate>(RS[fk], RQ[ki], RK);
                }
                koff = sK.adv_col<2>(koff - (4u * 16u * 8u), ki);
            }
        }

        // Convert scores with per-gathered-token sKsc[j] and mask j >= nvalid
        float RS_f32[4][8];
        const uint32_t k_col_lane = 2u * (lane_id & 3u);
        #pragma unroll
        for (uint32_t fk = 0; fk < 4u; ++fk) {
            const uint32_t j0 = fk * 16u + k_col_lane;
            const uint32_t j1 = j0 + 1u;
            const uint32_t j2 = j0 + 8u;
            const uint32_t j3 = j2 + 1u;
            const float ks0 = sKsc[j0], ks1 = sKsc[j1], ks2 = sKsc[j2], ks3 = sKsc[j3];
            RS_f32[fk][0] = (j0 < nvalid) ? (__int2float_rz(RS[fk][0]) * qsc[0] * ks0) : NEG_SCORE;
            RS_f32[fk][1] = (j1 < nvalid) ? (__int2float_rz(RS[fk][1]) * qsc[0] * ks1) : NEG_SCORE;
            RS_f32[fk][2] = (j0 < nvalid) ? (__int2float_rz(RS[fk][2]) * qsc[1] * ks0) : NEG_SCORE;
            RS_f32[fk][3] = (j1 < nvalid) ? (__int2float_rz(RS[fk][3]) * qsc[1] * ks1) : NEG_SCORE;
            RS_f32[fk][4] = (j2 < nvalid) ? (__int2float_rz(RS[fk][4]) * qsc[0] * ks2) : NEG_SCORE;
            RS_f32[fk][5] = (j3 < nvalid) ? (__int2float_rz(RS[fk][5]) * qsc[0] * ks3) : NEG_SCORE;
            RS_f32[fk][6] = (j2 < nvalid) ? (__int2float_rz(RS[fk][6]) * qsc[1] * ks2) : NEG_SCORE;
            RS_f32[fk][7] = (j3 < nvalid) ? (__int2float_rz(RS[fk][7]) * qsc[1] * ks3) : NEG_SCORE;
        }

        float o_scale[2];
        #pragma unroll
        for (uint32_t k = 0; k < 2; ++k) {
            float m_prev = m_val[k];
            float m_tmp = NEG_SCORE;
            #pragma unroll
            for (uint32_t fk = 0; fk < 4u; ++fk) {
                float ml = fmaxf(fmaxf(RS_f32[fk][k * 2 + 0], RS_f32[fk][k * 2 + 1]),
                                 fmaxf(RS_f32[fk][k * 2 + 4], RS_f32[fk][k * 2 + 5]));
                m_tmp = fmaxf(m_tmp, ml);
            }
            m_tmp -= S_FP8_OFFSET_64;
            m_tmp = fmaxf(m_tmp, __shfl_xor_sync(0xffffffffu, m_tmp, 1));
            m_tmp = fmaxf(m_tmp, __shfl_xor_sync(0xffffffffu, m_tmp, 2));
            m_val[k] = fmaxf(m_val[k], m_tmp);
            o_scale[k] = ptx_exp2(m_prev - m_val[k]);
            d_val[k] *= o_scale[k];

            float neg_m = -m_val[k];
            #pragma unroll
            for (uint32_t fk = 0; fk < 4u; ++fk) {
                RS_f32[fk][k * 2 + 0] = ptx_exp2(RS_f32[fk][k * 2 + 0] + neg_m);
                RS_f32[fk][k * 2 + 1] = ptx_exp2(RS_f32[fk][k * 2 + 1] + neg_m);
                RS_f32[fk][k * 2 + 4] = ptx_exp2(RS_f32[fk][k * 2 + 4] + neg_m);
                RS_f32[fk][k * 2 + 5] = ptx_exp2(RS_f32[fk][k * 2 + 5] + neg_m);
            }
        }
        #pragma unroll
        for (uint32_t fk = 0; fk < 4u; ++fk) {
            d_val[0] += RS_f32[fk][0] + RS_f32[fk][1] + RS_f32[fk][4] + RS_f32[fk][5];
            d_val[1] += RS_f32[fk][2] + RS_f32[fk][3] + RS_f32[fk][6] + RS_f32[fk][7];
        }

        uint32_t RS_f8[2][4];
        #pragma unroll
        for (uint32_t fk = 0; fk < 2u; ++fk) {
            floatx4_to_e4m3x4(RS_f8[fk] + 0, RS_f32[fk * 2 + 0] + 0, RS_f32[fk * 2 + 0] + 4);
            floatx4_to_e4m3x4(RS_f8[fk] + 1, RS_f32[fk * 2 + 0] + 2, RS_f32[fk * 2 + 0] + 6);
            floatx4_to_e4m3x4(RS_f8[fk] + 2, RS_f32[fk * 2 + 1] + 0, RS_f32[fk * 2 + 1] + 4);
            floatx4_to_e4m3x4(RS_f8[fk] + 3, RS_f32[fk * 2 + 1] + 2, RS_f32[fk * 2 + 1] + 6);
        }

        uint32_t RO_f16[8][4];
        {
            uint32_t voff = sV.offset(v_row_base, v_col_base);
            #pragma unroll
            for (uint32_t fv = 0; fv < 8u; ++fv) {
                uint32_t RV[4];
                ldmatrix_x4(RV, sV.base + voff);
                mma_f8f16_m16n16k32<MMAMode::kInit>(RO_f16[fv], RS_f8[0], RV);
                voff = sV.adv_row<16>(voff);
            }
            voff = sV.offset(v_row_base, v_col_base + 2u);
            #pragma unroll
            for (uint32_t fv = 0; fv < 8u; ++fv) {
                uint32_t RV[4];
                ldmatrix_x4(RV, sV.base + voff);
                mma_f8f16_m16n16k32<MMAMode::kInplaceUpdate>(RO_f16[fv], RS_f8[1], RV);
                voff = sV.adv_row<16>(voff);
            }
        }
        #pragma unroll
        for (uint32_t fv = 0; fv < 8u; ++fv) {
            float tmp[2];
            unpack_half2_to_float(tmp, RO_f16[fv][0]);
            RO[fv][0] = fmaf(RO[fv][0], o_scale[0], tmp[0]);
            RO[fv][1] = fmaf(RO[fv][1], o_scale[0], tmp[1]);
            unpack_half2_to_float(tmp, RO_f16[fv][1]);
            RO[fv][2] = fmaf(RO[fv][2], o_scale[1], tmp[0]);
            RO[fv][3] = fmaf(RO[fv][3], o_scale[1], tmp[1]);
            unpack_half2_to_float(tmp, RO_f16[fv][2]);
            RO[fv][4] = fmaf(RO[fv][4], o_scale[0], tmp[0]);
            RO[fv][5] = fmaf(RO[fv][5], o_scale[0], tmp[1]);
            unpack_half2_to_float(tmp, RO_f16[fv][3]);
            RO[fv][6] = fmaf(RO[fv][6], o_scale[1], tmp[0]);
            RO[fv][7] = fmaf(RO[fv][7], o_scale[1], tmp[1]);
        }
        __syncthreads();
    }
}

// =========================================================================
// 3. Dense SM89 Kernel: P5 (BQ=64, BK=128, W16, 4w, 3 CTAs/SM, <=168 regs, 0 spill)
//    Consumes HND K_int8 [H, Tp, 128] & HND V_fp8 [H, 128, Tp] (Tp multiple of 128)
// =========================================================================

__global__ void __launch_bounds__(128, 3)
sm89_dense_fp8_pv_p5_kernel(
    const int8_t* __restrict__ Q,          // [1, S, H, 128] NHD
    const float* __restrict__ Q_scale,     // [1, S, H] NHD per-token
    const int8_t* __restrict__ K,          // [H, Tp, 128] HND
    const float* __restrict__ K_scale,     // [H, NTB64, 4]
    const int8_t* __restrict__ V,          // [H, 128, Tp] HND 16-row permuted fp8
    const float* __restrict__ V_scale,     // [H, 128]
    nv_bfloat16* __restrict__ O,           // [1, S, H, 128] BF16 NHD
    uint32_t seq_len,
    uint32_t tp,
    uint32_t num_heads,
    uint32_t ntb64,
    float sm_scale)
{
    constexpr uint32_t CTA_K = 128;
    constexpr uint32_t K_BYTES = CTA_K * HEAD_DIM; // 16384 B

    extern __shared__ int8_t smem[];
    const uint32_t lane_id = threadIdx.x;
    const uint32_t warp_id = threadIdx.y;
    const uint32_t bx = blockIdx.x;
    const uint32_t head_id = blockIdx.y;

    uint32_t RQ[4][4];
    {
        float dummy_qsc[2];
        load_q_q64_to_regs(smem, Q, Q_scale, RQ, dummy_qsc, bx, head_id, seq_len, num_heads, warp_id, lane_id, sm_scale * LOG2E);
    }

    const uint32_t num_iters = (seq_len + 127u) >> 7;
    const float orig_sm_scale = sm_scale * LOG2E;

    float RO[8][8];
    #pragma unroll
    for (uint32_t fv = 0; fv < 8; ++fv)
        #pragma unroll
        for (uint32_t k = 0; k < 8; ++k) RO[fv][k] = 0.0f;
    float m_val[2] = {NEG_SCORE, NEG_SCORE};
    float d_val[2] = {0.0f, 0.0f};

    Smem<SwizzleMode::k128B, 8> smem_K(smem);
    Smem<SwizzleMode::k128B, 8> smem_V(smem + K_BYTES);

    auto load_k = [&](uint32_t it) {
        const uint32_t k_load_row = 32u * warp_id + (lane_id >> 3);
        const int8_t* kp = K + static_cast<size_t>(head_id) * tp * HEAD_DIM
                             + (it * CTA_K + k_load_row) * HEAD_DIM + (lane_id & 7u) * 16u;
        uint32_t koff = smem_K.offset(k_load_row, lane_id & 7u);
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            cp_load128(smem_K.base + koff, kp);
            kp += 4u * HEAD_DIM;
            koff = smem_K.adv_row<4>(koff);
        }
        cp_commit();
    };
    auto load_v = [&](uint32_t it) {
        const uint32_t v_load_d = 32u * warp_id + (lane_id >> 3);
        const int8_t* vp = V + static_cast<size_t>(head_id) * HEAD_DIM * tp
                             + v_load_d * tp + it * CTA_K + (lane_id & 7u) * 16u;
        uint32_t voff = smem_V.offset(v_load_d, lane_id & 7u);
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            cp_load128(smem_V.base + voff, vp);
            vp += 4u * tp;
            voff = smem_V.adv_row<4>(voff);
        }
        cp_commit();
    };

    if (num_iters > 0u) {
        load_k(0u);
        load_v(0u);
    }

    for (uint32_t iter = 0u; iter < num_iters; ++iter) {
        const bool is_last = (iter + 1u == num_iters);
        cp_wait<1>();
        __syncthreads();

        int32_t RS[8][8];
        {
            uint32_t koff = smem_K.offset((lane_id & 7u) + ((lane_id >> 4) * 8u), (lane_id >> 3) & 1u);
            uint32_t RK[4];
            #pragma unroll
            for (uint32_t fk = 0; fk < 8u; ++fk) {
                ldmatrix_x4(RK, smem_K.base + koff);
                koff = smem_K.adv_row<16>(koff);
                mma_s8_m16n16k32<MMAMode::kInit>(RS[fk], RQ[0], RK);
            }
            koff = smem_K.adv_col<2>(koff - (8u * 16u * 8u), 0);
            #pragma unroll
            for (uint32_t ki = 1u; ki < 4u; ++ki) {
                #pragma unroll
                for (uint32_t fk = 0; fk < 8u; ++fk) {
                    ldmatrix_x4(RK, smem_K.base + koff);
                    koff = smem_K.adv_row<16>(koff);
                    mma_s8_m16n16k32<MMAMode::kInplaceUpdate>(RS[fk], RQ[ki], RK);
                }
                koff = smem_K.adv_col<2>(koff - (8u * 16u * 8u), ki);
            }
        }

        const uint32_t kb0 = iter * 2u;
        const uint32_t kb1 = (kb0 + 1u < ntb64) ? (kb0 + 1u) : kb0;
        const float* ks_head = K_scale + static_cast<size_t>(head_id) * (ntb64 * 4u) + (lane_id & 3u);
        const float ks0 = ks_head[kb0 * 4u];
        const float ks1 = ks_head[kb1 * 4u];

        float RS_f32[8][8];
        #pragma unroll
        for (uint32_t fk = 0; fk < 8u; ++fk)
            #pragma unroll
            for (uint32_t k = 0; k < 8u; ++k) RS_f32[fk][k] = __int2float_rz(RS[fk][k]);

        float o_scale[2];
        #pragma unroll
        for (uint32_t k = 0; k < 2u; ++k) {
            const uint32_t r_k = min(bx * 64u + warp_id * 16u + (lane_id >> 2) + k * 8u, seq_len - 1u);
            const float qsc_k = Q_scale[static_cast<size_t>(r_k) * num_heads + head_id] * orig_sm_scale;
            const float sm0 = fmaxf(qsc_k * ks0, 1e-12f);
            const float sm1 = fmaxf(qsc_k * ks1, 1e-12f);

            if (is_last) {
                const uint32_t k_idx_base = iter * CTA_K + 2u * (lane_id & 3u);
                const float m0 = NEG_SCORE / sm0;
                const float m1 = NEG_SCORE / sm1;
                #pragma unroll
                for (uint32_t fk = 0; fk < 8u; ++fk) {
                    const float mv = (fk < 4u) ? m0 : m1;
                    const uint32_t base_j = k_idx_base + fk * 16u;
                    if (base_j + 0u >= seq_len) RS_f32[fk][k * 2 + 0] = mv;
                    if (base_j + 1u >= seq_len) RS_f32[fk][k * 2 + 1] = mv;
                    if (base_j + 8u >= seq_len) RS_f32[fk][k * 2 + 4] = mv;
                    if (base_j + 9u >= seq_len) RS_f32[fk][k * 2 + 5] = mv;
                }
            }

            const float m_prev = m_val[k];
            float mt0 = NEG_SCORE, mt1 = NEG_SCORE;
            #pragma unroll
            for (uint32_t fk = 0; fk < 4u; ++fk) {
                float ml = fmaxf(fmaxf(RS_f32[fk][k * 2 + 0], RS_f32[fk][k * 2 + 1]),
                                 fmaxf(RS_f32[fk][k * 2 + 4], RS_f32[fk][k * 2 + 5]));
                mt0 = fmaxf(mt0, ml);
            }
            #pragma unroll
            for (uint32_t fk = 4u; fk < 8u; ++fk) {
                float ml = fmaxf(fmaxf(RS_f32[fk][k * 2 + 0], RS_f32[fk][k * 2 + 1]),
                                 fmaxf(RS_f32[fk][k * 2 + 4], RS_f32[fk][k * 2 + 5]));
                mt1 = fmaxf(mt1, ml);
            }
            float m_tmp = fmaxf(fmaf(mt0, sm0, -S_FP8_OFFSET_128), fmaf(mt1, sm1, -S_FP8_OFFSET_128));
            m_tmp = fmaxf(m_tmp, __shfl_xor_sync(0xffffffffu, m_tmp, 1));
            m_tmp = fmaxf(m_tmp, __shfl_xor_sync(0xffffffffu, m_tmp, 2));
            m_val[k] = fmaxf(m_val[k], m_tmp);
            o_scale[k] = ptx_exp2(m_prev - m_val[k]);
            d_val[k] *= o_scale[k];

            const float neg_m = -m_val[k];
            #pragma unroll
            for (uint32_t fk = 0; fk < 4u; ++fk) {
                RS_f32[fk][k * 2 + 0] = ptx_exp2(fmaf(RS_f32[fk][k * 2 + 0], sm0, neg_m));
                RS_f32[fk][k * 2 + 1] = ptx_exp2(fmaf(RS_f32[fk][k * 2 + 1], sm0, neg_m));
                RS_f32[fk][k * 2 + 4] = ptx_exp2(fmaf(RS_f32[fk][k * 2 + 4], sm0, neg_m));
                RS_f32[fk][k * 2 + 5] = ptx_exp2(fmaf(RS_f32[fk][k * 2 + 5], sm0, neg_m));
                d_val[k] += RS_f32[fk][k * 2 + 0] + RS_f32[fk][k * 2 + 1] + RS_f32[fk][k * 2 + 4] + RS_f32[fk][k * 2 + 5];
            }
            #pragma unroll
            for (uint32_t fk = 4u; fk < 8u; ++fk) {
                RS_f32[fk][k * 2 + 0] = ptx_exp2(fmaf(RS_f32[fk][k * 2 + 0], sm1, neg_m));
                RS_f32[fk][k * 2 + 1] = ptx_exp2(fmaf(RS_f32[fk][k * 2 + 1], sm1, neg_m));
                RS_f32[fk][k * 2 + 4] = ptx_exp2(fmaf(RS_f32[fk][k * 2 + 4], sm1, neg_m));
                RS_f32[fk][k * 2 + 5] = ptx_exp2(fmaf(RS_f32[fk][k * 2 + 5], sm1, neg_m));
                d_val[k] += RS_f32[fk][k * 2 + 0] + RS_f32[fk][k * 2 + 1] + RS_f32[fk][k * 2 + 4] + RS_f32[fk][k * 2 + 5];
            }
        }

        uint32_t RS_f8[4][4];
        #pragma unroll
        for (uint32_t fk = 0; fk < 4u; ++fk) {
            floatx4_to_e4m3x4(RS_f8[fk] + 0, RS_f32[fk * 2 + 0] + 0, RS_f32[fk * 2 + 0] + 4);
            floatx4_to_e4m3x4(RS_f8[fk] + 1, RS_f32[fk * 2 + 0] + 2, RS_f32[fk * 2 + 0] + 6);
            floatx4_to_e4m3x4(RS_f8[fk] + 2, RS_f32[fk * 2 + 1] + 0, RS_f32[fk * 2 + 1] + 4);
            floatx4_to_e4m3x4(RS_f8[fk] + 3, RS_f32[fk * 2 + 1] + 2, RS_f32[fk * 2 + 1] + 6);
        }

        // Launch next K prefetch AFTER RS_f32 is dead (-48 live regs!), still overlapping full PV!
        __syncthreads();
        if (!is_last) {
            load_k(iter + 1u);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        uint32_t RO_f16[8][4];
        {
            const uint32_t v_row_base = (lane_id & 7u) + ((lane_id >> 4) * 8u);
            const uint32_t v_col_base = (lane_id >> 3) & 1u;
            uint32_t voff = smem_V.offset(v_row_base, v_col_base);
            #pragma unroll
            for (uint32_t fv = 0; fv < 8u; ++fv) {
                uint32_t RV[4];
                ldmatrix_x4(RV, smem_V.base + voff);
                mma_f8f16_m16n16k32<MMAMode::kInit>(RO_f16[fv], RS_f8[0], RV);
                voff = smem_V.adv_row<16>(voff);
            }
            #pragma unroll
            for (uint32_t fk = 1u; fk < 4u; ++fk) {
                voff = smem_V.offset(v_row_base, v_col_base + fk * 2u);
                #pragma unroll
                for (uint32_t fv = 0; fv < 8u; ++fv) {
                    uint32_t RV[4];
                    ldmatrix_x4(RV, smem_V.base + voff);
                    mma_f8f16_m16n16k32<MMAMode::kInplaceUpdate>(RO_f16[fv], RS_f8[fk], RV);
                    voff = smem_V.adv_row<16>(voff);
                }
            }
        }
        __syncthreads();
        if (!is_last) load_v(iter + 1u);

        #pragma unroll
        for (uint32_t fv = 0; fv < 8u; ++fv) {
            float tmp[2];
            unpack_half2_to_float(tmp, RO_f16[fv][0]);
            RO[fv][0] = fmaf(RO[fv][0], o_scale[0], tmp[0]);
            RO[fv][1] = fmaf(RO[fv][1], o_scale[0], tmp[1]);
            unpack_half2_to_float(tmp, RO_f16[fv][1]);
            RO[fv][2] = fmaf(RO[fv][2], o_scale[1], tmp[0]);
            RO[fv][3] = fmaf(RO[fv][3], o_scale[1], tmp[1]);
            unpack_half2_to_float(tmp, RO_f16[fv][2]);
            RO[fv][4] = fmaf(RO[fv][4], o_scale[0], tmp[0]);
            RO[fv][5] = fmaf(RO[fv][5], o_scale[0], tmp[1]);
            unpack_half2_to_float(tmp, RO_f16[fv][3]);
            RO[fv][6] = fmaf(RO[fv][6], o_scale[1], tmp[0]);
            RO[fv][7] = fmaf(RO[fv][7], o_scale[1], tmp[1]);
        }
    }

    store_o_q64_bf16(smem, RO, d_val, V_scale, O, bx, head_id, seq_len, num_heads, warp_id, lane_id);
}

// =========================================================================
// 4. Block-Sparse SM89 Engine 2C (P3): BQ=64, BK=64, 2-stage DB, 3 CTAs/SM
//    Full sol_route tail handover + optional token_aug + arbitrary T & blk_cnt==0
// =========================================================================

__global__ void __launch_bounds__(128, 3)
sm89_sparse_fp8_pv_p3_kernel(
    const int8_t* __restrict__ Q,             // [1, T, H, 128] NHD int8
    const float* __restrict__ Q_scale,        // [1, T, H] fp32 per-token
    const int8_t* __restrict__ K,             // [H, Tp, 128] HND int8
    const float* __restrict__ K_scale,        // [H, NTB, 4] fp32
    const int8_t* __restrict__ V,             // [H, 128, Tp] HND 16-row permuted fp8_e4m3
    const float* __restrict__ V_scale,        // [H, 128] fp32
    const uint16_t* __restrict__ blk_idx,     // [H, NQ, NTB]
    const int32_t* __restrict__ blk_cnt,      // [H, NQ]
    const __nv_bfloat16* __restrict__ o_part, // [H, NQ, 128] or nullptr
    const float* __restrict__ m_part,         // [H, NQ] or nullptr
    const float* __restrict__ l_part,         // [H, NQ] or nullptr
    const int8_t* __restrict__ vRow_fp8,      // [H, Tp, 128] or nullptr
    const uint32_t* __restrict__ tok_idx,     // [H, NG, n_tok] or nullptr
    const int32_t* __restrict__ tok_cnt,      // [H, NG] or nullptr
    nv_bfloat16* __restrict__ O,              // [1, T, H, 128] BF16 NHD
    uint32_t seq_len,
    uint32_t tp,
    uint32_t num_heads,
    uint32_t nq,
    uint32_t ntb,
    uint32_t n_tok,
    float sm_scale)
{
    constexpr uint32_t CTA_K = 64;
    constexpr uint32_t K_BYTES = CTA_K * HEAD_DIM; // 8192 B
    constexpr uint32_t STAGE_BYTES = 16384;        // 8KB K + 8KB V; 2 stages = 32KB

    extern __shared__ int8_t smem[];
    const uint32_t lane_id = threadIdx.x;
    const uint32_t warp_id = threadIdx.y;
    const uint32_t bx = blockIdx.x;
    const uint32_t head_id = blockIdx.y;

    uint32_t RQ[4][4];
    float qsc[2];
    load_q_q64_to_regs(smem, Q, Q_scale, RQ, qsc, bx, head_id, seq_len, num_heads, warp_id, lane_id, sm_scale * LOG2E);

    const size_t qb_slot = static_cast<size_t>(head_id) * nq + bx;
    const uint16_t* my_blk_idx = blk_idx + qb_slot * ntb;
    const uint32_t num_iters = static_cast<uint32_t>(max(0, blk_cnt[qb_slot]));
    const float* k_scale_head = K_scale + static_cast<size_t>(head_id) * (ntb * 4u) + (lane_id & 3u);

    float RO[8][8];
    float m_val[2], d_val[2];
    init_from_sol_tail(RO, m_val, d_val, o_part, m_part, l_part, qb_slot, lane_id);

    Smem<SwizzleMode::k128B, 8> smem_K0(smem);
    Smem<SwizzleMode::k64B,  4> smem_V0(smem + K_BYTES);
    Smem<SwizzleMode::k128B, 8> smem_K1(smem + STAGE_BYTES);
    Smem<SwizzleMode::k64B,  4> smem_V1(smem + STAGE_BYTES + K_BYTES);

    const uint32_t k_load_row = 16u * warp_id + (lane_id >> 3);
    const uint32_t k_smem_off = smem_K0.offset(k_load_row, lane_id & 7u);
    const uint32_t v_load_d = 32u * warp_id + (lane_id >> 2);
    const uint32_t v_smem_off = smem_V0.offset(v_load_d, lane_id & 3u);
    const uint32_t k_mma_off_base = smem_K0.offset((lane_id & 7u) + ((lane_id >> 4) * 8u), (lane_id >> 3) & 1u);
    const uint32_t v_row_base = (lane_id & 7u) + ((lane_id >> 4) * 8u);
    const uint32_t v_col_base = (lane_id >> 3) & 1u;

    const int8_t* K_head_base = K + static_cast<size_t>(head_id) * tp * HEAD_DIM + static_cast<size_t>(k_load_row) * HEAD_DIM + (lane_id & 7u) * 16u;
    const int8_t* V_head_base = V + static_cast<size_t>(head_id) * HEAD_DIM * tp + static_cast<size_t>(v_load_d) * tp + (lane_id & 3u) * 16u;

    auto stage_kv = [&](uint32_t kb_id, uint32_t st) {
        b128_t* sK_base = (st == 0u) ? smem_K0.base : smem_K1.base;
        b128_t* sV_base = (st == 0u) ? smem_V0.base : smem_V1.base;
        const int8_t* kp = K_head_base + static_cast<size_t>(kb_id) * CTA_K * HEAD_DIM;
        uint32_t koff = k_smem_off;
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            cp_load128(sK_base + koff, kp);
            kp += 4u * HEAD_DIM;
            koff = smem_K0.adv_row<4>(koff);
        }
        const int8_t* vp = V_head_base + kb_id * CTA_K;
        uint32_t voff = v_smem_off;
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            cp_load128(sV_base + voff, vp);
            vp += static_cast<size_t>(8u) * tp;
            voff = smem_V0.adv_row<8>(voff);
        }
        cp_commit();
    };

    if (num_iters > 0u) {
        stage_kv(static_cast<uint32_t>(my_blk_idx[0]), 0u);
    }

    for (uint32_t iter = 0u; iter < num_iters; ++iter) {
        const uint32_t cur = iter & 1u;
        const uint32_t nxt = cur ^ 1u;
        const uint32_t kb_cur = static_cast<uint32_t>(my_blk_idx[iter]);
        const bool is_tail_blk = ((kb_cur + 1u) * CTA_K > seq_len);

        if (iter + 1u < num_iters) {
            stage_kv(static_cast<uint32_t>(my_blk_idx[iter + 1u]), nxt);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        b128_t* sK_base = (cur == 0u) ? smem_K0.base : smem_K1.base;
        b128_t* sV_base = (cur == 0u) ? smem_V0.base : smem_V1.base;

        int32_t RS[4][8];
        {
            uint32_t koff = k_mma_off_base;
            uint32_t RK[4];
            #pragma unroll
            for (uint32_t fk = 0; fk < 4u; ++fk) {
                ldmatrix_x4(RK, sK_base + koff);
                koff = smem_K0.adv_row<16>(koff);
                mma_s8_m16n16k32<MMAMode::kInit>(RS[fk], RQ[0], RK);
            }
            koff = smem_K0.adv_col<2>(koff - (4u * 16u * 8u), 0);
            #pragma unroll
            for (uint32_t ki = 1u; ki < 4u; ++ki) {
                #pragma unroll
                for (uint32_t fk = 0; fk < 4u; ++fk) {
                    ldmatrix_x4(RK, sK_base + koff);
                    koff = smem_K0.adv_row<16>(koff);
                    mma_s8_m16n16k32<MMAMode::kInplaceUpdate>(RS[fk], RQ[ki], RK);
                }
                koff = smem_K0.adv_col<2>(koff - (4u * 16u * 8u), ki);
            }
        }

        const float ks = k_scale_head[kb_cur * 4u];
        const float sm_r0 = fmaxf(qsc[0] * ks, 1e-12f);
        const float sm_r1 = fmaxf(qsc[1] * ks, 1e-12f);

        float RS_f32[4][8];
        #pragma unroll
        for (uint32_t fk = 0; fk < 4u; ++fk)
            #pragma unroll
            for (uint32_t k = 0; k < 8u; ++k) RS_f32[fk][k] = __int2float_rz(RS[fk][k]);

        if (is_tail_blk) {
            const uint32_t k_idx_base = kb_cur * CTA_K + 2u * (lane_id & 3u);
            const float m0 = NEG_SCORE / sm_r0;
            const float m1 = NEG_SCORE / sm_r1;
            #pragma unroll
            for (uint32_t fk = 0; fk < 4u; ++fk) {
                #pragma unroll
                for (uint32_t k = 0; k < 8u; ++k) {
                    const uint32_t kv_idx = k_idx_base + fk * 16u + 8u * (k >> 2) + (k & 1u);
                    if (kv_idx >= seq_len) RS_f32[fk][k] = ((k & 2u) != 0u) ? m1 : m0;
                }
            }
        }

        float o_scale[2];
        #pragma unroll
        for (uint32_t k = 0; k < 2u; ++k) {
            const float cur_sm = (k == 0u) ? sm_r0 : sm_r1;
            const float m_prev = m_val[k];
            float m_tmp = NEG_SCORE;
            #pragma unroll
            for (uint32_t fk = 0; fk < 4u; ++fk) {
                float ml = fmaxf(fmaxf(RS_f32[fk][k * 2 + 0], RS_f32[fk][k * 2 + 1]),
                                 fmaxf(RS_f32[fk][k * 2 + 4], RS_f32[fk][k * 2 + 5]));
                m_tmp = fmaxf(m_tmp, ml);
            }
            m_tmp = fmaf(m_tmp, cur_sm, -S_FP8_OFFSET_64);
            m_tmp = fmaxf(m_tmp, __shfl_xor_sync(0xffffffffu, m_tmp, 1));
            m_tmp = fmaxf(m_tmp, __shfl_xor_sync(0xffffffffu, m_tmp, 2));
            m_val[k] = fmaxf(m_val[k], m_tmp);
            o_scale[k] = ptx_exp2(m_prev - m_val[k]);
            d_val[k] *= o_scale[k];

            const float neg_m = -m_val[k];
            #pragma unroll
            for (uint32_t fk = 0; fk < 4u; ++fk) {
                RS_f32[fk][k * 2 + 0] = ptx_exp2(fmaf(RS_f32[fk][k * 2 + 0], cur_sm, neg_m));
                RS_f32[fk][k * 2 + 1] = ptx_exp2(fmaf(RS_f32[fk][k * 2 + 1], cur_sm, neg_m));
                RS_f32[fk][k * 2 + 4] = ptx_exp2(fmaf(RS_f32[fk][k * 2 + 4], cur_sm, neg_m));
                RS_f32[fk][k * 2 + 5] = ptx_exp2(fmaf(RS_f32[fk][k * 2 + 5], cur_sm, neg_m));
            }
        }
        #pragma unroll
        for (uint32_t fk = 0; fk < 4u; ++fk) {
            d_val[0] += RS_f32[fk][0] + RS_f32[fk][1] + RS_f32[fk][4] + RS_f32[fk][5];
            d_val[1] += RS_f32[fk][2] + RS_f32[fk][3] + RS_f32[fk][6] + RS_f32[fk][7];
        }

        uint32_t RS_f8[2][4];
        #pragma unroll
        for (uint32_t fk = 0; fk < 2u; ++fk) {
            floatx4_to_e4m3x4(RS_f8[fk] + 0, RS_f32[fk * 2 + 0] + 0, RS_f32[fk * 2 + 0] + 4);
            floatx4_to_e4m3x4(RS_f8[fk] + 1, RS_f32[fk * 2 + 0] + 2, RS_f32[fk * 2 + 0] + 6);
            floatx4_to_e4m3x4(RS_f8[fk] + 2, RS_f32[fk * 2 + 1] + 0, RS_f32[fk * 2 + 1] + 4);
            floatx4_to_e4m3x4(RS_f8[fk] + 3, RS_f32[fk * 2 + 1] + 2, RS_f32[fk * 2 + 1] + 6);
        }

        uint32_t RO_f16[8][4];
        {
            uint32_t voff = smem_V0.offset(v_row_base, v_col_base);
            #pragma unroll
            for (uint32_t fv = 0; fv < 8u; ++fv) {
                uint32_t RV[4];
                ldmatrix_x4(RV, sV_base + voff);
                mma_f8f16_m16n16k32<MMAMode::kInit>(RO_f16[fv], RS_f8[0], RV);
                voff = smem_V0.adv_row<16>(voff);
            }
            voff = smem_V0.offset(v_row_base, v_col_base + 2u);
            #pragma unroll
            for (uint32_t fv = 0; fv < 8u; ++fv) {
                uint32_t RV[4];
                ldmatrix_x4(RV, sV_base + voff);
                mma_f8f16_m16n16k32<MMAMode::kInplaceUpdate>(RO_f16[fv], RS_f8[1], RV);
                voff = smem_V0.adv_row<16>(voff);
            }
        }

        #pragma unroll
        for (uint32_t fv = 0; fv < 8u; ++fv) {
            float tmp[2];
            unpack_half2_to_float(tmp, RO_f16[fv][0]);
            RO[fv][0] = fmaf(RO[fv][0], o_scale[0], tmp[0]);
            RO[fv][1] = fmaf(RO[fv][1], o_scale[0], tmp[1]);
            unpack_half2_to_float(tmp, RO_f16[fv][1]);
            RO[fv][2] = fmaf(RO[fv][2], o_scale[1], tmp[0]);
            RO[fv][3] = fmaf(RO[fv][3], o_scale[1], tmp[1]);
            unpack_half2_to_float(tmp, RO_f16[fv][2]);
            RO[fv][4] = fmaf(RO[fv][4], o_scale[0], tmp[0]);
            RO[fv][5] = fmaf(RO[fv][5], o_scale[0], tmp[1]);
            unpack_half2_to_float(tmp, RO_f16[fv][3]);
            RO[fv][6] = fmaf(RO[fv][6], o_scale[1], tmp[0]);
            RO[fv][7] = fmaf(RO[fv][7], o_scale[1], tmp[1]);
        }
        __syncthreads();
    }

    if (n_tok > 0u) {
        run_token_aug_tiles(
            smem, RQ, qsc, RO, m_val, d_val,
            K, K_scale, vRow_fp8, tok_idx, tok_cnt, n_tok,
            bx, head_id, tp, nq, ntb, warp_id, lane_id);
    }

    store_o_q64_bf16(smem, RO, d_val, V_scale, O, bx, head_id, seq_len, num_heads, warp_id, lane_id);
}

// =========================================================================
// 5. Block-Sparse SM89 Engine 2C (P5 Paired-Block): BQ=64, BK=128, 3 CTAs/SM
//    Automatically pairs ANY two routed blocks (kb0=idx[2p], kb1=idx[2p+1]) into
//    one 128-key tile to halve FP16->FP32 flush & push 93-95 TOPS; odd tail cleanly masked!
// =========================================================================

__global__ void __launch_bounds__(128, 3)
sm89_sparse_fp8_pv_p5_kernel(
    const int8_t* __restrict__ Q,
    const float* __restrict__ Q_scale,
    const int8_t* __restrict__ K,
    const float* __restrict__ K_scale,
    const int8_t* __restrict__ V,
    const float* __restrict__ V_scale,
    const uint16_t* __restrict__ blk_idx,
    const int32_t* __restrict__ blk_cnt,
    const __nv_bfloat16* __restrict__ o_part,
    const float* __restrict__ m_part,
    const float* __restrict__ l_part,
    const int8_t* __restrict__ vRow_fp8,
    const uint32_t* __restrict__ tok_idx,
    const int32_t* __restrict__ tok_cnt,
    nv_bfloat16* __restrict__ O,
    uint32_t seq_len,
    uint32_t tp,
    uint32_t num_heads,
    uint32_t nq,
    uint32_t ntb,
    uint32_t n_tok,
    float sm_scale)
{
    constexpr uint32_t K_BYTES = 128u * HEAD_DIM; // 16384 B

    extern __shared__ int8_t smem[];
    const uint32_t lane_id = threadIdx.x;
    const uint32_t warp_id = threadIdx.y;
    const uint32_t bx = blockIdx.x;
    const uint32_t head_id = blockIdx.y;

    uint32_t RQ[4][4];
    {
        float dummy_qsc[2];
        load_q_q64_to_regs(smem, Q, Q_scale, RQ, dummy_qsc, bx, head_id, seq_len, num_heads, warp_id, lane_id, sm_scale);
    }

    uint32_t n_blocks;
    float RO[8][8];
    float m_val[2], d_val[2];
    {
        const size_t qb_slot = static_cast<size_t>(head_id) * nq + bx;
        n_blocks = static_cast<uint32_t>(max(0, blk_cnt[qb_slot]));
        init_from_sol_tail(RO, m_val, d_val, o_part, m_part, l_part, qb_slot, lane_id);
    }

    Smem<SwizzleMode::k128B, 8> smem_K(smem);
    Smem<SwizzleMode::k128B, 8> smem_V(smem + K_BYTES);

    auto load_k_pair = [&](uint32_t i0) {
        const uint16_t* my_blk = blk_idx + (static_cast<size_t>(head_id) * nq + bx) * ntb;
        const uint32_t k_row_in_64 = 16u * warp_id + (lane_id >> 3);
        const int8_t* K_head = K + static_cast<size_t>(head_id) * tp * HEAD_DIM
                                 + k_row_in_64 * HEAD_DIM + (lane_id & 7u) * 16u;
        {
            const uint32_t kb0 = static_cast<uint32_t>(my_blk[i0]);
            const int8_t* kp = K_head + kb0 * 64u * HEAD_DIM;
            uint32_t off = smem_K.offset(k_row_in_64, lane_id & 7u);
            #pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) {
                cp_load128(smem_K.base + off, kp);
                kp += 4u * HEAD_DIM;
                off = smem_K.adv_row<4>(off);
            }
        }
        {
            const bool has1 = (i0 + 1u < n_blocks);
            const uint32_t kb1 = has1 ? static_cast<uint32_t>(my_blk[i0 + 1u]) : 0u;
            const int8_t* kp = K_head + kb1 * 64u * HEAD_DIM;
            uint32_t off = smem_K.offset(64u + k_row_in_64, lane_id & 7u);
            #pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) {
                cp_pred_load128_zero(smem_K.base + off, kp, has1);
                kp += 4u * HEAD_DIM;
                off = smem_K.adv_row<4>(off);
            }
        }
        cp_commit();
    };

    auto load_v_pair = [&](uint32_t i0) {
        const uint16_t* my_blk = blk_idx + (static_cast<size_t>(head_id) * nq + bx) * ntb;
        const uint32_t v_lane_c = lane_id & 7u;
        const bool v_is_hi = (v_lane_c >= 4u);
        const bool has1 = (i0 + 1u < n_blocks);
        const uint32_t kb = v_is_hi ? (has1 ? static_cast<uint32_t>(my_blk[i0 + 1u]) : 0u)
                                    : static_cast<uint32_t>(my_blk[i0]);
        const bool pred = (!v_is_hi) || has1;
        const uint32_t v_load_d = 32u * warp_id + (lane_id >> 3);
        const int8_t* vp = V + static_cast<size_t>(head_id) * HEAD_DIM * tp
                             + v_load_d * tp + (v_lane_c & 3u) * 16u + kb * 64u;
        uint32_t voff = smem_V.offset(v_load_d, v_lane_c);
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            cp_pred_load128_zero(smem_V.base + voff, vp, pred);
            vp += 4u * tp;
            voff = smem_V.adv_row<4>(voff);
        }
        cp_commit();
    };

    if (n_blocks > 0u) {
        load_k_pair(0u);
        load_v_pair(0u);
    }

    for (uint32_t i0 = 0u; i0 < n_blocks; i0 += 2u) {
        cp_wait<1>();
        __syncthreads();

        int32_t RS[8][8];
        {
            uint32_t koff = smem_K.offset((lane_id & 7u) + ((lane_id >> 4) * 8u), (lane_id >> 3) & 1u);
            uint32_t RK[4];
            #pragma unroll
            for (uint32_t fk = 0; fk < 8u; ++fk) {
                ldmatrix_x4(RK, smem_K.base + koff);
                koff = smem_K.adv_row<16>(koff);
                mma_s8_m16n16k32<MMAMode::kInit>(RS[fk], RQ[0], RK);
            }
            koff = smem_K.adv_col<2>(koff - (8u * 16u * 8u), 0);
            #pragma unroll
            for (uint32_t ki = 1u; ki < 4u; ++ki) {
                #pragma unroll
                for (uint32_t fk = 0; fk < 8u; ++fk) {
                    ldmatrix_x4(RK, smem_K.base + koff);
                    koff = smem_K.adv_row<16>(koff);
                    mma_s8_m16n16k32<MMAMode::kInplaceUpdate>(RS[fk], RQ[ki], RK);
                }
                koff = smem_K.adv_col<2>(koff - (8u * 16u * 8u), ki);
            }
        }

        float RS_f32[8][8];
        #pragma unroll
        for (uint32_t fk = 0; fk < 8u; ++fk)
            #pragma unroll
            for (uint32_t k = 0; k < 8u; ++k) RS_f32[fk][k] = __int2float_rz(RS[fk][k]);

        float ks0, ks1;
        uint32_t valid_pack;
        {
            const uint16_t* my_blk = blk_idx + (static_cast<size_t>(head_id) * nq + bx) * ntb;
            const uint32_t kb0 = static_cast<uint32_t>(my_blk[i0]);
            const bool has1 = (i0 + 1u < n_blocks);
            const uint32_t kb1 = has1 ? static_cast<uint32_t>(my_blk[i0 + 1u]) : kb0;
            const float* ks_head = K_scale + static_cast<size_t>(head_id) * (ntb * 4u) + (lane_id & 3u);
            ks0 = ks_head[kb0 * 4u];
            ks1 = ks_head[kb1 * 4u];
            const uint32_t v0 = min(64u, seq_len - min(kb0 * 64u, seq_len));
            const uint32_t v1 = has1 ? min(64u, seq_len - min(kb1 * 64u, seq_len)) : 0u;
            valid_pack = v0 | (v1 << 8);
        }

        float o_scale[2];
        uint32_t RS_f8[4][4];
        #pragma unroll
        for (uint32_t k = 0; k < 2u; ++k) {
            const uint32_t r_k = min(bx * 64u + warp_id * 16u + (lane_id >> 2) + k * 8u, seq_len - 1u);
            const float qsc_k = Q_scale[static_cast<size_t>(r_k) * num_heads + head_id] * sm_scale;
            const float sm0 = fmaxf(qsc_k * ks0, 1e-12f);
            const float sm1 = fmaxf(qsc_k * ks1, 1e-12f);

            if (valid_pack != (64u | (64u << 8))) {
                const uint32_t v0 = valid_pack & 0xFFu;
                const uint32_t v1 = valid_pack >> 8;
                const uint32_t col_lane = 2u * (lane_id & 3u);
                const float m0 = NEG_SCORE / sm0;
                const float m1 = NEG_SCORE / sm1;
                #pragma unroll
                for (uint32_t fk = 0; fk < 8u; ++fk) {
                    const uint32_t lim = (fk < 4u) ? v0 : v1;
                    const float mv = (fk < 4u) ? m0 : m1;
                    const uint32_t base_j = (fk & 3u) * 16u + col_lane;
                    if (base_j + 0u >= lim) RS_f32[fk][k * 2 + 0] = mv;
                    if (base_j + 1u >= lim) RS_f32[fk][k * 2 + 1] = mv;
                    if (base_j + 8u >= lim) RS_f32[fk][k * 2 + 4] = mv;
                    if (base_j + 9u >= lim) RS_f32[fk][k * 2 + 5] = mv;
                }
            }

            const float m_prev = m_val[k];
            float mt0 = NEG_SCORE, mt1 = NEG_SCORE;
            #pragma unroll
            for (uint32_t fk = 0; fk < 4u; ++fk) {
                float ml = fmaxf(fmaxf(RS_f32[fk][k * 2 + 0], RS_f32[fk][k * 2 + 1]),
                                 fmaxf(RS_f32[fk][k * 2 + 4], RS_f32[fk][k * 2 + 5]));
                mt0 = fmaxf(mt0, ml);
            }
            #pragma unroll
            for (uint32_t fk = 4u; fk < 8u; ++fk) {
                float ml = fmaxf(fmaxf(RS_f32[fk][k * 2 + 0], RS_f32[fk][k * 2 + 1]),
                                 fmaxf(RS_f32[fk][k * 2 + 4], RS_f32[fk][k * 2 + 5]));
                mt1 = fmaxf(mt1, ml);
            }
            float m_tmp = fmaxf(fmaf(mt0, sm0, -S_FP8_OFFSET_128), fmaf(mt1, sm1, -S_FP8_OFFSET_128));
            m_tmp = fmaxf(m_tmp, __shfl_xor_sync(0xffffffffu, m_tmp, 1));
            m_tmp = fmaxf(m_tmp, __shfl_xor_sync(0xffffffffu, m_tmp, 2));
            m_val[k] = fmaxf(m_val[k], m_tmp);
            o_scale[k] = ptx_exp2(m_prev - m_val[k]);
            d_val[k] *= o_scale[k];

            const float neg_m = -m_val[k];
            #pragma unroll
            for (uint32_t fk = 0; fk < 4u; ++fk) {
                const float cur_sm = (fk < 2u) ? sm0 : sm1;
                float a0 = ptx_exp2(fmaf(RS_f32[fk * 2u + 0u][k * 2 + 0], cur_sm, neg_m));
                float a1 = ptx_exp2(fmaf(RS_f32[fk * 2u + 0u][k * 2 + 1], cur_sm, neg_m));
                float a2 = ptx_exp2(fmaf(RS_f32[fk * 2u + 0u][k * 2 + 4], cur_sm, neg_m));
                float a3 = ptx_exp2(fmaf(RS_f32[fk * 2u + 0u][k * 2 + 5], cur_sm, neg_m));
                d_val[k] += a0 + a1 + a2 + a3;
                RS_f8[fk][k] = float4_to_e4m3x4_val(a0, a1, a2, a3);

                float b0 = ptx_exp2(fmaf(RS_f32[fk * 2u + 1u][k * 2 + 0], cur_sm, neg_m));
                float b1 = ptx_exp2(fmaf(RS_f32[fk * 2u + 1u][k * 2 + 1], cur_sm, neg_m));
                float b2 = ptx_exp2(fmaf(RS_f32[fk * 2u + 1u][k * 2 + 4], cur_sm, neg_m));
                float b3 = ptx_exp2(fmaf(RS_f32[fk * 2u + 1u][k * 2 + 5], cur_sm, neg_m));
                d_val[k] += b0 + b1 + b2 + b3;
                RS_f8[fk][2u + k] = float4_to_e4m3x4_val(b0, b1, b2, b3);
            }
        }

        // Launch next K pair prefetch AFTER RS_f32 is dead (-48 live regs!), still overlapping full PV!
        __syncthreads();
        if (i0 + 2u < n_blocks) {
            load_k_pair(i0 + 2u);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        uint32_t RO_f16[8][4];
        {
            const uint32_t v_row_base = (lane_id & 7u) + ((lane_id >> 4) * 8u);
            const uint32_t v_col_base = (lane_id >> 3) & 1u;
            uint32_t voff = smem_V.offset(v_row_base, v_col_base);
            #pragma unroll
            for (uint32_t fv = 0; fv < 8u; ++fv) {
                uint32_t RV[4];
                ldmatrix_x4(RV, smem_V.base + voff);
                mma_f8f16_m16n16k32<MMAMode::kInit>(RO_f16[fv], RS_f8[0], RV);
                voff = smem_V.adv_row<16>(voff);
            }
            #pragma unroll
            for (uint32_t fk = 1u; fk < 4u; ++fk) {
                voff = smem_V.offset(v_row_base, v_col_base + fk * 2u);
                #pragma unroll
                for (uint32_t fv = 0; fv < 8u; ++fv) {
                    uint32_t RV[4];
                    ldmatrix_x4(RV, smem_V.base + voff);
                    mma_f8f16_m16n16k32<MMAMode::kInplaceUpdate>(RO_f16[fv], RS_f8[fk], RV);
                    voff = smem_V.adv_row<16>(voff);
                }
            }
        }
        __syncthreads();
        if (i0 + 2u < n_blocks) load_v_pair(i0 + 2u);

        #pragma unroll
        for (uint32_t fv = 0; fv < 8u; ++fv) {
            float tmp[2];
            unpack_half2_to_float(tmp, RO_f16[fv][0]);
            RO[fv][0] = fmaf(RO[fv][0], o_scale[0], tmp[0]);
            RO[fv][1] = fmaf(RO[fv][1], o_scale[0], tmp[1]);
            unpack_half2_to_float(tmp, RO_f16[fv][1]);
            RO[fv][2] = fmaf(RO[fv][2], o_scale[1], tmp[0]);
            RO[fv][3] = fmaf(RO[fv][3], o_scale[1], tmp[1]);
            unpack_half2_to_float(tmp, RO_f16[fv][2]);
            RO[fv][4] = fmaf(RO[fv][4], o_scale[0], tmp[0]);
            RO[fv][5] = fmaf(RO[fv][5], o_scale[0], tmp[1]);
            unpack_half2_to_float(tmp, RO_f16[fv][3]);
            RO[fv][6] = fmaf(RO[fv][6], o_scale[1], tmp[0]);
            RO[fv][7] = fmaf(RO[fv][7], o_scale[1], tmp[1]);
        }
    }

    if (n_tok > 0u) {
        const uint32_t r0 = min(bx * 64u + warp_id * 16u + (lane_id >> 2), seq_len - 1u);
        const uint32_t r1 = min(bx * 64u + warp_id * 16u + (lane_id >> 2) + 8u, seq_len - 1u);
        float qsc_tok[2] = {
            Q_scale[static_cast<size_t>(r0) * num_heads + head_id] * sm_scale,
            Q_scale[static_cast<size_t>(r1) * num_heads + head_id] * sm_scale
        };
        run_token_aug_tiles(
            smem, RQ, qsc_tok, RO, m_val, d_val,
            K, K_scale, vRow_fp8, tok_idx, tok_cnt, n_tok,
            bx, head_id, tp, nq, ntb, warp_id, lane_id);
    }

    store_o_q64_bf16(smem, RO, d_val, V_scale, O, bx, head_id, seq_len, num_heads, warp_id, lane_id);
}

} // namespace seamkit_sm89_sage

// =========================================================================
// C ABI Exports (zero PyTorch ABI, pure ctypes)
// =========================================================================

SM89_SAGE_EXPORT int sm89_dense_qk_smooth_quant(
    const void* q_bf16,
    const void* k_bf16,
    void* k_mean_buf,    // [H, 128] fp32; may be NULL if compute_kmean==0 & no smooth
    void* q_int8,        // [1, S, H, 128] int8 NHD
    void* q_scale,       // [1, S, H] fp32 NHD
    void* k_int8,        // [H, Tp, 128] int8 HND
    void* k_scale,       // [H, NTB64, 4] fp32
    int seq_len,
    int tp,
    int num_heads,
    int compute_kmean,
    void* stream_ptr)
{
    if (seq_len <= 0 || num_heads <= 0 || tp < seq_len || (tp & 63) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const uint32_t s = static_cast<uint32_t>(seq_len);
    const uint32_t h = static_cast<uint32_t>(num_heads);
    const uint32_t tp_u = static_cast<uint32_t>(tp);
    const uint32_t ntb64 = (s + 63u) >> 6;

    if (compute_kmean && k_mean_buf != nullptr) {
        cudaMemsetAsync(k_mean_buf, 0, static_cast<size_t>(h) * 128u * sizeof(float), stream);
        const uint32_t splits = min(64u, (s + 255u) >> 8);
        seamkit_sm89_sage::k_mean_accumulate_nhd_bf16_kernel<<<dim3(splits, h), 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(k_bf16),
            static_cast<float*>(k_mean_buf),
            s, h);
    }

    seamkit_sm89_sage::dense_q_quant_per_token_nhd_kernel<<<dim3((s + 15u) >> 4, h), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q_bf16),
        static_cast<int8_t*>(q_int8),
        static_cast<float*>(q_scale),
        s, h);

    seamkit_sm89_sage::dense_k_smooth_quant_per_thread_hnd_kernel<<<dim3(tp_u >> 6, h), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(k_bf16),
        static_cast<const float*>(k_mean_buf),
        static_cast<int8_t*>(k_int8),
        static_cast<float*>(k_scale),
        s, tp_u, h, ntb64);

    return static_cast<int>(cudaGetLastError());
}

SM89_SAGE_EXPORT int sm89_dense_v_fp8_notmp(
    const void* v_bf16,
    void* v_fp8,         // [H, 128, Tp] fp8_e4m3
    void* v_scale,       // [H, 128] fp32
    int seq_len,
    int tp,
    int num_heads,
    float scale_max,
    void* stream_ptr)
{
    if (seq_len <= 0 || num_heads <= 0 || tp < seq_len || (tp & 63) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const uint32_t s = static_cast<uint32_t>(seq_len);
    const uint32_t h = static_cast<uint32_t>(num_heads);
    const uint32_t tp_u = static_cast<uint32_t>(tp);

    cudaMemsetAsync(v_scale, 0, static_cast<size_t>(h) * 128u * sizeof(float), stream);
    const uint32_t splits = min(64u, (s + 255u) >> 8);
    seamkit_sm89_sage::v_amax_nhd_bf16_kernel<<<dim3(splits, h), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(v_bf16),
        static_cast<float*>(v_scale),
        s, h);

    seamkit_sm89_sage::v_amax_to_scale_kernel<<<h, 128, 0, stream>>>(
        static_cast<float*>(v_scale), h, scale_max);

    seamkit_sm89_sage::v_transpose_permute_fp8_kernel<<<dim3(tp_u >> 6, h), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(v_bf16),
        static_cast<const float*>(v_scale),
        static_cast<int8_t*>(v_fp8),
        s, tp_u, h);

    return static_cast<int>(cudaGetLastError());
}

SM89_SAGE_EXPORT int sm89_dense_fp8_pv_p5(
    const void* q_int8,
    const void* q_scale,
    const void* k_int8,
    const void* k_scale,
    const void* v_fp8,
    const void* v_scale,
    void* out_bf16,
    int seq_len,
    int tp,
    int num_heads,
    float sm_scale,
    void* stream_ptr)
{
    if (seq_len <= 0 || num_heads <= 0 || tp < seq_len || (tp & 127) != 0) return -1;
    constexpr int smem = 32768;
    auto fn = seamkit_sm89_sage::sm89_dense_fp8_pv_p5_kernel;
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    const uint32_t s = static_cast<uint32_t>(seq_len);
    const uint32_t h = static_cast<uint32_t>(num_heads);
    const uint32_t ntb64 = (s + 63u) >> 6;
    dim3 grid((s + 63u) >> 6, h, 1);
    dim3 block(32, 4);
    fn<<<grid, block, smem, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        static_cast<const int8_t*>(q_int8),
        static_cast<const float*>(q_scale),
        static_cast<const int8_t*>(k_int8),
        static_cast<const float*>(k_scale),
        static_cast<const int8_t*>(v_fp8),
        static_cast<const float*>(v_scale),
        static_cast<nv_bfloat16*>(out_bf16),
        s, static_cast<uint32_t>(tp), h, ntb64, sm_scale);
    return static_cast<int>(cudaGetLastError());
}

SM89_SAGE_EXPORT int sm89_sparse_fp8_pv_p3(
    const void* q_int8,
    const void* q_scale,
    const void* k_int8,
    const void* k_scale,
    const void* v_fp8,
    const void* v_scale,
    const void* blk_idx,
    const void* blk_cnt,
    const void* o_part,
    const void* m_part,
    const void* l_part,
    const void* vrow_fp8,
    const void* tok_idx,
    const void* tok_cnt,
    void* out_bf16,
    int seq_len,
    int tp,
    int num_heads,
    int nq,
    int ntb,
    int n_tok,
    float sm_scale,
    void* stream_ptr)
{
    if (seq_len <= 0 || num_heads <= 0 || nq <= 0 || ntb <= 0 || tp < seq_len || (tp & 63) != 0) return -1;
    constexpr int smem = 32768;
    dim3 grid(static_cast<uint32_t>(nq), static_cast<uint32_t>(num_heads), 1);
    dim3 block(32, 4);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const uint32_t eff_ntok = (n_tok > 0 && tok_idx != nullptr && tok_cnt != nullptr && vrow_fp8 != nullptr)
                                  ? static_cast<uint32_t>(n_tok)
                                  : 0u;
    auto fn = seamkit_sm89_sage::sm89_sparse_fp8_pv_p3_kernel;
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    fn<<<grid, block, smem, stream>>>(
        static_cast<const int8_t*>(q_int8), static_cast<const float*>(q_scale),
        static_cast<const int8_t*>(k_int8), static_cast<const float*>(k_scale),
        static_cast<const int8_t*>(v_fp8), static_cast<const float*>(v_scale),
        static_cast<const uint16_t*>(blk_idx), static_cast<const int32_t*>(blk_cnt),
        static_cast<const __nv_bfloat16*>(o_part), static_cast<const float*>(m_part),
        static_cast<const float*>(l_part),
        eff_ntok ? static_cast<const int8_t*>(vrow_fp8) : nullptr,
        eff_ntok ? static_cast<const uint32_t*>(tok_idx) : nullptr,
        eff_ntok ? static_cast<const int32_t*>(tok_cnt) : nullptr,
        static_cast<nv_bfloat16*>(out_bf16),
        static_cast<uint32_t>(seq_len), static_cast<uint32_t>(tp),
        static_cast<uint32_t>(num_heads), static_cast<uint32_t>(nq),
        static_cast<uint32_t>(ntb), eff_ntok, sm_scale);
    return static_cast<int>(cudaGetLastError());
}

SM89_SAGE_EXPORT int sm89_sparse_fp8_pv_p5(
    const void* q_int8,
    const void* q_scale,
    const void* k_int8,
    const void* k_scale,
    const void* v_fp8,
    const void* v_scale,
    const void* blk_idx,
    const void* blk_cnt,
    const void* o_part,
    const void* m_part,
    const void* l_part,
    const void* vrow_fp8,
    const void* tok_idx,
    const void* tok_cnt,
    void* out_bf16,
    int seq_len,
    int tp,
    int num_heads,
    int nq,
    int ntb,
    int n_tok,
    float sm_scale,
    void* stream_ptr)
{
    if (seq_len <= 0 || num_heads <= 0 || nq <= 0 || ntb <= 0 || tp < seq_len || (tp & 63) != 0) return -1;
    constexpr int smem = 32768;
    dim3 grid(static_cast<uint32_t>(nq), static_cast<uint32_t>(num_heads), 1);
    dim3 block(32, 4);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const float sm_scale_log2 = sm_scale * seamkit_sm89_sage::LOG2E;
    const uint32_t eff_ntok = (n_tok > 0 && tok_idx != nullptr && tok_cnt != nullptr && vrow_fp8 != nullptr)
                                  ? static_cast<uint32_t>(n_tok)
                                  : 0u;
    auto fn = seamkit_sm89_sage::sm89_sparse_fp8_pv_p5_kernel;
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    fn<<<grid, block, smem, stream>>>(
        static_cast<const int8_t*>(q_int8), static_cast<const float*>(q_scale),
        static_cast<const int8_t*>(k_int8), static_cast<const float*>(k_scale),
        static_cast<const int8_t*>(v_fp8), static_cast<const float*>(v_scale),
        static_cast<const uint16_t*>(blk_idx), static_cast<const int32_t*>(blk_cnt),
        static_cast<const __nv_bfloat16*>(o_part), static_cast<const float*>(m_part),
        static_cast<const float*>(l_part),
        eff_ntok ? static_cast<const int8_t*>(vrow_fp8) : nullptr,
        eff_ntok ? static_cast<const uint32_t*>(tok_idx) : nullptr,
        eff_ntok ? static_cast<const int32_t*>(tok_cnt) : nullptr,
        static_cast<nv_bfloat16*>(out_bf16),
        static_cast<uint32_t>(seq_len), static_cast<uint32_t>(tp),
        static_cast<uint32_t>(num_heads), static_cast<uint32_t>(nq),
        static_cast<uint32_t>(ntb), eff_ntok, sm_scale_log2);
    return static_cast<int>(cudaGetLastError());
}
