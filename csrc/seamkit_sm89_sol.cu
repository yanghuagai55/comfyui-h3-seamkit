// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 comfyui-h3-seamkit contributors
//
// SM89-specialized, zero-CUTLASS, zero-PyTorch-ABI standalone Sol-Attn engine
// tailored for MiniMax H3 (B=1, D=128, BF16, non-causal, split-half RoPE).
//
// Key SM89 architecture upgrades over stock comfy_kitchen sol_attn:
//   1. Zero perm_d everywhere: Q_int8, cen8, kciP, gCen8, vTi(int8) are stored
//      unpermuted along head_dim so QK and PV use hardware ldmatrix.m8n8.x4
//      instead of scalar LDS.64.
//   2. Dual-mode streaming/direct producer (v_mode=0 Native Pure-INT8,
//      v_mode=1 Cross-Artery FP8-PV matching seamkit_sm89_sage.cu with 0 B extra
//      workspace memory).
//   3. Engine 2A (sm89_sol_exact_int8_v2): 100% Native Pure-INT8 (u8 x s8),
//      BQ=64, BK=64, 4 warps, 32 KB double-buffered SMEM, <=168 regs, 0 spill
//      (3 CTAs/SM), 4-group K_scale (1 LDG/tile), m16n16k32 ldmatrix.x4 QK,
//      ping-pong d[2][8] pipelined PV, and coalesced STG.E.128 epilogue.
//   4. Token routing v2 (sm89_sol_token_v2): full Pass-2 per-token PV tail
//      for both v_mode=0 (u8 x s8 INT8) and v_mode=1 (e4m3 x e4m3 FP8-PV)
//      with zero double-counting against route's pooled tail, split-merge into
//      exact handover units, and optional near-miss prefilter (tok_delta > 0).

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

#if defined(_WIN32)
#define H3_SOL_API extern "C" __declspec(dllexport)
#else
#define H3_SOL_API extern "C" __attribute__((visibility("default")))
#endif

namespace sm89_sol {

constexpr int HD = 128;
constexpr int BLK = 64;
constexpr int LD_TILE = HD + 8;  // 136 bf16 = 272 B (16 B aligned)
constexpr float NEG = -3.0e38f;
constexpr float TILE_MASKED = -1.0e37f;
constexpr float LOG2E = 1.44269504088896340736f;
constexpr float LOG2_255 = 7.994353436858858f;
constexpr float FP8_V_MAX = 2.25f;
constexpr int NTOK_MAX = 256;
constexpr int TOK_HIST_BINS = 128;
constexpr int TOK_GROUP = 2;

static inline size_t align16(size_t n) { return (n + 15u) & ~(size_t)15u; }

static inline int token_splits(int NG) {
    const int groups = (NG + BLK - 1) / BLK;
    return max(1, min(8, (512 + groups - 1) / groups));
}

// ---- Workspace layout plan (B=1, D=128) ----
struct Plan {
    int Tp, NTB, NPAD, NQ, NG, W;
    size_t qiP, qs, kiP, ksc, kbiasP, vTi, vsc;
    size_t kciP, kcs, vcT, thr, cen8, cens;
    size_t idx, cnt, oPart, mPart, lPart, statsV, qmean;
    size_t vRow, tokRef, tokBits, gCen8, gCens, gRef, gBits;
    size_t tokIdx, tokCnt, tokHist, tokTiles, tokTileCnt;
    size_t tokPartO, tokPartM, tokPartL;
    size_t scratch, total;

    Plan(int T, int H, int n_tok) {
        NTB = (T + BLK - 1) / BLK;
        Tp = NTB * BLK;
        NPAD = ((NTB + 63) / 64) * 64;
        NQ = NTB;
        NG = (NQ + TOK_GROUP - 1) / TOK_GROUP;
        W = (NTB + 31) / 32;
        const size_t h = (size_t)H;
        const size_t tok = (size_t)T * h;
        size_t o = 0;
        auto take = [&](size_t bytes) {
            const size_t s = o;
            o = align16(o + bytes);
            return s;
        };
        qiP     = take(tok * HD);                              // [1, T, H, 128] int8 (NHD, unpermuted)
        qs      = take(tok * sizeof(float));                   // [1, T, H] f32
        kiP     = take(h * Tp * HD);                           // [H, Tp, 128] int8 (v_mode=0: perm_key; v_mode=1: unperm)
        ksc     = take(h * NTB * 4 * sizeof(float));           // [H, NTB, 4] f32 (4-group K scale)
        kbiasP  = take((size_t)Tp * sizeof(float));            // [Tp] f32 (perm_key'd log2 bias, optional)
        vTi     = take(h * HD * Tp);                           // [H, 128, Tp] int8 (v_mode=0) or fp8_e4m3 16-row perm (v_mode=1)
        vsc     = take(h * HD * sizeof(float));                // [H, 128] f32
        kciP    = take(h * NPAD * HD);                         // [H, NPAD, 128] int8 (unpermuted)
        kcs     = take(h * NPAD * sizeof(float));              // [H, NPAD] f32
        vcT     = take(h * HD * NPAD * sizeof(uint16_t));      // [H, 128, NPAD] bf16
        thr     = take(h * NQ * sizeof(float));                // [H, NQ] f32
        idx     = take(h * NQ * NTB * sizeof(uint16_t));       // [H, NQ, NTB] u16
        cnt     = take(h * NQ * sizeof(int32_t));              // [H, NQ] i32
        cen8    = take(h * NQ * HD);                           // [H, NQ, 128] int8 (unpermuted)
        cens    = take(h * NQ * sizeof(float));                // [H, NQ] f32
        oPart   = take(h * NQ * HD * sizeof(uint16_t));        // [H, NQ, 128] bf16 (= o_acc * 255 / vsc)
        mPart   = take(h * NQ * sizeof(float));                // [H, NQ] f32 (log2)
        lPart   = take(h * NQ * sizeof(float));                // [H, NQ] f32 (= l_r * 255)
        statsV  = take(h * HD * sizeof(float));                // [H, 128] f32 (vamax atomicMax)
        qmean   = take(h * NQ * HD * sizeof(float));           // [H, NQ, 128] f32
        // Token routing (0 bytes when n_tok == 0; includes internal Pass-2 tail split buffers)
        const size_t on = (n_tok > 0) ? 1u : 0u;
        vRow       = take(on * h * Tp * HD);                   // [H, Tp, 128] int8 or fp8_e4m3
        tokRef     = take(on * h * NQ * sizeof(float));
        tokBits    = take(on * h * NQ * W * sizeof(uint32_t));
        gCen8      = take(on * h * NG * HD);
        gCens      = take(on * h * NG * sizeof(float));
        gRef       = take(on * h * NG * sizeof(float));
        gBits      = take(on * h * NG * W * sizeof(uint32_t));
        tokIdx     = take(on * h * NG * n_tok * sizeof(uint32_t));
        tokCnt     = take(on * h * NG * sizeof(int32_t));
        tokHist    = take(on * h * NG * TOK_HIST_BINS * sizeof(uint32_t));
        const size_t groups = (size_t)((NG + BLK - 1) / BLK) * h;
        tokTiles   = take(on * groups * NTB * sizeof(uint16_t));
        tokTileCnt = take(on * groups * sizeof(int32_t));
        const size_t nsplit = (size_t)token_splits(NG);
        tokPartO   = take(on * nsplit * h * NG * HD * sizeof(uint16_t));
        tokPartM   = take(on * nsplit * h * NG * sizeof(float));
        tokPartL   = take(on * nsplit * h * NG * sizeof(float));
        // Scratch: kc [H, NPAD, 128] + kmean [H, 128] + kcvar [H, 128]
        scratch    = take((h * NPAD * HD + 2u * h * HD) * sizeof(float));
        total = o;
    }
};

// ---- Permutations ----
// perm_key: maps physical K slot p in [0..63] to logical key s in [0..63]
// so INT8 PV A operand packs 4 consecutive logical keys per lane without shuffles.
__host__ __device__ __forceinline__ int perm_key(int p) {
    return 16 * (p >> 4) + 4 * ((p & 7) >> 1) + 2 * ((p >> 3) & 1) + (p & 1);
}
__host__ __device__ __forceinline__ int perm_key_inv(int s) {
    return 16 * (s >> 4) + 8 * ((s >> 1) & 1) + 4 * ((s >> 3) & 1) + 2 * ((s >> 2) & 1) + (s & 1);
}

// ---- SM89 PTX Primitives ----
__device__ __forceinline__ float ptx_exp2(float x) {
    float y;
    asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ int8_t q8(float x, float inv) {
    int v = __float2int_rn(x * inv);
    v = max(-127, min(127, v));
    return static_cast<int8_t>(v);
}

__device__ __forceinline__ uint32_t pack_s8x4(int8_t a, int8_t b, int8_t c, int8_t d) {
    return static_cast<uint32_t>(static_cast<uint8_t>(a))
         | (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8)
         | (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16)
         | (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
}

__device__ __forceinline__ uint32_t pack_u8x4(float a, float b, float c, float d) {
    int32_t qa, qb, qc, qd;
    uint32_t qdc, packed;
    asm volatile("cvt.rni.s32.f32 %0, %1;" : "=r"(qa) : "f"(a));
    asm volatile("cvt.rni.s32.f32 %0, %1;" : "=r"(qb) : "f"(b));
    asm volatile("cvt.rni.s32.f32 %0, %1;" : "=r"(qc) : "f"(c));
    asm volatile("cvt.rni.s32.f32 %0, %1;" : "=r"(qd) : "f"(d));
    asm volatile("cvt.pack.sat.u8.s32.b32 %0, %1, %2, 0;" : "=r"(qdc) : "r"(qd), "r"(qc));
    asm volatile("cvt.pack.sat.u8.s32.b32 %0, %1, %2, %3;" : "=r"(packed) : "r"(qb), "r"(qa), "r"(qdc));
    return packed;
}

__device__ __forceinline__ uint32_t pack_e4m3x4(float a, float b, float c, float d) {
    uint32_t out;
    asm volatile(
        "{\n"
        "  .reg .b16 lo, hi;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
        "  mov.b32 %0, {lo, hi};\n"
        "}\n"
        : "=r"(out)
        : "f"(a), "f"(b), "f"(c), "f"(d));
    return out;
}

__device__ __forceinline__ uint32_t pack_bf2(float lo, float hi) {
    __nv_bfloat162 p = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&p);
}

__device__ __forceinline__ void cp_async16_cg(void* dst, const void* src) {
    const uint32_t sptr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(sptr), "l"(src));
}

__device__ __forceinline__ void cp_async16_ca(void* dst, const void* src) {
    const uint32_t sptr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(sptr), "l"(src));
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t r[4], const void* smem_ptr) {
    const uint32_t sptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(sptr));
}

__device__ __forceinline__ void mma_s8_init(int32_t* d, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma_s8_acc(int32_t* d, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma_u8s8_init(int32_t* d, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.satfinite.s32.u8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma_u8s8_acc(int32_t* d, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.satfinite.s32.u8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma_bf16(float* d, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma_e4m3_f16_init(uint32_t* d, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                 "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%9};\n"
                 : "=r"(d[0]), "=r"(d[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
                   "r"(b[0]), "r"(b[1]), "r"(0u), "r"(0u));
}

__device__ __forceinline__ void mma_e4m3_f16_acc(uint32_t* d, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                 "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void unpack_f16x2(uint32_t src, float& lo, float& hi) {
    const uint16_t h0 = static_cast<uint16_t>(src & 0xffffu);
    const uint16_t h1 = static_cast<uint16_t>((src >> 16) & 0xffffu);
    asm volatile("cvt.f32.f16 %0, %1;" : "=f"(lo) : "h"(h0));
    asm volatile("cvt.f32.f16 %0, %1;" : "=f"(hi) : "h"(h1));
}

// Bank-free swizzle offsets (in 16-byte uint4 units):
//   k128B (8 uint4s/row, 128 B): row * 8 + (col16 ^ (row & 7))
//   k64B  (4 uint4s/row,  64 B): row * 4 + (col16 ^ ((row >> 1) & 3))
__device__ __forceinline__ int swz128_off(int row, int col16) {
    return (row << 3) + (col16 ^ (row & 7));
}
__device__ __forceinline__ int swz64_off(int row, int col16) {
    return (row << 2) + (col16 ^ ((row >> 1) & 3));
}

__device__ __forceinline__ int block_len_of(const int32_t* blen, int n, int T) {
    const int rem = min(BLK, T - n * BLK);
    return blen ? min(rem, max(1, blen[n])) : rem;
}

__device__ __forceinline__ float block_max128(float x, float* s) {
    const int d = threadIdx.x;
    s[d] = x;
    __syncthreads();
    #pragma unroll
    for (int w = 64; w; w >>= 1) {
        if (d < w) s[d] = fmaxf(s[d], s[d + w]);
        __syncthreads();
    }
    const float r = s[0];
    __syncthreads();
    return r;
}

__device__ __forceinline__ float block_sum128(float x, float* s) {
    const int d = threadIdx.x;
    s[d] = x;
    __syncthreads();
    #pragma unroll
    for (int w = 64; w; w >>= 1) {
        if (d < w) s[d] += s[d + w];
        __syncthreads();
    }
    const float r = s[0];
    __syncthreads();
    return r;
}

__device__ __forceinline__ float thr_of(float var, float tau, float log2s) {
    return tau * sqrtf(var * log2s * log2s + 1e-6f);
}

// Stage 64 x 128 BF16 tile into SMEM (zero-padded past len)
__device__ __forceinline__ void stage_tile64(
    __nv_bfloat16* tile, const __nv_bfloat16* __restrict__ src, int64_t stride, int len) {
    for (int idx = threadIdx.x; idx < BLK * (HD / 8); idx += HD) {
        const int t = idx >> 4;
        const int c8 = (idx & 15) * 8;
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (t < len) {
            val = *reinterpret_cast<const uint4*>(src + (int64_t)t * stride + c8);
        }
        *reinterpret_cast<uint4*>(tile + t * LD_TILE + c8) = val;
    }
}

// Fused per-head RMSNorm + split-half RoPE in place (exact match to H3 / comfy_kitchen)
__device__ __forceinline__ void norm_rope_rows_split_half(
    __nv_bfloat16* tile, int len, const float* __restrict__ fab_t0,
    const __nv_bfloat16* __restrict__ w, float eps, int rot) {
    const int lane = threadIdx.x & 31;
    const int wp = threadIdx.x >> 5;
    const int c0 = lane * 4;
    float wreg[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) wreg[i] = __bfloat162float(w[c0 + i]);
    const int poff = rot >> 3;
    const int src_lane = (c0 < (rot >> 1)) ? (lane + poff)
                       : (c0 < rot ? (lane - poff) : lane);
    for (int t = wp; t < len; t += 4) {
        __nv_bfloat16* row = tile + t * LD_TILE;
        float x[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = __bfloat162float(row[c0 + i]);
        float ss = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
        #pragma unroll
        for (int off = 16; off; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        const float rrms = rsqrtf(ss / (float)HD + eps);
        float n[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            n[i] = __bfloat162float(__float2bfloat16(x[i] * rrms * wreg[i]));
        }
        float p[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) p[i] = __shfl_sync(0xffffffffu, n[i], src_lane);
        float out[4];
        if (c0 < rot) {
            const float* fr = fab_t0 + (int64_t)t * (rot * 2) + c0 * 2;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = *reinterpret_cast<const float2*>(fr + i * 2);
                out[i] = f.x * n[i] + f.y * p[i];
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) out[i] = n[i];
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) row[c0 + i] = __float2bfloat16(out[i]);
    }
}

// Per-token absmax INT8 Q quantization (unpermuted NHD, 2 threads per token, 0 stack, warp-safe)
__device__ __forceinline__ void quant_q_rows_unperm(
    const __nv_bfloat16* tile, int len, int nrows,
    int8_t* __restrict__ qi, float* __restrict__ qs, int H) {
    const int tid = threadIdx.x;
    const int t = tid >> 1;      // 0..63
    const int half = tid & 1;    // 0 -> ch 0..63, 1 -> ch 64..127
    const bool in_bounds = t < nrows;
    const bool live = in_bounds && (t < len);
    const __nv_bfloat16* row = tile + t * LD_TILE + half * 64;
    float a = 0.f;
    if (live) {
        #pragma unroll 8
        for (int i = 0; i < 64; ++i) a = fmaxf(a, fabsf(__bfloat162float(row[i])));
    }
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
    if (!in_bounds) return;
    const float sc = live ? fmaxf(a / 127.0f, 1e-8f) : 0.f;
    if (half == 0) qs[(size_t)t * H] = sc;
    const float inv = live ? (1.0f / sc) : 0.f;
    int8_t* dst = qi + (size_t)t * H * HD + half * 64;
    #pragma unroll
    for (int blk16 = 0; blk16 < 64; blk16 += 16) {
        uint4 pack;
        if (live) {
            uint32_t w[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int o = blk16 + k * 4;
                w[k] = pack_s8x4(
                    q8(__bfloat162float(row[o + 0]), inv),
                    q8(__bfloat162float(row[o + 1]), inv),
                    q8(__bfloat162float(row[o + 2]), inv),
                    q8(__bfloat162float(row[o + 3]), inv));
            }
            pack = make_uint4(w[0], w[1], w[2], w[3]);
        } else {
            pack = make_uint4(0u, 0u, 0u, 0u);
        }
        *reinterpret_cast<uint4*>(dst + blk16) = pack;
    }
}

// Query-block centroid quantization (unpermuted d)
__device__ __forceinline__ float centroid_quant_unperm(
    const __nv_bfloat16* tile, int len, float* sred,
    int8_t* __restrict__ cen8, float* __restrict__ cens) {
    const int d = threadIdx.x;
    float c = 0.f;
    for (int t = 0; t < len; ++t) c += __bfloat162float(tile[t * LD_TILE + d]);
    c /= (float)len;
    const float csc = fmaxf(block_max128(fabsf(c), sred) / 127.0f, 1e-8f);
    int8_t* s8 = reinterpret_cast<int8_t*>(sred);
    s8[d] = q8(c, 1.0f / csc);
    __syncthreads();
    if (d < HD / 16) {
        reinterpret_cast<uint4*>(cen8)[d] = reinterpret_cast<const uint4*>(s8)[d];
    }
    if (d == 0) *cens = csc;
    return c;
}

// Intra-block query outlier concentration: kurt = max_t ||q_t - c||^2 / mean_t ||q_t - c||^2.
// Scale- and texture-invariant (flat background AND uniform texture stay ~1.3; small distant
// subjects / faces / fine text inside a 64-token block spike high). Zero extra SMEM, 0 stack.
__device__ __forceinline__ float compute_q_kurtosis_smem(
    const __nv_bfloat16* tile, int len, float c, float* sred) {
    const int tid = threadIdx.x;
    sred[tid] = c;
    __syncthreads();
    if (len <= 2) return 1.0f;
    const int wp = tid >> 5;
    const int lane = tid & 31;
    const int c0 = lane * 4;
    const float cm0 = sred[c0 + 0], cm1 = sred[c0 + 1], cm2 = sred[c0 + 2], cm3 = sred[c0 + 3];
    float wmax = 0.f;
    float wsum = 0.f;
    for (int t = wp; t < len; t += 4) {
        const __nv_bfloat16* row = tile + t * LD_TILE + c0;
        const float d0 = __bfloat162float(row[0]) - cm0;
        const float d1 = __bfloat162float(row[1]) - cm1;
        const float d2 = __bfloat162float(row[2]) - cm2;
        const float d3 = __bfloat162float(row[3]) - cm3;
        float r2 = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
        #pragma unroll
        for (int off = 16; off; off >>= 1) r2 += __shfl_xor_sync(0xffffffffu, r2, off);
        wmax = fmaxf(wmax, r2);
        wsum += r2;
    }
    __syncthreads();
    if (lane == 0) {
        sred[wp] = wmax;
        sred[4 + wp] = wsum;
    }
    __syncthreads();
    float kurt = 1.0f;
    if (tid == 0) {
        const float bmax = fmaxf(fmaxf(sred[0], sred[1]), fmaxf(sred[2], sred[3]));
        const float bmean = (sred[4] + sred[5] + sred[6] + sred[7]) / (float)len;
        kurt = (bmean > 1e-6f) ? (bmax / bmean) : 1.0f;
    }
    __syncthreads();
    return kurt;
}

// Dual-mode 4-group K quantization (unpermuted d, 0 stack):
//   V_MODE==0: perm_key on key axis, group g = (p & 7) >> 1
//   V_MODE==1: unpermuted key axis,  group g = (p & 7) >> 1 (exact Sage per-thread 4-group contract)
template <int V_MODE>
__device__ __forceinline__ void quant_k_rows_4grp(
    const __nv_bfloat16* tile, int len, const float* __restrict__ kmean,
    float* sred, int8_t* __restrict__ ki_dst, float* __restrict__ ksc_dst,
    const float* __restrict__ kbias_src, float* __restrict__ kbias_dst) {
    const int tid = threadIdx.x;
    const int p = tid >> 1;      // physical slot 0..63
    const int half = tid & 1;    // 0 -> ch 0..63, 1 -> ch 64..127
    const int s = (V_MODE == 0) ? perm_key(p) : p;
    const bool live = s < len;
    const __nv_bfloat16* row = tile + s * LD_TILE + half * 64;
    const float* km = kmean + half * 64;

    float a = 0.f;
    if (live) {
        #pragma unroll 8
        for (int i = 0; i < 64; ++i) {
            a = fmaxf(a, fabsf(__bfloat162float(row[i]) - km[i]));
        }
    }
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
    if (half == 0) sred[p] = a;
    __syncthreads();

    if (tid < 4) {
        float ga = 0.f;
        #pragma unroll
        for (int b8 = 0; b8 < 64; b8 += 8) {
            ga = fmaxf(ga, sred[b8 + 2 * tid]);
            ga = fmaxf(ga, sred[b8 + 2 * tid + 1]);
        }
        const float sc = fmaxf(ga / 127.0f, 1e-8f);
        ksc_dst[tid] = sc;
        sred[64 + tid] = 1.0f / sc;
    }
    if constexpr (V_MODE == 0) {
        if (kbias_src && kbias_dst && tid < 64) {
            const int sr = perm_key(tid);
            kbias_dst[tid] = (sr < len) ? kbias_src[sr] : NEG;
        }
    }
    __syncthreads();

    const int grp = (p & 7) >> 1;
    const float inv = sred[64 + grp];
    int8_t* dst = ki_dst + (size_t)p * HD + half * 64;
    #pragma unroll
    for (int blk16 = 0; blk16 < 64; blk16 += 16) {
        uint4 pack;
        if (live) {
            uint32_t w[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int o = blk16 + k * 4;
                w[k] = pack_s8x4(
                    q8(__bfloat162float(row[o + 0]) - km[o + 0], inv),
                    q8(__bfloat162float(row[o + 1]) - km[o + 1], inv),
                    q8(__bfloat162float(row[o + 2]) - km[o + 2], inv),
                    q8(__bfloat162float(row[o + 3]) - km[o + 3], inv));
            }
            pack = make_uint4(w[0], w[1], w[2], w[3]);
        } else {
            pack = make_uint4(0u, 0u, 0u, 0u);
        }
        *reinterpret_cast<uint4*>(dst + blk16) = pack;
    }
}

// Dual-mode V quantize + transpose from staged 64 x 128 BF16 tile (0 stack):
//   V_MODE==0: unpermuted int8 [H, 128, Tp] (+ unpermuted vRow [H, Tp, 128])
//   V_MODE==1: 16-row permuted fp8_e4m3 [H, 128, Tp] (+ unpermuted fp8 vRow [H, Tp, 128])
template <int V_MODE>
__device__ __forceinline__ void quant_v_tile_dual(
    const __nv_bfloat16* tile, int len, float inv,
    uint8_t* __restrict__ vTi_row, uint8_t* __restrict__ vRow_base,
    int d, float& sv_out, float& av_out) {
    float sv = 0.f, av = 0.f;
    #pragma unroll
    for (int b16 = 0; b16 < BLK; b16 += 16) {
        float v[16];
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            const int t = b16 + m;
            const float x = (t < len) ? __bfloat162float(tile[t * LD_TILE + d]) : 0.f;
            v[m] = x;
            sv += x;
            av = fmaxf(av, fabsf(x));
        }
        uint4 pack;
        if constexpr (V_MODE == 0) {
            uint32_t w[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int o = k * 4;
                w[k] = pack_s8x4(
                    q8(v[o + 0], inv), q8(v[o + 1], inv),
                    q8(v[o + 2], inv), q8(v[o + 3], inv));
            }
            pack = make_uint4(w[0], w[1], w[2], w[3]);
            *reinterpret_cast<uint4*>(vTi_row + b16) = pack;
            if (vRow_base) {
                const uint8_t* bp = reinterpret_cast<const uint8_t*>(&pack);
                #pragma unroll
                for (int m = 0; m < 16; ++m) {
                    vRow_base[(size_t)(b16 + m) * HD + d] = bp[m];
                }
            }
        } else {
            // 16-row permute: dst [0..15] <- src [0,1,8,9, 2,3,10,11, 4,5,12,13, 6,7,14,15]
            const uint32_t w0 = pack_e4m3x4(v[0] * inv, v[1] * inv, v[8] * inv, v[9] * inv);
            const uint32_t w1 = pack_e4m3x4(v[2] * inv, v[3] * inv, v[10] * inv, v[11] * inv);
            const uint32_t w2 = pack_e4m3x4(v[4] * inv, v[5] * inv, v[12] * inv, v[13] * inv);
            const uint32_t w3 = pack_e4m3x4(v[6] * inv, v[7] * inv, v[14] * inv, v[15] * inv);
            pack = make_uint4(w0, w1, w2, w3);
            *reinterpret_cast<uint4*>(vTi_row + b16) = pack;
            if (vRow_base) {
                const uint32_t r0 = pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
                const uint32_t r1 = pack_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv);
                const uint32_t r2 = pack_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv);
                const uint32_t r3 = pack_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv);
                const uint32_t rw[4] = {r0, r1, r2, r3};
                const uint8_t* bp = reinterpret_cast<const uint8_t*>(rw);
                #pragma unroll
                for (int m = 0; m < 16; ++m) {
                    vRow_base[(size_t)(b16 + m) * HD + d] = bp[m];
                }
            }
        }
    }
    sv_out = sv;
    av_out = av;
}

// ============================================================================
// KERNEL 1: Dual-mode streaming chunk producer (v_mode=0 INT8 / v_mode=1 FP8)
// ============================================================================
template <int V_MODE>
__global__ void __launch_bounds__(HD) sm89_sol_producer_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ fab,
    const __nv_bfloat16* __restrict__ qw,
    const __nv_bfloat16* __restrict__ kw,
    const float* __restrict__ kmean,
    const float* __restrict__ vscale,
    int8_t* __restrict__ qiP,
    float* __restrict__ qs,
    int8_t* __restrict__ kiP,
    float* __restrict__ ksc,
    uint8_t* __restrict__ vTi,
    uint8_t* __restrict__ vRow,
    __nv_bfloat16* __restrict__ vcT,
    float* __restrict__ ksumP,
    int8_t* __restrict__ cen8,
    float* __restrict__ cens,
    float* __restrict__ qmean,
    float* __restrict__ qkurt_out,
    float* __restrict__ vamax_next,
    const int32_t* __restrict__ blen,
    float rope_eps, int rot,
    int t0, int M, int T, int Tp, int H, int NPAD, int NQ, int NTB) {
    __shared__ __align__(16) __nv_bfloat16 sT[BLK * LD_TILE];
    __shared__ __align__(16) float sred[HD];

    const int blk_local = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int tb0 = t0 + blk_local * BLK;
    if (tb0 >= T) return;
    const int nblk = tb0 / BLK;
    const int nrows = min(BLK, min(M - blk_local * BLK, T - tb0));
    const int len = min(block_len_of(blen, nblk, T), nrows);
    if (len <= 0) return;

    const int64_t row_stride = (int64_t)3 * H * HD;
    const __nv_bfloat16* rows = qkv + (int64_t)(blk_local * BLK) * row_stride;
    const float* fab_t0 = fab + (int64_t)tb0 * (rot * 2);

    // ---- Q phase ----
    stage_tile64(sT, rows + (int64_t)h * HD, row_stride, len);
    __syncthreads();
    norm_rope_rows_split_half(sT, len, fab_t0, qw, rope_eps, rot);
    __syncthreads();
    quant_q_rows_unperm(sT, len, nrows, qiP + ((size_t)tb0 * H + h) * HD, qs + (size_t)tb0 * H + h, H);
    __syncthreads();
    const size_t qrow = (size_t)h * NQ + nblk;
    const float c = centroid_quant_unperm(sT, len, sred, cen8 + qrow * HD, cens + qrow);
    qmean[qrow * HD + tid] = c;
    __syncthreads();
    if (qkurt_out) {
        const float kv = compute_q_kurtosis_smem(sT, len, c, sred);
        if (tid == 0) qkurt_out[qrow] = kv;
    }

    // ---- K phase ----
    stage_tile64(sT, rows + (int64_t)(H + h) * HD, row_stride, len);
    __syncthreads();
    norm_rope_rows_split_half(sT, len, fab_t0, kw, rope_eps, rot);
    __syncthreads();
    {
        float sk = 0.f;
        for (int t = 0; t < len; ++t) sk += __bfloat162float(sT[t * LD_TILE + tid]);
        ksumP[((size_t)h * NPAD + nblk) * HD + tid] = sk;
    }
    const size_t dst0 = (size_t)h * Tp + (size_t)nblk * BLK;
    quant_k_rows_4grp<V_MODE>(
        sT, len, kmean + (size_t)h * HD, sred,
        kiP + dst0 * HD, ksc + ((size_t)h * NTB + nblk) * 4,
        nullptr, nullptr);
    __syncthreads();

    // ---- V phase ----
    stage_tile64(sT, rows + (int64_t)(2 * H + h) * HD, row_stride, len);
    __syncthreads();
    {
        const int d = tid;
        const float inv = 1.0f / fmaxf(vscale[(size_t)h * HD + d], 1e-8f);
        float sv = 0.f, av = 0.f;
        const size_t vbase = ((size_t)h * HD + d) * Tp + (size_t)nblk * BLK;
        uint8_t* vrow_ptr = vRow ? (vRow + ((size_t)h * Tp + (size_t)nblk * BLK) * HD) : nullptr;
        quant_v_tile_dual<V_MODE>(sT, len, inv, vTi + vbase, vrow_ptr, d, sv, av);
        vcT[((size_t)h * HD + d) * NPAD + nblk] = __float2bfloat16(sv);
        atomicMax(reinterpret_cast<unsigned int*>(&vamax_next[(size_t)h * HD + d]),
                  __float_as_uint(av));
    }
}

// ============================================================================
// KERNEL 2: Direct-path preprocess kernels + Producer-finish kernels
// ============================================================================
__global__ void prep_reduce_kv(
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    float* __restrict__ kc,
    __nv_bfloat16* __restrict__ vcT,
    float* __restrict__ vamax,
    const int32_t* __restrict__ blen,
    int T, int H, int NTB, int NPAD,
    int64_t ks_t, int64_t ks_h, int64_t vs_t, int64_t vs_h) {
    const int n = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const size_t o = ((size_t)h * NPAD + n) * HD + d;
    if (n >= NTB) {
        kc[o] = 0.f;
        vcT[((size_t)h * HD + d) * NPAD + n] = __float2bfloat16(0.f);
        return;
    }
    const int t0 = n * BLK;
    const int len = block_len_of(blen, n, T);
    float sk = 0.f, sv = 0.f, av = 0.f;
    for (int i = 0; i < len; ++i) {
        const float kk = __bfloat162float(k[(int64_t)(t0 + i) * ks_t + (int64_t)h * ks_h + d]);
        const float vv = __bfloat162float(v[(int64_t)(t0 + i) * vs_t + (int64_t)h * vs_h + d]);
        sk += kk;
        sv += vv;
        av = fmaxf(av, fabsf(vv));
    }
    kc[o] = sk / (float)len;
    vcT[((size_t)h * HD + d) * NPAD + n] = __float2bfloat16(sv);
    atomicMax(reinterpret_cast<unsigned int*>(&vamax[(size_t)h * HD + d]), __float_as_uint(av));
}

__global__ void prep_pooled_stats(
    const float* __restrict__ kc,
    float* __restrict__ kmean,
    const float* vamax,
    float* vsc,
    float* __restrict__ kcvar,
    int NTB, int NPAD, int v_mode) {
    const int h = blockIdx.x, d = threadIdx.x;
    float sm = 0.f, ss = 0.f;
    for (int n = 0; n < NTB; ++n) {
        const float x = kc[((size_t)h * NPAD + n) * HD + d];
        sm += x;
        ss = fmaf(x, x, ss);
    }
    const float m = sm / (float)NTB;
    kmean[(size_t)h * HD + d] = m;
    if (vamax && vsc) {
        const float denom = (v_mode == 1) ? FP8_V_MAX : 127.0f;
        vsc[(size_t)h * HD + d] = fmaxf(vamax[(size_t)h * HD + d] / denom, 1e-8f);
    }
    kcvar[(size_t)h * HD + d] = fmaxf(ss / (float)NTB - m * m, 0.f);
}

__global__ void prep_pooled_quant_unperm(
    const float* __restrict__ kc,
    const float* __restrict__ kmean,
    int8_t* __restrict__ kciP,
    float* __restrict__ kcs,
    int NTB, int NPAD) {
    __shared__ float sred[HD];
    const int n = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const size_t o = ((size_t)h * NPAD + n) * HD + d;
    const bool live = n < NTB;
    const float x = live ? (kc[o] - kmean[(size_t)h * HD + d]) : 0.f;
    const float sc = fmaxf(block_max128(fabsf(x), sred) / 127.0f, 1e-12f);
    if (d == 0) kcs[(size_t)h * NPAD + n] = live ? sc : 0.f;
    kciP[((size_t)h * NPAD + n) * HD + d] = live ? q8(x, 1.0f / sc) : (int8_t)0;
}

__global__ void prep_q_unperm(
    const __nv_bfloat16* __restrict__ q,
    const float* __restrict__ kcvar,
    int8_t* __restrict__ qiP,
    float* __restrict__ qs,
    float* __restrict__ thr,
    int8_t* __restrict__ cen8,
    float* __restrict__ cens,
    float* __restrict__ qmean,
    float* __restrict__ qkurt_out,
    const int32_t* __restrict__ blen,
    int T, int H, int NQ, float tau, float log2s,
    int64_t qs_t, int64_t qs_h) {
    __shared__ __align__(16) __nv_bfloat16 sQ[BLK * LD_TILE];
    __shared__ __align__(16) float sred[HD];
    const int qb = blockIdx.x, h = blockIdx.y;
    const int t0 = qb * BLK;
    const int len = block_len_of(blen, qb, T);
    const int nrows = min(BLK, T - t0);

    stage_tile64(sQ, q + (int64_t)t0 * qs_t + (int64_t)h * qs_h, qs_t, len);
    __syncthreads();
    quant_q_rows_unperm(sQ, len, nrows, qiP + ((size_t)t0 * H + h) * HD, qs + (size_t)t0 * H + h, H);
    __syncthreads();
    const size_t qrow = (size_t)h * NQ + qb;
    const float c = centroid_quant_unperm(sQ, len, sred, cen8 + qrow * HD, cens + qrow);
    qmean[qrow * HD + threadIdx.x] = c;
    __syncthreads();
    if (qkurt_out) {
        const float kv = compute_q_kurtosis_smem(sQ, len, c, sred);
        if (threadIdx.x == 0) qkurt_out[qrow] = kv;
    }
    const float var = block_sum128(c * c * kcvar[(size_t)h * HD + threadIdx.x], sred);
    if (threadIdx.x == 0) thr[qrow] = thr_of(var, tau, log2s);
}

template <int V_MODE>
__global__ void prep_k_4grp(
    const __nv_bfloat16* __restrict__ k,
    const float* __restrict__ kmean,
    int8_t* __restrict__ kiP,
    float* __restrict__ ksc,
    const float* __restrict__ kbias,
    float* __restrict__ kbiasP,
    const int32_t* __restrict__ blen,
    int T, int Tp, int H, int NTB,
    int64_t ks_t, int64_t ks_h) {
    __shared__ __align__(16) __nv_bfloat16 sK[BLK * LD_TILE];
    __shared__ __align__(16) float sred[HD];
    const int n = blockIdx.x, h = blockIdx.y;
    const int t0 = n * BLK;
    const int len = block_len_of(blen, n, T);

    stage_tile64(sK, k + (int64_t)t0 * ks_t + (int64_t)h * ks_h, ks_t, len);
    __syncthreads();
    const size_t dst0 = (size_t)h * Tp + (size_t)n * BLK;
    quant_k_rows_4grp<V_MODE>(
        sK, len, kmean + (size_t)h * HD, sred,
        kiP + dst0 * HD, ksc + ((size_t)h * NTB + n) * 4,
        (kbias && h == 0) ? (kbias + t0) : nullptr,
        (kbias && h == 0) ? (kbiasP + (size_t)n * BLK) : nullptr);
}

template <int V_MODE>
__global__ void prep_v_dual(
    const __nv_bfloat16* __restrict__ v,
    const float* __restrict__ vsc,
    uint8_t* __restrict__ vTi,
    uint8_t* __restrict__ vRow,
    const int32_t* __restrict__ blen,
    int T, int Tp, int H, int64_t vs_t, int64_t vs_h) {
    __shared__ __align__(16) __nv_bfloat16 sV[BLK * LD_TILE];
    const int n = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const int t0 = n * BLK;
    const int len = block_len_of(blen, n, T);
    stage_tile64(sV, v + (int64_t)t0 * vs_t + (int64_t)h * vs_h, vs_t, len);
    __syncthreads();
    const float inv = 1.0f / fmaxf(vsc[(size_t)h * HD + d], 1e-8f);
    float sv_dummy = 0.f, av_dummy = 0.f;
    const size_t vbase = ((size_t)h * HD + d) * Tp + (size_t)n * BLK;
    uint8_t* vrow_ptr = vRow ? (vRow + ((size_t)h * Tp + (size_t)n * BLK) * HD) : nullptr;
    quant_v_tile_dual<V_MODE>(sV, len, inv, vTi + vbase, vrow_ptr, d, sv_dummy, av_dummy);
}

__global__ void prep_sums_to_means(
    float* __restrict__ kc, float* __restrict__ kmean_next,
    const int32_t* __restrict__ blen, int T, int NTB, int NPAD) {
    const int h = blockIdx.x, d = threadIdx.x;
    float total = 0.f;
    int tokens = 0;
    for (int n = 0; n < NTB; ++n) {
        const size_t o = ((size_t)h * NPAD + n) * HD + d;
        const float sum = kc[o];
        total += sum;
        const int len = block_len_of(blen, n, T);
        tokens += len;
        kc[o] = sum / (float)len;
    }
    kmean_next[(size_t)h * HD + d] = total / (float)max(1, tokens);
}

__global__ void prep_thr_from_cen_unperm(
    const int8_t* __restrict__ cen8, const float* __restrict__ cens,
    const float* __restrict__ kcvar, float* __restrict__ thr,
    int NQ, float tau, float log2s) {
    __shared__ float sred[HD];
    const int qb = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const float c = (float)cen8[((size_t)h * NQ + qb) * HD + d] * cens[(size_t)h * NQ + qb];
    const float var = block_sum128(c * c * kcvar[(size_t)h * HD + d], sred);
    if (d == 0) thr[(size_t)h * NQ + qb] = thr_of(var, tau, log2s);
}

// Per-head self-calibrating kurtosis small-subject guard (0 B extra VRAM: reads kurt from
// mPart before route writes mPart, adjusts thr in-place). Promotes top `exact_frac` concentrated
// outlier query blocks (distant faces, fine calligraphy, thin wires) to exact attention
// (`thr = -1e30f`) and smoothly tightens the next tier (`exact_frac .. 2.5*exact_frac`) by
// `tight_mult`, while keeping flat and uniformly textured background blocks 100% fast sparse.
__global__ void __launch_bounds__(256) prep_apply_q_outlier_guard(
    const float* __restrict__ qkurt,
    float* __restrict__ thr,
    int NQ, int sink_qs, int sink_qe,
    float exact_frac, float tight_mult) {
    constexpr int NBINS = 64;
    __shared__ float smin[256], smax[256];
    __shared__ uint32_t shist[NBINS];
    __shared__ uint32_t scnt[256];
    __shared__ float sk_exact, sk_tight;
    __shared__ int sactive;

    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const float* krow = qkurt + (size_t)h * NQ;
    float* trow = thr + (size_t)h * NQ;

    float lo = 1e30f, hi = -1e30f;
    uint32_t n_local = 0u;
    for (int qb = tid; qb < NQ; qb += 256) {
        if (qb >= sink_qs && qb < sink_qe) continue;
        const float kv = krow[qb];
        if (kv > 1.001f && isfinite(kv)) {
            lo = fminf(lo, kv);
            hi = fmaxf(hi, kv);
            n_local += 1u;
        }
    }
    smin[tid] = lo;
    smax[tid] = hi;
    scnt[tid] = n_local;
    if (tid < NBINS) shist[tid] = 0u;
    __syncthreads();

    for (int w = 128; w > 0; w >>= 1) {
        if (tid < w) {
            smin[tid] = fminf(smin[tid], smin[tid + w]);
            smax[tid] = fmaxf(smax[tid], smax[tid + w]);
            scnt[tid] += scnt[tid + w];
        }
        __syncthreads();
    }

    const uint32_t n_vid = scnt[0];
    const float kmin = smin[0];
    const float kmax = smax[0];
    if (n_vid < 8u || kmax <= kmin + 1e-4f) return;

    const float inv_span = (float)(NBINS - 1) / (kmax - kmin);
    for (int qb = tid; qb < NQ; qb += 256) {
        if (qb >= sink_qs && qb < sink_qe) continue;
        const float kv = krow[qb];
        if (kv > 1.001f && isfinite(kv)) {
            int b = (int)((kv - kmin) * inv_span);
            b = max(0, min(NBINS - 1, b));
            atomicAdd(&shist[b], 1u);
        }
    }
    __syncthreads();

    if (tid == 0) {
        const float ef = fmaxf(0.f, fminf(0.50f, exact_frac));
        const float tf = fmaxf(ef, fminf(0.65f, ef * 2.5f));
        const uint32_t target_exact = max(1u, (uint32_t)ceilf((float)n_vid * ef));
        const uint32_t target_tight = max(target_exact, (uint32_t)ceilf((float)n_vid * tf));
        int bin_exact = NBINS - 1;
        int bin_tight = NBINS - 1;
        uint32_t cum = 0u;
        bool found_e = false, found_t = false;
        for (int b = NBINS - 1; b >= 0; --b) {
            cum += shist[b];
            if (!found_e && cum >= target_exact) {
                bin_exact = b;
                found_e = true;
            }
            if (!found_t && cum >= target_tight) {
                bin_tight = b;
                found_t = true;
                break;
            }
        }
        const float span = kmax - kmin;
        const float ke = kmin + ((float)bin_exact / (float)(NBINS - 1)) * span;
        const float kt = kmin + ((float)bin_tight / (float)(NBINS - 1)) * span;
        // Guard against flat noise distributions: require clear tail separation above min.
        sk_exact = fmaxf(ke, kmin + 0.15f * span);
        sk_tight = fmaxf(kt, kmin + 0.08f * span);
        sactive = (ef > 0.f) ? 1 : 0;
    }
    __syncthreads();
    if (!sactive) return;

    const float ke = sk_exact;
    const float kt = sk_tight;
    const float tm = fmaxf(0.10f, fminf(1.0f, tight_mult));
    for (int qb = tid; qb < NQ; qb += 256) {
        if (qb >= sink_qs && qb < sink_qe) continue;
        const float kv = krow[qb];
        if (kv >= ke) {
            trow[qb] = -1e30f;
        } else if (kv >= kt) {
            trow[qb] *= tm;
        }
    }
}

// ============================================================================
// KERNEL 3: sm89_sol_route_kernel (ldmatrix.x4 + near-miss tok_delta prefilter)
// ============================================================================
__global__ void __launch_bounds__(128) sm89_sol_route_kernel(
    const int8_t* __restrict__ cen8, const float* __restrict__ cens,
    const int8_t* __restrict__ kciP, const float* __restrict__ kcs,
    const __nv_bfloat16* __restrict__ vcT, const float* __restrict__ vsc,
    const float* __restrict__ threshold,
    uint16_t* __restrict__ blk_idx, int32_t* __restrict__ blk_cnt,
    __nv_bfloat16* __restrict__ o_part, float* __restrict__ m_part,
    float* __restrict__ l_part,
    float* __restrict__ tok_ref, uint32_t* __restrict__ cand_bits,
    const int32_t* __restrict__ blen, int tail,
    int T, int NTB, int NPAD, int NQ,
    int sink_s, int sink_e, int sink_qs, int sink_qe,
    int diag_lo, int diag_span, float scale_log2, float tok_delta) {
    constexpr int BN = 64, NKT = 8, NT = 16, PKC = 4, LDV = BN + 8;
    __shared__ __align__(16) int8_t sKc[BN * HD];        // 8 KB (k128B swizzled)
    __shared__ __align__(16) __nv_bfloat16 sVcT[HD * LDV];  // 18 KB
    __shared__ float sLen[BN];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, qd = lane & 3;
    const int h = blockIdx.y;
    const int qb_base = blockIdx.x * BLK;
    const int q0 = qb_base + warp * 16 + g;
    const int qr[2] = {q0, q0 + 8};
    const bool live[2] = {qr[0] < NQ, qr[1] < NQ};

    // Stage query centroids into sKc, then load via ldmatrix.x4 into qa[4][4]
    uint4* sKc16 = reinterpret_cast<uint4*>(sKc);
    for (int idx = tid; idx < BLK * 8; idx += 128) {
        const int r = idx >> 3, c16 = idx & 7;
        const int qrow = min(qb_base + r, NQ - 1);
        sKc16[swz128_off(r, c16)] = *reinterpret_cast<const uint4*>(
            cen8 + ((size_t)h * NQ + qrow) * HD + c16 * 16);
    }
    __syncthreads();

    uint32_t qa[4][4];
    {
        const int qr_ld = warp * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
        const int c16_hi = lane >> 4;
        #pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            ldmatrix_x4(qa[kc], sKc16 + swz128_off(qr_ld, kc * 2 + c16_hi));
        }
    }
    __syncthreads();

    float qsc[2], thr[2];
    bool q_in_sink[2];
    {
        const int r0 = min(qr[0], NQ - 1), r1 = min(qr[1], NQ - 1);
        qsc[0] = live[0] ? cens[(size_t)h * NQ + r0] * scale_log2 : 0.f;
        qsc[1] = live[1] ? cens[(size_t)h * NQ + r1] * scale_log2 : 0.f;
        thr[0] = live[0] ? threshold[(size_t)h * NQ + r0] : 0.f;
        thr[1] = live[1] ? threshold[(size_t)h * NQ + r1] : 0.f;
        q_in_sink[0] = live[0] && qr[0] >= sink_qs && qr[0] < sink_qe;
        q_in_sink[1] = live[1] && qr[1] >= sink_qs && qr[1] < sink_qe;
    }

    const int S = max(0, min(sink_e, NTB) - sink_s);
    int cnt[2] = {live[0] ? S : 0, live[1] ? S : 0};
    #pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        if (live[rr]) {
            uint16_t* row = blk_idx + ((size_t)h * NQ + qr[rr]) * NTB;
            for (int i = qd; i < S; i += 4) row[i] = (uint16_t)(sink_s + i);
        }
    }

    float o_acc[NT][4];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        o_acc[nt][0] = 0.f; o_acc[nt][1] = 0.f; o_acc[nt][2] = 0.f; o_acc[nt][3] = 0.f;
    }
    float m_r[2] = {NEG, NEG}, l_r[2] = {0.f, 0.f};
    float refm[2] = {NEG, NEG};
    const int W = (NTB + 31) >> 5;
    const int k_ld_sub = (lane >> 4) * 8 + (lane & 7);
    const int k_c16_sub = (lane >> 3) & 1;

    for (int gs = 0; gs < NTB; gs += BN) {
        uint32_t cbits[2][2] = {{0u, 0u}, {0u, 0u}};
        __syncthreads();
        for (int idx = tid; idx < BN * 8; idx += 128) {
            const int p = idx >> 3, c16 = idx & 7;
            cp_async16_ca(sKc16 + swz128_off(p, c16),
                          kciP + ((int64_t)h * NPAD + gs + p) * HD + c16 * 16);
        }
        if (tail) {
            for (int idx = tid; idx < HD * (BN / 8); idx += 128) {
                const int c = idx >> 3, part = idx & 7;
                cp_async16_ca(sVcT + c * LDV + part * 8,
                              vcT + ((int64_t)h * HD + c) * NPAD + gs + part * 8);
            }
        }
        if (tid < BN) sLen[tid] = (gs + tid < NTB) ? (float)block_len_of(blen, gs + tid, T) : 0.f;
        cp_commit();
        cp_wait<0>();
        __syncthreads();

        int32_t s_acc[NKT][4];
        #pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            #pragma unroll
            for (int np = 0; np < 4; ++np) {
                uint32_t kb[4];
                ldmatrix_x4(kb, sKc16 + swz128_off(np * 16 + k_ld_sub, kc * 2 + k_c16_sub));
                if (kc == 0) {
                    mma_s8_init(s_acc[2 * np], qa[0], &kb[0]);
                    mma_s8_init(s_acc[2 * np + 1], qa[0], &kb[2]);
                } else {
                    mma_s8_acc(s_acc[2 * np], qa[kc], &kb[0]);
                    mma_s8_acc(s_acc[2 * np + 1], qa[kc], &kb[2]);
                }
            }
        }

        float pv[NKT][4];
        #pragma unroll
        for (int nt = 0; nt < NKT; ++nt) {
            const int c0 = nt * 8 + qd * 2;
            const float ks0 = kcs[(int64_t)h * NPAD + gs + c0];
            const float ks1 = kcs[(int64_t)h * NPAD + gs + c0 + 1];
            #pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                bool cand[2], pre[2], valid[2];
                float score[2];
                #pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    const int b = gs + c0 + cc;
                    valid[cc] = live[rr] && b < NTB;
                    pre[cc] = valid[cc] && b >= sink_s && b < sink_e;
                    score[cc] = valid[cc]
                        ? ((float)s_acc[nt][rr * 2 + cc] * qsc[rr] * (cc ? ks1 : ks0))
                        : NEG;
                    const bool in_diag = (diag_span >= 0) &&
                        ((unsigned)(b - qr[rr] - diag_lo) <= (unsigned)diag_span);
                    const bool routed = valid[cc] && ((score[cc] >= thr[rr]) || in_diag);
                    cand[cc] = !pre[cc] && (q_in_sink[rr] ? valid[cc] : routed);
                }

                int prefix = (int)cand[0] + (int)cand[1];
                int x = __shfl_up_sync(0xffffffffu, prefix, 1, 4);
                if (qd >= 1) prefix += x;
                x = __shfl_up_sync(0xffffffffu, prefix, 2, 4);
                if (qd >= 2) prefix += x;
                const int before = prefix - (int)cand[0] - (int)cand[1];
                const int total = __shfl_sync(0xffffffffu, prefix, 3, 4);
                const int slot0 = cnt[rr] + before;
                const int slot1 = slot0 + (int)cand[0];
                if (live[rr]) {
                    uint16_t* row = blk_idx + ((size_t)h * NQ + qr[rr]) * NTB;
                    if (cand[0]) row[slot0] = (uint16_t)(gs + c0);
                    if (cand[1]) row[slot1] = (uint16_t)(gs + c0 + 1);
                }
                cnt[rr] += total;

                // Token routing partition: blocks unrouted by both this row and its
                // TOK_GROUP partner (and passing optional tok_delta > 0) leave route's
                // pooled tail and move cleanly to Pass-2 per-token PV tail (zero double-counting).
                bool ctok[2] = {false, false};
                if (cand_bits) {
                    const bool nm0 = (tok_delta <= 0.f) || (score[0] >= thr[rr] - tok_delta);
                    const bool nm1 = (tok_delta <= 0.f) || (score[1] >= thr[rr] - tok_delta);
                    const uint32_t unr = (valid[0] && !pre[0] && !cand[0] && nm0 ? 1u : 0u)
                                       | (valid[1] && !pre[1] && !cand[1] && nm1 ? 2u : 0u);
                    const uint32_t peer = __shfl_xor_sync(0xffffffffu, unr | (live[rr] ? 4u : 0u), 4);
                    const uint32_t both = unr & ((peer & 4u) ? peer : 3u);
                    #pragma unroll
                    for (int cc = 0; cc < 2; ++cc) {
                        ctok[cc] = ((both >> cc) & 1u) != 0u;
                        if (ctok[cc]) {
                            const int bit = c0 + cc;
                            cbits[rr][bit >> 5] |= 1u << (bit & 31);
                            refm[rr] = fmaxf(refm[rr], score[cc]);
                        }
                    }
                }

                // Exact partition: routed, sink, and token-pass blocks leave route's pooled tail.
                // Blocks pruned by optional tok_delta > 0 have ctok=false and stay pooled here.
                pv[nt][rr * 2 + 0] = (tail && valid[0] && !(pre[0] || cand[0] || ctok[0])) ? score[0] : NEG;
                pv[nt][rr * 2 + 1] = (tail && valid[1] && !(pre[1] || cand[1] || ctok[1])) ? score[1] : NEG;
            }
        }

        if (cand_bits) {
            #pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                #pragma unroll
                for (int wd = 0; wd < 2; ++wd) {
                    uint32_t b = cbits[rr][wd];
                    b |= __shfl_xor_sync(0xffffffffu, b, 1);
                    b |= __shfl_xor_sync(0xffffffffu, b, 2);
                    const int word = (gs >> 5) + wd;
                    if (qd == 0 && live[rr] && word < W) {
                        cand_bits[((size_t)h * NQ + qr[rr]) * W + word] = b;
                    }
                }
            }
        }

        if (!tail) continue;

        float m_new[2] = {m_r[0], m_r[1]};
        #pragma unroll
        for (int nt = 0; nt < NKT; ++nt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) m_new[e >> 1] = fmaxf(m_new[e >> 1], pv[nt][e]);
        }
        #pragma unroll
        for (int off = 1; off <= 2; off <<= 1) {
            m_new[0] = fmaxf(m_new[0], __shfl_xor_sync(0xffffffffu, m_new[0], off));
            m_new[1] = fmaxf(m_new[1], __shfl_xor_sync(0xffffffffu, m_new[1], off));
        }
        const float alpha0 = ptx_exp2(m_r[0] - m_new[0]);
        const float alpha1 = ptx_exp2(m_r[1] - m_new[1]);
        m_r[0] = m_new[0];
        m_r[1] = m_new[1];

        float l_add[2] = {0.f, 0.f};
        #pragma unroll
        for (int nt = 0; nt < NKT; ++nt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int rr = e >> 1;
                const int b = gs + nt * 8 + qd * 2 + (e & 1);
                const float p = (pv[nt][e] <= TILE_MASKED) ? 0.f : ptx_exp2(pv[nt][e] - m_new[rr]);
                pv[nt][e] = p;
                l_add[rr] += p * sLen[b - gs];
            }
        }
        #pragma unroll
        for (int off = 1; off <= 2; off <<= 1) {
            l_add[0] += __shfl_xor_sync(0xffffffffu, l_add[0], off);
            l_add[1] += __shfl_xor_sync(0xffffffffu, l_add[1], off);
        }
        l_r[0] = l_r[0] * alpha0 + l_add[0];
        l_r[1] = l_r[1] * alpha1 + l_add[1];

        uint32_t pa[PKC][4];
        #pragma unroll
        for (int kk = 0; kk < PKC; ++kk) {
            pa[kk][0] = pack_bf2(pv[2 * kk][0], pv[2 * kk][1]);
            pa[kk][1] = pack_bf2(pv[2 * kk][2], pv[2 * kk][3]);
            pa[kk][2] = pack_bf2(pv[2 * kk + 1][0], pv[2 * kk + 1][1]);
            pa[kk][3] = pack_bf2(pv[2 * kk + 1][2], pv[2 * kk + 1][3]);
        }
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            o_acc[nt][0] *= alpha0; o_acc[nt][1] *= alpha0;
            o_acc[nt][2] *= alpha1; o_acc[nt][3] *= alpha1;
            const __nv_bfloat16* vcol = sVcT + (nt * 8 + g) * LDV;
            #pragma unroll
            for (int kk = 0; kk < PKC; ++kk) {
                uint32_t vb[2];
                vb[0] = *reinterpret_cast<const uint32_t*>(vcol + kk * 16 + qd * 2);
                vb[1] = *reinterpret_cast<const uint32_t*>(vcol + kk * 16 + qd * 2 + 8);
                mma_bf16(o_acc[nt], pa[kk], vb);
            }
        }
    }

    #pragma unroll
    for (int off = 1; off <= 2; off <<= 1) {
        refm[0] = fmaxf(refm[0], __shfl_xor_sync(0xffffffffu, refm[0], off));
        refm[1] = fmaxf(refm[1], __shfl_xor_sync(0xffffffffu, refm[1], off));
    }
    #pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        if (!live[rr]) continue;
        const size_t qs_idx = (size_t)h * NQ + qr[rr];
        if (qd == 0) {
            blk_cnt[qs_idx] = cnt[rr];
            if (tok_ref) tok_ref[qs_idx] = refm[rr];
            m_part[qs_idx] = m_r[rr];
            l_part[qs_idx] = l_r[rr] * 255.0f;
        }
        __nv_bfloat16* orow = o_part + qs_idx * HD;
        const float* vsrow = vsc + (size_t)h * HD;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int c = nt * 8 + qd * 2;
            orow[c]     = __float2bfloat16(o_acc[nt][rr * 2]     * (255.0f / vsrow[c]));
            orow[c + 1] = __float2bfloat16(o_acc[nt][rr * 2 + 1] * (255.0f / vsrow[c + 1]));
        }
    }
}

// ============================================================================
// KERNEL 4: sm89_sol_token_v2 (5-8x faster token routing, dual v_mode=0/1)
// ============================================================================
constexpr float HLO = 8.f;
constexpr float HW = 0.25f;
constexpr int NB_FINE = 96;
constexpr float HW_COARSE = 2.f;

__device__ __forceinline__ int hist_bin(float rel) {
    const float fine = (float)NB_FINE * HW;
    return (rel < fine) ? (int)(rel / HW)
                        : min(TOK_HIST_BINS - 1, NB_FINE + (int)((rel - fine) / HW_COARSE));
}

__device__ __forceinline__ float hist_edge(int b) {
    return (b <= NB_FINE) ? (float)b * HW
                          : ((float)NB_FINE * HW + (float)(b - NB_FINE) * HW_COARSE);
}

__global__ void sm89_token_group_kernel(
    const float* __restrict__ qmean,
    const float* __restrict__ tok_ref,
    const uint32_t* __restrict__ bits,
    int8_t* __restrict__ gcen8,
    float* __restrict__ gcens,
    float* __restrict__ gref,
    uint32_t* __restrict__ gbits,
    int NQ, int NG, int W) {
    __shared__ __align__(16) float sred[HD];
    const int grp = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const int qb0 = grp * TOK_GROUP, qb1 = min(NQ, qb0 + TOK_GROUP);
    float c = 0.f;
    for (int qb = qb0; qb < qb1; ++qb) c += qmean[((size_t)h * NQ + qb) * HD + d];
    c /= (float)(qb1 - qb0);
    const float csc = fmaxf(block_max128(fabsf(c), sred) / 127.0f, 1e-8f);
    const size_t gs = (size_t)h * NG + grp;
    gcen8[gs * HD + d] = q8(c, 1.0f / csc);
    if (d == 0) {
        gcens[gs] = csc;
        float r = NEG;
        for (int qb = qb0; qb < qb1; ++qb) r = fmaxf(r, tok_ref[(size_t)h * NQ + qb]);
        gref[gs] = r;
    }
    for (int w = d; w < W; w += HD) {
        uint32_t u = 0xffffffffu;
        for (int qb = qb0; qb < qb1; ++qb) u &= bits[((size_t)h * NQ + qb) * W + w];
        gbits[gs * W + w] = u;
    }
}

__global__ void sm89_token_tiles_kernel(
    const uint32_t* __restrict__ bits,
    uint16_t* __restrict__ tiles,
    int32_t* __restrict__ tile_cnt,
    int NG, int NTB, int W) {
    __shared__ uint32_t su[2048];
    const int grp = blockIdx.x, h = blockIdx.y, qb0 = grp * BLK;
    for (int w = threadIdx.x; w < W; w += blockDim.x) {
        uint32_t u = 0u;
        for (int r = 0; r < BLK && qb0 + r < NG; ++r) {
            u |= bits[((size_t)h * NG + qb0 + r) * W + w];
        }
        su[w] = u;
    }
    __syncthreads();
    uint16_t* out = tiles + ((size_t)h * gridDim.x + grp) * NTB;
    if (threadIdx.x == 0) {
        int n = 0;
        for (int w = 0; w < W; ++w) {
            uint32_t u = su[w];
            while (u) {
                const int b = __ffs(u) - 1;
                out[n++] = (uint16_t)(w * 32 + b);
                u &= u - 1;
            }
        }
        tile_cnt[(size_t)h * gridDim.x + grp] = n;
    }
}

// Pass 1 (QK histogram only, adaptive stride): 16KB sK + 16KB hist = 32KB SMEM
__global__ void __launch_bounds__(128, 3) sm89_sol_token_v2_p1_kernel(
    const int8_t* __restrict__ cen8, const float* __restrict__ cens,
    const int8_t* __restrict__ kiP, const float* __restrict__ ksc,
    const uint32_t* __restrict__ bits,
    const uint16_t* __restrict__ tiles, const int32_t* __restrict__ tile_cnt,
    const float* __restrict__ tok_ref, uint32_t* __restrict__ tok_hist,
    const int32_t* __restrict__ blen,
    int T, int Tp, int NG, int NTB,
    int NQB, int sink_q_start, int sink_q_end, float scale_log2, int p1_stride, int v_mode) {
    constexpr int NSTAGE = 2, NKT = 8;
    __shared__ __align__(16) int8_t sK[NSTAGE * BLK * HD];            // 16 KB
    __shared__ __align__(16) uint32_t sHist[BLK * TOK_HIST_BINS / 2];  // 16 KB

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, qd = lane & 3;
    const int h = blockIdx.z;
    const int split = blockIdx.y, nsplit = gridDim.y;
    const int W = (NTB + 31) >> 5;
    const uint16_t* my_tiles = tiles + ((size_t)h * gridDim.x + blockIdx.x) * NTB;
    const int n_tiles = tile_cnt[(size_t)h * gridDim.x + blockIdx.x];
    if (n_tiles <= 0) return;

    const int step = (n_tiles >= 256) ? p1_stride : 1;
    const int chunk = (n_tiles + nsplit - 1) / nsplit;
    const int kb_begin = split * chunk;
    const int kb_end = min(n_tiles, kb_begin + chunk);
    if (kb_begin >= kb_end) return;

    const int qb0 = blockIdx.x * BLK;
    const int64_t kd_base = (int64_t)h * Tp * HD;
    const int row0 = warp * 16 + g;
    const int rows[2] = {row0, row0 + 8};
    const int qbr[2] = {qb0 + row0, qb0 + row0 + 8};
    bool active[2];
    #pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int m0 = qbr[rr] * TOK_GROUP;
        const int m1 = min(NQB, m0 + TOK_GROUP) - 1;
        active[rr] = (qbr[rr] < NG) && !(m0 >= sink_q_start && m1 < sink_q_end);
    }

    uint4* sK16_0 = reinterpret_cast<uint4*>(sK);
    for (int idx = tid; idx < BLK * 8; idx += 128) {
        const int r = idx >> 3, c16 = idx & 7;
        const int qrow = min(qb0 + r, NG - 1);
        sK16_0[swz128_off(r, c16)] = *reinterpret_cast<const uint4*>(
            cen8 + ((size_t)h * NG + qrow) * HD + c16 * 16);
    }
    for (int i = tid; i < BLK * TOK_HIST_BINS / 2; i += 128) sHist[i] = 0u;
    __syncthreads();

    uint32_t qa[4][4];
    {
        const int qr_ld = warp * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
        const int c16_hi = lane >> 4;
        #pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            ldmatrix_x4(qa[kc], sK16_0 + swz128_off(qr_ld, kc * 2 + c16_hi));
        }
    }
    float qsc[2], ref_f[2];
    {
        const int r0 = min(qbr[0], NG - 1), r1 = min(qbr[1], NG - 1);
        qsc[0] = cens[(size_t)h * NG + r0] * scale_log2;
        qsc[1] = cens[(size_t)h * NG + r1] * scale_log2;
        ref_f[0] = active[0] ? tok_ref[(size_t)h * NG + r0] : NEG;
        ref_f[1] = active[1] ? tok_ref[(size_t)h * NG + r1] : NEG;
    }
    __syncthreads();

    const uint32_t* bmrow[2] = {
        bits + ((size_t)h * NG + min(qbr[0], NG - 1)) * W,
        bits + ((size_t)h * NG + min(qbr[1], NG - 1)) * W,
    };

    auto stage_k = [&](int kbi, int buf) {
        const int64_t k0 = (int64_t)kbi * BLK;
        uint4* dst16 = reinterpret_cast<uint4*>(sK + (size_t)buf * BLK * HD);
        for (int idx = tid; idx < BLK * 8; idx += 128) {
            const int p = idx >> 3, c16 = idx & 7;
            cp_async16_cg(dst16 + swz128_off(p, c16), kiP + kd_base + (k0 + p) * HD + c16 * 16);
        }
    };

    stage_k(my_tiles[kb_begin], 0);
    cp_commit();

    const int k_ld_sub = (lane >> 4) * 8 + (lane & 7);
    const int k_c16_sub = (lane >> 3) & 1;

    for (int kb = kb_begin, it = 0; kb < kb_end; kb += step, ++it) {
        const int j = my_tiles[kb];
        const int cur = it & 1;
        const int ahead = kb + step;
        if (ahead < kb_end) stage_k(my_tiles[ahead], cur ^ 1);
        cp_commit();
        cp_wait<1>();
        __syncthreads();

        const bool masked[2] = {
            !active[0] || !((__ldg(bmrow[0] + (j >> 5)) >> (j & 31)) & 1u),
            !active[1] || !((__ldg(bmrow[1] + (j >> 5)) >> (j & 31)) & 1u),
        };
        if (__all_sync(0xffffffffu, masked[0] && masked[1])) {
            __syncthreads();
            continue;
        }

        const uint4* sK16 = reinterpret_cast<const uint4*>(sK + (size_t)cur * BLK * HD);
        int32_t s_acc[NKT][4];
        #pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            #pragma unroll
            for (int np = 0; np < 4; ++np) {
                uint32_t kb_r[4];
                ldmatrix_x4(kb_r, sK16 + swz128_off(np * 16 + k_ld_sub, kc * 2 + k_c16_sub));
                if (kc == 0) {
                    mma_s8_init(s_acc[2 * np], qa[0], &kb_r[0]);
                    mma_s8_init(s_acc[2 * np + 1], qa[0], &kb_r[2]);
                } else {
                    mma_s8_acc(s_acc[2 * np], qa[kc], &kb_r[0]);
                    mma_s8_acc(s_acc[2 * np + 1], qa[kc], &kb_r[2]);
                }
            }
        }

        const float ks = __ldg(ksc + ((size_t)h * NTB + j) * 4 + qd);
        const float qks0 = qsc[0] * ks;
        const float qks1 = qsc[1] * ks;
        const int blk_len = blen ? block_len_of(blen, j, T) : min(BLK, T - j * BLK);
        const bool need_mask = (blk_len < BLK);

        #pragma unroll
        for (int nt = 0; nt < NKT; ++nt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int row = e >> 1;
                if (masked[row]) continue;
                const int p_slot = nt * 8 + qd * 2 + (e & 1);
                const int tok_local = (v_mode == 0) ? perm_key(p_slot) : p_slot;
                if (need_mask && tok_local >= blk_len) continue;
                const float s = __int2float_rn(s_acc[nt][e]) * (row ? qks1 : qks0);
                const float rel = s - ref_f[row] + HLO;
                if (rel >= 0.f) {
                    const int bin = hist_bin(rel);
                    atomicAdd(&sHist[(rows[row] * TOK_HIST_BINS + bin) >> 1],
                              (bin & 1) ? 0x10000u : 1u);
                }
            }
        }
        __syncthreads();
    }
    cp_wait<0>();

    for (int i = tid; i < BLK * TOK_HIST_BINS; i += 128) {
        const int r = i / TOK_HIST_BINS, qb = qb0 + r;
        const uint32_t c = (sHist[i >> 1] >> ((i & 1) ? 16 : 0)) & 0xffffu;
        if (qb < NG && c) {
            atomicAdd(&tok_hist[((size_t)h * NG + qb) * TOK_HIST_BINS + (i % TOK_HIST_BINS)], c);
        }
    }
}

// Pass 2 (tail == 0): QK token extract only, zero V traffic, 16.25 KB SMEM
__global__ void __launch_bounds__(128, 3) sm89_sol_token_v2_p2_notail_kernel(
    const int8_t* __restrict__ cen8, const float* __restrict__ cens,
    const int8_t* __restrict__ kiP, const float* __restrict__ ksc,
    const uint32_t* __restrict__ bits,
    const uint16_t* __restrict__ tiles, const int32_t* __restrict__ tile_cnt,
    const float* __restrict__ tok_ref, const uint32_t* __restrict__ tok_hist,
    uint32_t* __restrict__ tok_idx, int32_t* __restrict__ tok_cnt,
    const int32_t* __restrict__ blen,
    int T, int Tp, int NG, int NTB, int n_tok,
    int NQB, int sink_q_start, int sink_q_end, float scale_log2, int p1_stride, int v_mode) {
    constexpr int NSTAGE = 2, NKT = 8;
    __shared__ __align__(16) int8_t sK[NSTAGE * BLK * HD];  // 16 KB
    __shared__ __align__(16) float sthr[BLK];                // 256 B

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, qd = lane & 3;
    const int h = blockIdx.z;
    const int split = blockIdx.y, nsplit = gridDim.y;
    const int W = (NTB + 31) >> 5;
    const uint16_t* my_tiles = tiles + ((size_t)h * gridDim.x + blockIdx.x) * NTB;
    const int n_tiles = tile_cnt[(size_t)h * gridDim.x + blockIdx.x];
    if (n_tiles <= 0) return;

    const int chunk = (n_tiles + nsplit - 1) / nsplit;
    const int kb_begin = split * chunk;
    const int kb_end = min(n_tiles, kb_begin + chunk);
    if (kb_begin >= kb_end) return;

    const int qb0 = blockIdx.x * BLK;
    const int64_t kd_base = (int64_t)h * Tp * HD;
    const int row0 = warp * 16 + g;
    const int rows[2] = {row0, row0 + 8};
    const int qbr[2] = {qb0 + row0, qb0 + row0 + 8};
    bool active[2];
    #pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int m0 = qbr[rr] * TOK_GROUP;
        const int m1 = min(NQB, m0 + TOK_GROUP) - 1;
        active[rr] = (qbr[rr] < NG) && !(m0 >= sink_q_start && m1 < sink_q_end);
    }

    uint4* sK16_0 = reinterpret_cast<uint4*>(sK);
    for (int idx = tid; idx < BLK * 8; idx += 128) {
        const int r = idx >> 3, c16 = idx & 7;
        const int qrow = min(qb0 + r, NG - 1);
        sK16_0[swz128_off(r, c16)] = *reinterpret_cast<const uint4*>(
            cen8 + ((size_t)h * NG + qrow) * HD + c16 * 16);
    }
    if (tid < BLK) {
        const int qb = qb0 + tid;
        float t = 3.0e38f;
        const int m0 = qb * TOK_GROUP, m1 = min(NQB, m0 + TOK_GROUP) - 1;
        if (qb < NG && !(m0 >= sink_q_start && m1 < sink_q_end)) {
            const uint32_t* hh = tok_hist + ((size_t)h * NG + qb) * TOK_HIST_BINS;
            const uint32_t mult = (uint32_t)((n_tiles >= 256) ? p1_stride : 1);
            uint32_t acc = 0;
            int b = TOK_HIST_BINS - 1;
            for (; b >= 0; --b) {
                acc += hh[b] * mult;
                if (acc > (uint32_t)n_tok) break;
            }
            t = tok_ref[(size_t)h * NG + qb] - HLO + hist_edge(b + 1);
        }
        sthr[tid] = t;
    }
    __syncthreads();

    uint32_t qa[4][4];
    {
        const int qr_ld = warp * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
        const int c16_hi = lane >> 4;
        #pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            ldmatrix_x4(qa[kc], sK16_0 + swz128_off(qr_ld, kc * 2 + c16_hi));
        }
    }
    float qsc[2], thr[2] = {sthr[rows[0]], sthr[rows[1]]};
    {
        const int r0 = min(qbr[0], NG - 1), r1 = min(qbr[1], NG - 1);
        qsc[0] = cens[(size_t)h * NG + r0] * scale_log2;
        qsc[1] = cens[(size_t)h * NG + r1] * scale_log2;
    }
    __syncthreads();

    const uint32_t* bmrow[2] = {
        bits + ((size_t)h * NG + min(qbr[0], NG - 1)) * W,
        bits + ((size_t)h * NG + min(qbr[1], NG - 1)) * W,
    };

    auto stage_k = [&](int kbi, int buf) {
        const int64_t k0 = (int64_t)kbi * BLK;
        uint4* dst16 = reinterpret_cast<uint4*>(sK + (size_t)buf * BLK * HD);
        for (int idx = tid; idx < BLK * 8; idx += 128) {
            const int p = idx >> 3, c16 = idx & 7;
            cp_async16_cg(dst16 + swz128_off(p, c16), kiP + kd_base + (k0 + p) * HD + c16 * 16);
        }
    };

    stage_k(my_tiles[kb_begin], 0);
    cp_commit();

    const int k_ld_sub = (lane >> 4) * 8 + (lane & 7);
    const int k_c16_sub = (lane >> 3) & 1;

    for (int kb = kb_begin, it = 0; kb < kb_end; ++kb, ++it) {
        const int j = my_tiles[kb];
        const int cur = it & 1;
        if (kb + 1 < kb_end) stage_k(my_tiles[kb + 1], cur ^ 1);
        cp_commit();
        cp_wait<1>();
        __syncthreads();

        const bool masked[2] = {
            !active[0] || !((__ldg(bmrow[0] + (j >> 5)) >> (j & 31)) & 1u),
            !active[1] || !((__ldg(bmrow[1] + (j >> 5)) >> (j & 31)) & 1u),
        };
        if (__all_sync(0xffffffffu, masked[0] && masked[1])) {
            __syncthreads();
            continue;
        }

        const uint4* sK16 = reinterpret_cast<const uint4*>(sK + (size_t)cur * BLK * HD);
        int32_t s_acc[NKT][4];
        #pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            #pragma unroll
            for (int np = 0; np < 4; ++np) {
                uint32_t kb_r[4];
                ldmatrix_x4(kb_r, sK16 + swz128_off(np * 16 + k_ld_sub, kc * 2 + k_c16_sub));
                if (kc == 0) {
                    mma_s8_init(s_acc[2 * np], qa[0], &kb_r[0]);
                    mma_s8_init(s_acc[2 * np + 1], qa[0], &kb_r[2]);
                } else {
                    mma_s8_acc(s_acc[2 * np], qa[kc], &kb_r[0]);
                    mma_s8_acc(s_acc[2 * np + 1], qa[kc], &kb_r[2]);
                }
            }
        }

        const float ks = __ldg(ksc + ((size_t)h * NTB + j) * 4 + qd);
        const float qks0 = qsc[0] * ks;
        const float qks1 = qsc[1] * ks;
        const int blk_len = blen ? block_len_of(blen, j, T) : min(BLK, T - j * BLK);
        const bool need_mask = (blk_len < BLK);

        uint32_t sel[2] = {0u, 0u};
        #pragma unroll
        for (int nt = 0; nt < NKT; ++nt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int row = e >> 1;
                if (masked[row]) continue;
                const int p_slot = nt * 8 + qd * 2 + (e & 1);
                const int tok_local = (v_mode == 0) ? perm_key(p_slot) : p_slot;
                if (need_mask && tok_local >= blk_len) continue;
                const float s = __int2float_rn(s_acc[nt][e]) * (row ? qks1 : qks0);
                if (s >= thr[row]) sel[row] |= 1u << (nt * 2 + (e & 1));
            }
        }
        #pragma unroll
        for (int row = 0; row < 2; ++row) {
            const int mine = __popc(sel[row]);
            int prefix = mine;
            int x = __shfl_up_sync(0xffffffffu, prefix, 1, 4);
            if (qd >= 1) prefix += x;
            x = __shfl_up_sync(0xffffffffu, prefix, 2, 4);
            if (qd >= 2) prefix += x;
            const int total = __shfl_sync(0xffffffffu, prefix, 3, 4);
            uint32_t base = 0u;
            if (qd == 0 && total) {
                base = (uint32_t)atomicAdd(&tok_cnt[(size_t)h * NG + qbr[row]], total);
            }
            base = __shfl_sync(0xffffffffu, base, lane & ~3);
            const uint32_t first = base + (uint32_t)(prefix - mine);
            #pragma unroll
            for (int b = 0; b < 2 * NKT; ++b) {
                if (sel[row] & (1u << b)) {
                    const uint32_t slot = first + (uint32_t)__popc(sel[row] & ((1u << b) - 1u));
                    if (slot < (uint32_t)n_tok) {
                        const int p_slot = (b >> 1) * 8 + qd * 2 + (b & 1);
                        const int tok_local = (v_mode == 0) ? perm_key(p_slot) : p_slot;
                        tok_idx[((size_t)h * NG + qbr[row]) * n_tok + slot] =
                            (uint32_t)(j * BLK + tok_local);
                    }
                }
            }
        }
        __syncthreads();
    }
    cp_wait<0>();
}

// Pass 2 (tail != 0): Dual-mode QK extract + exact per-token PV tail (zero double-counting!)
//   V_MODE==0: u8 x s8 INT8 PV (unpermuted int8 vTi)
//   V_MODE==1: e4m3 x e4m3 FP8-PV (16-row permuted fp8_e4m3 vTi, f16 accum, 128x scaling)
//   SMEM = exactly 32,768 B (16KB sK + 16KB sVt; sthr transiently reuses sVt(0) before loop).
//   Outputs (part_o, part_m, part_l) in exact handover units (o_real*255/vsc, m_log2, l_real*255).
template <int V_MODE>
__global__ void __launch_bounds__(128, 3) sm89_sol_token_v2_p2_tail_kernel(
    const int8_t* __restrict__ cen8, const float* __restrict__ cens,
    const int8_t* __restrict__ kiP, const float* __restrict__ ksc,
    const uint8_t* __restrict__ vTi,
    const uint32_t* __restrict__ bits,
    const uint16_t* __restrict__ tiles, const int32_t* __restrict__ tile_cnt,
    const float* __restrict__ tok_ref, const uint32_t* __restrict__ tok_hist,
    uint32_t* __restrict__ tok_idx, int32_t* __restrict__ tok_cnt,
    __nv_bfloat16* __restrict__ part_o, float* __restrict__ part_m,
    float* __restrict__ part_l, const int32_t* __restrict__ blen,
    int T, int Tp, int NG, int NTB, int n_tok,
    int NQB, int sink_q_start, int sink_q_end, float scale_log2, int p1_stride) {
    constexpr int NSTAGE = 2, NKT = 8, NT = 16;
    // 32,768 B exact SMEM: 8KB sQ (persistent cen8, frees 16 qa regs!) + 16KB sK[2] + 8KB sVt
    __shared__ __align__(16) int8_t sQ[BLK * HD];            //  8 KB (k128B, read-only after prologue)
    __shared__ __align__(16) int8_t sK[NSTAGE * BLK * HD];   // 16 KB (k128B, double-buffered)
    __shared__ __align__(16) int8_t sVt[HD * BLK];           //  8 KB (k64B, overlapped with QK+softmax)

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, qd = lane & 3;
    const int qb0 = blockIdx.x * BLK;
    const int row0 = warp * 16 + g;
    const int qbr0 = qb0 + row0;

    const int n_tiles = tile_cnt[(size_t)blockIdx.z * gridDim.x + blockIdx.x];
    const int chunk = (n_tiles + (int)gridDim.y - 1) / (int)gridDim.y;
    const int kb_begin = (int)blockIdx.y * chunk;
    const int kb_end = min(n_tiles, kb_begin + chunk);
    if (kb_begin >= kb_end) {
        // Must still write empty tail state so merge never reads uninitialized memory
        const __nv_bfloat162 z2 = __floats2bfloat162_rn(0.f, 0.f);
        #pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int qr = qbr0 + rr * 8;
            if (qr >= NG) continue;
            const size_t qs = ((size_t)blockIdx.y * gridDim.z + blockIdx.z) * NG + qr;
            if (qd == 0) {
                part_m[qs] = NEG;
                part_l[qs] = 0.f;
            }
            __nv_bfloat16* orow = part_o + qs * HD;
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                *reinterpret_cast<__nv_bfloat162*>(orow + nt * 8 + qd * 2) = z2;
            }
        }
        return;
    }

    const int W = (NTB + 31) >> 5;
    uint32_t act_mask = 0u;
    #pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int qr = qbr0 + rr * 8;
        const int m0 = qr * TOK_GROUP;
        const int m1 = min(NQB, m0 + TOK_GROUP) - 1;
        if (qr < NG && !(m0 >= sink_q_start && m1 < sink_q_end)) act_mask |= (1u << rr);
    }

    // Stage centroids permanently in sQ and transient thresholds in sVt before KV loop
    uint4* sQ16 = reinterpret_cast<uint4*>(sQ);
    for (int idx = tid; idx < BLK * 8; idx += 128) {
        const int r = idx >> 3, c16 = idx & 7;
        const int qrow = min(qb0 + r, NG - 1);
        sQ16[swz128_off(r, c16)] = *reinterpret_cast<const uint4*>(
            cen8 + ((size_t)blockIdx.z * NG + qrow) * HD + c16 * 16);
    }
    float* sthr = reinterpret_cast<float*>(sVt);
    if (tid < BLK) {
        const int qb = qb0 + tid;
        float t = 3.0e38f;
        const int m0 = qb * TOK_GROUP, m1 = min(NQB, m0 + TOK_GROUP) - 1;
        if (qb < NG && !(m0 >= sink_q_start && m1 < sink_q_end)) {
            const uint32_t* hh = tok_hist + ((size_t)blockIdx.z * NG + qb) * TOK_HIST_BINS;
            const uint32_t mult = (uint32_t)((n_tiles >= 256) ? p1_stride : 1);
            uint32_t acc = 0;
            int b = TOK_HIST_BINS - 1;
            for (; b >= 0; --b) {
                acc += hh[b] * mult;
                if (acc > (uint32_t)n_tok) break;
            }
            t = tok_ref[(size_t)blockIdx.z * NG + qb] - HLO + hist_edge(b + 1);
        }
        sthr[tid] = t;
    }
    __syncthreads();

    const float thr[2] = {sthr[row0], sthr[row0 + 8]};
    float qsc[2];
    {
        const int r0 = min(qbr0, NG - 1), r1 = min(qbr0 + 8, NG - 1);
        qsc[0] = cens[(size_t)blockIdx.z * NG + r0] * scale_log2;
        qsc[1] = cens[(size_t)blockIdx.z * NG + r1] * scale_log2;
    }
    __syncthreads();

    kiP += (int64_t)blockIdx.z * Tp * HD;
    vTi += (int64_t)blockIdx.z * HD * Tp;

    float o_acc[NT][4];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        o_acc[nt][0] = 0.f; o_acc[nt][1] = 0.f; o_acc[nt][2] = 0.f; o_acc[nt][3] = 0.f;
    }
    float m_r[2] = {NEG, NEG}, l_r[2] = {0.f, 0.f}, c_r[2] = {NEG, NEG};

    const uint32_t bm_off0 = ((uint32_t)blockIdx.z * (uint32_t)NG + (uint32_t)min(qbr0, NG - 1)) * (uint32_t)W;
    const uint32_t bm_off1 = ((uint32_t)blockIdx.z * (uint32_t)NG + (uint32_t)min(qbr0 + 8, NG - 1)) * (uint32_t)W;
    const uint32_t tile_base = ((uint32_t)blockIdx.z * gridDim.x + blockIdx.x) * (uint32_t)NTB + (uint32_t)kb_begin;
    const int n_my = kb_end - kb_begin;
    const int qr_ld = warp * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int c16_hi = lane >> 4;
    const int k_ld_sub = (lane >> 4) * 8 + (lane & 7);
    const int k_c16_sub = (lane >> 3) & 1;

    auto stage_k = [&](int kbi, int buf) {
        const int64_t k0 = (int64_t)kbi * BLK;
        uint4* dstK = reinterpret_cast<uint4*>(sK + (size_t)buf * BLK * HD);
        for (int idx = tid; idx < BLK * 8; idx += 128) {
            const int p = idx >> 3, c16 = idx & 7;
            cp_async16_cg(dstK + swz128_off(p, c16), kiP + (k0 + p) * HD + c16 * 16);
        }
    };
    auto stage_v = [&](int kbi) {
        const int64_t k0 = (int64_t)kbi * BLK;
        uint4* dstV = reinterpret_cast<uint4*>(sVt);
        for (int idx = tid; idx < HD * 4; idx += 128) {
            const int c = idx >> 2, part = idx & 3;
            cp_async16_cg(dstV + swz64_off(c, part), vTi + (int64_t)c * Tp + k0 + part * 16);
        }
    };

    // Pipeline invariant: 1 cp.async group in flight (K_cur) at loop entry
    stage_k((int)tiles[tile_base], 0);
    cp_commit();

    for (int kb = 0; kb < n_my; ++kb) {
        const int j = (int)tiles[tile_base + (uint32_t)kb];
        const int cur = kb & 1;
        cp_wait<0>();
        __syncthreads();

        // Issue V(cur) (overlaps with QK+softmax) then K(next) (overlaps with QK+softmax+PV)
        stage_v(j);
        cp_commit();
        if (kb + 1 < n_my) stage_k((int)tiles[tile_base + (uint32_t)(kb + 1)], cur ^ 1);
        cp_commit();

        const bool masked[2] = {
            !(act_mask & 1u) || !((__ldg(bits + bm_off0 + (uint32_t)(j >> 5)) >> (j & 31)) & 1u),
            !(act_mask & 2u) || !((__ldg(bits + bm_off1 + (uint32_t)(j >> 5)) >> (j & 31)) & 1u),
        };
        if (__all_sync(0xffffffffu, masked[0] && masked[1])) {
            cp_wait<1>();
            __syncthreads();
            __syncthreads();
            continue;
        }

        const uint4* sK16 = reinterpret_cast<const uint4*>(sK + (size_t)cur * BLK * HD);
        int32_t s_acc[NKT][4];
        #pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            uint32_t qa_k[4];
            ldmatrix_x4(qa_k, sQ16 + swz128_off(qr_ld, kc * 2 + c16_hi));
            #pragma unroll
            for (int np = 0; np < 4; ++np) {
                uint32_t kb_r[4];
                ldmatrix_x4(kb_r, sK16 + swz128_off(np * 16 + k_ld_sub, kc * 2 + k_c16_sub));
                if (kc == 0) {
                    mma_s8_init(s_acc[2 * np], qa_k, &kb_r[0]);
                    mma_s8_init(s_acc[2 * np + 1], qa_k, &kb_r[2]);
                } else {
                    mma_s8_acc(s_acc[2 * np], qa_k, &kb_r[0]);
                    mma_s8_acc(s_acc[2 * np + 1], qa_k, &kb_r[2]);
                }
            }
        }

        const float ks = __ldg(ksc + ((size_t)blockIdx.z * NTB + j) * 4 + qd);
        const float qks0 = qsc[0] * ks;
        const float qks1 = qsc[1] * ks;
        const int blk_len = blen ? block_len_of(blen, j, T) : min(BLK, T - j * BLK);
        const bool need_mask = (blk_len < BLK);

        float p_val[NKT][4];
        uint32_t sel[2] = {0u, 0u};
        #pragma unroll
        for (int nt = 0; nt < NKT; ++nt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int row = e >> 1;
                float s = NEG;
                if (!masked[row]) {
                    const int p_slot = nt * 8 + qd * 2 + (e & 1);
                    const int tok_local = (V_MODE == 0) ? perm_key(p_slot) : p_slot;
                    if (!need_mask || tok_local < blk_len) {
                        s = __int2float_rn(s_acc[nt][e]) * (row ? qks1 : qks0);
                        if (s >= thr[row]) sel[row] |= 1u << (nt * 2 + (e & 1));
                    }
                }
                p_val[nt][e] = s;
            }
        }

        // Reserve slots for top-n_tok tokens; only listed tokens leave the tail!
        #pragma unroll
        for (int row = 0; row < 2; ++row) {
            const int mine = __popc(sel[row]);
            int prefix = mine;
            int x = __shfl_up_sync(0xffffffffu, prefix, 1, 4);
            if (qd >= 1) prefix += x;
            x = __shfl_up_sync(0xffffffffu, prefix, 2, 4);
            if (qd >= 2) prefix += x;
            const int total = __shfl_sync(0xffffffffu, prefix, 3, 4);
            const size_t qslot = (size_t)blockIdx.z * NG + (qbr0 + row * 8);
            uint32_t base = 0u;
            if (qd == 0 && total) base = (uint32_t)atomicAdd(&tok_cnt[qslot], total);
            base = __shfl_sync(0xffffffffu, base, lane & ~3);
            const uint32_t first = base + (uint32_t)(prefix - mine);
            #pragma unroll
            for (int b = 0; b < 2 * NKT; ++b) {
                if (sel[row] & (1u << b)) {
                    const uint32_t slot = first + (uint32_t)__popc(sel[row] & ((1u << b) - 1u));
                    if (slot < (uint32_t)n_tok) {
                        const int nt = b >> 1;
                        const int p_slot = nt * 8 + qd * 2 + (b & 1);
                        const int tok_local = (V_MODE == 0) ? perm_key(p_slot) : p_slot;
                        tok_idx[qslot * n_tok + slot] = (uint32_t)(j * BLK + tok_local);
                        p_val[nt][row * 2 + (b & 1)] = NEG;
                    }
                }
            }
        }

        // Guarded tile-local online softmax (c_r floored at m_r - 20 for full 8-bit dynamic range)
        float bmax[2] = {
            (m_r[0] > TILE_MASKED) ? (m_r[0] - 20.f) : NEG,
            (m_r[1] > TILE_MASKED) ? (m_r[1] - 20.f) : NEG,
        };
        bool has[2] = {false, false};
        #pragma unroll
        for (int nt = 0; nt < NKT; ++nt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int row = e >> 1;
                if (p_val[nt][e] > TILE_MASKED) {
                    has[row] = true;
                    bmax[row] = fmaxf(bmax[row], p_val[nt][e]);
                }
            }
        }
        #pragma unroll
        for (int off = 1; off <= 2; off <<= 1) {
            bmax[0] = fmaxf(bmax[0], __shfl_xor_sync(0xffffffffu, bmax[0], off));
            bmax[1] = fmaxf(bmax[1], __shfl_xor_sync(0xffffffffu, bmax[1], off));
            has[0] |= (__shfl_xor_sync(0xffffffffu, (int)has[0], off) != 0);
            has[1] |= (__shfl_xor_sync(0xffffffffu, (int)has[1], off) != 0);
        }

        // V_MODE==0 uses peak 255 (LOG2_255); V_MODE==1 uses peak 128 (7.0f -> 3.55x FP16 headroom)
        constexpr float P_LOG2_PEAK = (V_MODE == 0) ? LOG2_255 : 7.0f;
        float alpha[2], m_off[2];
        #pragma unroll
        for (int row = 0; row < 2; ++row) {
            if (has[row]) {
                alpha[row] = (c_r[row] > TILE_MASKED) ? ptx_exp2(c_r[row] - bmax[row]) : 0.f;
                c_r[row] = bmax[row];
                m_r[row] = fmaxf(m_r[row], bmax[row]);
                m_off[row] = bmax[row] - P_LOG2_PEAK;
            } else {
                alpha[row] = 1.f;
                m_off[row] = 3.0e38f;
            }
        }

        uint32_t pa[2][4];
        if constexpr (V_MODE == 0) {
            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int b0 = 4 * kk;
                pa[kk][0] = pack_u8x4(
                    ptx_exp2(p_val[b0][0] - m_off[0]), ptx_exp2(p_val[b0][1] - m_off[0]),
                    ptx_exp2(p_val[b0 + 1][0] - m_off[0]), ptx_exp2(p_val[b0 + 1][1] - m_off[0]));
                pa[kk][1] = pack_u8x4(
                    ptx_exp2(p_val[b0][2] - m_off[1]), ptx_exp2(p_val[b0][3] - m_off[1]),
                    ptx_exp2(p_val[b0 + 1][2] - m_off[1]), ptx_exp2(p_val[b0 + 1][3] - m_off[1]));
                pa[kk][2] = pack_u8x4(
                    ptx_exp2(p_val[b0 + 2][0] - m_off[0]), ptx_exp2(p_val[b0 + 2][1] - m_off[0]),
                    ptx_exp2(p_val[b0 + 3][0] - m_off[0]), ptx_exp2(p_val[b0 + 3][1] - m_off[0]));
                pa[kk][3] = pack_u8x4(
                    ptx_exp2(p_val[b0 + 2][2] - m_off[1]), ptx_exp2(p_val[b0 + 2][3] - m_off[1]),
                    ptx_exp2(p_val[b0 + 3][2] - m_off[1]), ptx_exp2(p_val[b0 + 3][3] - m_off[1]));
            }
            uint32_t li0 = 0u, li1 = 0u;
            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                li0 = __dp4a(pa[kk][0], 0x01010101u, li0);
                li0 = __dp4a(pa[kk][2], 0x01010101u, li0);
                li1 = __dp4a(pa[kk][1], 0x01010101u, li1);
                li1 = __dp4a(pa[kk][3], 0x01010101u, li1);
            }
            #pragma unroll
            for (int off = 1; off <= 2; off <<= 1) {
                li0 += __shfl_xor_sync(0xffffffffu, li0, off);
                li1 += __shfl_xor_sync(0xffffffffu, li1, off);
            }
            l_r[0] = fmaf(l_r[0], alpha[0], __int2float_rn((int32_t)li0));
            l_r[1] = fmaf(l_r[1], alpha[1], __int2float_rn((int32_t)li1));
        } else {
            float l_tile0 = 0.f, l_tile1 = 0.f;
            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int b0 = 4 * kk;
                const float p00 = ptx_exp2(p_val[b0][0] - m_off[0]);
                const float p01 = ptx_exp2(p_val[b0][1] - m_off[0]);
                const float p02 = ptx_exp2(p_val[b0][2] - m_off[1]);
                const float p03 = ptx_exp2(p_val[b0][3] - m_off[1]);
                const float p10 = ptx_exp2(p_val[b0 + 1][0] - m_off[0]);
                const float p11 = ptx_exp2(p_val[b0 + 1][1] - m_off[0]);
                const float p12 = ptx_exp2(p_val[b0 + 1][2] - m_off[1]);
                const float p13 = ptx_exp2(p_val[b0 + 1][3] - m_off[1]);
                l_tile0 += p00 + p01 + p10 + p11;
                l_tile1 += p02 + p03 + p12 + p13;
                pa[kk][0] = pack_e4m3x4(p00, p01, p10, p11);
                pa[kk][1] = pack_e4m3x4(p02, p03, p12, p13);
                const float p20 = ptx_exp2(p_val[b0 + 2][0] - m_off[0]);
                const float p21 = ptx_exp2(p_val[b0 + 2][1] - m_off[0]);
                const float p22 = ptx_exp2(p_val[b0 + 2][2] - m_off[1]);
                const float p23 = ptx_exp2(p_val[b0 + 2][3] - m_off[1]);
                const float p30 = ptx_exp2(p_val[b0 + 3][0] - m_off[0]);
                const float p31 = ptx_exp2(p_val[b0 + 3][1] - m_off[0]);
                const float p32 = ptx_exp2(p_val[b0 + 3][2] - m_off[1]);
                const float p33 = ptx_exp2(p_val[b0 + 3][3] - m_off[1]);
                l_tile0 += p20 + p21 + p30 + p31;
                l_tile1 += p22 + p23 + p32 + p33;
                pa[kk][2] = pack_e4m3x4(p20, p21, p30, p31);
                pa[kk][3] = pack_e4m3x4(p22, p23, p32, p33);
            }
            #pragma unroll
            for (int off = 1; off <= 2; off <<= 1) {
                l_tile0 += __shfl_xor_sync(0xffffffffu, l_tile0, off);
                l_tile1 += __shfl_xor_sync(0xffffffffu, l_tile1, off);
            }
            l_r[0] = fmaf(l_r[0], alpha[0], l_tile0);
            l_r[1] = fmaf(l_r[1], alpha[1], l_tile1);
        }

        cp_wait<1>();
        __syncthreads();
        const uint4* sVt16 = reinterpret_cast<const uint4*>(sVt);
        #pragma unroll
        for (int np = 0; np < 8; ++np) {
            uint32_t vb[4];
            const int nt0 = 2 * np, nt1 = 2 * np + 1;
            if constexpr (V_MODE == 0) {
                int32_t d0[4], d1[4];
                ldmatrix_x4(vb, sVt16 + swz64_off(np * 16 + k_ld_sub, k_c16_sub));
                mma_u8s8_init(d0, pa[0], &vb[0]);
                mma_u8s8_init(d1, pa[0], &vb[2]);
                ldmatrix_x4(vb, sVt16 + swz64_off(np * 16 + k_ld_sub, 2 + k_c16_sub));
                mma_u8s8_acc(d0, pa[1], &vb[0]);
                mma_u8s8_acc(d1, pa[1], &vb[2]);
                o_acc[nt0][0] = fmaf(o_acc[nt0][0], alpha[0], __int2float_rn(d0[0]));
                o_acc[nt0][1] = fmaf(o_acc[nt0][1], alpha[0], __int2float_rn(d0[1]));
                o_acc[nt0][2] = fmaf(o_acc[nt0][2], alpha[1], __int2float_rn(d0[2]));
                o_acc[nt0][3] = fmaf(o_acc[nt0][3], alpha[1], __int2float_rn(d0[3]));
                o_acc[nt1][0] = fmaf(o_acc[nt1][0], alpha[0], __int2float_rn(d1[0]));
                o_acc[nt1][1] = fmaf(o_acc[nt1][1], alpha[0], __int2float_rn(d1[1]));
                o_acc[nt1][2] = fmaf(o_acc[nt1][2], alpha[1], __int2float_rn(d1[2]));
                o_acc[nt1][3] = fmaf(o_acc[nt1][3], alpha[1], __int2float_rn(d1[3]));
            } else {
                uint32_t d0[2], d1[2];
                ldmatrix_x4(vb, sVt16 + swz64_off(np * 16 + k_ld_sub, k_c16_sub));
                mma_e4m3_f16_init(d0, pa[0], &vb[0]);
                mma_e4m3_f16_init(d1, pa[0], &vb[2]);
                ldmatrix_x4(vb, sVt16 + swz64_off(np * 16 + k_ld_sub, 2 + k_c16_sub));
                mma_e4m3_f16_acc(d0, pa[1], &vb[0]);
                mma_e4m3_f16_acc(d1, pa[1], &vb[2]);
                float t0, t1;
                unpack_f16x2(d0[0], t0, t1);
                o_acc[nt0][0] = fmaf(o_acc[nt0][0], alpha[0], t0);
                o_acc[nt0][1] = fmaf(o_acc[nt0][1], alpha[0], t1);
                unpack_f16x2(d0[1], t0, t1);
                o_acc[nt0][2] = fmaf(o_acc[nt0][2], alpha[1], t0);
                o_acc[nt0][3] = fmaf(o_acc[nt0][3], alpha[1], t1);
                unpack_f16x2(d1[0], t0, t1);
                o_acc[nt1][0] = fmaf(o_acc[nt1][0], alpha[0], t0);
                o_acc[nt1][1] = fmaf(o_acc[nt1][1], alpha[0], t1);
                unpack_f16x2(d1[1], t0, t1);
                o_acc[nt1][2] = fmaf(o_acc[nt1][2], alpha[1], t0);
                o_acc[nt1][3] = fmaf(o_acc[nt1][3], alpha[1], t1);
            }
        }
        __syncthreads();
    }
    cp_wait<0>();

    // Write this split's softmax state in exact handover units (o*255/vsc, m_log2, l*255)
    constexpr float UNIT_SCALE = (V_MODE == 0) ? 1.0f : (255.0f / 128.0f);
    #pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int qr = qbr0 + rr * 8;
        if (qr >= NG) continue;
        const size_t qs = ((size_t)blockIdx.y * gridDim.z + blockIdx.z) * NG + qr;
        const float f = (m_r[rr] > TILE_MASKED) ? (ptx_exp2(c_r[rr] - m_r[rr]) * UNIT_SCALE) : 0.f;
        if (qd == 0) {
            part_m[qs] = m_r[rr];
            part_l[qs] = l_r[rr] * f;
        }
        __nv_bfloat16* orow = part_o + qs * HD;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int c = nt * 8 + qd * 2;
            *reinterpret_cast<__nv_bfloat162*>(orow + c) =
                __floats2bfloat162_rn(o_acc[nt][rr * 2] * f, o_acc[nt][rr * 2 + 1] * f);
        }
    }
}

// Merge Pass-2 split tail states into route's exact handover buffers (oPart, mPart, lPart)
__global__ void sm89_token_merge_tail_kernel(
    const __nv_bfloat16* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    __nv_bfloat16* __restrict__ o_part,
    float* __restrict__ m_part,
    float* __restrict__ l_part,
    int NQ, int NG, int nsplit) {
    const int qb = blockIdx.x, h = blockIdx.y, c = threadIdx.x;
    const size_t qs = (size_t)h * NQ + qb;
    const size_t qg = (size_t)h * NG + qb / TOK_GROUP;
    const size_t stride = (size_t)gridDim.y * NG;

    const float rm = m_part[qs], rl = l_part[qs], ro = __bfloat162float(o_part[qs * HD + c]);
    float m = rm;
    for (int s = 0; s < nsplit; ++s) {
        m = fmaxf(m, part_m[qg + (size_t)s * stride]);
    }
    float l = 0.f, o = 0.f;
    if (m > TILE_MASKED) {
        if (rm > TILE_MASKED) {
            const float w = ptx_exp2(rm - m);
            l += rl * w;
            o += ro * w;
        }
        for (int s = 0; s < nsplit; ++s) {
            const size_t p = qg + (size_t)s * stride;
            const float pm = part_m[p];
            const float w = (pm > TILE_MASKED) ? ptx_exp2(pm - m) : 0.f;
            l += part_l[p] * w;
            o += __bfloat162float(part_o[p * HD + c]) * w;
        }
    }
    __syncthreads();
    o_part[qs * HD + c] = __float2bfloat16(o);
    if (c == 0) {
        m_part[qs] = m;
        l_part[qs] = l;
    }
}

__global__ void sm89_token_sort_kernel(
    uint32_t* __restrict__ tok_idx, const int32_t* __restrict__ tok_cnt, int NG, int n_tok) {
    __shared__ uint32_t s[NTOK_MAX];
    const size_t qs = (size_t)blockIdx.y * NG + blockIdx.x;
    const int n = min(tok_cnt[qs], n_tok), t = threadIdx.x;
    uint32_t* row = tok_idx + qs * n_tok;
    s[t] = (t < n) ? row[t] : 0xffffffffu;
    __syncthreads();
    for (int k = 2; k <= NTOK_MAX; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int p = t ^ j;
            if (p > t) {
                const bool up = (t & k) == 0;
                const uint32_t a = s[t], b = s[p];
                if ((a > b) == up) { s[t] = b; s[p] = a; }
            }
            __syncthreads();
        }
    }
    if (t < n) row[t] = s[t];
}

// ============================================================================
// KERNEL 5: Engine 2A — sm89_sol_exact_int8_v2 (100% Native Pure-INT8, 3-CTA/SM)
//   BQ=64, BK=64, 4 warps, 32 KB SMEM, <=168 regs, 0 bytes stack spill!
//   ldmatrix.x4 QK + 1-LDG K_scale + ping-pong d[2][8] PV + STG.E.128 epilogue.
// ============================================================================
template <bool HAS_TOK>
__global__ void __launch_bounds__(128, 3) sm89_sol_exact_int8_v2_kernel(
    const int8_t* __restrict__ qiP,
    const float* __restrict__ qs,
    const int8_t* __restrict__ kiP,
    const float* __restrict__ ksc,
    const float* __restrict__ kbiasP,
    const int8_t* __restrict__ vTi,
    const float* __restrict__ vsc,
    const uint16_t* __restrict__ blk_idx,
    const int32_t* __restrict__ blk_cnt,
    const __nv_bfloat16* __restrict__ o_part,
    const float* __restrict__ m_part,
    const float* __restrict__ l_part,
    const int8_t* __restrict__ vRow,
    const uint32_t* __restrict__ tok_idx,
    const int32_t* __restrict__ tok_cnt,
    const int32_t* __restrict__ blen,
    int n_tok,
    __nv_bfloat16* __restrict__ out,
    int T, int Tp, int H, int NQ, int NTB, float scale_log2) {
    constexpr int NSTAGE = 2, NKT = 8, NT = 16;
    __shared__ __align__(16) int8_t sK[NSTAGE * BLK * HD];   // 16 KB (k128B)
    __shared__ __align__(16) int8_t sVt[NSTAGE * HD * BLK];  // 16 KB (k64B)

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, qd = lane & 3;
    const int q_block = blockIdx.x, h = blockIdx.y;
    const int q_base = q_block * BLK;
    const int q_row0 = q_base + warp * 16 + g;

    // Pre-offset head pointers once to cut live 64-bit address registers
    kiP += (int64_t)h * Tp * HD;
    vTi += (int64_t)h * HD * Tp;
    ksc += (size_t)h * NTB * 4;

    // 1. Coalesced Q load into sK(0) -> ldmatrix.x4 into qa[4][4]
    uint4* sK0_16 = reinterpret_cast<uint4*>(sK);
    for (int idx = tid; idx < BLK * 8; idx += 128) {
        const int r = idx >> 3, c16 = idx & 7;
        const int gr = min(q_base + r, T - 1);
        sK0_16[swz128_off(r, c16)] = *reinterpret_cast<const uint4*>(
            qiP + ((int64_t)gr * H + h) * HD + c16 * 16);
    }
    __syncthreads();

    uint32_t qa[4][4];
    {
        const int qr_ld = warp * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
        const int c16_hi = lane >> 4;
        #pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            ldmatrix_x4(qa[kc], sK0_16 + swz128_off(qr_ld, kc * 2 + c16_hi));
        }
    }
    __syncthreads();

    float qsc[2];
    {
        const int r0 = min(q_row0, T - 1), r1 = min(q_row0 + 8, T - 1);
        qsc[0] = __ldg(qs + (int64_t)r0 * H + h) * scale_log2;
        qsc[1] = __ldg(qs + (int64_t)r1 * H + h) * scale_log2;
    }

    // 2. Resume route's handover state (o_part, m_part, l_part)
    const size_t qb_s = (size_t)h * NQ + q_block;
    const uint16_t* my_idx = blk_idx + qb_s * NTB;
    const int n_blocks = blk_cnt[qb_s];

    float o_acc[NT][4];
    float m_r[2], l_r[2];
    {
        const __nv_bfloat16* orow = o_part + qb_s * HD;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int c = nt * 8 + qd * 2;
            const __nv_bfloat162 v2 = *reinterpret_cast<const __nv_bfloat162*>(orow + c);
            const float2 f2 = __bfloat1622float2(v2);
            o_acc[nt][0] = f2.x; o_acc[nt][2] = f2.x;
            o_acc[nt][1] = f2.y; o_acc[nt][3] = f2.y;
        }
        const float mp = m_part[qb_s];
        const float lp = l_part[qb_s];
        m_r[0] = mp; m_r[1] = mp;
        l_r[0] = lp; l_r[1] = lp;
    }

    const int k_ld_sub = (lane >> 4) * 8 + (lane & 7);
    const int k_c16_sub = (lane >> 3) & 1;

    auto stage_kv = [&](int kbi, int buf) {
        const int64_t k0 = (int64_t)kbi * BLK;
        uint4* dstK = reinterpret_cast<uint4*>(sK + (size_t)buf * BLK * HD);
        uint4* dstV = reinterpret_cast<uint4*>(sVt + (size_t)buf * HD * BLK);
        for (int idx = tid; idx < BLK * 8; idx += 128) {
            const int p = idx >> 3, c16 = idx & 7;
            cp_async16_cg(dstK + swz128_off(p, c16), kiP + (k0 + p) * HD + c16 * 16);
        }
        for (int idx = tid; idx < HD * 4; idx += 128) {
            const int c = idx >> 2, part = idx & 3;
            cp_async16_cg(dstV + swz64_off(c, part), vTi + (int64_t)c * Tp + k0 + part * 16);
        }
    };

    // Monotonic online softmax + ping-pong d[2][8] PV (zero RAW bubbles, <=168 regs, 0 spill)
    auto softmax_and_pv = [&](int cur, float (&p_val)[NKT][4], float (&bmax)[2]) {
        #pragma unroll
        for (int off = 1; off <= 2; off <<= 1) {
            bmax[0] = fmaxf(bmax[0], __shfl_xor_sync(0xffffffffu, bmax[0], off));
            bmax[1] = fmaxf(bmax[1], __shfl_xor_sync(0xffffffffu, bmax[1], off));
        }
        const float alpha0 = ptx_exp2(m_r[0] - bmax[0]);
        const float alpha1 = ptx_exp2(m_r[1] - bmax[1]);
        m_r[0] = bmax[0];
        m_r[1] = bmax[1];

        const float m_off0 = bmax[0] - LOG2_255;
        const float m_off1 = bmax[1] - LOG2_255;
        #pragma unroll
        for (int nt = 0; nt < NKT; ++nt) {
            p_val[nt][0] = ptx_exp2(p_val[nt][0] - m_off0);
            p_val[nt][1] = ptx_exp2(p_val[nt][1] - m_off0);
            p_val[nt][2] = ptx_exp2(p_val[nt][2] - m_off1);
            p_val[nt][3] = ptx_exp2(p_val[nt][3] - m_off1);
        }

        uint32_t pa[2][4];
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int b0 = 4 * kk;
            pa[kk][0] = pack_u8x4(p_val[b0][0], p_val[b0][1], p_val[b0 + 1][0], p_val[b0 + 1][1]);
            pa[kk][1] = pack_u8x4(p_val[b0][2], p_val[b0][3], p_val[b0 + 1][2], p_val[b0 + 1][3]);
            pa[kk][2] = pack_u8x4(p_val[b0 + 2][0], p_val[b0 + 2][1], p_val[b0 + 3][0], p_val[b0 + 3][1]);
            pa[kk][3] = pack_u8x4(p_val[b0 + 2][2], p_val[b0 + 2][3], p_val[b0 + 3][2], p_val[b0 + 3][3]);
        }

        uint32_t li0 = 0u, li1 = 0u;
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            li0 = __dp4a(pa[kk][0], 0x01010101u, li0);
            li0 = __dp4a(pa[kk][2], 0x01010101u, li0);
            li1 = __dp4a(pa[kk][1], 0x01010101u, li1);
            li1 = __dp4a(pa[kk][3], 0x01010101u, li1);
        }
        #pragma unroll
        for (int off = 1; off <= 2; off <<= 1) {
            li0 += __shfl_xor_sync(0xffffffffu, li0, off);
            li1 += __shfl_xor_sync(0xffffffffu, li1, off);
        }
        l_r[0] = fmaf(l_r[0], alpha0, __int2float_rn((int32_t)li0));
        l_r[1] = fmaf(l_r[1], alpha1, __int2float_rn((int32_t)li1));

        // Ping-pong d[2][8] PV with single 4-reg vb reuse: zero spill, full TC/FMA overlap
        const uint4* sVt16 = reinterpret_cast<const uint4*>(sVt + (size_t)cur * HD * BLK);
        int32_t d[2][8];
        auto pv_mul = [&](int np, int32_t dst[8]) {
            uint32_t vb[4];
            ldmatrix_x4(vb, sVt16 + swz64_off(np * 16 + k_ld_sub, k_c16_sub));
            mma_u8s8_init(&dst[0], pa[0], &vb[0]);
            mma_u8s8_init(&dst[4], pa[0], &vb[2]);
            ldmatrix_x4(vb, sVt16 + swz64_off(np * 16 + k_ld_sub, 2 + k_c16_sub));
            mma_u8s8_acc(&dst[0], pa[1], &vb[0]);
            mma_u8s8_acc(&dst[4], pa[1], &vb[2]);
        };
        auto pv_acc = [&](int np, const int32_t src[8]) {
            const int nt0 = 2 * np, nt1 = 2 * np + 1;
            o_acc[nt0][0] = fmaf(o_acc[nt0][0], alpha0, __int2float_rn(src[0]));
            o_acc[nt0][1] = fmaf(o_acc[nt0][1], alpha0, __int2float_rn(src[1]));
            o_acc[nt0][2] = fmaf(o_acc[nt0][2], alpha1, __int2float_rn(src[2]));
            o_acc[nt0][3] = fmaf(o_acc[nt0][3], alpha1, __int2float_rn(src[3]));
            o_acc[nt1][0] = fmaf(o_acc[nt1][0], alpha0, __int2float_rn(src[4]));
            o_acc[nt1][1] = fmaf(o_acc[nt1][1], alpha0, __int2float_rn(src[5]));
            o_acc[nt1][2] = fmaf(o_acc[nt1][2], alpha1, __int2float_rn(src[6]));
            o_acc[nt1][3] = fmaf(o_acc[nt1][3], alpha1, __int2float_rn(src[7]));
        };
        pv_mul(0, d[0]);
        #pragma unroll
        for (int np = 1; np < 8; ++np) {
            pv_mul(np, d[np & 1]);
            pv_acc(np - 1, d[(np - 1) & 1]);
        }
        pv_acc(7, d[1]);
    };

    // 3. Main routed block loop (2-stage cp.async double buffer)
    if (n_blocks > 0) {
        stage_kv(my_idx[0], 0);
        cp_commit();
    }

    for (int kb = 0; kb < n_blocks; ++kb) {
        const int cur = kb & 1;
        const int kbi = my_idx[kb];
        if (kb + 1 < n_blocks) stage_kv(my_idx[kb + 1], cur ^ 1);
        cp_commit();
        cp_wait<1>();
        __syncthreads();

        const uint4* sK16 = reinterpret_cast<const uint4*>(sK + (size_t)cur * BLK * HD);
        int32_t s_acc[NKT][4];
        #pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            #pragma unroll
            for (int np = 0; np < 4; ++np) {
                uint32_t kb_r[4];
                ldmatrix_x4(kb_r, sK16 + swz128_off(np * 16 + k_ld_sub, kc * 2 + k_c16_sub));
                if (kc == 0) {
                    mma_s8_init(s_acc[2 * np], qa[0], &kb_r[0]);
                    mma_s8_init(s_acc[2 * np + 1], qa[0], &kb_r[2]);
                } else {
                    mma_s8_acc(s_acc[2 * np], qa[kc], &kb_r[0]);
                    mma_s8_acc(s_acc[2 * np + 1], qa[kc], &kb_r[2]);
                }
            }
        }

        const float ks = __ldg(ksc + (size_t)kbi * 4 + qd);
        const float qks0 = qsc[0] * ks;
        const float qks1 = qsc[1] * ks;
        const int blk_len = blen ? block_len_of(blen, kbi, T) : min(BLK, T - kbi * BLK);
        const bool need_mask = (blk_len < BLK);

        float p_val[NKT][4];
        float bmax[2] = {m_r[0], m_r[1]};
        #pragma unroll
        for (int nt = 0; nt < NKT; ++nt) {
            float b0 = 0.f, b1 = 0.f;
            if (kbiasP != nullptr) {
                const int c0 = nt * 8 + qd * 2;
                b0 = __ldg(kbiasP + (size_t)kbi * BLK + c0);
                b1 = __ldg(kbiasP + (size_t)kbi * BLK + c0 + 1);
            }
            if (!need_mask) {
                if (kbiasP != nullptr) {
                    p_val[nt][0] = fmaf(__int2float_rn(s_acc[nt][0]), qks0, b0);
                    p_val[nt][1] = fmaf(__int2float_rn(s_acc[nt][1]), qks0, b1);
                    p_val[nt][2] = fmaf(__int2float_rn(s_acc[nt][2]), qks1, b0);
                    p_val[nt][3] = fmaf(__int2float_rn(s_acc[nt][3]), qks1, b1);
                } else {
                    p_val[nt][0] = __int2float_rn(s_acc[nt][0]) * qks0;
                    p_val[nt][1] = __int2float_rn(s_acc[nt][1]) * qks0;
                    p_val[nt][2] = __int2float_rn(s_acc[nt][2]) * qks1;
                    p_val[nt][3] = __int2float_rn(s_acc[nt][3]) * qks1;
                }
            } else {
                const int p0 = nt * 8 + qd * 2;
                const bool v0 = perm_key(p0) < blk_len;
                const bool v1 = perm_key(p0 + 1) < blk_len;
                p_val[nt][0] = v0 ? fmaf(__int2float_rn(s_acc[nt][0]), qks0, b0) : NEG;
                p_val[nt][1] = v1 ? fmaf(__int2float_rn(s_acc[nt][1]), qks0, b1) : NEG;
                p_val[nt][2] = v0 ? fmaf(__int2float_rn(s_acc[nt][2]), qks1, b0) : NEG;
                p_val[nt][3] = v1 ? fmaf(__int2float_rn(s_acc[nt][3]), qks1, b1) : NEG;
            }
            bmax[0] = fmaxf(bmax[0], fmaxf(p_val[nt][0], p_val[nt][1]));
            bmax[1] = fmaxf(bmax[1], fmaxf(p_val[nt][2], p_val[nt][3]));
        }

        softmax_and_pv(cur, p_val, bmax);
        __syncthreads();
    }

    // 4. Optional token_aug gathered tiles (only compiled in HAS_TOK=true variant!)
    // Uses a lean non-ping-pong PV accumulator so HAS_TOK=true also stays <=168 regs, 0 spill!
    if constexpr (HAS_TOK) {
        if (n_tok > 0) {
            cp_wait<0>();
            __syncthreads();
            const int8_t* vRow_h = vRow + (int64_t)h * Tp * HD;
            float* sKsc = reinterpret_cast<float*>(sVt + (size_t)HD * BLK);  // idle stage-1 V buffer
            const int NG = (NQ + TOK_GROUP - 1) / TOK_GROUP;
            const size_t qs_tok = (size_t)h * NG + q_block / TOK_GROUP;
            const int n_sel = min(tok_cnt[qs_tok], n_tok);
            const uint32_t* my_tok = tok_idx + qs_tok * n_tok;

            uint4* sK0 = reinterpret_cast<uint4*>(sK);
            int8_t* sVt0 = sVt;
            #pragma unroll 1
            for (int ti = 0; ti < (n_sel + BLK - 1) / BLK; ++ti) {
                const int nvalid = min(BLK, n_sel - ti * BLK);
                #pragma unroll 1
                for (int idx = tid; idx < BLK * 8; idx += 128) {
                    const int p = idx >> 3, c16 = idx & 7;
                    const int jj = perm_key(p);
                    if (jj < nvalid) {
                        const uint32_t t = my_tok[ti * BLK + jj];
                        const int64_t src_p = (int64_t)(t >> 6) * BLK + perm_key_inv((int)(t & 63u));
                        cp_async16_cg(sK0 + swz128_off(p, c16), kiP + src_p * HD + c16 * 16);
                    } else {
                        sK0[swz128_off(p, c16)] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                if (tid < BLK) {
                    const int jj = perm_key(tid);
                    float ks_v = -1.0f;
                    if (jj < nvalid) {
                        const uint32_t t = my_tok[ti * BLK + jj];
                        const int src_slot = perm_key_inv((int)(t & 63u));
                        ks_v = ksc[(size_t)(t >> 6) * 4 + ((src_slot & 7) >> 1)];
                    }
                    sKsc[tid] = ks_v;
                }
                #pragma unroll 1
                for (int idx = tid; idx < BLK * 8; idx += 128) {
                    const int j = idx >> 3, c16 = idx & 7;
                    uint4 raw = make_uint4(0u, 0u, 0u, 0u);
                    if (j < nvalid) {
                        raw = *reinterpret_cast<const uint4*>(
                            vRow_h + (int64_t)my_tok[ti * BLK + j] * HD + c16 * 16);
                    }
                    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const uint32_t v32 = words[w];
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const int c = c16 * 16 + w * 4 + b;
                            const int col16 = (j >> 4) ^ ((c >> 1) & 3);
                            sVt0[c * BLK + (col16 << 4) + (j & 15)] =
                                static_cast<int8_t>((v32 >> (b * 8)) & 0xffu);
                        }
                    }
                }
                cp_commit();
                cp_wait<0>();
                __syncthreads();

                int32_t s_acc[NKT][4];
                #pragma unroll
                for (int kc = 0; kc < 4; ++kc) {
                    #pragma unroll
                    for (int np = 0; np < 4; ++np) {
                        uint32_t kb_r[4];
                        ldmatrix_x4(kb_r, sK0 + swz128_off(np * 16 + k_ld_sub, kc * 2 + k_c16_sub));
                        if (kc == 0) {
                            mma_s8_init(s_acc[2 * np], qa[0], &kb_r[0]);
                            mma_s8_init(s_acc[2 * np + 1], qa[0], &kb_r[2]);
                        } else {
                            mma_s8_acc(s_acc[2 * np], qa[kc], &kb_r[0]);
                            mma_s8_acc(s_acc[2 * np + 1], qa[kc], &kb_r[2]);
                        }
                    }
                }

                float p_val[NKT][4];
                float bmax[2] = {m_r[0], m_r[1]};
                #pragma unroll
                for (int nt = 0; nt < NKT; ++nt) {
                    const int p0 = nt * 8 + qd * 2;
                    const float ks0 = sKsc[p0];
                    const float ks1 = sKsc[p0 + 1];
                    p_val[nt][0] = (ks0 >= 0.f) ? (__int2float_rn(s_acc[nt][0]) * qsc[0] * ks0) : NEG;
                    p_val[nt][1] = (ks1 >= 0.f) ? (__int2float_rn(s_acc[nt][1]) * qsc[0] * ks1) : NEG;
                    p_val[nt][2] = (ks0 >= 0.f) ? (__int2float_rn(s_acc[nt][2]) * qsc[1] * ks0) : NEG;
                    p_val[nt][3] = (ks1 >= 0.f) ? (__int2float_rn(s_acc[nt][3]) * qsc[1] * ks1) : NEG;
                    bmax[0] = fmaxf(bmax[0], fmaxf(p_val[nt][0], p_val[nt][1]));
                    bmax[1] = fmaxf(bmax[1], fmaxf(p_val[nt][2], p_val[nt][3]));
                }
                #pragma unroll
                for (int off = 1; off <= 2; off <<= 1) {
                    bmax[0] = fmaxf(bmax[0], __shfl_xor_sync(0xffffffffu, bmax[0], off));
                    bmax[1] = fmaxf(bmax[1], __shfl_xor_sync(0xffffffffu, bmax[1], off));
                }
                const float alpha0 = ptx_exp2(m_r[0] - bmax[0]);
                const float alpha1 = ptx_exp2(m_r[1] - bmax[1]);
                m_r[0] = bmax[0]; m_r[1] = bmax[1];
                const float mo0 = bmax[0] - LOG2_255, mo1 = bmax[1] - LOG2_255;
                #pragma unroll
                for (int nt = 0; nt < NKT; ++nt) {
                    p_val[nt][0] = ptx_exp2(p_val[nt][0] - mo0);
                    p_val[nt][1] = ptx_exp2(p_val[nt][1] - mo0);
                    p_val[nt][2] = ptx_exp2(p_val[nt][2] - mo1);
                    p_val[nt][3] = ptx_exp2(p_val[nt][3] - mo1);
                }
                uint32_t pa[2][4];
                #pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    const int b0 = 4 * kk;
                    pa[kk][0] = pack_u8x4(p_val[b0][0], p_val[b0][1], p_val[b0 + 1][0], p_val[b0 + 1][1]);
                    pa[kk][1] = pack_u8x4(p_val[b0][2], p_val[b0][3], p_val[b0 + 1][2], p_val[b0 + 1][3]);
                    pa[kk][2] = pack_u8x4(p_val[b0 + 2][0], p_val[b0 + 2][1], p_val[b0 + 3][0], p_val[b0 + 3][1]);
                    pa[kk][3] = pack_u8x4(p_val[b0 + 2][2], p_val[b0 + 2][3], p_val[b0 + 3][2], p_val[b0 + 3][3]);
                }
                uint32_t li0 = 0u, li1 = 0u;
                #pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    li0 = __dp4a(pa[kk][0], 0x01010101u, li0);
                    li0 = __dp4a(pa[kk][2], 0x01010101u, li0);
                    li1 = __dp4a(pa[kk][1], 0x01010101u, li1);
                    li1 = __dp4a(pa[kk][3], 0x01010101u, li1);
                }
                #pragma unroll
                for (int off = 1; off <= 2; off <<= 1) {
                    li0 += __shfl_xor_sync(0xffffffffu, li0, off);
                    li1 += __shfl_xor_sync(0xffffffffu, li1, off);
                }
                l_r[0] = fmaf(l_r[0], alpha0, __int2float_rn((int32_t)li0));
                l_r[1] = fmaf(l_r[1], alpha1, __int2float_rn((int32_t)li1));

                const uint4* sVt16 = reinterpret_cast<const uint4*>(sVt0);
                #pragma unroll
                for (int np = 0; np < 8; ++np) {
                    int32_t d0[4], d1[4];
                    uint32_t vb[4];
                    ldmatrix_x4(vb, sVt16 + swz64_off(np * 16 + k_ld_sub, k_c16_sub));
                    mma_u8s8_init(d0, pa[0], &vb[0]);
                    mma_u8s8_init(d1, pa[0], &vb[2]);
                    ldmatrix_x4(vb, sVt16 + swz64_off(np * 16 + k_ld_sub, 2 + k_c16_sub));
                    mma_u8s8_acc(d0, pa[1], &vb[0]);
                    mma_u8s8_acc(d1, pa[1], &vb[2]);
                    const int nt0 = 2 * np, nt1 = 2 * np + 1;
                    o_acc[nt0][0] = fmaf(o_acc[nt0][0], alpha0, __int2float_rn(d0[0]));
                    o_acc[nt0][1] = fmaf(o_acc[nt0][1], alpha0, __int2float_rn(d0[1]));
                    o_acc[nt0][2] = fmaf(o_acc[nt0][2], alpha1, __int2float_rn(d0[2]));
                    o_acc[nt0][3] = fmaf(o_acc[nt0][3], alpha1, __int2float_rn(d0[3]));
                    o_acc[nt1][0] = fmaf(o_acc[nt1][0], alpha0, __int2float_rn(d1[0]));
                    o_acc[nt1][1] = fmaf(o_acc[nt1][1], alpha0, __int2float_rn(d1[1]));
                    o_acc[nt1][2] = fmaf(o_acc[nt1][2], alpha1, __int2float_rn(d1[2]));
                    o_acc[nt1][3] = fmaf(o_acc[nt1][3], alpha1, __int2float_rn(d1[3]));
                }
                __syncthreads();
            }
        }
    }

    // 5. Vectorized STG.E.128 epilogue staged via idle sK (16 KB = 64 x 128 BF16)
    cp_wait<0>();
    __syncthreads();
    __nv_bfloat16* sOut = reinterpret_cast<__nv_bfloat16*>(sK);
    const float inv0 = (l_r[0] > 0.f) ? (1.0f / l_r[0]) : 0.f;
    const float inv1 = (l_r[1] > 0.f) ? (1.0f / l_r[1]) : 0.f;
    const float* vsc_row = vsc + (size_t)h * HD;
    const int r_loc0 = warp * 16 + g;
    const int r_loc1 = r_loc0 + 8;

    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int c = nt * 8 + qd * 2;
        const float vs0 = __ldg(vsc_row + c);
        const float vs1 = __ldg(vsc_row + c + 1);
        *reinterpret_cast<__nv_bfloat162*>(sOut + r_loc0 * HD + c) =
            __floats2bfloat162_rn(o_acc[nt][0] * inv0 * vs0, o_acc[nt][1] * inv0 * vs1);
        *reinterpret_cast<__nv_bfloat162*>(sOut + r_loc1 * HD + c) =
            __floats2bfloat162_rn(o_acc[nt][2] * inv1 * vs0, o_acc[nt][3] * inv1 * vs1);
    }
    __syncthreads();

    for (int idx = tid; idx < BLK * (HD / 8); idx += 128) {
        const int r = idx >> 4;
        const int c8 = (idx & 15) * 8;
        const int gr = q_base + r;
        if (gr < T) {
            *reinterpret_cast<uint4*>(out + ((int64_t)gr * H + h) * HD + c8) =
                *reinterpret_cast<const uint4*>(sOut + r * HD + c8);
        }
    }
}

// Tiny zero/copy helpers avoid pulling heavy cudart_static memcpy/memset bloat into the DLL
__global__ void zero_u32_kernel(uint32_t* __restrict__ dst, size_t n_words) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_words) dst[i] = 0u;
}

__global__ void prep_mask_q_prefix_thr_kernel(
    float* __restrict__ thr,
    int NQ,
    int skip_qb_start,
    int skip_qb_end)
{
    const int h = (int)blockIdx.x;
    const int lo = max(0, skip_qb_start);
    const int hi = min(NQ, skip_qb_end);
    float* thr_h = thr + (size_t)h * NQ;
    for (int qb = lo + (int)threadIdx.x; qb < hi; qb += (int)blockDim.x) {
        thr_h[qb] = 1e30f;
    }
}

__global__ void post_zero_q_prefix_counts_kernel(
    int32_t* __restrict__ cnt,
    int32_t* __restrict__ tokCnt,
    float* __restrict__ lPart,
    int NQ,
    int NG,
    int skip_qb_start,
    int skip_qb_end,
    int has_tok)
{
    const int h = (int)blockIdx.x;
    const int lo_q = max(0, skip_qb_start);
    const int hi_q = min(NQ, skip_qb_end);
    int32_t* cnt_h = cnt + (size_t)h * NQ;
    float* l_h = lPart + (size_t)h * NQ;
    for (int qb = lo_q + (int)threadIdx.x; qb < hi_q; qb += (int)blockDim.x) {
        cnt_h[qb] = 0;
        l_h[qb] = 0.0f;
    }
    if (has_tok && tokCnt != nullptr) {
        const int lo_g = max(0, (lo_q + 3) >> 2);
        const int hi_g = min(NG, hi_q >> 2);
        int32_t* tc_h = tokCnt + (size_t)h * NG;
        for (int g = lo_g + (int)threadIdx.x; g < hi_g; g += (int)blockDim.x) {
            tc_h[g] = 0;
        }
    }
}

__global__ void copy_f32_kernel(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

static inline void launch_zero_bytes(void* ptr, size_t bytes, cudaStream_t stream) {
    const size_t nw = (bytes + 3u) >> 2;
    if (nw == 0) return;
    zero_u32_kernel<<<(unsigned)((nw + 255u) >> 8), 256, 0, stream>>>(
        reinterpret_cast<uint32_t*>(ptr), nw);
}

static inline void launch_copy_f32(void* dst, const void* src, size_t n_f32, cudaStream_t stream) {
    if (n_f32 == 0) return;
    copy_f32_kernel<<<(unsigned)((n_f32 + 255u) >> 8), 256, 0, stream>>>(
        reinterpret_cast<float*>(dst), reinterpret_cast<const float*>(src), n_f32);
}

}  // namespace sm89_sol

// ============================================================================
// C ABI EXPORTS (ctypes, zero PyTorch ABI)
// ============================================================================
H3_SOL_API int h3_sm89_sol_plan(int T, int H, int n_tok, int64_t* out, int cap) {
    if (T <= 0 || H <= 0 || n_tok < 0 || n_tok > sm89_sol::NTOK_MAX || (n_tok % sm89_sol::BLK) != 0)
        return -1;
    if ((T + sm89_sol::BLK - 1) / sm89_sol::BLK > 65535 || H > 65535)
        return -2;
    const sm89_sol::Plan p(T, H, n_tok);
    const int64_t vals[] = {
        p.Tp, p.NTB, p.NPAD, p.NQ, p.NG, p.W,
        (int64_t)p.qiP, (int64_t)p.qs, (int64_t)p.kiP, (int64_t)p.ksc, (int64_t)p.kbiasP,
        (int64_t)p.vTi, (int64_t)p.vsc, (int64_t)p.kciP, (int64_t)p.kcs, (int64_t)p.vcT,
        (int64_t)p.thr, (int64_t)p.idx, (int64_t)p.cnt, (int64_t)p.cen8, (int64_t)p.cens,
        (int64_t)p.oPart, (int64_t)p.mPart, (int64_t)p.lPart, (int64_t)p.statsV, (int64_t)p.qmean,
        (int64_t)p.vRow, (int64_t)p.tokRef, (int64_t)p.tokBits, (int64_t)p.gCen8, (int64_t)p.gCens,
        (int64_t)p.gRef, (int64_t)p.gBits, (int64_t)p.tokIdx, (int64_t)p.tokCnt,
        (int64_t)p.tokHist, (int64_t)p.tokTiles, (int64_t)p.tokTileCnt,
        (int64_t)p.scratch, (int64_t)p.total,
    };
    const int count = (int)(sizeof(vals) / sizeof(vals[0]));
    if (out && cap >= count) {
        for (int i = 0; i < count; ++i) out[i] = vals[i];
    }
    return count;
}

H3_SOL_API int h3_sm89_sol_producer_begin(
    void* workspace, int T, int H, int n_tok, void* stream_ptr) {
    if (!workspace || T <= 0 || H <= 0) return -1;
    const sm89_sol::Plan p(T, H, n_tok);
    char* w = reinterpret_cast<char*>(workspace);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    sm89_sol::launch_zero_bytes(w + p.vcT, (size_t)H * sm89_sol::HD * p.NPAD * sizeof(uint16_t), stream);
    sm89_sol::launch_zero_bytes(w + p.statsV, (size_t)H * sm89_sol::HD * sizeof(float), stream);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

H3_SOL_API int h3_sm89_sol_producer_chunk(
    void* workspace, const void* qkv, const void* fab,
    const void* qw, const void* kw, const void* kmean, const void* vscale,
    const void* blen, float rope_eps, int rot_dim, int t0, int M,
    int T, int H, int n_tok, int v_mode, void* stream_ptr) {
    if (!workspace || !qkv || !fab || !qw || !kw || !kmean || !vscale) return -1;
    if (M <= 0) return 0;
    const sm89_sol::Plan p(T, H, n_tok);
    char* w = reinterpret_cast<char*>(workspace);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int nblocks = (M + sm89_sol::BLK - 1) / sm89_sol::BLK;
    dim3 grid(nblocks, H);
    if (v_mode == 1) {
        sm89_sol::sm89_sol_producer_kernel<1><<<grid, sm89_sol::HD, 0, stream>>>(
            (const __nv_bfloat16*)qkv, (const float*)fab,
            (const __nv_bfloat16*)qw, (const __nv_bfloat16*)kw,
            (const float*)kmean, (const float*)vscale,
            (int8_t*)(w + p.qiP), (float*)(w + p.qs),
            (int8_t*)(w + p.kiP), (float*)(w + p.ksc),
            (uint8_t*)(w + p.vTi), n_tok ? (uint8_t*)(w + p.vRow) : nullptr,
            (__nv_bfloat16*)(w + p.vcT), (float*)(w + p.scratch),
            (int8_t*)(w + p.cen8), (float*)(w + p.cens),
            (float*)(w + p.qmean), (float*)(w + p.mPart), (float*)(w + p.statsV),
            (const int32_t*)blen, rope_eps, rot_dim, t0, M, T, p.Tp, H, p.NPAD, p.NQ, p.NTB);
    } else {
        sm89_sol::sm89_sol_producer_kernel<0><<<grid, sm89_sol::HD, 0, stream>>>(
            (const __nv_bfloat16*)qkv, (const float*)fab,
            (const __nv_bfloat16*)qw, (const __nv_bfloat16*)kw,
            (const float*)kmean, (const float*)vscale,
            (int8_t*)(w + p.qiP), (float*)(w + p.qs),
            (int8_t*)(w + p.kiP), (float*)(w + p.ksc),
            (uint8_t*)(w + p.vTi), n_tok ? (uint8_t*)(w + p.vRow) : nullptr,
            (__nv_bfloat16*)(w + p.vcT), (float*)(w + p.scratch),
            (int8_t*)(w + p.cen8), (float*)(w + p.cens),
            (float*)(w + p.qmean), (float*)(w + p.mPart), (float*)(w + p.statsV),
            (const int32_t*)blen, rope_eps, rot_dim, t0, M, T, p.Tp, H, p.NPAD, p.NQ, p.NTB);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -4;
}

H3_SOL_API int h3_sm89_sol_preprocess(
    const void* q, const void* k, const void* v, void* workspace,
    const void* key_bias, const void* blen,
    int T, int H, int n_tok, int v_mode, float tau, float scale,
    int64_t qs_t, int64_t qs_h, int64_t ks_t, int64_t ks_h, int64_t vs_t, int64_t vs_h,
    void* stream_ptr) {
    if (!q || !k || !v || !workspace || T <= 0 || H <= 0) return -1;
    const sm89_sol::Plan p(T, H, n_tok);
    char* w = reinterpret_cast<char*>(workspace);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const float scale_log2 = scale * sm89_sol::LOG2E;
    float* kc = reinterpret_cast<float*>(w + p.scratch);
    float* kmean = kc + (size_t)H * p.NPAD * sm89_sol::HD;
    float* kcvar = kmean + (size_t)H * sm89_sol::HD;

    sm89_sol::launch_zero_bytes(w + p.vsc, (size_t)H * sm89_sol::HD * sizeof(float), stream);
    sm89_sol::prep_reduce_kv<<<dim3(p.NPAD, H), sm89_sol::HD, 0, stream>>>(
        (const __nv_bfloat16*)k, (const __nv_bfloat16*)v,
        kc, (__nv_bfloat16*)(w + p.vcT), (float*)(w + p.vsc),
        (const int32_t*)blen, T, H, p.NTB, p.NPAD, ks_t, ks_h, vs_t, vs_h);
    sm89_sol::prep_pooled_stats<<<H, sm89_sol::HD, 0, stream>>>(
        kc, kmean, (const float*)(w + p.vsc), (float*)(w + p.vsc), kcvar, p.NTB, p.NPAD, v_mode);
    sm89_sol::prep_pooled_quant_unperm<<<dim3(p.NPAD, H), sm89_sol::HD, 0, stream>>>(
        kc, kmean, (int8_t*)(w + p.kciP), (float*)(w + p.kcs), p.NTB, p.NPAD);
    sm89_sol::prep_q_unperm<<<dim3(p.NQ, H), sm89_sol::HD, 0, stream>>>(
        (const __nv_bfloat16*)q, kcvar,
        (int8_t*)(w + p.qiP), (float*)(w + p.qs), (float*)(w + p.thr),
        (int8_t*)(w + p.cen8), (float*)(w + p.cens), (float*)(w + p.qmean),
        (float*)(w + p.mPart),
        (const int32_t*)blen, T, H, p.NQ, tau, scale_log2, qs_t, qs_h);
    if (v_mode == 1) {
        sm89_sol::prep_k_4grp<1><<<dim3(p.NTB, H), sm89_sol::HD, 0, stream>>>(
            (const __nv_bfloat16*)k, kmean, (int8_t*)(w + p.kiP), (float*)(w + p.ksc),
            nullptr, nullptr, (const int32_t*)blen, T, p.Tp, H, p.NTB, ks_t, ks_h);
        sm89_sol::prep_v_dual<1><<<dim3(p.NTB, H), sm89_sol::HD, 0, stream>>>(
            (const __nv_bfloat16*)v, (const float*)(w + p.vsc),
            (uint8_t*)(w + p.vTi), n_tok ? (uint8_t*)(w + p.vRow) : nullptr,
            (const int32_t*)blen, T, p.Tp, H, vs_t, vs_h);
    } else {
        sm89_sol::prep_k_4grp<0><<<dim3(p.NTB, H), sm89_sol::HD, 0, stream>>>(
            (const __nv_bfloat16*)k, kmean, (int8_t*)(w + p.kiP), (float*)(w + p.ksc),
            (const float*)key_bias, key_bias ? (float*)(w + p.kbiasP) : nullptr,
            (const int32_t*)blen, T, p.Tp, H, p.NTB, ks_t, ks_h);
        sm89_sol::prep_v_dual<0><<<dim3(p.NTB, H), sm89_sol::HD, 0, stream>>>(
            (const __nv_bfloat16*)v, (const float*)(w + p.vsc),
            (uint8_t*)(w + p.vTi), n_tok ? (uint8_t*)(w + p.vRow) : nullptr,
            (const int32_t*)blen, T, p.Tp, H, vs_t, vs_h);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -4;
}

H3_SOL_API int h3_sm89_sol_finish(
    void* workspace, const void* vscale, void* kmean_next, void* vamax_out,
    const void* blen, int T, int H, int n_tok, float tau, float scale, void* stream_ptr) {
    if (!workspace || !vscale || !kmean_next || !vamax_out) return -1;
    const sm89_sol::Plan p(T, H, n_tok);
    char* w = reinterpret_cast<char*>(workspace);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const float scale_log2 = scale * sm89_sol::LOG2E;
    const size_t stats_f32 = (size_t)H * sm89_sol::HD;
    float* kc = reinterpret_cast<float*>(w + p.scratch);
    float* kmean = kc + (size_t)H * p.NPAD * sm89_sol::HD;
    float* kcvar = kmean + (size_t)H * sm89_sol::HD;

    sm89_sol::launch_copy_f32(w + p.vsc, vscale, stats_f32, stream);
    sm89_sol::prep_sums_to_means<<<H, sm89_sol::HD, 0, stream>>>(
        kc, (float*)kmean_next, (const int32_t*)blen, T, p.NTB, p.NPAD);
    sm89_sol::prep_pooled_stats<<<H, sm89_sol::HD, 0, stream>>>(
        kc, kmean, nullptr, nullptr, kcvar, p.NTB, p.NPAD, 0);
    sm89_sol::prep_pooled_quant_unperm<<<dim3(p.NPAD, H), sm89_sol::HD, 0, stream>>>(
        kc, kmean, (int8_t*)(w + p.kciP), (float*)(w + p.kcs), p.NTB, p.NPAD);
    sm89_sol::prep_thr_from_cen_unperm<<<dim3(p.NQ, H), sm89_sol::HD, 0, stream>>>(
        (const int8_t*)(w + p.cen8), (const float*)(w + p.cens), kcvar,
        (float*)(w + p.thr), p.NQ, tau, scale_log2);
    sm89_sol::launch_copy_f32(vamax_out, w + p.statsV, stats_f32, stream);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -4;
}

H3_SOL_API int h3_sm89_sol_apply_q_outlier_guard(
    void* workspace, int T, int H, int n_tok,
    int sink_q_start, int sink_q_end,
    float exact_frac, float tight_mult, void* stream_ptr) {
    if (!workspace || T <= 0 || H <= 0) return -1;
    if (exact_frac <= 0.f) return 0;
    const sm89_sol::Plan p(T, H, n_tok);
    char* w = reinterpret_cast<char*>(workspace);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    sm89_sol::prep_apply_q_outlier_guard<<<H, 256, 0, stream>>>(
        (const float*)(w + p.mPart), (float*)(w + p.thr),
        p.NQ, sink_q_start, sink_q_end, exact_frac, tight_mult);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -8;
}

H3_SOL_API int h3_sm89_sol_mask_q_prefix(
    void* workspace, int T, int H, int n_tok,
    int skip_qb_start, int skip_qb_end, int phase, void* stream_ptr) {
    if (!workspace || T <= 0 || H <= 0) return -1;
    if (skip_qb_end <= skip_qb_start || skip_qb_end <= 0) return 0;
    const sm89_sol::Plan p(T, H, n_tok);
    char* w = reinterpret_cast<char*>(workspace);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (phase == 0) {
        sm89_sol::prep_mask_q_prefix_thr_kernel<<<H, 256, 0, stream>>>(
            (float*)(w + p.thr), p.NQ, skip_qb_start, skip_qb_end);
    } else {
        sm89_sol::post_zero_q_prefix_counts_kernel<<<H, 256, 0, stream>>>(
            (int32_t*)(w + p.cnt),
            n_tok > 0 ? (int32_t*)(w + p.tokCnt) : nullptr,
            (float*)(w + p.lPart),
            p.NQ, p.NG, skip_qb_start, skip_qb_end, n_tok > 0 ? 1 : 0);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -9;
}

H3_SOL_API int h3_sm89_sol_route_and_token(
    void* workspace, const void* ext_threshold, const void* blen,
    int tail, int T, int H, int sink_start, int sink_end,
    int sink_q_start, int sink_q_end, int diag_lo, int diag_span,
    float scale, int n_tok, int v_mode, float tok_delta, int p1_stride, void* stream_ptr) {
    if (!workspace || T <= 0 || H <= 0) return -1;
    const sm89_sol::Plan p(T, H, n_tok);
    char* w = reinterpret_cast<char*>(workspace);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const float scale_log2 = scale * sm89_sol::LOG2E;
    const void* thr = ext_threshold ? ext_threshold : (const void*)(w + p.thr);

    dim3 rgrid((p.NQ + sm89_sol::BLK - 1) / sm89_sol::BLK, H);
    sm89_sol::sm89_sol_route_kernel<<<rgrid, 128, 0, stream>>>(
        (const int8_t*)(w + p.cen8), (const float*)(w + p.cens),
        (const int8_t*)(w + p.kciP), (const float*)(w + p.kcs),
        (const __nv_bfloat16*)(w + p.vcT), (const float*)(w + p.vsc),
        (const float*)thr, (uint16_t*)(w + p.idx), (int32_t*)(w + p.cnt),
        (__nv_bfloat16*)(w + p.oPart), (float*)(w + p.mPart), (float*)(w + p.lPart),
        n_tok ? (float*)(w + p.tokRef) : nullptr,
        n_tok ? (uint32_t*)(w + p.tokBits) : nullptr,
        (const int32_t*)blen, tail, T, p.NTB, p.NPAD, p.NQ,
        sink_start, sink_end, sink_q_start, sink_q_end,
        diag_lo, diag_span, scale_log2, tok_delta);

    if (n_tok > 0) {
        const int stride = max(1, p1_stride);
        const int nsplit = sm89_sol::token_splits(p.NG);
        const int gx = (p.NG + sm89_sol::BLK - 1) / sm89_sol::BLK;
        sm89_sol::sm89_token_group_kernel<<<dim3(p.NG, H), sm89_sol::HD, 0, stream>>>(
            (const float*)(w + p.qmean), (const float*)(w + p.tokRef),
            (const uint32_t*)(w + p.tokBits),
            (int8_t*)(w + p.gCen8), (float*)(w + p.gCens),
            (float*)(w + p.gRef), (uint32_t*)(w + p.gBits), p.NQ, p.NG, p.W);
        sm89_sol::sm89_token_tiles_kernel<<<dim3(gx, H), 128, 0, stream>>>(
            (const uint32_t*)(w + p.gBits), (uint16_t*)(w + p.tokTiles),
            (int32_t*)(w + p.tokTileCnt), p.NG, p.NTB, p.W);
        sm89_sol::launch_zero_bytes(w + p.tokHist, (size_t)H * p.NG * sm89_sol::TOK_HIST_BINS * sizeof(uint32_t), stream);
        sm89_sol::launch_zero_bytes(w + p.tokCnt, (size_t)H * p.NG * sizeof(int32_t), stream);

        const int nsplit1 = max(nsplit, (p.NTB + 1023 * stride - 1) / (1023 * stride));
        dim3 g1(gx, nsplit1, H), g2(gx, nsplit, H);
        sm89_sol::sm89_sol_token_v2_p1_kernel<<<g1, 128, 0, stream>>>(
            (const int8_t*)(w + p.gCen8), (const float*)(w + p.gCens),
            (const int8_t*)(w + p.kiP), (const float*)(w + p.ksc),
            (const uint32_t*)(w + p.gBits),
            (const uint16_t*)(w + p.tokTiles), (const int32_t*)(w + p.tokTileCnt),
            (const float*)(w + p.gRef), (uint32_t*)(w + p.tokHist),
            (const int32_t*)blen,
            T, p.Tp, p.NG, p.NTB, p.NQ, sink_q_start, sink_q_end, scale_log2, stride, v_mode);
        if (tail == 0) {
            sm89_sol::sm89_sol_token_v2_p2_notail_kernel<<<g2, 128, 0, stream>>>(
                (const int8_t*)(w + p.gCen8), (const float*)(w + p.gCens),
                (const int8_t*)(w + p.kiP), (const float*)(w + p.ksc),
                (const uint32_t*)(w + p.gBits),
                (const uint16_t*)(w + p.tokTiles), (const int32_t*)(w + p.tokTileCnt),
                (const float*)(w + p.gRef), (const uint32_t*)(w + p.tokHist),
                (uint32_t*)(w + p.tokIdx), (int32_t*)(w + p.tokCnt),
                (const int32_t*)blen,
                T, p.Tp, p.NG, p.NTB, n_tok, p.NQ, sink_q_start, sink_q_end, scale_log2, stride, v_mode);
        } else {
            if (v_mode == 1) {
                sm89_sol::sm89_sol_token_v2_p2_tail_kernel<1><<<g2, 128, 0, stream>>>(
                    (const int8_t*)(w + p.gCen8), (const float*)(w + p.gCens),
                    (const int8_t*)(w + p.kiP), (const float*)(w + p.ksc),
                    (const uint8_t*)(w + p.vTi),
                    (const uint32_t*)(w + p.gBits),
                    (const uint16_t*)(w + p.tokTiles), (const int32_t*)(w + p.tokTileCnt),
                    (const float*)(w + p.gRef), (const uint32_t*)(w + p.tokHist),
                    (uint32_t*)(w + p.tokIdx), (int32_t*)(w + p.tokCnt),
                    (__nv_bfloat16*)(w + p.tokPartO), (float*)(w + p.tokPartM),
                    (float*)(w + p.tokPartL), (const int32_t*)blen,
                    T, p.Tp, p.NG, p.NTB, n_tok, p.NQ, sink_q_start, sink_q_end, scale_log2, stride);
            } else {
                sm89_sol::sm89_sol_token_v2_p2_tail_kernel<0><<<g2, 128, 0, stream>>>(
                    (const int8_t*)(w + p.gCen8), (const float*)(w + p.gCens),
                    (const int8_t*)(w + p.kiP), (const float*)(w + p.ksc),
                    (const uint8_t*)(w + p.vTi),
                    (const uint32_t*)(w + p.gBits),
                    (const uint16_t*)(w + p.tokTiles), (const int32_t*)(w + p.tokTileCnt),
                    (const float*)(w + p.gRef), (const uint32_t*)(w + p.tokHist),
                    (uint32_t*)(w + p.tokIdx), (int32_t*)(w + p.tokCnt),
                    (__nv_bfloat16*)(w + p.tokPartO), (float*)(w + p.tokPartM),
                    (float*)(w + p.tokPartL), (const int32_t*)blen,
                    T, p.Tp, p.NG, p.NTB, n_tok, p.NQ, sink_q_start, sink_q_end, scale_log2, stride);
            }
            sm89_sol::sm89_token_merge_tail_kernel<<<dim3(p.NQ, H), sm89_sol::HD, 0, stream>>>(
                (const __nv_bfloat16*)(w + p.tokPartO), (const float*)(w + p.tokPartM),
                (const float*)(w + p.tokPartL),
                (__nv_bfloat16*)(w + p.oPart), (float*)(w + p.mPart), (float*)(w + p.lPart),
                p.NQ, p.NG, nsplit);
        }
        sm89_sol::sm89_token_sort_kernel<<<dim3(p.NG, H), sm89_sol::NTOK_MAX, 0, stream>>>(
            (uint32_t*)(w + p.tokIdx), (const int32_t*)(w + p.tokCnt), p.NG, n_tok);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -4;
}

H3_SOL_API int h3_sm89_sol_exact_int8_v2(
    void* workspace, void* out, const void* blen,
    int has_bias, int T, int H, int n_tok, float scale, void* stream_ptr) {
    if (!workspace || !out || T <= 0 || H <= 0) return -1;
    const sm89_sol::Plan p(T, H, n_tok);
    char* w = reinterpret_cast<char*>(workspace);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const float scale_log2 = scale * sm89_sol::LOG2E;
    dim3 grid(p.NQ, H);
    const float* kb_ptr = has_bias ? (const float*)(w + p.kbiasP) : nullptr;

    if (n_tok > 0) {
        sm89_sol::sm89_sol_exact_int8_v2_kernel<true><<<grid, 128, 0, stream>>>(
            (const int8_t*)(w + p.qiP), (const float*)(w + p.qs),
            (const int8_t*)(w + p.kiP), (const float*)(w + p.ksc), kb_ptr,
            (const int8_t*)(w + p.vTi), (const float*)(w + p.vsc),
            (const uint16_t*)(w + p.idx), (const int32_t*)(w + p.cnt),
            (const __nv_bfloat16*)(w + p.oPart), (const float*)(w + p.mPart),
            (const float*)(w + p.lPart),
            (const int8_t*)(w + p.vRow), (const uint32_t*)(w + p.tokIdx),
            (const int32_t*)(w + p.tokCnt), (const int32_t*)blen, n_tok,
            (__nv_bfloat16*)out, T, p.Tp, H, p.NQ, p.NTB, scale_log2);
    } else {
        sm89_sol::sm89_sol_exact_int8_v2_kernel<false><<<grid, 128, 0, stream>>>(
            (const int8_t*)(w + p.qiP), (const float*)(w + p.qs),
            (const int8_t*)(w + p.kiP), (const float*)(w + p.ksc), kb_ptr,
            (const int8_t*)(w + p.vTi), (const float*)(w + p.vsc),
            (const uint16_t*)(w + p.idx), (const int32_t*)(w + p.cnt),
            (const __nv_bfloat16*)(w + p.oPart), (const float*)(w + p.mPart),
            (const float*)(w + p.lPart),
            nullptr, nullptr, nullptr, (const int32_t*)blen, 0,
            (__nv_bfloat16*)out, T, p.Tp, H, p.NQ, p.NTB, scale_log2);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -4;
}
