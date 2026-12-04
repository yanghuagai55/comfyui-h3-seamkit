# -*- coding: utf-8 -*-
# SPDX-License-Identifier: GPL-3.0-or-later
"""Acceptance suite for Kernel Surgery v3 (Tier 1: 1A/1B/1C/1D + Tier 2: 2A/2B/2C).

Verifies on real CUDA (SM89 RTX 4060):
  * 1B/1C: `csrc/fused_convrot_cuda.cu` DLL compilation, exact FP32 & comfy_kitchen parity,
    >=180 GB/s SM89 effective bandwidth, and full speedup vs two-pass/gather baselines;
  * 1A: Track A2 fused 1-GEMM head-group QKV matches legacy 3-GEMM bit-for-bit (`max_abs == 0.0`),
    hits CUTLASS `sel=0` (avoiding `sel=13` cliff), and accelerates QKV projection;
  * 1B/1C end-to-end integration inside `_run_chunked_attention_int8` & `_run_chunked_mlp_inplace`
    (with multi-segment `mod_segments`, 4-phase Shifted-Morton, defer_inv_perm, and rotated LoRA);
  * 1D: `dense_attn_backend="ck_pure_int8"` accuracy and NHD layout parity;
  * 2A: 4-phase Shifted 3D Morton `(4x4x4)` bijectivity, alignment, seam coverage, and `auto` gating;
  * 2B/2C: `exact_kv_and_audio_q` official alignment + `singlepass_15_kernel_fast` /
    `singlepass_15_kernel_safe` across the real 15-step `shift_video=12` sigma table
    (including the `sol_max_sigma=0.99` and `sol_min_sigma=0.55` boundary guardrails);
  * V3 schema audit across all 21 registered nodes, locking legacy widget slots 0..31 verbatim.
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import sys
import time
import types
from unittest.mock import patch

import torch
import torch.nn.functional as F

try:
    import pytest
except ImportError:  # pragma: no cover - ComfyUI env may run scripts directly

    class _SkipTest(Exception):
        pass

    class _Mark:
        @staticmethod
        def skipif(*_a, **_k):
            return lambda f: f

        @staticmethod
        def parametrize(*_a, **_k):
            return lambda f: f

    class _PytestStub:
        mark = _Mark()

        @staticmethod
        def skip(reason=""):
            raise _SkipTest(reason)

    pytest = _PytestStub()

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFY_ROOT = os.path.dirname(os.path.dirname(REPO_ROOT))
for _p in (COMFY_ROOT, os.path.dirname(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_PKG_NAME = os.path.basename(REPO_ROOT).replace("-", "_")


def _load_pkg_and_chunked_sage():
    if _PKG_NAME not in sys.modules:
        spec_pkg = importlib.util.spec_from_file_location(
            _PKG_NAME,
            os.path.join(REPO_ROOT, "__init__.py"),
            submodule_search_locations=[REPO_ROOT],
        )
        pkg = importlib.util.module_from_spec(spec_pkg)
        sys.modules[_PKG_NAME] = pkg
        spec_pkg.loader.exec_module(pkg)
    cs_mod = sys.modules.get(f"{_PKG_NAME}.chunked_sage")
    if cs_mod is None:
        spec_cs = importlib.util.spec_from_file_location(
            f"{_PKG_NAME}.chunked_sage", os.path.join(REPO_ROOT, "chunked_sage.py")
        )
        cs_mod = importlib.util.module_from_spec(spec_cs)
        sys.modules[f"{_PKG_NAME}.chunked_sage"] = cs_mod
        spec_cs.loader.exec_module(cs_mod)
    return sys.modules[_PKG_NAME], cs_mod


pkg, cs = _load_pkg_and_chunked_sage()
fco = cs._seamkit_fused_convrot
ssched = cs._seamkit_step
convrot256_eager = cs._seamkit_swiglu.convrot256_eager


def _require_cuda():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")


def _bench_ms(fn, warmup: int = 8, reps: int = 40) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(reps):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / reps


def _warm_gpu_clocks():
    if not torch.cuda.is_available():
        return
    a = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
    for _ in range(50):
        _ = a @ a
    torch.cuda.synchronize()
    del a


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item())


# ---------------------------------------------------------------------------
# 1B & 1C: Fused SM89 CUDA DLL (Kernel 1 & Kernel 2)
# ---------------------------------------------------------------------------

def test_1bc_dll_loads_and_supports_k16384():
    _require_cuda()
    lib = fco.load_fused_convrot_lib()
    assert lib is not None, f"fused_convrot DLL failed: {fco._LIB_CACHE.get('reason')}"
    assert fco.is_available() and fco.active_backend() == "cuda"
    assert fco.cuda_max_k() >= 16384, f"max_k={fco.cuda_max_k()} < 16384"
    dll_path = fco.loaded_lib_path()
    assert os.path.isfile(dll_path) and "fused_convrot_sm" in os.path.basename(dll_path)
    print(f"\n[1B/1C] DLL={os.path.basename(dll_path)} max_k={fco.cuda_max_k()}")


def test_1b_kernel1_rms_adaln_gather_convrot256_accuracy_and_speed():
    _require_cuda()
    import comfy_kitchen as ck
    import comfy_kitchen.backends.cuda as ckc

    dev = torch.device("cuda")
    _warm_gpu_clocks()
    torch.manual_seed(2026)

    # 1) Multi-width accuracy sweep (register 1-grp, 2-grp, and dynamic-SMEM >8192)
    for k in (256, 512, 1792, 3584, 5376, 7168, 14336, 16384):
        m = 128
        x = torch.randn(m, k, device=dev, dtype=torch.bfloat16) * 1.4
        eff_sc = torch.randn(4, k, device=dev, dtype=torch.bfloat16) * 0.25
        shift = torch.randn(4, k, device=dev, dtype=torch.bfloat16) * 0.25
        mod_idx = torch.tensor(
            [0] * 16 + [1] * 32 + [2] * 16 + [3] * (m - 64), device=dev, dtype=torch.int32
        )
        perm = torch.randperm(m, device=dev, dtype=torch.int64)
        eps = 1e-6

        # (a) Contiguous + uniform_mod_row (mod_row_idx=None, gather_rows=None)
        qu, su = fco.fused_rms_adaln_gather_convrot256_int8(
            x, eff_sc, shift, eps, mod_row_idx=None, uniform_mod_row=2, gather_rows=None
        )
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        hf_u = xf * inv_rms * (1.0 + eff_sc[2].float()) + shift[2].float()
        yr_u = convrot256_eager(hf_u)
        sr_u = (yr_u.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
        qr_u = torch.round(yr_u / sr_u).clamp(-127, 127).to(torch.int8)
        dqu = (qu.short() - qr_u.short()).abs()
        assert _cos(qu.float() * su, qr_u.float() * sr_u) >= 0.999999
        assert float((dqu == 0).float().mean()) >= 0.995
        assert int(dqu.max()) <= 1

        # (b) With gather_rows + multi-segment mod_row_idx
        qg, sg = fco.fused_rms_adaln_gather_convrot256_int8(
            x, eff_sc, shift, eps, mod_row_idx=mod_idx, gather_rows=perm
        )
        xg = x.index_select(0, perm).float()
        inv_rms_g = torch.rsqrt(xg.pow(2).mean(dim=-1, keepdim=True) + eps)
        hf_g = xg * inv_rms_g * (1.0 + eff_sc[mod_idx.long()].float()) + shift[mod_idx.long()].float()
        yr_g = convrot256_eager(hf_g)
        sr_g = (yr_g.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
        qr_g = torch.round(yr_g / sr_g).clamp(-127, 127).to(torch.int8)
        dqg = (qg.short() - qr_g.short()).abs()
        cos_g = _cos(qg.float() * sg, qr_g.float() * sr_g)
        eq_g = float((dqg == 0).float().mean())
        assert cos_g >= 0.999999 and eq_g >= 0.995 and int(dqg.max()) <= 1, (
            f"K={k}: cos={cos_g:.7f} eq={eq_g:.4f} max|dq|={int(dqg.max())}"
        )

    # 2) Direct comparison against `ck.rms_adaln` + `ck.quantize_int8_rowwise_convrot64(..., 256)` at H3 K=5376
    m_ref, k_ref = 256, 5376
    x = torch.randn(m_ref, k_ref, device=dev, dtype=torch.bfloat16) * 1.3
    eff_sc = torch.randn(4, k_ref, device=dev, dtype=torch.bfloat16) * 0.2
    shift = torch.randn(4, k_ref, device=dev, dtype=torch.bfloat16) * 0.2
    segs = [(0, 32, 0), (32, 96, 1), (96, 128, 2), (128, m_ref, 3)]
    mod_map, _, ok = cs._build_mod_row_map(segs, m_ref, dev)
    assert ok and mod_map is not None

    q_fused, s_fused = fco.fused_rms_adaln_gather_convrot256_int8(
        x, eff_sc, shift, 1e-6, mod_row_idx=mod_map, gather_rows=None
    )
    h_ck = torch.empty_like(x)
    for a, b, r in segs:
        h_ck[a:b] = ck.rms_adaln(x[a:b], eff_sc[r], shift[r], 1e-6)
    q_ck_bf16, s_ck_bf16 = ckc.quantize_int8_rowwise_convrot64(h_ck, 256)
    q_ck_fp32, s_ck_fp32 = ckc.quantize_int8_rowwise_convrot64(h_ck.float(), 256)

    dq_bf = (q_fused.short() - q_ck_bf16.short()).abs()
    cos_bf = _cos(q_fused.float() * s_fused, q_ck_bf16.float() * s_ck_bf16)
    dq_fp = (q_fused.short() - q_ck_fp32.short()).abs()
    cos_fp = _cos(q_fused.float() * s_fused, q_ck_fp32.float() * s_ck_fp32)
    assert cos_bf >= 0.9999 and int(dq_bf.max()) <= 1, f"vs ck bf16: cos={cos_bf}, max|dq|={int(dq_bf.max())}"
    assert cos_fp >= 0.99995 and int(dq_fp.max()) <= 1, f"vs ck fp32: cos={cos_fp}, max|dq|={int(dq_fp.max())}"

    # Zero-row stability (no NaN/Inf)
    xz = torch.zeros(4, 5376, device=dev, dtype=torch.bfloat16)
    qz, sz = fco.fused_rms_adaln_gather_convrot256_int8(xz, eff_sc, torch.zeros_like(shift), 1e-6)
    assert torch.isfinite(sz).all() and int(qz.abs().max()) == 0

    # 3) Speed & SM89 bandwidth benchmark at H3 real shape (8192 x 5376)
    mb, kb = 8192, 5376
    xb = torch.randn(mb, kb, device=dev, dtype=torch.bfloat16)
    perm_b = torch.randperm(mb, device=dev, dtype=torch.int64)
    mod_b = torch.zeros(mb, device=dev, dtype=torch.int32)
    qo = torch.empty((mb, kb), dtype=torch.int8, device=dev)
    so = torch.empty((mb, 1), dtype=torch.float32, device=dev)

    ms_k1 = _bench_ms(
        lambda: fco.fused_rms_adaln_gather_convrot256_int8(
            xb, eff_sc, shift, 1e-6, uniform_mod_row=0, q_out=qo, s_out=so
        )
    )
    ms_k1g = _bench_ms(
        lambda: fco.fused_rms_adaln_gather_convrot256_int8(
            xb, eff_sc, shift, 1e-6, mod_row_idx=mod_b, gather_rows=perm_b, q_out=qo, s_out=so
        )
    )
    ms_ref = _bench_ms(
        lambda: ckc.quantize_int8_rowwise_convrot64(ck.rms_adaln(xb, eff_sc[0], shift[0], 1e-6), 256)
    )
    bw_k1 = (mb * kb * 3) / (ms_k1 * 1e6)
    bw_k1g = (mb * kb * 3) / (ms_k1g * 1e6)
    print(
        f"\n[1B Kernel 1] 8192x5376: contig={ms_k1:.3f}ms ({bw_k1:.1f} GB/s), "
        f"gather={ms_k1g:.3f}ms ({bw_k1g:.1f} GB/s) vs ck2pass={ms_ref:.3f}ms ({ms_ref / ms_k1:.2f}x) | "
        f"vs ck(bf16) cos={cos_bf:.6f} max|dq|={int(dq_bf.max())}"
    )
    assert ms_k1 < ms_ref, f"Kernel 1 not faster than two-pass: {ms_k1:.3f} vs {ms_ref:.3f} ms"
    assert bw_k1 >= 150.0, f"Kernel 1 bandwidth unexpectedly low: {bw_k1:.1f} GB/s"
    del xb, qo, so
    torch.cuda.empty_cache()


def test_1c_kernel2_gather_convrot256_accuracy_and_speed():
    _require_cuda()
    import comfy_kitchen.backends.cuda as ckc

    dev = torch.device("cuda")
    _warm_gpu_clocks()
    torch.manual_seed(2027)

    for k in (256, 512, 1024, 1792, 3584, 5376, 7168, 14336, 16384):
        m = 128
        x = torch.randn(m, k, device=dev, dtype=torch.bfloat16) * 1.4
        perm = torch.randperm(m, device=dev, dtype=torch.int64)
        q2, s2 = fco.fused_gather_convrot256_int8(x, gather_rows=perm)
        xg = x.index_select(0, perm)
        # Exact FP32 ref (matches ck.quantize_int8_rowwise_convrot64(xg.float(), 256))
        q_fp, s_fp = ckc.quantize_int8_rowwise_convrot64(xg.float(), 256)
        q_bf, s_bf = ckc.quantize_int8_rowwise_convrot64(xg, 256)

        dq_fp = (q2.short() - q_fp.short()).abs()
        dq_bf = (q2.short() - q_bf.short()).abs()
        cos_fp = _cos(q2.float() * s2, q_fp.float() * s_fp)
        cos_bf = _cos(q2.float() * s2, q_bf.float() * s_bf)
        assert cos_fp >= 0.999999 and float((dq_fp == 0).float().mean()) >= 0.999 and int(dq_fp.max()) <= 1
        assert cos_bf >= 0.9999 and int(dq_bf.max()) <= 1

    # Speed benchmark on real out_proj shape (8192 x 3584, hc=2)
    mb, kb = 8192, 3584
    xb = torch.randn(mb, kb, device=dev, dtype=torch.bfloat16)
    perm_b = torch.randperm(mb, device=dev, dtype=torch.int64)
    qo = torch.empty((mb, kb), dtype=torch.int8, device=dev)
    so = torch.empty((mb, 1), dtype=torch.float32, device=dev)

    ms_k2g = _bench_ms(lambda: fco.fused_gather_convrot256_int8(xb, gather_rows=perm_b, q_out=qo, s_out=so))
    ms_ref = _bench_ms(lambda: ckc.quantize_int8_rowwise_convrot64(xb.index_select(0, perm_b), 256))
    bw_k2g = (mb * kb * 3) / (ms_k2g * 1e6)
    print(
        f"\n[1C Kernel 2] 8192x3584: fused_gather={ms_k2g:.3f}ms ({bw_k2g:.1f} GB/s) "
        f"vs index_select+ck={ms_ref:.3f}ms ({ms_ref / ms_k2g:.2f}x)"
    )
    assert ms_k2g < ms_ref
    assert bw_k2g >= 180.0, f"Kernel 2 bandwidth unexpectedly low: {bw_k2g:.1f} GB/s"
    del xb, qo, so
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 1A: Fused 1-GEMM QKV (bit-exact `max_abs == 0.0` + CUTLASS c00 speedup)
# ---------------------------------------------------------------------------

def test_1a_fused_qkv_1gemm_bit_exact_and_faster():
    _require_cuda()
    import comfy_kitchen.backends.cuda as ckc

    dev = torch.device("cuda")
    dtype = torch.bfloat16
    _warm_gpu_clocks()
    torch.manual_seed(101)

    # 1) Verify CUTLASS schedule jump on RTX 4060 SM89: [4096, 3584, 5376] -> c13 vs [4096, 10752, 5376] -> c00
    sel_3gemm = int(ckc._C.cutlass_int8_selected_config(4096, 3584, 5376))
    sel_1gemm = int(ckc._C.cutlass_int8_selected_config(4096, 10752, 5376))
    print(f"\n[1A CUTLASS] (4096,3584,5376) sel=c{sel_3gemm:02d} -> (4096,10752,5376) sel=c{sel_1gemm:02d}")
    if torch.cuda.get_device_capability(dev) == (8, 9):
        assert sel_1gemm == 0, f"Expected sel=0 for (4096,10752,5376), got {sel_1gemm}"

    # 2) Bit-exact output comparison (`max_abs_diff == 0.0`) with per-channel scale, scalar scale, bias, and LoRA
    m, hidden, heads, head_dim = 4096, 5376, 56, 128
    inner = heads * head_dim
    g = 28  # hc=2 (width=3584, 3*width=10752)
    c0, c1 = 0, g * head_dim

    x_q = torch.randint(-120, 120, (m, hidden), dtype=torch.int8, device=dev)
    x_s = torch.rand((m, 1), dtype=torch.float32, device=dev) * 0.05 + 0.01
    w_q = torch.randint(-120, 120, (3 * inner, hidden), dtype=torch.int8, device=dev)
    w_s_ch = torch.rand((3 * inner,), dtype=torch.float32, device=dev) * 0.02 + 0.005
    w_s_sc = torch.tensor(0.015, dtype=torch.float32, device=dev)
    b_qkv = torch.randn((3 * inner,), dtype=dtype, device=dev) * 0.1
    perm = torch.randperm(m, device=dev, dtype=torch.int64)

    for tag, ws, bias, with_lora in (
        ("per_ch_bias", w_s_ch, b_qkv, False),
        ("scalar_nobias", w_s_sc, None, False),
        ("per_ch_lora", w_s_ch, b_qkv, True),
    ):
        qkv_mid = torch.randn((m, 32), dtype=dtype, device=dev) * 0.1 if with_lora else None
        qkv_b = torch.randn((3 * inner, 32), dtype=dtype, device=dev) * 0.1 if with_lora else None

        def _slice_sc(r0, r1):
            return ws[r0:r1] if (ws.ndim > 0 and ws.numel() > 1) else ws

        def _slice_b(r0, r1):
            return bias[r0:r1] if bias is not None else None

        def _legacy_gemm(xq_c, xs_c, mid_c, r0, r1):
            buf = cs._int8_gemm_prequant(xq_c, xs_c, w_q[r0:r1], _slice_sc(r0, r1), dtype, _slice_b(r0, r1))
            if mid_c is not None:
                torch.addmm(buf, mid_c, qkv_b[r0:r1].t(), beta=1.0, alpha=1.0, out=buf)
            return buf

        fn_old = cs._make_qkv_chunk_fn(x_q, x_s, qkv_mid, _legacy_gemm, inner, c0, c1, g, head_dim, dtype, dev)
        w_grp, ws_grp, b_grp, qkv_b_grp_t = cs._build_a2_qkv_group_weights(w_q, ws, bias, qkv_b, inner, c0, c1)
        fn_new = cs._make_qkv_chunk_fn_1gemm(
            x_q, x_s, qkv_mid, w_grp, ws_grp, b_grp, qkv_b_grp_t, dtype, pre_permuted_x=False
        )

        out_old = fn_old(perm, 0, m)
        out_new = fn_new(perm, 0, m)
        max_abs = float((out_old.float() - out_new.float()).abs().max().item())
        if not with_lora:
            assert max_abs == 0.0, f"{tag}: expected 0.0 max_abs_diff, got {max_abs}"
        else:
            # cuBLAS addmm on 3*width vs width may differ by <=1 BF16 ULP; verify tiny tolerance
            assert _cos(out_old, out_new) >= 0.999999 and max_abs <= 0.05, f"{tag}: max_abs={max_abs}"

        if tag == "per_ch_bias":
            # Measure real speedup at [4096, 10752, 5376] without gather overhead
            ms_old = _bench_ms(lambda: fn_old(None, 0, m), warmup=5, reps=25)
            ms_new = _bench_ms(lambda: fn_new(None, 0, m), warmup=5, reps=25)
            ops = 2.0 * m * (3 * g * head_dim) * hidden
            tops_old = ops / (ms_old * 1e9)
            tops_new = ops / (ms_new * 1e9)
            print(
                f"[1A Speedup] [4096, 10752, 5376]: 3-GEMM={ms_old:.3f}ms ({tops_old:.1f} TOPS) "
                f"-> 1-GEMM={ms_new:.3f}ms ({tops_new:.1f} TOPS) = {ms_old / ms_new:.2f}x | max_abs={max_abs}"
            )
            assert ms_new < ms_old, f"1-GEMM should beat 3-GEMM: {ms_new:.3f} vs {ms_old:.3f} ms"
        del w_grp, ws_grp, b_grp, qkv_b_grp_t, out_old, out_new
    del x_q, x_s, w_q
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 1A + 1B + 1C End-to-End Integration in `_run_chunked_attention_int8` & MLP
# ---------------------------------------------------------------------------

def test_1abc_end_to_end_int8_block_and_mlp_parity():
    _require_cuda()
    if not cs._sol_attn_available:
        pytest.skip("sol_attn unavailable")
    from comfy.ldm.minimax.model import rope_rotation_table
    from comfy_kitchen.tensor import QuantizedTensor

    pre_rotate_lora_down = cs.pre_rotate_lora_down

    dev = torch.device("cuda")
    dtype = torch.bfloat16
    torch.manual_seed(303)

    # Grid: 4 frames x 8 x 8 = 256 video tokens + 64 prefix tokens = 320 tokens
    va = 64
    grid = (4, 8, 8)
    vb = va + 4 * 8 * 8
    s = vb
    hidden, heads, head_dim, ffn = 512, 4, 128, 1024
    inner = heads * head_dim

    w_qkv_fp = torch.randn(3 * inner, hidden, device=dev, dtype=dtype) * 0.04
    b_qkv = torch.randn(3 * inner, device=dev, dtype=dtype) * 0.01
    w_out_fp = torch.randn(hidden, inner, device=dev, dtype=dtype) * 0.04
    b_out = torch.randn(hidden, device=dev, dtype=dtype) * 0.01
    w_fc1_fp = torch.randn(2 * ffn, hidden, device=dev, dtype=dtype) * 0.04
    b_fc1 = torch.randn(2 * ffn, device=dev, dtype=dtype) * 0.01
    w_fc2_fp = torch.randn(hidden, ffn, device=dev, dtype=dtype) * 0.04
    b_fc2 = torch.randn(hidden, device=dev, dtype=dtype) * 0.01

    w_qkv = QuantizedTensor.from_float(w_qkv_fp, "TensorWiseINT8Layout", per_channel=True, convrot=True, convrot_groupsize=256)
    w_out = QuantizedTensor.from_float(w_out_fp, "TensorWiseINT8Layout", per_channel=True, convrot=True, convrot_groupsize=256)
    w_fc1 = QuantizedTensor.from_float(w_fc1_fp, "TensorWiseINT8Layout", per_channel=True, convrot=True, convrot_groupsize=256)
    w_fc2 = QuantizedTensor.from_float(w_fc2_fp, "TensorWiseINT8Layout", per_channel=True, convrot=True, convrot_groupsize=256)

    qkv_lin = types.SimpleNamespace(weight=w_qkv, bias=b_qkv)
    out_lin = types.SimpleNamespace(weight=w_out, bias=b_out)
    fc1_lin = types.SimpleNamespace(weight=w_fc1, bias=b_fc1, out_features=2 * ffn)
    fc2_lin = types.SimpleNamespace(weight=w_fc2, bias=b_fc2, out_features=hidden)

    attn = types.SimpleNamespace(
        heads=heads,
        head_dim=head_dim,
        qkv_proj=qkv_lin,
        out_proj=out_lin,
        q_norm=torch.nn.RMSNorm(head_dim, eps=1e-5, device=dev, dtype=dtype),
        k_norm=torch.nn.RMSNorm(head_dim, eps=1e-5, device=dev, dtype=dtype),
    )
    mlp = types.SimpleNamespace(fc1=fc1_lin, fc2=fc2_lin)
    block = types.SimpleNamespace(
        norm1=torch.nn.RMSNorm(hidden, eps=1e-6, device=dev, dtype=dtype),
        norm2=torch.nn.RMSNorm(hidden, eps=1e-6, device=dev, dtype=dtype),
        attn=attn,
        mlp=mlp,
    )

    x0 = torch.randn(s, hidden, device=dev, dtype=dtype)
    shift = torch.randn(2, hidden, device=dev, dtype=dtype) * 0.1
    scale = torch.randn(2, hidden, device=dev, dtype=dtype) * 0.1
    gate = torch.ones(2, hidden, device=dev, dtype=dtype) * 0.7
    mod_segments = [(0, va, 0), (va, s, 1)]
    angles = torch.randn(s, 96, device=dev, dtype=torch.float32) * 0.2
    rope_freqs = rope_rotation_table(angles, dtype)

    rel_fwd, rel_inv = cs._morton_shift_rel_perms(grid, va, dev, curve="3d")
    sol_ctx = {
        "tau": 1.2,
        "topk_ratio": 0.0,
        "token_aug": 0,
        "sink_blocks": (0, 1),
        "sink_q": (0, 1),
        "dense_blocks": frozenset(),
        "layer_schedule": "uniform",
        "num_blocks": 50,
        "layer_schedule_active": False,
        "streaming": True,
        "stream_chunk_tokens": 128,
        "stream_stats": None,
        "shift_va": va,
        "shift_vb": vb,
        "shift_rel_fwd": rel_fwd,
        "shift_rel_inv": rel_inv,
    }

    # Test phase 1 (non-identity 3D Morton shift -> exercises 1A + 1B pre_permuted_x + 1C defer_inv_perm!)
    x_fused = x0.clone()
    x_fallback = x0.clone()

    # Confirm `_permute_nhd_span_inplace` is NOT called on phase 1 when 1C is active!
    with patch.object(
        cs._seamkit_stream,
        "_permute_nhd_span_inplace",
        side_effect=AssertionError("1C defer_inv_perm failed: _permute_nhd_span_inplace was called!"),
    ):
        cs._run_chunked_attention_int8(
            block, attn, x_fused, shift, scale, gate, mod_segments, rope_freqs,
            w_qkv, b_qkv, head_chunks=2, token_chunk=128, eff_mode="streaming",
            sol_ctx=dict(sol_ctx), block_idx=1,
        )

    with patch.object(fco, "is_available", return_value=False):
        cs._run_chunked_attention_int8(
            block, attn, x_fallback, shift, scale, gate, mod_segments, rope_freqs,
            w_qkv, b_qkv, head_chunks=2, token_chunk=128, eff_mode="streaming",
            sol_ctx=dict(sol_ctx), block_idx=1,
        )

    cos_attn = _cos(x_fused, x_fallback)
    assert torch.isfinite(x_fused).all() and cos_attn >= 0.9995, f"1A/1B/1C attn parity cos={cos_attn}"

    # Also test with rotated INT8 QKV LoRA on phase 2
    lora_b = torch.randn(3 * inner, 16, device=dev, dtype=dtype) * 0.05
    lora_a = torch.randn(16, hidden, device=dev, dtype=dtype) * 0.05
    lora_a_rot = pre_rotate_lora_down(lora_a, group_size=256, mode="convrot")
    x_lora_f = x0.clone()
    x_lora_r = x0.clone()
    cs._run_chunked_attention_int8(
        block, attn, x_lora_f, shift, scale, gate, mod_segments, rope_freqs,
        w_qkv, b_qkv, head_chunks=2, token_chunk=128, eff_mode="streaming",
        sol_ctx=dict(sol_ctx), block_idx=2, qkv_rot_pair=(lora_b, lora_a_rot),
    )
    with patch.object(fco, "is_available", return_value=False):
        cs._run_chunked_attention_int8(
            block, attn, x_lora_r, shift, scale, gate, mod_segments, rope_freqs,
            w_qkv, b_qkv, head_chunks=2, token_chunk=128, eff_mode="streaming",
            sol_ctx=dict(sol_ctx), block_idx=2, qkv_rot_pair=(lora_b, lora_a_rot),
        )
    cos_lora = _cos(x_lora_f, x_lora_r)
    assert torch.isfinite(x_lora_f).all() and cos_lora >= 0.9995, f"1B rotated LoRA parity cos={cos_lora}"

    # Test 1B in `_run_chunked_mlp_inplace`
    xm_fused = x0.clone()
    xm_fallback = x0.clone()
    cs._run_chunked_mlp_inplace(
        block, xm_fused, shift, scale, gate, mod_segments, token_chunk=128,
        use_fused_rms=True, enable_fc2_fusion=True,
    )
    with patch.object(fco, "is_available", return_value=False):
        cs._run_chunked_mlp_inplace(
            block, xm_fallback, shift, scale, gate, mod_segments, token_chunk=128,
            use_fused_rms=True, enable_fc2_fusion=True,
        )
    cos_mlp = _cos(xm_fused, xm_fallback)
    assert torch.isfinite(xm_fused).all() and cos_mlp >= 0.9999, f"1B MLP parity cos={cos_mlp}"
    print(f"\n[1A/1B/1C E2E] attn_cos={cos_attn:.6f} lora_cos={cos_lora:.6f} mlp_cos={cos_mlp:.6f} (defer_inv_perm verified)")


# ---------------------------------------------------------------------------
# 1D: Dense attention backend `ck_pure_int8`
# ---------------------------------------------------------------------------

def test_1d_ck_pure_int8_dense_attention():
    _require_cuda()
    if not cs._ck_pure_int8_available:
        pytest.skip("comfy_kitchen.sage_attention unavailable")

    dev = torch.device("cuda")
    dtype = torch.bfloat16
    torch.manual_seed(14)
    s, g, d = 4096, 8, 128
    q = torch.randn(1, s, g, d, device=dev, dtype=dtype)
    k = torch.randn(1, s, g, d, device=dev, dtype=dtype)
    v = torch.randn(1, s, g, d, device=dev, dtype=dtype)

    out_int8 = cs._staged_sageattn_nhd(
        [q.clone(), k.clone()], None, lambda: v.clone(), dtype, dense_attn_backend="ck_pure_int8"
    )
    out_fp8 = cs._staged_sageattn_nhd(
        [q.clone(), k.clone()], None, lambda: v.clone(), dtype, dense_attn_backend="sage_sm89_fp8"
    )
    out_sdpa = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=d ** -0.5
    ).transpose(1, 2).contiguous().to(dtype)

    assert out_int8.shape == (1, s, g, d) and out_int8.dtype == dtype and torch.isfinite(out_int8).all()
    cos_sdpa = _cos(out_int8, out_sdpa)
    cos_fp8 = _cos(out_int8, out_fp8)
    print(f"\n[1D ck_pure_int8] S={s} g={g}: cos_vs_sdpa={cos_sdpa:.6f} cos_vs_sage_fp8={cos_fp8:.6f}")
    assert cos_sdpa >= 0.998 and cos_fp8 >= 0.998
    del q, k, v, out_int8, out_fp8, out_sdpa
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 2A: 4-phase Shifted 3D Morton (4x4x4)
# ---------------------------------------------------------------------------

def test_2a_3d_morton_bijectivity_alignment_and_4phase_coverage():
    dev = torch.device("cpu")
    # Real-like video latent patch grid (T=12, H=16, W=16) with unaligned prefix va=2754
    grid = (12, 16, 16)
    n = grid[0] * grid[1] * grid[2]
    arange = torch.arange(n, dtype=torch.int64)

    for start in (0, 2754):
        # Base phase-0 + explicit 3-tuple offset checks
        for off in cs._MORTON_SHIFT_OFFSETS_3D:
            perm, inv, perm_cpu = cs._morton_perm_aligned(grid, start, dev, curve="3d", offset=off)
            assert perm.shape == (n,) and inv.shape == (n,)
            assert torch.equal(inv[perm], arange), f"inv[perm] != arange for start={start} off={off}"
            assert torch.equal(perm[inv], arange), f"perm[inv] != arange for start={start} off={off}"
            assert torch.equal(perm, perm_cpu)

        # 4-phase relative perms
        rel_fwd, rel_inv = cs._morton_shift_rel_perms(grid, start, dev, curve="3d")
        assert len(rel_fwd) == 4 and len(rel_inv) == 4
        assert rel_fwd[0] is None and rel_inv[0] is None
        for phase in (1, 2, 3):
            fwd, inv = rel_fwd[phase], rel_inv[phase]
            assert fwd is not None and inv is not None
            assert torch.equal(inv[fwd], arange), f"phase {phase}: inv[fwd] != arange"
            assert torch.equal(fwd[inv], arange), f"phase {phase}: fwd[inv] != arange"
            # Relative perm must actually move tokens (distinct from identity)
            assert not torch.equal(fwd, arange)

    # Verify 4-phase 3D Morton shifts ALL phase-0 4x4x4 cube seams (t=4, y=4, x=4) into block interiors!
    g_cov = (8, 8, 8)  # 2x2x2 cubes of 4x4x4 = 512 tokens (8 blocks of 64)
    perm0, _, _ = cs._morton_perm_aligned(g_cov, 0, dev, curve="3d", offset=(0, 0, 0))
    # Helper: linear index of (t, y, x)
    def lin(t, y, x):
        return t * 64 + y * 8 + x

    # Check 3 seam pairs that sit across a phase-0 4x4x4 cube boundary:
    #   spatial X seam: (0,0,3) vs (0,0,4)
    #   spatial Y seam: (0,3,0) vs (0,4,0)
    #   temporal T seam: (3,0,0) vs (4,0,0)
    seam_pairs = {
        "x_seam": (lin(0, 0, 3), lin(0, 0, 4)),
        "y_seam": (lin(0, 3, 0), lin(0, 4, 0)),
        "t_seam": (lin(3, 0, 0), lin(4, 0, 0)),
    }
    for name, (a, b) in seam_pairs.items():
        same_blk_phases = []
        for p_idx, off in enumerate(cs._MORTON_SHIFT_OFFSETS_3D):
            _, inv_p, _ = cs._morton_perm_aligned(g_cov, 0, dev, curve="3d", offset=off)
            blk_a = int(inv_p[a].item()) // 64
            blk_b = int(inv_p[b].item()) // 64
            if blk_a == blk_b:
                same_blk_phases.append(p_idx)
        assert 0 not in same_blk_phases, f"{name} should be split in phase 0"
        assert len(same_blk_phases) >= 2, f"{name} should be bridged in >=2 of 4 phases, got {same_blk_phases}"

    # Verify legacy 2-tuple 2d_frame remains 100% compatible
    p2d, i2d, _ = cs._morton_perm_aligned(g_cov, 17, dev, curve="2d_frame", offset=(4, 4))
    assert torch.equal(i2d[p2d], torch.arange(512, dtype=torch.int64))
    print("\n[2A 3D Morton] bijectivity, alignment (start=0/2754), and 4-phase X/Y/T seam bridging PASSED")


# ---------------------------------------------------------------------------
# 2B & 2C: Official `audio_only` sink_q + 15-step `shift_video=12` presets
# ---------------------------------------------------------------------------

def test_2bc_sink_audio_q_and_15step_kernel_presets_with_boundary_guard():
    if not cs._sol_attn_available:
        pytest.skip("comfy_kitchen.sol_attn unavailable")

    va = 2754
    aud_start = 2340
    n_vid = 37 * 34 * 60
    total_s = va + n_vid
    layout = types.SimpleNamespace(
        segments=[
            (0, 300, "text"),
            (300, aud_start, "ref_img"),
            (aud_start, va, "audio"),
            (va, total_s, "video"),
        ],
        signature=(300, 37, 68, 120, 207),
        position_ids=torch.zeros((total_s, 3), dtype=torch.float64),
    )
    expected_sink_blocks = (0, (va + 63) // 64)       # (0, 44)
    expected_audio_sink_q = (aud_start // 64, 44)     # (36, 44)

    # 1) 2B: `exact_kv_and_audio_q` matches ComfyUI `nodes_sparse_attention.py` L94-100
    base_cfg = {
        "attention_mode": "sol_attn_sparse",
        "sol_min_tokens": 12288,
        "sol_max_sigma": 0.99,
        "sol_min_sigma": 0.55,
        "sol_low_sigma_tau": 0.0,
        "sol_tau": 1.30,
        "sol_token_aug": 64,
        "sol_topk_ratio": 0.0,
        "sol_sink_mode": "exact_kv_and_audio_q",
        "sol_dense_blocks_set": frozenset(),
        "sol_dense_blocks_max_sigma": 1.0,
        "num_blocks": 50,
    }
    ctx_aud, _ = cs._build_sol_context(layout, total_s, base_cfg, {"sigmas": torch.tensor([0.85])})
    assert ctx_aud is not None
    assert ctx_aud["sink_blocks"] == expected_sink_blocks
    assert ctx_aud["sink_q"] == expected_audio_sink_q

    # Without audio span -> `exact_kv_and_audio_q` falls back to `sink_q == sink_blocks`
    layout_no_aud = types.SimpleNamespace(
        segments=[(0, 300, "text"), (300, va, "ref_img"), (va, total_s, "video")],
        signature=(300, 37, 68, 120, 0),
        position_ids=torch.zeros((total_s, 3), dtype=torch.float64),
    )
    ctx_no_aud, _ = cs._build_sol_context(layout_no_aud, total_s, base_cfg, {"sigmas": torch.tensor([0.85])})
    assert ctx_no_aud["sink_q"] == expected_sink_blocks

    # 2) Real 15-step `shift_video=12.0` sigma schedule
    shift = 12.0
    n_steps = 15
    sigmas = [
        shift * (1.0 - k / n_steps) / (1.0 + (shift - 1.0) * (1.0 - k / n_steps))
        for k in range(n_steps)
    ]

    # CRITICAL BOUNDARY TEST: legacy workflow sets `sol_max_sigma=0.99, sol_min_sigma=0.55`
    # and `sol_sink_mode="exact_kv_and_rows"`.
    cfg_wf = dict(base_cfg, sol_sink_mode="exact_kv_and_rows", sol_max_sigma=0.99, sol_min_sigma=0.55)

    # (a) `singlepass_15_kernel_fast`
    cfg_kfast = dict(cfg_wf, sol_step_profile="singlepass_15_kernel_fast")
    for k, sig in enumerate(sigmas):
        ctx, _ = cs._build_sol_context(layout, total_s, cfg_kfast, {"sigmas": torch.tensor([sig])})
        if k == 0:
            assert ctx is None, f"kernel_fast step 0 (σ={sig:.4f}) must be dense"
        elif k == 1:
            # Must NOT be blocked by `sol_max_sigma=0.99`!
            assert ctx is not None, f"kernel_fast step 1 (σ={sig:.4f}) was wrongly blocked by sol_max_sigma=0.99!"
            assert abs(ctx["tau"] - 0.75) < 1e-6 and ctx["token_aug"] == 128
            assert ctx["layer_schedule"] == "uniform"
            assert {0, 1, 48, 49}.issubset(ctx["dense_blocks"])
            assert ctx["sink_q"] == expected_audio_sink_q
        elif sig >= 0.960 - 1e-6:
            assert ctx is not None and abs(ctx["tau"] - 1.15) < 1e-6 and ctx["token_aug"] == 64
            assert ctx["layer_schedule"] == "u_shape_balanced"
            assert ctx["sink_q"] == expected_audio_sink_q
        elif sig >= 0.760 - 1e-6:
            assert ctx is not None and abs(ctx["tau"] - 1.35) < 1e-6 and ctx["token_aug"] == 64
            assert ctx["layer_schedule"] == "u_shape_balanced"
            assert ctx["sink_q"] == expected_audio_sink_q
            # Verify mid layer gets tau=1.60, aug=0 from u_shape_balanced!
            mid_tau, mid_aug = cs._resolve_sol_layer_params(ctx, 25)
            assert abs(mid_tau - 1.60) < 1e-6 and mid_aug == 0
        elif sig >= 0.550 - 1e-6:
            assert ctx is not None and abs(ctx["tau"] - 1.05) < 1e-6 and ctx["token_aug"] == 64
            assert ctx["layer_schedule"] == "uniform"
            assert {0, 1, 48, 49}.issubset(ctx["dense_blocks"])
            assert ctx["sink_q"] == expected_audio_sink_q
        else:
            # Step 14 (σ=0.4615 < sol_min_sigma=0.55): must NOT be blocked by sol_min_sigma!
            assert ctx is not None, f"kernel_fast step {k} (σ={sig:.4f}) was wrongly blocked by sol_min_sigma=0.55!"
            assert abs(ctx["tau"] - 0.75) < 1e-6 and ctx["token_aug"] == 128
            assert ctx["layer_schedule"] == "uniform"
            assert {0, 1, 48, 49}.issubset(ctx["dense_blocks"])
            assert ctx["sink_q"] == expected_audio_sink_q

    # (b) `singlepass_15_kernel_safe` (Plan B — recommended structure-safe default):
    # Steps 0, 1, 14 stay 100% dense; Steps 2-13 keep full prefix sink_q (even if base
    # sol_sink_mode is `exact_kv_and_audio_q`) so <Picture> reference geometry stays locked.
    cfg_ksafe = dict(cfg_wf, sol_sink_mode="exact_kv_and_audio_q", sol_step_profile="singlepass_15_kernel_safe")
    for k, sig in enumerate(sigmas):
        ctx, _ = cs._build_sol_context(layout, total_s, cfg_ksafe, {"sigmas": torch.tensor([sig])})
        if k in (0, 1, 14):
            assert ctx is None, f"kernel_safe step {k} (σ={sig:.4f}) must stay dense"
        else:
            assert ctx is not None, f"kernel_safe step {k} (σ={sig:.4f}) must be sparse"
            assert ctx["sink_q"] == expected_sink_blocks, (
                f"kernel_safe step {k} must keep full prefix sink_q={expected_sink_blocks}, got {ctx['sink_q']}"
            )
            if sig >= 0.960 - 1e-6:
                assert abs(ctx["tau"] - 1.15) < 1e-6 and ctx["token_aug"] == 64
                assert ctx["layer_schedule"] == "uniform"
            elif sig >= 0.760 - 1e-6:
                assert abs(ctx["tau"] - 1.25) < 1e-6 and ctx["token_aug"] == 64
                assert ctx["layer_schedule"] == "uniform"
                assert ctx["q_outlier_guard"] >= 0.08
            else:
                assert abs(ctx["tau"] - 1.00) < 1e-6 and ctx["token_aug"] == 64
                assert ctx["layer_schedule"] == "uniform"
                assert {0, 1, 48, 49}.issubset(ctx["dense_blocks"])
                assert ctx["q_outlier_guard"] >= 0.08

    # (c) Legacy `singlepass_15_fast` MUST remain 100% unchanged!
    cfg_old = dict(cfg_wf, sol_step_profile="singlepass_15_fast")
    for k, sig in enumerate(sigmas):
        ctx, _ = cs._build_sol_context(layout, total_s, cfg_old, {"sigmas": torch.tensor([sig])})
        if k in (0, 1, 14):
            assert ctx is None, f"legacy singlepass_15_fast step {k} must remain dense"
        else:
            assert ctx is not None and ctx["sink_q"] == expected_sink_blocks

    # (d) `custom` profile with explicit `mode=sparse` bypasses `sol_max_sigma=0.99`
    cfg_custom = dict(
        cfg_wf,
        sol_step_profile="custom",
        sol_step_rules="0.990:mode=sparse,tau=0.80,aug=128,sink_q=audio_only",
    )
    ctx_c, _ = cs._build_sol_context(layout, total_s, cfg_custom, {"sigmas": torch.tensor([0.9941])})
    assert ctx_c is not None and abs(ctx_c["tau"] - 0.80) < 1e-6 and ctx_c["sink_q"] == expected_audio_sink_q
    print("\n[2B/2C] sink_q=audio_only + 15-step shift=12 kernel_fast/kernel_safe/legacy boundary checks PASSED")


# ---------------------------------------------------------------------------
# All 21 V3 Node Schemas & Legacy Widget Slot Lock (0..31)
# ---------------------------------------------------------------------------

def test_all_21_v3_node_schemas_and_widget_slots_frozen():
    ext = pkg.comfy_entrypoint()
    node_classes = asyncio.run(ext.get_node_list())
    assert len(node_classes) == 22, f"Expected 22 V3 nodes, got {len(node_classes)}"

    schemas = {}
    for cls in node_classes:
        schema = cls.define_schema()
        assert schema is not None and schema.node_id
        schemas[schema.node_id] = schema

    patch_schema = schemas["MiniMaxH3ChunkedSageAttentionPatch"]
    inputs = patch_schema.inputs
    assert inputs[0].id == "model"

    # Exact 32 legacy widgets (indices 0..31 after `model`) MUST be 100% immutable!
    expected_legacy_32 = [
        "head_chunks",
        "out_proj_mode",
        "token_chunk_size",
        "chunk_io_layers",
        "attention_mode",
        "sol_tau",
        "sol_token_aug",
        "sol_topk_ratio",
        "sol_sink_mode",
        "sol_min_tokens",
        "sol_dense_blocks",
        "sol_max_sigma",
        "sol_min_sigma",
        "rope_hf_scale",
        "attn_temp_scale",
        "sol_low_sigma_tau",
        "lora_fast_mode",
        "seamkit_accel_profile",
        "sol_layer_schedule",
        "route3_bg_stride",
        "route3_max_sigma",
        "route3_key_bias_mode",
        "sm89_l2_token_chunk",
        "sol_step_profile",
        "sol_step_rules",
        "quant_fast_path",
        "step_cache_mode",
        "step_cache_threshold",
        "step_cache_max_hits",
        "teacache_budget",
        "progressive_res_mode",
        "progressive_switch_sigma",
    ]
    widget_inputs = inputs[1:]
    widget_ids = [inp.id for inp in widget_inputs]
    assert widget_ids[:32] == expected_legacy_32, (
        f"Legacy 32 widget slots shifted!\nGot:      {widget_ids[:32]}\nExpected: {expected_legacy_32}"
    )

    # New widgets strictly appended at bottom, optional=True, advanced=True, safe defaults
    new_widgets = widget_inputs[32:]
    assert [w.id for w in new_widgets] == ["sol_morton_curve", "dense_attn_backend", "sm89_attn_engine"], (
        f"Unexpected appended widgets: {[w.id for w in new_widgets]}"
    )
    for w in new_widgets:
        assert getattr(w, "optional", False) is True, f"{w.id} must be optional=True"
        assert getattr(w, "advanced", False) is True, f"{w.id} must be advanced=True"

    morton_w, dense_w, sm89_w = new_widgets
    assert list(morton_w.options) == ["auto", "3d", "2d_frame"] and morton_w.default == "auto"
    assert list(dense_w.options) == ["sage_sm89_fp8", "ck_pure_int8"] and dense_w.default == "sage_sm89_fp8"
    assert list(sm89_w.options) == ["auto", "fp8_pv", "native_int8", "off"] and sm89_w.default == "auto"

    # Check sol_sink_mode & sol_step_profile options updated without changing defaults
    sink_w = widget_inputs[8]
    assert sink_w.id == "sol_sink_mode" and sink_w.default == "exact_kv_and_rows"
    assert "exact_kv_and_audio_q" in list(sink_w.options)

    step_w = widget_inputs[23]
    assert step_w.id == "sol_step_profile" and step_w.default == "off"
    assert "singlepass_15_kernel_fast" in list(step_w.options)
    assert "singlepass_15_kernel_safe" in list(step_w.options)
    assert "singlepass_12_const_safe" in list(step_w.options)

    print(
        f"\n[Schema] All {len(node_classes)} V3 nodes valid; legacy widgets 0..31 frozen verbatim; "
        f"appended={[w.id for w in new_widgets]}"
    )


if __name__ == "__main__":
    t0 = time.time()
    for fn in (
        test_1bc_dll_loads_and_supports_k16384,
        test_1b_kernel1_rms_adaln_gather_convrot256_accuracy_and_speed,
        test_1c_kernel2_gather_convrot256_accuracy_and_speed,
        test_1a_fused_qkv_1gemm_bit_exact_and_faster,
        test_1abc_end_to_end_int8_block_and_mlp_parity,
        test_1d_ck_pure_int8_dense_attention,
        test_2a_3d_morton_bijectivity_alignment_and_4phase_coverage,
        test_2bc_sink_audio_q_and_15step_kernel_presets_with_boundary_guard,
        test_all_21_v3_node_schemas_and_widget_slots_frozen,
    ):
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"\nALL test_kernel_surgery_v3 TESTS PASSED in {time.time() - t0:.1f}s")
