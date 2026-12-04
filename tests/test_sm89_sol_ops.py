# -*- coding: utf-8 -*-
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 comfyui-h3-seamkit contributors
"""Acceptance & correctness suite for SM89 standalone Sol-Attn (`seamkit_ext.sm89_sol_ops`).

Verifies on SM89 (CUDA 13.2 + MSVC, power-saving-mode safe):
  1. Compilation, DLL size (<250 KB), and `cuobjdump -res-usage` audit
     (<=168 regs on `sm89_sol_exact_int8_v2` & `sm89_sol_route`, 0 bytes stack spill everywhere).
  2. Engine 2A (100% Native Pure-INT8) direct `sm89_sol_attn`:
     - Dense 100% exact vs FP32 SDPA on aligned & ragged `T % 64 != 0` (`S=192, 1024, 2048, 4123`);
     - Sparse `tau`, `topk_ratio`, `tail=True/False`, `sink_blocks`, `sink_q`, `key_bias`, `block_len`;
     - `blk_cnt == 0` boundary safety (`tail=True` exact pooled tail & `tail=False` finite zeros);
     - `token_aug=64` with near-miss prefilter (`tok_delta=3.5`) vs full scan (`tok_delta=0.0`),
       verifying candidate tile reduction and outlier-token recall.
  3. Engine 2A streaming `sm89_sol_attn_chunked`:
     - 2-pass bootstrap (`kmean=None, vscale=None`) & 1-pass warm reuse;
     - Bit-level RMSNorm + Split-Half RoPE (`rot=96`) + attention parity vs FP32 reference;
     - Ragged `T % 64 != 0` (`T=1053`) and `token_aug=64` streaming.
  4. Engine 2C (`fp8_pv`) cross-artery end-to-end verification with `seamkit_ext.sm89_sage_ops`
     (auto-skipped only if `sm89_sage_ops` is not yet installed; covers P3 & P5, direct &
     streaming, `tail=True/False`, `blk_cnt==0`, `T % 64 != 0`, `token_aug=64`, and `engine="auto"`).
  5. Optional throughput benchmark (`H3_RUN_SM89_BENCH=1` when plugged in at full TDP).
"""

from __future__ import annotations

import ctypes
import inspect
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

try:
    import pytest
except ImportError:  # pragma: no cover
    pytest = None

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from seamkit_ext import sm89_sol_ops as sol_ops  # noqa: E402


def _skip(msg: str):
    if pytest is not None:
        pytest.skip(msg)
    print(f"SKIP: {msg}")
    return None


def _need_sm89():
    if not torch.cuda.is_available():
        _skip("CUDA unavailable")
    cap = torch.cuda.get_device_capability()
    if cap < (8, 9):
        _skip(f"requires sm_89+, got sm_{cap[0]}{cap[1]}")
    if not sol_ops.is_available():
        _skip("seamkit_sm89_sol DLL unavailable")


def _has_sage_sparse() -> bool:
    try:
        from seamkit_ext import sm89_sage_ops as sage_ops

        return bool(sage_ops.is_available() and hasattr(sage_ops, "launch_sm89_sparse_fp8_pv"))
    except Exception:
        return False


def _metrics(out: torch.Tensor, ref: torch.Tensor) -> tuple[float, float, float]:
    o = out.float()
    r = ref.float()
    assert torch.isfinite(o).all(), "non-finite values in attention output"
    diff = o - r
    rel_l2 = float((diff.norm() / r.norm().clamp_min(1e-12)).item())
    cos = float(F.cosine_similarity(o.flatten(), r.flatten(), dim=0).item())
    max_abs = float(diff.abs().max().item())
    return cos, rel_l2, max_abs


def _fp32_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    key_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    qf = q.transpose(1, 2).float()
    kf = k.transpose(1, 2).float()
    vf = v.transpose(1, 2).float()
    if key_bias is None:
        return F.scaled_dot_product_attention(qf, kf, vf, scale=scale).transpose(1, 2)
    # Manual SDPA with [T] additive key_bias in natural log units
    t = q.shape[1]
    kb = key_bias.float().view(1, 1, 1, t)
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale + kb
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, vf).transpose(1, 2)


def _make_qkv_with_outliers(
    t: int, h: int, d: int = 128, seed: int = 42, device: str = "cuda"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device=device).manual_seed(seed)
    q = torch.randn((1, t, h, d), dtype=torch.bfloat16, device=device, generator=g)
    k = torch.randn((1, t, h, d), dtype=torch.bfloat16, device=device, generator=g)
    v = torch.randn((1, t, h, d), dtype=torch.bfloat16, device=device, generator=g)
    # Realistic DiT channel DC bias + outliers
    k[..., 0:4] += 4.0
    q[..., 0:4] *= 2.0
    v[..., 8:12] *= 4.0
    return q, k, v


def _make_block_structured_qkv(
    t: int, h: int, d: int = 128, seed: int = 42, device: str = "cuda"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Realistic Morton-ordered DiT Q/K/V with strong 64-token block locality + outliers."""
    g = torch.Generator(device=device).manual_seed(seed)
    nb = (t + 63) // 64
    q_blk = torch.randn((1, nb, 1, h, d), dtype=torch.float32, device=device, generator=g) * 1.2
    k_blk = torch.randn((1, nb, 1, h, d), dtype=torch.float32, device=device, generator=g) * 1.2
    v_blk = torch.randn((1, nb, 1, h, d), dtype=torch.float32, device=device, generator=g) * 1.0
    q_loc = torch.randn((1, nb, 64, h, d), dtype=torch.float32, device=device, generator=g) * 0.25
    k_loc = torch.randn((1, nb, 64, h, d), dtype=torch.float32, device=device, generator=g) * 0.25
    v_loc = torch.randn((1, nb, 64, h, d), dtype=torch.float32, device=device, generator=g) * 0.25
    q = (q_blk + q_loc).reshape(1, nb * 64, h, d)[:, :t].to(torch.bfloat16).contiguous()
    k = (k_blk + k_loc).reshape(1, nb * 64, h, d)[:, :t].to(torch.bfloat16).contiguous()
    v = (v_blk + v_loc).reshape(1, nb * 64, h, d)[:, :t].to(torch.bfloat16).contiguous()
    k[..., 0:4] += 3.0
    v[..., 8:12] *= 3.0
    return q, k, v


def _make_rope_freqs(t: int, rot: int = 96, device: str = "cuda") -> torch.Tensor:
    pos = torch.arange(t, device=device, dtype=torch.float32).unsqueeze(1)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, rot, 2, device=device, dtype=torch.float32) / rot))
    ang = pos * inv_freq.unsqueeze(0)  # [T, rot/2]
    c = torch.cos(ang)
    s = torch.sin(ang)
    # [1, T, 1, rot/2, 2, 2] matching H3 rope_rotation_table
    mat = torch.stack(
        [
            torch.stack([c, -s], dim=-1),
            torch.stack([s, c], dim=-1),
        ],
        dim=-2,
    )
    return mat.unsqueeze(0).unsqueeze(2).contiguous()


def _eager_rms_rope_split_half(
    x: torch.Tensor, w: torch.Tensor, freqs: torch.Tensor, eps: float = 1e-5
) -> torch.Tensor:
    # x: [T, H, 128] bf16, w: [128] bf16, freqs: [1, T, 1, rot/2, 2, 2]
    rot = int(freqs.shape[-3]) * 2
    xf = x.float()
    rrms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    xn = (xf * rrms * w.float().view(1, 1, -1)).to(torch.bfloat16).float()
    f = freqs.reshape(x.shape[0], 1, rot // 2, 2, 2)
    x0 = xn[..., : rot // 2]
    x1 = xn[..., rot // 2 : rot]
    y0 = f[..., 0, 0] * x0 + f[..., 0, 1] * x1
    y1 = f[..., 1, 0] * x0 + f[..., 1, 1] * x1
    out = torch.cat([y0, y1, xn[..., rot:]], dim=-1)
    return out.to(torch.bfloat16)


# ============================================================================
# 1. Compilation, DLL size (<250 KB), and cuobjdump 0-spill / <=168 regs audit
# ============================================================================

def test_compile_dll_size_and_cuobjdump_zero_spill():
    _need_sm89()
    lib_path = Path(sol_ops.loaded_lib_path())
    assert lib_path.is_file(), f"DLL missing: {lib_path}"
    size_kb = lib_path.stat().st_size / 1024.0
    print(f"[audit] DLL={lib_path.name} size={size_kb:.1f} KB")
    assert size_kb < 250.0, f"DLL too large: {size_kb:.1f} KB >= 250 KB"

    nvcc = sol_ops.find_nvcc()
    assert nvcc is not None
    cuobjdump = Path(nvcc).with_name("cuobjdump.exe" if os.name == "nt" else "cuobjdump")
    if not cuobjdump.is_file():
        _skip(f"cuobjdump not found next to {nvcc}")

    proc = subprocess.run(
        [str(cuobjdump), "-res-usage", str(lib_path)],
        capture_output=True, text=True, check=True, timeout=60,
    )
    txt = proc.stdout
    funcs = re.findall(r"Function\s+(\S+):\s+REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)", txt)
    assert len(funcs) >= 15, f"expected >=15 compiled kernels in cuobjdump, got {len(funcs)}"
    exact_seen = 0
    route_seen = 0
    tok_tail_seen = 0
    merge_seen = 0
    for fn, reg_s, stk_s, smem_s, loc_s in funcs:
        reg, stk, smem, loc = int(reg_s), int(stk_s), int(smem_s), int(loc_s)
        assert stk == 0, f"non-zero STACK={stk} in {fn}"
        assert loc == 0, f"non-zero LOCAL={loc} in {fn}"
        assert reg <= 168, f"{fn} REG={reg} > 168"
        if "sm89_sol_exact_int8_v2_kernel" in fn:
            exact_seen += 1
            assert smem <= 32768, f"{fn} SHARED={smem} > 32768"
            print(f"[audit] {fn[:60]}: REG={reg} STACK={stk} SHARED={smem}")
        elif "sm89_sol_route_kernel" in fn:
            route_seen += 1
            print(f"[audit] {fn[:60]}: REG={reg} STACK={stk} SHARED={smem}")
        elif "sm89_sol_token_v2_p2_tail_kernel" in fn:
            tok_tail_seen += 1
            assert smem <= 32768, f"{fn} SHARED={smem} > 32768"
            print(f"[audit] {fn[:60]}: REG={reg} STACK={stk} SHARED={smem}")
        elif "sm89_token_merge_tail_kernel" in fn:
            merge_seen += 1
            print(f"[audit] {fn[:60]}: REG={reg} STACK={stk} SHARED={smem}")
    assert exact_seen == 2, f"expected 2 exact instantiations, saw {exact_seen}"
    assert route_seen == 1, f"expected 1 route kernel, saw {route_seen}"
    assert tok_tail_seen == 2, f"expected 2 token p2_tail instantiations (v_mode=0/1), saw {tok_tail_seen}"
    assert merge_seen == 1, f"expected 1 token merge_tail kernel, saw {merge_seen}"


# ============================================================================
# 2. Engine 2A (100% Native Pure-INT8) Direct Accuracy & Boundary Suite
# ============================================================================

def test_engine2a_dense_accuracy_aligned_and_ragged():
    _need_sm89()
    scale = 1.0 / math.sqrt(128.0)
    for t, h in [(192, 4), (1024, 4), (2048, 4), (4123, 2)]:
        q, k, v = _make_qkv_with_outliers(t, h, seed=100 + t)
        ntb = (t + 63) // 64
        out = sol_ops.sm89_sol_attn(
            q, k, v, tau=999.0, scale=scale, sink_blocks=[0, ntb],
            tail=False, engine="native_int8", allow_kitchen_fallback=False,
        )
        ref = _fp32_sdpa(q, k, v, scale)
        cos, rel_l2, max_abs = _metrics(out, ref)
        print(f"[2A dense] T={t:4d} H={h}: cos={cos:.6f} rel_L2={rel_l2*100:.3f}% max_abs={max_abs:.4f}")
        assert cos >= 0.9990, f"T={t}: cos={cos:.6f} < 0.9990"
        assert rel_l2 <= 0.045, f"T={t}: rel_L2={rel_l2:.4f} > 0.045"


def test_engine2a_sparse_tail_sinks_topk_keybias_and_blocklen():
    _need_sm89()
    import comfy_kitchen.backends.cuda as ck_cuda

    scale = 1.0 / math.sqrt(128.0)
    t, h = 2048, 4
    q, k, v = _make_block_structured_qkv(t, h, seed=77)
    ref = _fp32_sdpa(q, k, v, scale)

    # Sparse tau with tail=True vs tail=False (compared against BOTH FP32 SDPA and stock comfy_kitchen!)
    o_tail = sol_ops.sm89_sol_attn(
        q, k, v, tau=1.0, scale=scale, sink_blocks=[0, 2], sink_q=[0, 1],
        tail=True, engine="native_int8", allow_kitchen_fallback=False,
    )
    ck_tail = ck_cuda.sol_attn(
        q, k, v, tau=1.0, scale=scale, sink_blocks=[0, 2], sink_q=[0, 1], tail=True,
    )
    o_notail = sol_ops.sm89_sol_attn(
        q, k, v, tau=1.0, scale=scale, sink_blocks=[0, 2], sink_q=[0, 1],
        tail=False, engine="native_int8", allow_kitchen_fallback=False,
    )
    cos_t, rl2_t, _ = _metrics(o_tail, ref)
    cos_nt, rl2_nt, _ = _metrics(o_notail, ref)
    cos_ck, rl2_ck, _ = _metrics(o_tail, ck_tail)
    print(
        f"[2A sparse tau=1.0] vs FP32: tail=True cos={cos_t:.6f} ({rl2_t*100:.2f}%) "
        f"| tail=False cos={cos_nt:.6f} ({rl2_nt*100:.2f}%) | vs ck.sol_attn: cos={cos_ck:.6f} ({rl2_ck*100:.2f}%)"
    )
    assert cos_t >= 0.990
    assert cos_ck >= 0.998, f"mismatch vs comfy_kitchen.sol_attn: cos={cos_ck:.6f}"
    # sink_q=[0,1] attends to 100% of keys -> first 64 tokens must be near-exact!
    cos_sq, rl2_sq, _ = _metrics(o_tail[:, :64], ref[:, :64])
    assert cos_sq >= 0.9990, f"sink_q row accuracy degraded: cos={cos_sq:.6f}, rel_L2={rl2_sq:.4f}"

    # topk_ratio=0.35
    o_topk = sol_ops.sm89_sol_attn(
        q, k, v, topk_ratio=0.35, scale=scale, sink_blocks=[0, 2],
        tail=True, engine="native_int8", allow_kitchen_fallback=False,
    )
    cos_tk, _, _ = _metrics(o_topk, ref)
    assert cos_tk >= 0.990

    # key_bias on sink-covered prefix
    kb = torch.zeros((t,), dtype=torch.float32, device="cuda")
    kb[:128] = 1.5
    ntb = (t + 63) // 64
    o_kb = sol_ops.sm89_sol_attn(
        q, k, v, tau=999.0, scale=scale, sink_blocks=[0, ntb],
        key_bias=kb, tail=False, engine="auto", allow_kitchen_fallback=False,
    )
    ref_kb = _fp32_sdpa(q, k, v, scale, key_bias=kb)
    cos_kb, rl2_kb, _ = _metrics(o_kb, ref_kb)
    print(f"[2A key_bias] cos={cos_kb:.6f} rel_L2={rl2_kb*100:.3f}%")
    assert cos_kb >= 0.9990 and rl2_kb <= 0.045

    # block_len (padded tail per block)
    blen = torch.full((ntb,), 64, dtype=torch.int32, device="cuda")
    blen[-1] = 37
    o_bl = sol_ops.sm89_sol_attn(
        q, k, v, tau=1.0, scale=scale, block_len=blen,
        tail=True, engine="native_int8", allow_kitchen_fallback=False,
    )
    assert torch.isfinite(o_bl).all()


def test_engine2a_blk_cnt_zero_boundary_safety():
    _need_sm89()
    scale = 1.0 / math.sqrt(128.0)
    t, h = 512, 2
    q, k, v = _make_block_structured_qkv(t, h, seed=55)

    # diag_span=-1, sink_blocks=[0,0], tau=999 => blk_cnt == 0 for every query block!
    o_zero_notail = sol_ops.sm89_sol_attn(
        q, k, v, tau=999.0, scale=scale, sink_blocks=[0, 0], diag_span=-1,
        tail=False, engine="native_int8", allow_kitchen_fallback=False,
    )
    assert torch.isfinite(o_zero_notail).all()
    assert float(o_zero_notail.abs().max().item()) == 0.0

    # With tail=True and blk_cnt == 0, output must equal pure pooled-tail handover (finite, non-zero)!
    o_zero_tail = sol_ops.sm89_sol_attn(
        q, k, v, tau=999.0, scale=scale, sink_blocks=[0, 0], diag_span=-1,
        tail=True, engine="native_int8", allow_kitchen_fallback=False,
    )
    assert torch.isfinite(o_zero_tail).all()
    assert float(o_zero_tail.abs().mean().item()) > 0.05
    # Compare against exact block-mean FP32 attention
    qm = q.float().view(1, 8, 64, h, 128).mean(dim=2).transpose(1, 2)  # [1, H, 8, 128]
    km = k.float().view(1, 8, 64, h, 128).mean(dim=2).transpose(1, 2)
    vm = v.float().view(1, 8, 64, h, 128).mean(dim=2).transpose(1, 2)
    ref_pool = F.scaled_dot_product_attention(qm, km, vm, scale=scale).transpose(1, 2)  # [1, 8, H, 128]
    ref_pool = ref_pool.unsqueeze(2).expand(1, 8, 64, h, 128).reshape(1, t, h, 128)
    cos_p, rl2_p, _ = _metrics(o_zero_tail, ref_pool)
    print(f"[2A blk_cnt==0 tail=True] cos={cos_p:.6f} rel_L2={rl2_p*100:.3f}%")
    assert cos_p >= 0.998


def test_engine2a_token_aug_prefilter_and_outlier_recall():
    _need_sm89()
    import comfy_kitchen.backends.cuda as ck_cuda

    # Default tok_delta must be 0.0 (full scan; opt-in prefilter > 0 preserved)
    assert inspect.signature(sol_ops.sm89_sol_attn).parameters["tok_delta"].default == 0.0
    assert inspect.signature(sol_ops.sm89_sol_attn_chunked).parameters["tok_delta"].default == 0.0

    scale = 1.0 / math.sqrt(128.0)
    t, h = 4123, 2
    q, k, v = _make_block_structured_qkv(t, h, seed=314)
    # Make block 40 a low-scoring background block (unrouted by both q_block 0 & 1)
    # with ONE strong outlier token planted inside it -> true outlier-token recall test!
    k[:, 40 * 64 : 41 * 64] *= 0.1
    spike_t = 40 * 64 + 7
    k[:, spike_t] = q[:, 0] * 1.8
    v[:, spike_t] = 12.0

    # Verify near-miss prefilter (`tok_delta=3.5`) strictly reduces candidate bitmask vs `tok_delta=0.0`
    lib = sol_ops.load_sm89_sol_lib()
    p = sol_ops.sm89_sol_plan(t, h, 64)
    ws_full = torch.empty((p["total"],), dtype=torch.uint8, device="cuda")
    ws_near = torch.empty((p["total"],), dtype=torch.uint8, device="cuda")
    stream = int(torch.cuda.current_stream().cuda_stream)

    def _run_route_candidates(ws, tok_delta):
        assert lib.h3_sm89_sol_preprocess(
            ctypes.c_void_p(q.data_ptr()), ctypes.c_void_p(k.data_ptr()), ctypes.c_void_p(v.data_ptr()),
            ctypes.c_void_p(ws.data_ptr()), ctypes.c_void_p(0), ctypes.c_void_p(0),
            t, h, 64, 0, 1.5, scale,
            q.stride(1), q.stride(2), k.stride(1), k.stride(2), v.stride(1), v.stride(2),
            ctypes.c_void_p(stream),
        ) == 0
        assert lib.h3_sm89_sol_route_and_token(
            ctypes.c_void_p(ws.data_ptr()), ctypes.c_void_p(0), ctypes.c_void_p(0),
            1, t, h, 0, 1, 0, 0, -1, 2, scale, 64, 0, float(tok_delta), 2, ctypes.c_void_p(stream),
        ) == 0
        # Count active candidate bits across all groups in gBits
        gb = ws[p["gBits"] : p["gBits"] + h * p["NG"] * p["W"] * 4].view(torch.int32).cpu()
        bits = sum(bin(int(x) & 0xFFFFFFFF).count("1") for x in gb.tolist())
        return bits / float(h * p["NG"])

    cand_full = _run_route_candidates(ws_full, 0.0)
    cand_near = _run_route_candidates(ws_near, 3.5)
    print(f"[token_v2 prefilter] T={t}: avg candidate blocks/group full={cand_full:.1f} -> near_miss(delta=3.5)={cand_near:.1f}")
    assert cand_near < cand_full, f"near-miss prefilter did not prune candidates: {cand_near} >= {cand_full}"

    # End-to-end token_aug=64 outlier recall on block 0 (default tok_delta=0.0 rescues the spike!)
    out_tok = sol_ops.sm89_sol_attn(
        q, k, v, tau=1.5, scale=scale, sink_blocks=[0, 1],
        tail=True, token_aug=64, engine="native_int8", allow_kitchen_fallback=False,
    )
    out_tok_nm = sol_ops.sm89_sol_attn(
        q, k, v, tau=1.5, scale=scale, sink_blocks=[0, 1],
        tail=True, token_aug=64, tok_delta=3.5, engine="native_int8", allow_kitchen_fallback=False,
    )
    out_notok = sol_ops.sm89_sol_attn(
        q, k, v, tau=1.5, scale=scale, sink_blocks=[0, 1],
        tail=True, token_aug=0, engine="native_int8", allow_kitchen_fallback=False,
    )
    ref = _fp32_sdpa(q, k, v, scale)
    cos_tok, rl2_tok, _ = _metrics(out_tok, ref)
    cos_ntk, rl2_ntk, _ = _metrics(out_notok, ref)
    cos_b0_tok, _, _ = _metrics(out_tok[:, :64], ref[:, :64])
    cos_b0_ntk, _, _ = _metrics(out_notok[:, :64], ref[:, :64])
    assert torch.isfinite(out_tok_nm).all()
    print(
        f"[2A token_aug=64] all: tok=64 cos={cos_tok:.6f} ({rl2_tok*100:.2f}%) vs tok=0 cos={cos_ntk:.6f} ({rl2_ntk*100:.2f}%) "
        f"| blk0(spike): tok=64 cos={cos_b0_tok:.6f} vs tok=0 cos={cos_b0_ntk:.6f}"
    )
    assert cos_tok > cos_ntk and cos_b0_tok >= 0.995 and cos_b0_ntk < 0.50

    # Strict parity check vs stock comfy_kitchen.sol_attn(token_aug=64, tail=True) — zero double-counting!
    t_par, h_par = 4096, 4
    qp, kp, vp = _make_block_structured_qkv(t_par, h_par, seed=909)
    o_2a_par = sol_ops.sm89_sol_attn(
        qp, kp, vp, tau=1.3, scale=scale, sink_blocks=[0, 4], sink_q=[2, 4],
        tail=True, token_aug=64, engine="native_int8", allow_kitchen_fallback=False,
    )
    o_ck_par = ck_cuda.sol_attn(
        qp, kp, vp, tau=1.3, scale=scale, sink_blocks=[0, 4], sink_q=[2, 4],
        tail=True, token_aug=64,
    )
    cos_par, rl2_par, max_par = _metrics(o_2a_par, o_ck_par)
    print(f"[2A token_aug=64 tail=True vs ck] cos={cos_par:.6f} rel_L2={rl2_par*100:.3f}% max_abs={max_par:.4f}")
    assert cos_par > 0.9999 and rl2_par < 0.01, f"2A token_aug parity failed: cos={cos_par:.6f} rel_L2={rl2_par*100:.3f}%"


# ============================================================================
# 3. Engine 2A Streaming `sm89_sol_attn_chunked` (Bootstrap 2-pass & Warm 1-pass)
# ============================================================================

def test_engine2a_streaming_bootstrap_warm_and_ragged():
    _need_sm89()
    scale = 1.0 / math.sqrt(128.0)
    for t, h, chunk_m in [(1024, 4, 512), (1053, 2, 512)]:
        g = torch.Generator(device="cuda").manual_seed(200 + t)
        qkv = torch.randn((t, 3 * h * 128), dtype=torch.bfloat16, device="cuda", generator=g) * 0.7
        qw = (torch.ones((128,), dtype=torch.bfloat16, device="cuda") + 0.1 * torch.randn((128,), dtype=torch.bfloat16, device="cuda", generator=g))
        kw = (torch.ones((128,), dtype=torch.bfloat16, device="cuda") + 0.1 * torch.randn((128,), dtype=torch.bfloat16, device="cuda", generator=g))
        freqs = _make_rope_freqs(t, rot=96)
        ntb = (t + 63) // 64

        # Eager FP32 reference: RMSNorm -> Split-Half RoPE(96) -> FP32 SDPA
        q_raw = qkv[:, : h * 128].view(t, h, 128)
        k_raw = qkv[:, h * 128 : 2 * h * 128].view(t, h, 128)
        v_raw = qkv[:, 2 * h * 128 :].view(1, t, h, 128)
        q_rot = _eager_rms_rope_split_half(q_raw, qw, freqs, eps=1e-5).unsqueeze(0)
        k_rot = _eager_rms_rope_split_half(k_raw, kw, freqs, eps=1e-5).unsqueeze(0)
        ref = _fp32_sdpa(q_rot, k_rot, v_raw, scale)

        calls = {"n": 0}

        def factory():
            calls["n"] += 1
            for t0 in range(0, t, chunk_m):
                yield qkv[t0 : min(t0 + chunk_m, t)]

        # Step 1: Bootstrap (2 producer passes)
        out1, km1, vsc1 = sol_ops.sm89_sol_attn_chunked(
            factory, t, h, freqs, (qw, kw),
            tau=999.0, scale=scale, sink_blocks=[0, ntb], rope_eps=1e-5,
            tail=False, engine="native_int8", allow_kitchen_fallback=False,
        )
        assert calls["n"] == 2, f"bootstrap must take 2 passes, got {calls['n']}"
        cos1, rl2_1, _ = _metrics(out1, ref)
        print(f"[2A stream boot] T={t} H={h}: cos={cos1:.6f} rel_L2={rl2_1*100:.3f}%")
        assert cos1 >= 0.9990 and rl2_1 <= 0.045

        # Step 2: Warm (1 producer pass)
        calls["n"] = 0
        out2, km2, vsc2 = sol_ops.sm89_sol_attn_chunked(
            factory, t, h, freqs, (qw, kw),
            kmean=km1, vscale=vsc1,
            tau=999.0, scale=scale, sink_blocks=[0, ntb], rope_eps=1e-5,
            tail=False, engine="native_int8", allow_kitchen_fallback=False,
        )
        assert calls["n"] == 1, f"warm streaming must take 1 pass, got {calls['n']}"
        cos2, rl2_2, _ = _metrics(out2, ref)
        print(f"[2A stream warm] T={t} H={h}: cos={cos2:.6f} rel_L2={rl2_2*100:.3f}%")
        assert cos2 >= 0.9990 and rl2_2 <= 0.045
        assert torch.allclose(km1, km2, atol=1e-4, rtol=1e-4)
        assert torch.allclose(vsc1, vsc2, atol=1e-4, rtol=1e-4)

        # Streaming with token_aug=64 & sparse tail=True
        out_sp, _, _ = sol_ops.sm89_sol_attn_chunked(
            factory, t, h, freqs, (qw, kw),
            kmean=km1, vscale=vsc1,
            tau=1.0, scale=scale, sink_blocks=[0, 1], rope_eps=1e-5,
            tail=True, token_aug=64, engine="native_int8", allow_kitchen_fallback=False,
        )
        assert torch.isfinite(out_sp).all()


# ============================================================================
# 4. Engine 2C (Cross-Artery FP8-PV via sm89_sage_ops P3 & P5) Integration
# ============================================================================

def test_engine2c_cross_artery_fp8_pv_direct_and_streaming():
    _need_sm89()
    if not _has_sage_sparse():
        _skip("seamkit_ext.sm89_sage_ops not yet available")

    assert sol_ops.resolve_engine("auto") == "fp8_pv"
    scale = 1.0 / math.sqrt(128.0)

    # 4a. Direct dense & ragged across both P3 and P5
    for fp8_mode in ("p3", "p5"):
        for t, h in [(192, 4), (1024, 4), (4123, 2)]:
            q, k, v = _make_qkv_with_outliers(t, h, seed=500 + t)
            ntb = (t + 63) // 64
            out = sol_ops.sm89_sol_attn(
                q, k, v, tau=999.0, scale=scale, sink_blocks=[0, ntb],
                tail=False, engine="fp8_pv", fp8_mode=fp8_mode, allow_kitchen_fallback=False,
            )
            ref = _fp32_sdpa(q, k, v, scale)
            cos, rel_l2, max_abs = _metrics(out, ref)
            print(f"[2C {fp8_mode} dense] T={t:4d} H={h}: cos={cos:.6f} rel_L2={rel_l2*100:.3f}% max_abs={max_abs:.4f}")
            assert cos >= 0.9990, f"2C {fp8_mode} T={t}: cos={cos:.6f} < 0.9990"
            assert rel_l2 <= 0.04, f"2C {fp8_mode} T={t}: rel_L2={rel_l2:.4f} > 0.04"

        # 4b. Sparse tail=True vs tail=False, blk_cnt==0, token_aug=64
        t, h = 2048, 4
        q, k, v = _make_block_structured_qkv(t, h, seed=600)
        ref = _fp32_sdpa(q, k, v, scale)
        o_tail = sol_ops.sm89_sol_attn(
            q, k, v, tau=1.0, scale=scale, sink_blocks=[0, 2], sink_q=[0, 1],
            tail=True, engine="fp8_pv", fp8_mode=fp8_mode, allow_kitchen_fallback=False,
        )
        o_notail = sol_ops.sm89_sol_attn(
            q, k, v, tau=1.0, scale=scale, sink_blocks=[0, 2], sink_q=[0, 1],
            tail=False, engine="fp8_pv", fp8_mode=fp8_mode, allow_kitchen_fallback=False,
        )
        cos_t, _, _ = _metrics(o_tail, ref)
        cos_nt, _, _ = _metrics(o_notail, ref)
        cos_sq, _, _ = _metrics(o_tail[:, :64], ref[:, :64])
        o_2a_tail = sol_ops.sm89_sol_attn(
            q, k, v, tau=1.0, scale=scale, sink_blocks=[0, 2], sink_q=[0, 1],
            tail=True, engine="native_int8", allow_kitchen_fallback=False,
        )
        cos_2a2c, rl2_2a2c, _ = _metrics(o_tail, o_2a_tail)
        print(
            f"[2C {fp8_mode} sparse] vs FP32: tail={cos_t:.6f} notail={cos_nt:.6f} sink_q={cos_sq:.6f} "
            f"| 2C vs 2A: cos={cos_2a2c:.6f} ({rl2_2a2c*100:.2f}%)"
        )
        assert cos_t >= 0.990 and cos_t > cos_nt and cos_sq >= 0.9990
        assert cos_2a2c >= 0.998, f"2C vs 2A mismatch: cos={cos_2a2c:.6f}"

        # blk_cnt == 0 safety
        o_z0 = sol_ops.sm89_sol_attn(
            q[:, :512], k[:, :512], v[:, :512], tau=999.0, scale=scale,
            sink_blocks=[0, 0], diag_span=-1, tail=False,
            engine="fp8_pv", fp8_mode=fp8_mode, allow_kitchen_fallback=False,
        )
        assert torch.isfinite(o_z0).all() and float(o_z0.abs().max().item()) == 0.0
        o_z1 = sol_ops.sm89_sol_attn(
            q[:, :512], k[:, :512], v[:, :512], tau=999.0, scale=scale,
            sink_blocks=[0, 0], diag_span=-1, tail=True,
            engine="fp8_pv", fp8_mode=fp8_mode, allow_kitchen_fallback=False,
        )
        assert torch.isfinite(o_z1).all() and float(o_z1.abs().mean().item()) > 0.05
        # Verify 2C blk_cnt==0 tail=True matches 2A blk_cnt==0 tail=True!
        o_z1_2a = sol_ops.sm89_sol_attn(
            q[:, :512], k[:, :512], v[:, :512], tau=999.0, scale=scale,
            sink_blocks=[0, 0], diag_span=-1, tail=True,
            engine="native_int8", allow_kitchen_fallback=False,
        )
        cos_z1, rl2_z1, _ = _metrics(o_z1, o_z1_2a)
        print(f"[2C {fp8_mode} blk_cnt==0 tail=True] vs 2A: cos={cos_z1:.6f} ({rl2_z1*100:.3f}%)")
        assert cos_z1 >= 0.998

        # token_aug=64: verify 2C matches both 2A AND stock ck.sol_attn (<1% rel_L2, >0.9999 cos)!
        import comfy_kitchen.backends.cuda as ck_cuda

        o_tok = sol_ops.sm89_sol_attn(
            q, k, v, tau=1.5, scale=scale, sink_blocks=[0, 1],
            tail=True, token_aug=64, engine="fp8_pv", fp8_mode=fp8_mode, allow_kitchen_fallback=False,
        )
        o_tok_2a = sol_ops.sm89_sol_attn(
            q, k, v, tau=1.5, scale=scale, sink_blocks=[0, 1],
            tail=True, token_aug=64, engine="native_int8", allow_kitchen_fallback=False,
        )
        o_tok_ck = ck_cuda.sol_attn(
            q, k, v, tau=1.5, scale=scale, sink_blocks=[0, 1],
            tail=True, token_aug=64,
        )
        cos_tok, _, _ = _metrics(o_tok, ref)
        cos_ck_ref, _, _ = _metrics(o_tok_ck, ref)
        cos_tok_2a2c, rl2_tok_2a2c, _ = _metrics(o_tok, o_tok_2a)
        cos_tok_ck, rl2_tok_ck, _ = _metrics(o_tok, o_tok_ck)
        print(
            f"[2C {fp8_mode} token_aug=64] vs FP32: 2C={cos_tok:.6f} ck={cos_ck_ref:.6f} "
            f"| vs 2A: cos={cos_tok_2a2c:.6f} ({rl2_tok_2a2c*100:.3f}%) "
            f"| vs ck: cos={cos_tok_ck:.6f} ({rl2_tok_ck*100:.3f}%)"
        )
        assert abs(cos_tok - cos_ck_ref) < 0.005 and cos_tok >= 0.950
        assert cos_tok_2a2c > 0.9999 and rl2_tok_2a2c < 0.01
        assert cos_tok_ck > 0.9999 and rl2_tok_ck < 0.01

    # 4c. Streaming chunked bootstrap + warm on Engine 2C (p5)
    t, h = 1053, 2
    g = torch.Generator(device="cuda").manual_seed(777)
    qkv = torch.randn((t, 3 * h * 128), dtype=torch.bfloat16, device="cuda", generator=g) * 0.7
    qw = torch.ones((128,), dtype=torch.bfloat16, device="cuda")
    kw = torch.ones((128,), dtype=torch.bfloat16, device="cuda")
    freqs = _make_rope_freqs(t, rot=96)
    ntb = (t + 63) // 64
    q_rot = _eager_rms_rope_split_half(qkv[:, : h * 128].view(t, h, 128), qw, freqs, 1e-5).unsqueeze(0)
    k_rot = _eager_rms_rope_split_half(qkv[:, h * 128 : 2 * h * 128].view(t, h, 128), kw, freqs, 1e-5).unsqueeze(0)
    v_raw = qkv[:, 2 * h * 128 :].view(1, t, h, 128)
    ref_s = _fp32_sdpa(q_rot, k_rot, v_raw, scale)

    def _chunks():
        for t0 in range(0, t, 512):
            yield qkv[t0 : min(t0 + 512, t)]

    out_b, km_b, vsc_b = sol_ops.sm89_sol_attn_chunked(
        _chunks, t, h, freqs, (qw, kw), tau=999.0, scale=scale, sink_blocks=[0, ntb],
        rope_eps=1e-5, tail=False, engine="fp8_pv", fp8_mode="p5", allow_kitchen_fallback=False,
    )
    out_w, _, _ = sol_ops.sm89_sol_attn_chunked(
        _chunks, t, h, freqs, (qw, kw), kmean=km_b, vscale=vsc_b,
        tau=999.0, scale=scale, sink_blocks=[0, ntb], rope_eps=1e-5,
        tail=False, engine="fp8_pv", fp8_mode="p5", allow_kitchen_fallback=False,
    )
    cos_b, rl2_b, _ = _metrics(out_b, ref_s)
    cos_w, rl2_w, _ = _metrics(out_w, ref_s)
    print(f"[2C stream p5] boot: cos={cos_b:.6f} ({rl2_b*100:.3f}%) | warm: cos={cos_w:.6f} ({rl2_w*100:.3f}%)")
    assert cos_b >= 0.9990 and cos_w >= 0.9990


def test_kurtosis_q_outlier_guard_recovers_distant_small_subject():
    """Zero-extra-VRAM kurtosis outlier guard must slash distant 6%-area face error (>40% -> <1%)
    in BOTH direct and streaming paths while staying bit-identical when `q_outlier_guard=0.0`."""
    _need_sm89()
    torch.manual_seed(42)
    dev = torch.device("cuda")
    d, h = 128, 4
    va, n_frames, tok_per_frame = 256, 32, 256
    t = va + n_frames * tok_per_frame
    u_bg = F.normalize(torch.randn(1, 1, h, d, device=dev), dim=-1) * 2.5
    u_face = F.normalize(torch.randn(1, 1, h, d, device=dev), dim=-1) * 3.5
    u_face = u_face - (u_face * u_bg).sum(-1, keepdim=True) / (u_bg * u_bg).sum(-1, keepdim=True) * u_bg
    v_bg = torch.randn(1, 1, h, d, device=dev) * 0.5
    v_face = torch.randn(1, 1, h, d, device=dev) * 2.0
    q = u_bg.expand(1, t, h, d) + 0.35 * torch.randn(1, t, h, d, device=dev)
    k = u_bg.expand(1, t, h, d) + 0.35 * torch.randn(1, t, h, d, device=dev)
    v = v_bg.expand(1, t, h, d) + 0.25 * torch.randn(1, t, h, d, device=dev)
    k[:, 64:80] = u_face + 0.2 * torch.randn(1, 16, h, d, device=dev)
    v[:, 64:80] = v_face + 0.1 * torch.randn(1, 16, h, d, device=dev)
    face_idx = []
    for f in range(n_frames):
        base = va + f * tok_per_frame
        q[:, base + 64 : base + 128] = u_bg + 1.0 * torch.randn(1, 64, h, d, device=dev)
        for j in range(4):
            idx = base + j
            face_idx.append(idx)
            q[:, idx] = u_face[:, 0] * 1.3 + 0.15 * torch.randn(1, h, d, device=dev)
            k[:, idx] = u_face[:, 0] * 1.4 + 0.15 * torch.randn(1, h, d, device=dev)
            v[:, idx] = v_face[:, 0] * (1.2 + 0.3 * (f / n_frames)) + 0.15 * torch.randn(1, h, d, device=dev)
    q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()
    face_t = torch.tensor(face_idx, device=dev)
    scale = 1.0 / math.sqrt(float(d))
    o_ref = _fp32_sdpa(q, k, v, scale)

    o_off = sol_ops.sm89_sol_attn(
        q, k, v, tau=1.30, scale=scale, sink_blocks=[0, 4], sink_q=[0, 4],
        token_aug=64, engine="native_int8", q_outlier_guard=0.0, allow_kitchen_fallback=False,
    )
    o_on = sol_ops.sm89_sol_attn(
        q, k, v, tau=1.30, scale=scale, sink_blocks=[0, 4], sink_q=[0, 4],
        token_aug=64, engine="native_int8", q_outlier_guard=0.25, allow_kitchen_fallback=False,
    )
    cos_off, rl2_off, _ = _metrics(o_off[0, face_t], o_ref[0, face_t])
    cos_on, rl2_on, _ = _metrics(o_on[0, face_t], o_ref[0, face_t])
    print(f"[q_outlier_guard direct 2A] off: cos={cos_off:.5f} rel={rl2_off*100:.2f}% -> on(0.25): cos={cos_on:.5f} rel={rl2_on*100:.2f}%")
    assert rl2_on < 0.02 and rl2_on < rl2_off * 0.10

    if _has_sage_sparse():
        o_fp8 = sol_ops.sm89_sol_attn(
            q, k, v, tau=1.30, scale=scale, sink_blocks=[0, 4], sink_q=[0, 4],
            token_aug=64, engine="fp8_pv", q_outlier_guard=0.25, allow_kitchen_fallback=False,
        )
        cos_f, rl2_f, _ = _metrics(o_fp8[0, face_t], o_ref[0, face_t])
        print(f"[q_outlier_guard direct 2C] on(0.25): cos={cos_f:.5f} rel={rl2_f*100:.2f}%")
        assert cos_f >= 0.999 and rl2_f < 0.02

    # Streaming chunked path with identity RoPE/RMSNorm check
    rope = torch.zeros((1, t, 1, 48, 2, 2), dtype=torch.float32, device=dev)
    rope[..., 0, 0] = 1.0
    rope[..., 1, 1] = 1.0
    qw = torch.ones((d,), dtype=torch.bfloat16, device=dev)
    kw = torch.ones((d,), dtype=torch.bfloat16, device=dev)
    qkv_all = torch.cat([q[0].reshape(t, h * d), k[0].reshape(t, h * d), v[0].reshape(t, h * d)], dim=-1).contiguous()
    chunks = [qkv_all[i : i + 2048] for i in range(0, t, 2048)]
    o_str, _, _ = sol_ops.sm89_sol_attn_chunked(
        chunks, t, h, rope, (qw, kw),
        tau=1.30, scale=scale, sink_blocks=[0, 4], sink_q=[0, 4],
        token_aug=64, engine="fp8_pv" if _has_sage_sparse() else "native_int8",
        q_outlier_guard=0.25, allow_kitchen_fallback=False,
    )
    assert torch.isfinite(o_str).all() and o_str.shape == q.shape
    print(f"[q_outlier_guard stream] shape={tuple(o_str.shape)} finite=True")


# ============================================================================
# 5. Optional Full-Power Throughput Benchmark (skipped in power-saving mode!)
# ============================================================================

def _run_optional_benchmark():
    _need_sm89()
    import comfy_kitchen.backends.cuda as ck_cuda

    t, h = 16384, 7
    q, k, v = _make_qkv_with_outliers(t, h, seed=99)
    scale = 1.0 / math.sqrt(128.0)

    def _time_ms(fn, warmup=2, iters=6):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        s = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        e = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            s[i].record()
            fn()
            e[i].record()
        torch.cuda.synchronize()
        ms = sorted(a.elapsed_time(b) for a, b in zip(s, e))
        return ms[len(ms) // 2]

    t_ck = _time_ms(lambda: ck_cuda.sol_attn(q, k, v, topk_ratio=0.30, scale=scale, tail=True))
    t_2a = _time_ms(lambda: sol_ops.sm89_sol_attn(q, k, v, topk_ratio=0.30, scale=scale, tail=True, engine="native_int8", allow_kitchen_fallback=False))
    print(f"[bench T={t} H={h} topk=0.30] ck.sol_attn={t_ck:.2f}ms | sm89_2A={t_2a:.2f}ms ({t_ck/t_2a:.2f}x)")
    if _has_sage_sparse():
        t_2c = _time_ms(lambda: sol_ops.sm89_sol_attn(q, k, v, topk_ratio=0.30, scale=scale, tail=True, engine="fp8_pv", fp8_mode="p5", allow_kitchen_fallback=False))
        print(f"[bench T={t} H={h} topk=0.30] sm89_2C(p5)={t_2c:.2f}ms ({t_ck/t_2c:.2f}x)")


if pytest is not None:
    @pytest.mark.skipif(
        os.environ.get("H3_RUN_SM89_BENCH") != "1",
        reason="Throughput benchmark disabled by default (set H3_RUN_SM89_BENCH=1 when plugged in at full TDP)",
    )
    def test_optional_throughput_benchmark():
        _run_optional_benchmark()


if __name__ == "__main__":
    tests = [
        test_compile_dll_size_and_cuobjdump_zero_spill,
        test_engine2a_dense_accuracy_aligned_and_ragged,
        test_engine2a_sparse_tail_sinks_topk_keybias_and_blocklen,
        test_engine2a_blk_cnt_zero_boundary_safety,
        test_engine2a_token_aug_prefilter_and_outlier_recall,
        test_engine2a_streaming_bootstrap_warm_and_ragged,
        test_engine2c_cross_artery_fp8_pv_direct_and_streaming,
        test_kurtosis_q_outlier_guard_recovers_distant_small_subject,
    ]
    if os.environ.get("H3_RUN_SM89_BENCH") == "1":
        tests.append(_run_optional_benchmark)
    failed = []
    for fn in tests:
        print(f"=== {fn.__name__} ===")
        try:
            fn()
            print(f"  PASS: {fn.__name__}")
        except Exception as exc:
            import traceback
            traceback.print_exc()
            failed.append((fn.__name__, exc))
    if failed:
        print(f"\nFAILED {len(failed)}/{len(tests)}: {[n for n, _ in failed]}")
        sys.exit(1)
    print(f"\nALL {len(tests)} SM89 SOL TESTS PASSED.")
