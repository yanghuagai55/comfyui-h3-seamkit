# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 comfyui-h3-seamkit contributors
"""Unit, CUDA kernel, E2E DiTBlock parity & RTX 4060 speedup tests for P0/P1.

Covers:
  - P0: `singlepass_6_pika_safe` 6-step schedule knots & schema check.
  - P1: `seamkit_ext.dna_ref_cache` (span resolution, refresh policy, INT8 KV quant,
        mmap spill + temp file cleanup, content-fingerprint invalidation, sigma reset).
  - P1 CUDA: `h3_sm89_sol_mask_q_prefix` (`q_skip_range` with live text + skipped ref
        + live target) across direct & chunked, Engine 2A & 2C, `token_aug=64`, `q_outlier_guard=0.10`.
  - P1 E2E: Real `DiTBlock` (`INT8 ConvRot` + `BF16`, Track A2 streaming + Non-A2 Sol-Attn
        + Asymmetric Dense Attention + LoRA side-branch + Morton 2D) capture/hit parity vs uncached.
  - P1 GPU Benchmark: Real H3-width (`H=5376, heads=56, FFN=14336`) RTX 4060 CUDA wall-time
        speedup across `ref_ratio = 20%, 35%, 45%`.
"""

from __future__ import annotations

import os
import pathlib
import sys
import time
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
COMFY_ROOT = REPO_ROOT.parent.parent
if str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import comfy.quant_ops as qops  # noqa: E402
import comfy_kitchen as ck  # noqa: E402
from comfy.ldm.minimax.model import DiTBlock, rope_rotation_table  # noqa: E402

import chunked_sage as cs  # noqa: E402
from seamkit_ext import dna_ref_cache as dna  # noqa: E402
from seamkit_ext import sm89_sol_ops as sol_ops  # noqa: E402
from seamkit_ext import step_cache as sc  # noqa: E402
from seamkit_ext import step_schedule as ss  # noqa: E402


def _cos_and_rel(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    assert torch.isfinite(af).all() and torch.isfinite(bf).all(), "Non-finite tensor detected"
    cos = float(F.cosine_similarity(af, bf, dim=0).item())
    rel = float(((af - bf).norm() / bf.norm().clamp_min(1e-12)).item())
    return cos, rel


def _make_rope_freqs(seq_len: int, rot_dim: int = 96, device: str = "cuda", dtype=torch.bfloat16) -> torch.Tensor:
    pos = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(1)
    half = rot_dim // 2
    inv = 1.0 / (10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    ang = pos * inv.unsqueeze(0)
    ang_dup = torch.cat([ang, ang], dim=-1)
    return rope_rotation_table(ang_dup, dtype)


class _DummyLayout:
    def __init__(self, segments):
        self.segments = segments


# ============================================================================
# 1. Pure Unit Tests (P0 + P1)
# ============================================================================

def test_p0_singlepass_6_pika_safe_knots():
    assert "singlepass_6_pika_safe" in ss.STEP_PROFILES
    assert "singlepass_6_pika_safe" in ss.SELF_GOVERNING_PROFILES
    pika_sigmas = [1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333]
    decs = [
        ss.resolve_step_decision(
            "singlepass_6_pika_safe", "", cur_sigma=s, base_tau=1.3, base_aug=64, base_schedule="uniform"
        )
        for s in pika_sigmas
    ]
    assert decs[0].force_dense is True
    assert not decs[1].force_dense and abs(decs[1].tau - 1.00) < 1e-6 and decs[1].token_aug == 128 and decs[1].extra_dense_spec == "0-3,46-49"
    assert not decs[2].force_dense and abs(decs[2].tau - 1.15) < 1e-6 and decs[2].token_aug == 64 and decs[2].extra_dense_spec == ""
    assert not decs[3].force_dense and abs(decs[3].tau - 1.15) < 1e-6 and decs[3].token_aug == 64 and decs[3].extra_dense_spec == ""
    assert not decs[4].force_dense and abs(decs[4].tau - 1.00) < 1e-6 and decs[4].token_aug == 64 and decs[4].extra_dense_spec == "0-3,46-49"
    assert not decs[5].force_dense and abs(decs[5].tau - 0.90) < 1e-6 and decs[5].token_aug == 128 and decs[5].extra_dense_spec == "0-3,46-49"
    assert all(d.q_outlier_guard >= 0.10 for d in decs[1:])
    assert "dna_ref_auto" in sc.STEP_CACHE_MODES and "dna_ref" in sc.STEP_CACHE_MODES
    print("[PASS] test_p0_singlepass_6_pika_safe_knots")


def test_resolve_ref_prefix_span_and_refresh_steps():
    # Ref2VA: text(80) | ref_img(2048) | ref_audio(256) | audio(400) | video(8000)
    lay_ref2va = _DummyLayout([
        (0, 80, "text"),
        (80, 2128, "ref_img"),
        (2128, 2384, "ref_audio"),
        (2384, 2784, "audio"),
        (2784, 10784, "video"),
    ])
    rs, re, ratio = dna.resolve_ref_prefix_span(lay_ref2va, 10784)
    assert (rs, re) == (80, 2384) and abs(ratio - (2304 / 10784)) < 1e-6

    # T2VA (text only, no visual/audio ref): must return (0, 0, 0.0)
    lay_t2va = _DummyLayout([(0, 80, "text"), (80, 480, "audio"), (480, 8480, "video")])
    assert dna.resolve_ref_prefix_span(lay_t2va, 8480) == (0, 0, 0.0)

    # Interleaved ref after target: unsafe -> (0, 0, 0.0)
    lay_bad = _DummyLayout([(0, 80, "text"), (80, 480, "audio"), (480, 1000, "ref_img"), (1000, 2000, "video")])
    assert dna.resolve_ref_prefix_span(lay_bad, 2000) == (0, 0, 0.0)

    # Refresh schedules
    assert dna.compute_dna_refresh_steps(6) == frozenset((0,))
    assert dna.compute_dna_refresh_steps(8) == frozenset((0,))
    assert dna.compute_dna_refresh_steps(12) == frozenset((0, 6))
    assert dna.compute_dna_refresh_steps(15) == frozenset((0, 7))
    print("[PASS] test_resolve_ref_prefix_span_and_refresh_steps")


def test_quantize_kv_int8_accuracy():
    g = torch.Generator().manual_seed(7)
    x = torch.randn((512, 8, 128), generator=g, dtype=torch.bfloat16) * 2.5
    x[0] = 0.0  # zero row safety
    q, s = dna.quantize_kv_int8(x)
    rec = dna.dequantize_kv_int8(q, s, torch.bfloat16)
    cos, rel = _cos_and_rel(rec, x)
    assert cos > 0.9999 and rel < 0.01, f"INT8 KV quant accuracy too low: cos={cos:.6f} rel={rel:.5f}"
    assert float(rec[0].abs().max().item()) == 0.0
    print(f"[PASS] test_quantize_kv_int8_accuracy (cos={cos:.6f}, rel_L2={rel:.5f})")


def test_cache_lifecycle_mmap_spill_and_invalidation():
    lay = _DummyLayout([(0, 64, "text"), (64, 1088, "ref_img"), (1088, 1216, "audio"), (1216, 4096, "video")])
    sigmas = torch.tensor([1.0, 0.973, 0.923, 0.80, 0.571, 0.333, 0.0])
    h = torch.randn((4096, 256), dtype=torch.bfloat16)

    # 1) Normal RAM cache + capture -> hit -> fingerprint change invalidates -> sigma jump resets
    cache = dna.DnaRefKVCache(dna.DnaRefCacheConfig(mode="dna_ref_auto"))
    ctx0 = cache.begin_step(h, lay, cur_sigma=1.0, sample_sigmas=sigmas, num_blocks=2, heads=4, head_dim=128)
    assert ctx0 is not None and ctx0.is_capture and ctx0.storage_kind == "ram"
    k_dummy = torch.randn((1024, 4, 128), dtype=torch.bfloat16)
    v_dummy = torch.randn((1024, 4, 128), dtype=torch.bfloat16)
    for b in range(2):
        ctx0.store_raw_kv(b, 0, 4, k_dummy, v_dummy)
        ctx0.mark_block_done(b)
    cache.finish_step(ctx0)

    ctx1 = cache.begin_step(h, lay, cur_sigma=0.973, sample_sigmas=sigmas, num_blocks=2, heads=4, head_dim=128)
    assert ctx1 is not None and ctx1.is_hit and ctx1.q_skip_range == (1, 17)
    k_rd, v_rd = ctx1.load_raw_kv(0, 0, 4, torch.device("cpu"), torch.bfloat16)
    cos_k, _ = _cos_and_rel(k_rd, k_dummy)
    cos_v, _ = _cos_and_rel(v_rd, v_dummy)
    assert cos_k > 0.9999 and cos_v > 0.9999

    # Prompt/ref change -> fingerprint invalidates -> forces re-capture
    h_changed = h.clone()
    h_changed[100] += 5.0
    ctx2 = cache.begin_step(h_changed, lay, cur_sigma=0.923, sample_sigmas=sigmas, num_blocks=2, heads=4, head_dim=128)
    assert ctx2 is not None and ctx2.is_capture
    cache.clear()

    # 2) Auto mode skips when ref_ratio < 12%, while forced `dna_ref` activates
    lay_small_ref = _DummyLayout([(0, 64, "text"), (64, 384, "ref_img"), (384, 4096, "video")])
    c_auto = dna.DnaRefKVCache(dna.DnaRefCacheConfig(mode="dna_ref_auto"))
    assert c_auto.begin_step(h, lay_small_ref, cur_sigma=1.0, sample_sigmas=sigmas, num_blocks=2, heads=4, head_dim=128) is None
    c_force = dna.DnaRefKVCache(dna.DnaRefCacheConfig(mode="dna_ref"))
    ctx_f = c_force.begin_step(h, lay_small_ref, cur_sigma=1.0, sample_sigmas=sigmas, num_blocks=2, heads=4, head_dim=128)
    assert ctx_f is not None and ctx_f.is_capture
    c_force.clear()

    # 3) Forced mmap spill + clean temp file removal on clear()
    c_mmap = dna.DnaRefKVCache(dna.DnaRefCacheConfig(mode="dna_ref", ram_reserve_gib=1e6, allow_mmap_spill=True))
    ctx_m = c_mmap.begin_step(h, lay, cur_sigma=1.0, sample_sigmas=sigmas, num_blocks=2, heads=4, head_dim=128)
    assert ctx_m is not None and ctx_m.storage_kind == "mmap"
    paths = list(c_mmap._tmp_paths)
    assert len(paths) == 2 and all(os.path.exists(p) for p in paths)
    ctx_m.store_raw_kv(0, 0, 4, k_dummy, v_dummy)
    ctx_m.store_raw_kv(1, 0, 4, k_dummy, v_dummy)
    ctx_m.mark_block_done(0)
    ctx_m.mark_block_done(1)
    c_mmap.finish_step(ctx_m)
    ctx_m_hit = c_mmap.begin_step(h, lay, cur_sigma=0.973, sample_sigmas=sigmas, num_blocks=2, heads=4, head_dim=128)
    assert ctx_m_hit is not None and ctx_m_hit.is_hit
    k_m, _ = ctx_m_hit.load_raw_kv(1, 0, 4, torch.device("cpu"), torch.bfloat16)
    assert _cos_and_rel(k_m, k_dummy)[0] > 0.9999
    c_mmap.clear()
    assert all(not os.path.exists(p) for p in paths), f"Temp mmap files leaked: {paths}"
    print("[PASS] test_cache_lifecycle_mmap_spill_and_invalidation")


# ============================================================================
# 2. CUDA Kernel Tests: `q_skip_range` (Engine 2A & 2C, direct & chunked)
# ============================================================================

def test_sm89_sol_q_skip_range_direct_and_chunked():
    if not torch.cuda.is_available() or not sol_ops.is_available():
        print("[SKIP] test_sm89_sol_q_skip_range_direct_and_chunked (no SM89 Sol DLL)")
        return

    t = 2048 + 19  # ragged T % 64 != 0
    h = 4
    d = 128
    g = torch.Generator(device="cuda").manual_seed(123)
    q = torch.randn((1, t, h, d), device="cuda", dtype=torch.bfloat16, generator=g)
    k = torch.randn((1, t, h, d), device="cuda", dtype=torch.bfloat16, generator=g)
    v = torch.randn((1, t, h, d), device="cuda", dtype=torch.bfloat16, generator=g)
    k[..., :4] += 2.5

    # Case A: live text [0:128) (qb 0..1), skipped ref [128:896) (qb 2..13), live audio+video [896:T)
    skip_lo, skip_hi = 2, 14
    sink_blocks = [0, 16]
    sink_q = [0, 16]

    q_zeroed = q.clone()
    q_zeroed[:, skip_lo * 64 : skip_hi * 64] = 0.0

    for eng in ("native_int8", "fp8_pv"):
        if eng == "fp8_pv" and sol_ops.resolve_engine("fp8_pv") != "fp8_pv":
            continue
        ref_out = sol_ops.sm89_sol_attn(
            q, k, v, tau=1.15, sink_blocks=sink_blocks, sink_q=sink_q,
            token_aug=64, engine=eng, q_outlier_guard=0.10,
        )
        skip_out = sol_ops.sm89_sol_attn(
            q_zeroed, k, v, tau=1.15, sink_blocks=sink_blocks, sink_q=sink_q,
            token_aug=64, engine=eng, q_outlier_guard=0.10,
            q_skip_range=(skip_lo, skip_hi),
        )
        assert torch.isfinite(skip_out).all(), f"Non-finite output in direct {eng}"
        assert float(skip_out[:, skip_lo * 64 : skip_hi * 64].abs().max().item()) == 0.0
        cos_txt, rel_txt = _cos_and_rel(skip_out[:, : skip_lo * 64], ref_out[:, : skip_lo * 64])
        cos_tgt, rel_tgt = _cos_and_rel(skip_out[:, skip_hi * 64 :], ref_out[:, skip_hi * 64 :])
        assert cos_txt > 0.9999 and rel_txt < 0.005, f"Direct {eng} text drift: cos={cos_txt}, rel={rel_txt}"
        assert cos_tgt > 0.9999 and rel_tgt < 0.005, f"Direct {eng} target drift: cos={cos_tgt}, rel={rel_tgt}"

    # Chunked streaming test
    rope = _make_rope_freqs(t, 96, device="cuda", dtype=torch.bfloat16)
    qw = torch.ones(d, device="cuda", dtype=torch.bfloat16)
    kw = torch.ones(d, device="cuda", dtype=torch.bfloat16)
    fused_full = torch.cat([q.reshape(t, h * d), k.reshape(t, h * d), v.reshape(t, h * d)], dim=-1).contiguous()
    fused_zero = fused_full.clone()
    fused_zero[skip_lo * 64 : skip_hi * 64, : h * d] = 0.0

    def _chunks(src):
        for t0 in range(0, t, 512):
            yield src[t0 : min(t0 + 512, t)]

    for eng in ("native_int8", "fp8_pv"):
        if eng == "fp8_pv" and sol_ops.resolve_engine("fp8_pv") != "fp8_pv":
            continue
        out_ref, km, vsc = sol_ops.sm89_sol_attn_chunked(
            lambda: _chunks(fused_full), t, h, rope, (qw, kw),
            tau=1.15, sink_blocks=sink_blocks, sink_q=sink_q,
            token_aug=64, engine=eng, q_outlier_guard=0.10,
        )
        out_skip, _, _ = sol_ops.sm89_sol_attn_chunked(
            lambda: _chunks(fused_zero), t, h, rope, (qw, kw),
            kmean=km, vscale=vsc,
            tau=1.15, sink_blocks=sink_blocks, sink_q=sink_q,
            token_aug=64, engine=eng, q_outlier_guard=0.10,
            q_skip_range=(skip_lo, skip_hi),
        )
        assert torch.isfinite(out_skip).all(), f"Non-finite output in chunked {eng}"
        assert float(out_skip[:, skip_lo * 64 : skip_hi * 64].abs().max().item()) == 0.0
        cos_txt, rel_txt = _cos_and_rel(out_skip[:, : skip_lo * 64], out_ref[:, : skip_lo * 64])
        cos_tgt, rel_tgt = _cos_and_rel(out_skip[:, skip_hi * 64 :], out_ref[:, skip_hi * 64 :])
        assert cos_txt > 0.9999 and rel_txt < 0.005, f"Chunked {eng} text drift: cos={cos_txt}, rel={rel_txt}"
        assert cos_tgt > 0.9999 and rel_tgt < 0.005, f"Chunked {eng} target drift: cos={cos_tgt}, rel={rel_tgt}"

    print("[PASS] test_sm89_sol_q_skip_range_direct_and_chunked (2A & 2C, live text + zeroed ref + exact target)")


# ============================================================================
# 3. End-to-End Synthetic DiTBlock Parity (INT8 ConvRot + BF16 + LoRA + A2/Non-A2/Dense)
# ============================================================================

def _quantize_linear_convrot_int8(lin: nn.Linear, gs: int = 256) -> None:
    w_bf16 = lin.weight.detach().to(device="cuda", dtype=torch.bfloat16).contiguous()
    w_q, w_s = ck.backends.cuda.quantize_int8_rowwise_convrot(w_bf16, gs)
    params = qops.TensorWiseINT8Layout.Params(
        scale=w_s.squeeze(-1).contiguous(),
        orig_dtype=torch.bfloat16,
        orig_shape=tuple(w_bf16.shape),
        convrot=True,
        convrot_groupsize=gs,
    )
    qt = qops.QuantizedTensor(w_q, "TensorWiseINT8Layout", params)
    lin.weight = nn.Parameter(qt, requires_grad=False)
    lin.layout_type = "TensorWiseINT8Layout"


def _make_test_dit_block(
    hidden: int = 1024, heads: int = 8, head_dim: int = 128, ffn: int = 2048,
    quantize_int8: bool = True, seed: int = 42,
) -> DiTBlock:
    torch.manual_seed(seed)
    blk = DiTBlock(
        hidden, heads, head_dim, ffn,
        512, 1e-5, 1e-5,
        dtype=torch.bfloat16, device="cuda", operations=nn,
    ).eval()
    for p in blk.parameters():
        p.requires_grad_(False)
    # Keep weights well-scaled so residual updates aren't explosive
    with torch.no_grad():
        for name, mod in blk.named_modules():
            if isinstance(mod, nn.Linear):
                mod.weight.mul_(0.02 / max(1e-3, float(mod.weight.float().std())))
                if mod.bias is not None:
                    mod.bias.zero_()
    if quantize_int8:
        _quantize_linear_convrot_int8(blk.attn.qkv_proj)
        _quantize_linear_convrot_int8(blk.attn.out_proj)
        _quantize_linear_convrot_int8(blk.mlp.fc1)
        _quantize_linear_convrot_int8(blk.mlp.fc2)
    return blk


def test_e2e_dit_block_dna_parity():
    if not torch.cuda.is_available():
        print("[SKIP] test_e2e_dit_block_dna_parity (CUDA unavailable)")
        return

    s_txt, s_ref, s_aud, s_vid = 70, 1024, 128, 1280
    s_tot = s_txt + s_ref + s_aud + s_vid  # 2502 (ragged % 64 != 0!)
    rs, re = s_txt, s_txt + s_ref
    lay = _DummyLayout([
        (0, s_txt, "text"),
        (s_txt, re, "ref_img"),
        (re, re + s_aud, "audio"),
        (re + s_aud, s_tot, "video"),
    ])
    mod_segments = [(0, s_txt, 0), (s_txt, re, 1), (re, re + s_aud, 2), (re + s_aud, s_tot, 0)]
    sigmas = torch.tensor([1.0, 0.92, 0.70, 0.0])

    g = torch.Generator(device="cuda").manual_seed(99)
    x0 = torch.randn((s_tot, 1024), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5
    t_emb = torch.randn((3, 512), device="cuda", dtype=torch.bfloat16, generator=g) * 0.2
    rope = _make_rope_freqs(s_tot, 96, device="cuda", dtype=torch.bfloat16)

    # Create a small LoRA on qkv_proj + out_proj for testing LoRA side-branch compatibility
    lora_qkv_b = torch.randn((3 * 1024, 16), device="cuda", dtype=torch.bfloat16, generator=g) * 0.01
    lora_qkv_a = torch.randn((16, 1024), device="cuda", dtype=torch.bfloat16, generator=g) * 0.01
    lora_out_b = torch.randn((1024, 16), device="cuda", dtype=torch.bfloat16, generator=g) * 0.01
    lora_out_a = torch.randn((16, 1024), device="cuda", dtype=torch.bfloat16, generator=g) * 0.01

    configs = [
        ("INT8_A2_Sol_FP8PV_streaming_LoRA", True, True, "streaming", "sol", True),
        ("INT8_A2_Sol_FP8PV_exact",          True, True, "exact",     "sol", False),
        ("INT8_NonA2_Sol_streaming",         True, False, "streaming", "sol", False),
        ("INT8_Dense_Sage_streaming_LoRA",   True, False, "streaming", "dense", True),
        ("INT8_Dense_PureINT8_exact",        True, False, "exact",     "dense_ck", False),
        ("BF16_Dense_streaming_LoRA",        False, False, "streaming", "dense", True),
        ("BF16_Sol_exact",                   False, False, "exact",     "sol", False),
    ]

    for label, is_int8, use_a2, mode, attn_kind, with_lora in configs:
        blk = _make_test_dit_block(quantize_int8=is_int8, seed=42)
        attn_fwd = cs._make_chunked_attn_forward(2, 1024, mode)
        blk.attn.forward = types.MethodType(attn_fwd, blk.attn)
        blk_fwd = cs._make_chunked_block_forward(2, mode, 1024, enable_ext_accel=True)

        sol_ctx = None
        if attn_kind == "sol":
            sol_ctx = {
                "tau": 1.15,
                "token_aug": 64,
                "topk_ratio": 0.0,
                "sink_blocks": (0, (re + s_aud + 63) // 64),
                "sink_q": (0, (re + s_aud + 63) // 64),
                "dense_blocks": frozenset(),
                "num_blocks": 1,
                "layer_schedule": "uniform",
                "streaming": use_a2,
                "stream_stats": None,
                "stream_chunk_tokens": 512,
                "sm89_attn_engine": "fp8_pv" if sol_ops.is_available() else "off",
                "q_outlier_guard": 0.10,
            }

        topts_base = {
            "block_index": 0,
            "_chunked_sage_sol_ctx": sol_ctx,
            "_chunked_sage_dense_attn_backend": "ck_pure_int8" if attn_kind == "dense_ck" else "sage_sm89_fp8",
            "_chunked_sage_sm89_attn_engine": "fp8_pv" if sol_ops.is_available() else "off",
        }
        if with_lora:
            topts_base["_chunked_sage_active_loras"] = {
                id(blk.attn.qkv_proj): [(lora_qkv_b, lora_qkv_a, 1.0)],
                id(blk.attn.out_proj): [(lora_out_b, lora_out_a, 1.0)],
            }

        # 1) Uncached reference output
        x_ref = x0.clone()
        y_ref = blk_fwd(blk, x_ref, t_emb, mod_segments, rope, transformer_options=dict(topts_base))

        # 2) DnA Capture (step 0) -> must match reference bit-for-bit (or ~0.99999)
        cache = dna.DnaRefKVCache(dna.DnaRefCacheConfig(mode="dna_ref"))
        ctx_cap = cache.begin_step(x0, lay, cur_sigma=1.0, sample_sigmas=sigmas, num_blocks=1, heads=8, head_dim=128)
        assert ctx_cap is not None and ctx_cap.is_capture
        topts_cap = dict(topts_base, _chunked_sage_dna_step=ctx_cap)
        y_cap = blk_fwd(blk, x0.clone(), t_emb, mod_segments, rope, transformer_options=topts_cap)
        cache.finish_step(ctx_cap)
        cos_cap, rel_cap = _cos_and_rel(y_cap[re:], y_ref[re:])
        assert cos_cap > 0.9999 and rel_cap < 0.005, f"{label} CAPTURE drift: cos={cos_cap} rel={rel_cap}"

        # 3) DnA HIT (step 1) -> skips all ref rows [rs:re), keeps text [0:rs) & target [re:S) live!
        ctx_hit = cache.begin_step(x0, lay, cur_sigma=0.92, sample_sigmas=sigmas, num_blocks=1, heads=8, head_dim=128)
        assert ctx_hit is not None and ctx_hit.is_hit
        topts_hit = dict(topts_base, _chunked_sage_dna_step=ctx_hit)
        y_hit = blk_fwd(blk, x0.clone(), t_emb, mod_segments, rope, transformer_options=topts_hit)

        cos_txt, rel_txt = _cos_and_rel(y_hit[:rs], y_ref[:rs])
        cos_tgt, rel_tgt = _cos_and_rel(y_hit[re:], y_ref[re:])
        # Note: ref rows [rs:re) are untouched (stay equal to x0[rs:re)) since FinalLayer never reads them
        ref_untouched = float((y_hit[rs:re] - x0[rs:re]).abs().max().item())
        assert ref_untouched == 0.0, f"{label} unexpectedly mutated skipped ref rows ({ref_untouched})"
        assert cos_txt > 0.9995 and rel_txt < 0.025, f"{label} HIT text drift: cos={cos_txt:.6f} rel={rel_txt:.5f}"
        assert cos_tgt > 0.9995 and rel_tgt < 0.025, f"{label} HIT target drift: cos={cos_tgt:.6f} rel={rel_tgt:.5f}"
        print(f"  [PASS] {label:36s} | text cos={cos_txt:.6f} rel={rel_txt:.5f} | target cos={cos_tgt:.6f} rel={rel_tgt:.5f}")
        cache.clear()
        del blk
        torch.cuda.empty_cache()

    print("[PASS] test_e2e_dit_block_dna_parity (all 7 paths verified!)")


# ============================================================================
# 4. Synthetic Real-H3-Width RTX 4060 Speedup Benchmark (No video render!)
# ============================================================================

def bench_dna_speedup_rtx4060():
    if not torch.cuda.is_available() or not sol_ops.is_available():
        print("[SKIP] bench_dna_speedup_rtx4060 (no SM89 GPU)")
        return

    print("\n=== Synthetic Real-H3-Width RTX 4060 Benchmark (H=5376, heads=56, FFN=14336, INT8 ConvRot + A2 FP8-PV) ===")
    blk = _make_test_dit_block(hidden=5376, heads=56, head_dim=128, ffn=14336, quantize_int8=True, seed=7)
    attn_fwd = cs._make_chunked_attn_forward(4, 2048, "streaming")
    blk.attn.forward = types.MethodType(attn_fwd, blk.attn)
    blk_fwd = cs._make_chunked_block_forward(4, "streaming", 2048, enable_ext_accel=True)

    s_tot = 16384
    s_txt = 64
    s_aud = 256
    t_emb = torch.randn((3, 512), device="cuda", dtype=torch.bfloat16) * 0.1
    rope = _make_rope_freqs(s_tot, 96, device="cuda", dtype=torch.bfloat16)
    x_init = torch.randn((s_tot, 5376), device="cuda", dtype=torch.bfloat16) * 0.5
    sigmas = torch.tensor([1.0, 0.92, 0.80, 0.0])

    for ref_pct in (20, 35, 45):
        s_ref = ((int(s_tot * ref_pct / 100) + 63) // 64) * 64
        rs, re = s_txt, s_txt + s_ref
        lay = _DummyLayout([
            (0, s_txt, "text"),
            (s_txt, re, "ref_img"),
            (re, re + s_aud, "audio"),
            (re + s_aud, s_tot, "video"),
        ])
        mod_segs = [(0, s_txt, 0), (s_txt, re, 1), (re, re + s_aud, 2), (re + s_aud, s_tot, 0)]
        sol_ctx = {
            "tau": 1.15, "token_aug": 64, "topk_ratio": 0.0,
            "sink_blocks": (0, (re + s_aud + 63) // 64),
            "sink_q": (0, (re + s_aud + 63) // 64),
            "dense_blocks": frozenset(), "num_blocks": 1,
            "layer_schedule": "uniform", "streaming": True,
            "stream_stats": None, "stream_chunk_tokens": 4096,
            "sm89_attn_engine": "fp8_pv", "q_outlier_guard": 0.10,
        }
        topts = {"block_index": 0, "_chunked_sage_sol_ctx": sol_ctx, "_chunked_sage_sm89_attn_engine": "fp8_pv"}

        # Warmup uncached
        blk_fwd(blk, x_init.clone(), t_emb, mod_segs, rope, transformer_options=dict(topts))
        torch.cuda.synchronize()
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(3):
            blk_fwd(blk, x_init.clone(), t_emb, mod_segs, rope, transformer_options=dict(topts))
        ev1.record()
        torch.cuda.synchronize()
        ms_full = ev0.elapsed_time(ev1) / 3.0

        # Capture once
        cache = dna.DnaRefKVCache(dna.DnaRefCacheConfig(mode="dna_ref"))
        ctx_cap = cache.begin_step(x_init, lay, cur_sigma=1.0, sample_sigmas=sigmas, num_blocks=1, heads=56, head_dim=128)
        blk_fwd(blk, x_init.clone(), t_emb, mod_segs, rope, transformer_options=dict(topts, _chunked_sage_dna_step=ctx_cap))
        cache.finish_step(ctx_cap)

        # Warmup + time DnA HIT
        ctx_hit = cache.begin_step(x_init, lay, cur_sigma=0.92, sample_sigmas=sigmas, num_blocks=1, heads=56, head_dim=128)
        blk_fwd(blk, x_init.clone(), t_emb, mod_segs, rope, transformer_options=dict(topts, _chunked_sage_dna_step=ctx_hit))
        torch.cuda.synchronize()
        ev0.record()
        for _ in range(3):
            blk_fwd(blk, x_init.clone(), t_emb, mod_segs, rope, transformer_options=dict(topts, _chunked_sage_dna_step=ctx_hit))
        ev1.record()
        torch.cuda.synchronize()
        ms_hit = ev0.elapsed_time(ev1) / 3.0
        speedup = ms_full / max(1e-3, ms_hit)
        print(
            f"  ref={ref_pct:2d}% ({s_ref:5d}/{s_tot} toks, q_skip={ctx_hit.q_skip_range}) | "
            f"Uncached={ms_full:6.1f} ms/blk | DnA HIT={ms_hit:6.1f} ms/blk | Speedup={speedup:.2f}x"
        )
        cache.clear()
        assert speedup > 1.05, f"Expected positive speedup at ref={ref_pct}%, got {speedup:.2f}x"

    del blk
    torch.cuda.empty_cache()


if __name__ == "__main__":
    t0 = time.time()
    test_p0_singlepass_6_pika_safe_knots()
    test_resolve_ref_prefix_span_and_refresh_steps()
    test_quantize_kv_int8_accuracy()
    test_cache_lifecycle_mmap_spill_and_invalidation()
    test_sm89_sol_q_skip_range_direct_and_chunked()
    test_e2e_dit_block_dna_parity()
    bench_dna_speedup_rtx4060()
    print(f"\nALL test_dna_ref_cache TESTS PASSED in {time.time() - t0:.2f}s")
