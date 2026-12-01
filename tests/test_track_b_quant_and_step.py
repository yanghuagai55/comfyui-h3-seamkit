# -*- coding: utf-8 -*-
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for:
  1. Optional per-step differentiation (`seamkit_ext/step_schedule.py`) + `_build_sol_context` wiring;
  2. Optional toggles (`sm89_l2_token_chunk`, `sol_step_profile`, `quant_fast_path`);
  3. Track B `AsymW4A8Int8Layout` + `TensorCoreConvRotW4A4Layout` fast paths in `chunked_sage.py`
     (real `blocks.0` INT8 -> W4A8/W4A4 conversion via `tools/convert_h3_quant.py` + `mixed_precision_ops`
     `strict=True` load + ChunkedSage Attention/MLP exact & streaming & A2 forward equivalence!).
"""

from __future__ import annotations

import importlib.util
import os
import sys
import time
import types

import torch
import torch.nn.functional as F

COMFY_ROOT = r"D:\comfyui\ComfyUI"
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (COMFY_ROOT, os.path.dirname(REPO_ROOT), REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_PKG_NAME = os.path.basename(REPO_ROOT).replace("-", "_")


def _load_mod(subpath: str, modname: str):
    if _PKG_NAME not in sys.modules:
        spec_pkg = importlib.util.spec_from_file_location(
            _PKG_NAME,
            os.path.join(REPO_ROOT, "__init__.py"),
            submodule_search_locations=[REPO_ROOT],
        )
        sys.modules[_PKG_NAME] = importlib.util.module_from_spec(spec_pkg)
    full = f"{_PKG_NAME}.{modname}"
    cached = sys.modules.get(full)
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location(full, os.path.join(REPO_ROOT, subpath))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full] = mod
    spec.loader.exec_module(mod)
    return mod


cs = _load_mod("chunked_sage.py", "chunked_sage")
step_mod = sys.modules[f"{_PKG_NAME}.seamkit_ext.step_schedule"]
quant_mod = sys.modules[f"{_PKG_NAME}.seamkit_ext.quant_fast_ops"]
conv_mod = _load_mod(os.path.join("tools", "convert_h3_quant.py"), "tools_convert_h3_quant")


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


# ---------------------------------------------------------------------------
# Part 1 — Per-step differentiation (Track A optional step controls)
# ---------------------------------------------------------------------------

def test_step_schedule_off_is_inert():
    dec = step_mod.resolve_step_decision(
        "off", "0.0:mode=dense", cur_sigma=0.5, base_tau=1.3, base_aug=64, base_schedule="uniform"
    )
    assert dec is None


def test_step_schedule_presets():
    # Pass-2 preset: sigma=0.85 & 0.54 -> fast u_shape_balanced + dtau=+0.10, aug=0; sigma=0.20 -> sharp uniform
    d1 = step_mod.resolve_step_decision(
        "early_fast_late_sharp", "", cur_sigma=0.85, base_tau=1.35, base_aug=64, base_schedule="uniform"
    )
    assert d1 is not None and not d1.force_dense
    assert abs(d1.tau - 1.45) < 1e-6 and d1.token_aug == 0 and d1.layer_schedule == "u_shape_balanced"

    d3 = step_mod.resolve_step_decision(
        "early_fast_late_sharp", "", cur_sigma=0.20, base_tau=1.35, base_aug=0, base_schedule="u_shape_balanced"
    )
    assert d3 is not None and not d3.force_dense
    assert abs(d3.tau - 1.10) < 1e-6 and d3.token_aug == 64 and d3.layer_schedule == "uniform"
    assert d3.extra_dense_spec == "48-49"

    # Pass-1 preset: sigma=0.95 -> force_dense; sigma=0.70 -> u_shape_balanced; sigma=0.30 -> sharp uniform
    p0 = step_mod.resolve_step_decision(
        "high_dense_mid_fast_low_sharp", "", cur_sigma=0.95, base_tau=1.10, base_aug=64, base_schedule="uniform"
    )
    assert p0 is not None and p0.force_dense and p0.a3_enabled is False

    p_mid = step_mod.resolve_step_decision(
        "high_dense_mid_fast_low_sharp", "", cur_sigma=0.70, base_tau=1.10, base_aug=64, base_schedule="uniform"
    )
    assert p_mid is not None and not p_mid.force_dense and p_mid.layer_schedule == "u_shape_balanced"


def test_step_schedule_custom_rules_and_build_sol_context():
    if not cs._sol_attn_available:
        return
    from comfy.ldm.minimax.model import PackedLayout

    layout = PackedLayout(text_len=64, latent_t=4, latent_h=8, latent_w=8, audio_t=16)
    rules = "0.75:sched=u_shape_balanced,dtau=0.15,aug=0; 0.30:mode=dense; 0.0:sched=uniform,tau=0.95,aug=64,dense=48-49,a3=off"
    cfg = {
        "attention_mode": "sol_attn_sparse",
        "sol_tau": 1.30,
        "sol_token_aug": 64,
        "sol_topk_ratio": 0.0,
        "sol_sink_mode": "exact_kv_and_rows",
        "sol_min_tokens": 0,
        "sol_dense_blocks_set": frozenset(),
        "sol_max_sigma": 0.95,
        "sol_min_sigma": 0.0,
        "sol_layer_schedule": "uniform",
        "sol_step_profile": "custom",
        "sol_step_rules": rules,
        "num_blocks": 50,
    }
    ctx_hi, _ = cs._build_sol_context(layout, layout.seq_len, cfg, {"sigmas": torch.tensor([0.85])})
    assert ctx_hi is not None
    assert abs(ctx_hi["tau"] - 1.45) < 1e-6 and ctx_hi["token_aug"] == 0 and ctx_hi["layer_schedule"] == "u_shape_balanced"

    # Middle rule forces dense -> returns (None, None)
    ctx_mid, _ = cs._build_sol_context(layout, layout.seq_len, cfg, {"sigmas": torch.tensor([0.40])})
    assert ctx_mid is None

    # Low sigma rule switches to sharp uniform + dense {48, 49}
    ctx_lo, _ = cs._build_sol_context(layout, layout.seq_len, cfg, {"sigmas": torch.tensor([0.20])})
    assert ctx_lo is not None
    assert abs(ctx_lo["tau"] - 0.95) < 1e-6 and ctx_lo["token_aug"] == 64
    assert ctx_lo["layer_schedule"] == "uniform" and {48, 49}.issubset(ctx_lo["dense_blocks"])


def test_converter_preset_decisions():
    for b in (0, 5, 44, 49):
        assert conv_mod.decide_layer_format(b, "mlp.fc1", 50, "hybrid_int8_w4a4_mid", 6) is None
        assert conv_mod.decide_layer_format(b, "mlp.fc1", 50, "hybrid_w4a8_w4a4_mid", 6) == "asym_w4a8_int8"
    for b in (6, 25, 43):
        assert conv_mod.decide_layer_format(b, "mlp.fc1", 50, "hybrid_int8_w4a4_mid", 6) == "convrot_w4a4"
        assert conv_mod.decide_layer_format(b, "attn.qkv_proj", 50, "hybrid_int8_w4a4_mid", 6) is None
        assert conv_mod.decide_layer_format(b, "mlp.fc2", 50, "hybrid_w4a8_w4a4_mid", 6) == "convrot_w4a4"
        assert conv_mod.decide_layer_format(b, "attn.qkv_proj", 50, "hybrid_w4a8_w4a4_mid", 6) == "asym_w4a8_int8"
        assert conv_mod.decide_layer_format(b, "mlp.fc1", 50, "w4a8_all", 6) == "asym_w4a8_int8"
        assert conv_mod.decide_layer_format(b, "mlp.fc1", 50, "w6a8_all", 6) == "w6a8_int8"


# ---------------------------------------------------------------------------
# Part 2 — CUDA Track B: W4A8 Attention + ConvRot-W4A4 MLP end-to-end DiTBlock
# ---------------------------------------------------------------------------

def test_w4a8_and_w4a4_chunked_ditblock_cuda():
    if not torch.cuda.is_available():
        print("[SKIP] test_w4a8_and_w4a4_chunked_ditblock_cuda: needs CUDA")
        return

    import comfy.ops
    from comfy.ldm.minimax.model import DiTBlock, rope_rotation_table

    dev = torch.device("cuda")
    dtype = torch.bfloat16
    hidden, heads, head_dim, ffn = 512, 4, 128, 1024

    # Build a synthetic BF16 reference block and quantize it using our exact converter helper:
    # Attention -> asym_w4a8_int8, MLP -> convrot_w4a4 (the exact `hybrid_w4a8_w4a4_mid` layout!)
    gen = torch.Generator(device="cpu").manual_seed(99)
    ref_blk = DiTBlock(
        hidden=hidden, heads=heads, head_dim=head_dim, ffn=ffn, t_dim=8,
        eps=1e-5, qk_eps=1e-5, apply_silu=False, adaln_dtype=torch.float32,
        gate_compress=False, dtype=dtype, device="cpu", operations=comfy.ops.disable_weight_init,
    )
    for p in ref_blk.parameters():
        p.data.normal_(0.0, 0.03, generator=gen)
    ref_blk.to(dev).requires_grad_(False).eval()

    sd_q = {}
    q_layers_meta = {}
    ref_sd = ref_blk.state_dict()
    targets = {
        "attn.qkv_proj": "asym_w4a8_int8",
        "attn.out_proj": "asym_w4a8_int8",
        "mlp.fc1": "convrot_w4a4",
        "mlp.fc2": "convrot_w4a4",
    }
    for k, v in ref_sd.items():
        matched = None
        for sub in targets:
            if k == f"{sub}.weight":
                matched = sub
                break
        if matched is None:
            sd_q[k] = v.cpu()
        else:
            entries, conf = conv_mod.quantize_weight_to_state_dict(
                v.to(dev, dtype=dtype), matched, targets[matched], scale_search=False
            )
            sd_q.update(entries)
            q_layers_meta[matched] = conf

    ops = comfy.ops.mixed_precision_ops(quant_config=q_layers_meta, compute_dtype=dtype)
    q_blk = DiTBlock(
        hidden=hidden, heads=heads, head_dim=head_dim, ffn=ffn, t_dim=8,
        eps=1e-5, qk_eps=1e-5, apply_silu=False, adaln_dtype=torch.float32,
        gate_compress=False, dtype=dtype, device="cpu", operations=ops,
    )
    missing, unexpected = q_blk.load_state_dict(sd_q, strict=True)
    assert not missing and not unexpected, f"strict load mismatch: {missing} / {unexpected}"
    q_blk.to(dev).requires_grad_(False).eval()

    assert quant_mod.is_w4a8_grouped(q_blk.attn.qkv_proj.weight)
    assert quant_mod.is_w4a8_grouped(q_blk.attn.out_proj.weight)
    assert quant_mod.is_convrot_w4a4(q_blk.mlp.fc1.weight)
    assert quant_mod.is_convrot_w4a4(q_blk.mlp.fc2.weight)

    s = 1024
    va = 128
    g_dev = torch.Generator(device=dev).manual_seed(101)
    x0 = torch.randn(s, hidden, device=dev, dtype=dtype, generator=g_dev) * 0.4
    t_emb = torch.randn(2, 8, device=dev, dtype=dtype, generator=g_dev) * 0.2
    segs = [(0, va, 1), (va, s, 0)]
    rope = rope_rotation_table(torch.randn(s, 96, device=dev, dtype=torch.float32, generator=g_dev) * 0.3, dtype)

    # Stock unpatched W4A8+W4A4 forward as ground truth for the quantized block
    with torch.inference_mode():
        out_stock_q = q_blk(x0.clone(), t_emb, segs, rope, transformer_options={})

    # Patch with our ChunkedSage W4A8/W4A4 fast path (exact, streaming, AND A2 Sol-Attn streaming!)
    q_blk.attn.forward = types.MethodType(cs._make_chunked_attn_forward(head_chunks=2, token_chunk=512), q_blk.attn)

    for mode in ("exact", "streaming"):
        q_blk.forward = types.MethodType(
            cs._make_chunked_block_forward(
                head_chunks=2, out_proj_mode=mode, token_chunk=512,
                enable_ext_accel=True, enable_quant_fast_path=True,
            ),
            q_blk,
        )
        with torch.inference_mode():
            out_fast = q_blk(x0.clone(), t_emb, segs, rope, transformer_options={"block_index": 0})
        c_val = _cos(out_fast, out_stock_q)
        print(f"  [Track B] hybrid W4A8+W4A4 mode={mode:9s} vs stock quantized: cos={c_val:.6f}")
        assert c_val >= 0.999, f"W4A8+W4A4 {mode} diverged: cos={c_val:.6f}"

    # Verify W4A8 + Track A2 `sol_attn_chunked` streaming with real Morton permutation
    if cs._sol_attn_available:
        stream_mod = sys.modules[f"{_PKG_NAME}.seamkit_ext.sol_streaming"]
        rel_fwd, rel_inv = cs._morton_shift_rel_perms((7, 8, 16), va, dev)  # 7*8*16 = 896 = 1024 - 128
        passes = {"passes": 0}
        cache = stream_mod.StreamStatsCache()
        sol_ctx = {
            "tau": 1.3,
            "topk_ratio": 0.0,
            "token_aug": 64,
            "sink_blocks": (0, (va + 63) // 64),
            "sink_q": (0, (va + 63) // 64),
            "dense_blocks": frozenset(),
            "shift_va": va,
            "shift_vb": s,
            "shift_rel_fwd": rel_fwd,
            "shift_rel_inv": rel_inv,
            "layer_schedule": "uniform",
            "num_blocks": 50,
            "layer_schedule_active": False,
            "streaming": True,
            "stream_stats": cache,
            "stream_chunk_tokens": 512,
            "_a2_pass_counter": passes,
        }
        q_blk.forward = types.MethodType(
            cs._make_chunked_block_forward(
                head_chunks=2, out_proj_mode="streaming", token_chunk=512,
                enable_ext_accel=True, enable_quant_fast_path=True,
            ),
            q_blk,
        )
        with torch.inference_mode():
            out_a2 = q_blk(
                x0.clone(), t_emb, segs, rope,
                transformer_options={"_chunked_sage_sol_ctx": sol_ctx, "block_index": 1, "sigmas": torch.tensor([0.5])},
            )
        assert passes["passes"] == 4, f"W4A8+A2 expected 2 groups x 2 passes = 4, got {passes['passes']}"
        c_a2 = _cos(out_a2, out_stock_q)
        print(f"  [Track B] hybrid W4A8+W4A4 + A2 streaming (Morton phase 1): cos={c_a2:.6f} passes={passes['passes']}")
        assert c_a2 >= 0.995, f"W4A8+A2 streaming diverged: cos={c_a2:.6f}"

    del ref_blk, q_blk, x0
    torch.cuda.empty_cache()


def test_auto_sigmas_by_duration_and_mode():
    """Verify `nodes.compute_auto_sigmas` scales smoothly by seconds, MP, and mode."""
    nodes_mod = _load_mod("nodes.py", "nodes")
    p1_10, p2_10, m10 = nodes_mod.compute_auto_sigmas(10.0, 1.98, "4+3_standard")
    assert len(p1_10) == 5 and len(p2_10) == 4
    assert m10["pass1_steps"] == 4 and m10["pass2_steps"] == 3 and m10["pass1_shift"] == 12.0
    assert m10["pass2_list"] == [0.85, 0.54, 0.2, 0.0], f"unexpected 10s 1080p sigmas: {m10['pass2_list']}"

    _, _, m10_vsr = nodes_mod.compute_auto_sigmas(10.0, 1.00, "4+3_standard")
    assert m10_vsr["pass2_list"] == [0.8, 0.48, 0.18, 0.0], f"unexpected 10s 1MP sigmas: {m10_vsr['pass2_list']}"

    _, _, m5 = nodes_mod.compute_auto_sigmas(5.0, 1.98, "4+3_standard")
    _, _, m15 = nodes_mod.compute_auto_sigmas(15.0, 1.98, "4+3_standard")
    assert m5["pass1_shift"] < m10["pass1_shift"] < m15["pass1_shift"]
    assert m5["pass2_list"][0] < m10["pass2_list"][0] < m15["pass2_list"][0]

    p1_c, p2_c, mc = nodes_mod.compute_auto_sigmas(10.0, 1.98, "6+3_combat")
    assert len(p1_c) == 7 and len(p2_c) == 4 and mc["pass1_steps"] == 6

    _, p2_t, mt = nodes_mod.compute_auto_sigmas(10.0, 1.98, "4+2_turbo")
    assert len(p2_t) == 3 and mt["pass2_steps"] == 2

    _, p2_d, md = nodes_mod.compute_auto_sigmas(10.0, 1.98, "4+4_detail")
    assert len(p2_d) == 5 and md["pass2_steps"] == 4


if __name__ == "__main__":
    t0 = time.time()
    for fn in (
        test_step_schedule_off_is_inert,
        test_step_schedule_presets,
        test_step_schedule_custom_rules_and_build_sol_context,
        test_converter_preset_decisions,
        test_auto_sigmas_by_duration_and_mode,
        test_w4a8_and_w4a4_chunked_ditblock_cuda,
    ):
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"\nALL TRACK B + STEP-SCHEDULE TESTS PASSED in {time.time() - t0:.1f}s")
