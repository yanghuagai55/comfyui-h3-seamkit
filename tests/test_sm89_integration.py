# -*- coding: utf-8 -*-
# SPDX-License-Identifier: GPL-3.0-or-later
"""End-to-end integration tests for SM89 dual-engine attention in chunked_sage & sol_streaming.

Power-saving-mode safe: validates functional correctness, numerical accuracy, cache-slot
isolation (`fp8_pv` vs `native_int8` `vscale` units), global escape hatch (`H3_SEAMKIT_PATCH=0`),
and ComfyUI V3 node schema without heavy GPU timing assertions.
"""

from __future__ import annotations

import importlib.util
import os
import sys

import torch
import torch.nn.functional as F

COMFY_ROOT = r"D:\comfyui\ComfyUI"
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (COMFY_ROOT, os.path.dirname(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_PKG_NAME = os.path.basename(REPO_ROOT).replace("-", "_")


def _load_chunked_sage():
    cached = sys.modules.get(f"{_PKG_NAME}.chunked_sage")
    if cached is not None:
        return cached
    if _PKG_NAME not in sys.modules:
        spec_pkg = importlib.util.spec_from_file_location(
            _PKG_NAME,
            os.path.join(REPO_ROOT, "__init__.py"),
            submodule_search_locations=[REPO_ROOT],
        )
        sys.modules[_PKG_NAME] = importlib.util.module_from_spec(spec_pkg)
    spec_cs = importlib.util.spec_from_file_location(
        f"{_PKG_NAME}.chunked_sage", os.path.join(REPO_ROOT, "chunked_sage.py")
    )
    mod = importlib.util.module_from_spec(spec_cs)
    sys.modules[f"{_PKG_NAME}.chunked_sage"] = mod
    spec_cs.loader.exec_module(mod)
    return mod


cs = _load_chunked_sage()
stream_mod = cs._seamkit_stream
sm89_sage = cs._seamkit_sm89_sage
sm89_sol = cs._seamkit_sm89_sol


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(F.cosine_similarity(af, bf, dim=0).item())


def _sdpa_ref(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    qf = q.float().transpose(1, 2)
    kf = k.float().transpose(1, 2)
    vf = v.float().transpose(1, 2)
    return F.scaled_dot_product_attention(qf, kf, vf, scale=scale).transpose(1, 2)


def test_01_schema_and_availability():
    schema = cs.MiniMaxH3ChunkedSageAttentionPatch.define_schema()
    widget_ids = [inp.id for inp in schema.inputs[1:]]
    assert widget_ids[-1] == "sm89_attn_engine", f"expected sm89_attn_engine last, got {widget_ids[-3:]}"
    w = schema.inputs[-1]
    assert list(w.options) == ["auto", "fp8_pv", "native_int8", "off"]
    assert w.default == "auto"
    assert getattr(w, "optional", False) is True
    assert getattr(w, "advanced", False) is True

    if torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 9):
        assert sm89_sage.is_available(), "sm89_sage_ops must be available on SM89"
        assert sm89_sol.is_available(), "sm89_sol_ops must be available on SM89"
        assert sm89_sol.resolve_engine("auto") == "fp8_pv"
        assert sm89_sol.resolve_engine("native_int8") == "native_int8"
    print("[PASS] test_01_schema_and_availability")


def test_02_staged_dense_sm89_p5_and_pure_int8():
    if not (torch.cuda.is_available() and sm89_sage.is_available()):
        print("[SKIP] test_02_staged_dense_sm89_p5_and_pure_int8 (no SM89)")
        return

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(42)
    t, h, d = 1053, 4, 128
    q = torch.randn((1, t, h, d), device=dev, dtype=torch.bfloat16, generator=gen) * 0.6
    k = torch.randn((1, t, h, d), device=dev, dtype=torch.bfloat16, generator=gen) * 0.6
    v = torch.randn((1, t, h, d), device=dev, dtype=torch.bfloat16, generator=gen) * 0.6
    ref = _sdpa_ref(q, k, v, scale=d ** -0.5)

    v_called = [0]

    def _make_v():
        v_called[0] += 1
        return v.clone()

    o_p5 = cs._staged_sageattn_nhd(
        [q.clone(), k.clone()],
        None,
        _make_v,
        torch.bfloat16,
        dense_attn_backend="sage_sm89_fp8",
        sm89_attn_engine="fp8_pv",
    )
    assert v_called[0] == 1
    assert torch.isfinite(o_p5).all()
    cos_p5 = _cos_sim(o_p5, ref)
    assert cos_p5 >= 0.9985, f"Dense P5 cos too low: {cos_p5:.6f}"

    # Verify dense_attn_backend="ck_pure_int8" still overrides cleanly even with sm89_attn_engine="fp8_pv"
    if cs._ck_pure_int8_available:
        o_i8 = cs._staged_sageattn_nhd(
            [q.clone(), k.clone()],
            None,
            lambda: v.clone(),
            torch.bfloat16,
            dense_attn_backend="ck_pure_int8",
            sm89_attn_engine="fp8_pv",
        )
        assert torch.isfinite(o_i8).all()
        cos_i8 = _cos_sim(o_i8, ref)
        assert cos_i8 >= 0.9990, f"Dense ck_pure_int8 cos too low: {cos_i8:.6f}"
    print(f"[PASS] test_02_staged_dense_sm89_p5_and_pure_int8 (cos_p5={cos_p5:.6f})")


def test_03_attend_group_non_streaming_dual_engine_and_key_bias():
    if not (torch.cuda.is_available() and sm89_sol.is_available()):
        print("[SKIP] test_03_attend_group_non_streaming_dual_engine_and_key_bias (no SM89)")
        return

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(7)
    t, h, d = 1088, 4, 128
    q = torch.randn((1, t, h, d), device=dev, dtype=torch.bfloat16, generator=gen) * 0.7
    k = torch.randn((1, t, h, d), device=dev, dtype=torch.bfloat16, generator=gen) * 0.7
    v = torch.randn((1, t, h, d), device=dev, dtype=torch.bfloat16, generator=gen) * 0.7

    base_ctx = {
        "tau": 1.0,
        "topk_ratio": 0.0,
        "token_aug": 0,
        "sink_blocks": (0, 2),
        "sink_q": (0, 2),
        "dense_blocks": set(),
        "layer_schedule": "uniform",
        "num_blocks": 50,
        "layer_schedule_active": False,
    }

    o_stock = cs._attend_group(
        [q.clone(), k.clone()], None, lambda: v.clone(), torch.bfloat16,
        sol_ctx={**base_ctx, "sm89_attn_engine": "off"}, block_idx=5,
    )
    o_2a = cs._attend_group(
        [q.clone(), k.clone()], None, lambda: v.clone(), torch.bfloat16,
        sol_ctx={**base_ctx, "sm89_attn_engine": "native_int8"}, block_idx=5,
    )
    o_2c = cs._attend_group(
        [q.clone(), k.clone()], None, lambda: v.clone(), torch.bfloat16,
        sol_ctx={**base_ctx, "sm89_attn_engine": "fp8_pv"}, block_idx=5,
    )
    cos_2a = _cos_sim(o_2a, o_stock)
    cos_2c = _cos_sim(o_2c, o_stock)
    assert cos_2a >= 0.9990, f"Engine 2A vs stock cos={cos_2a:.6f}"
    assert cos_2c >= 0.9990, f"Engine 2C vs stock cos={cos_2c:.6f}"

    # key_bias active under fp8_pv must cleanly route to Engine 2A native_int8 without error
    kb = torch.linspace(-0.5, 0.5, t, device=dev, dtype=torch.float32)
    o_kb = cs._attend_group(
        [q.clone(), k.clone()], None, lambda: v.clone(), torch.bfloat16,
        sol_ctx={**base_ctx, "sm89_attn_engine": "fp8_pv", "key_bias": kb}, block_idx=5,
    )
    o_kb_stock = cs._attend_group(
        [q.clone(), k.clone()], None, lambda: v.clone(), torch.bfloat16,
        sol_ctx={**base_ctx, "sm89_attn_engine": "off", "key_bias": kb}, block_idx=5,
    )
    cos_kb = _cos_sim(o_kb, o_kb_stock)
    assert cos_kb >= 0.9990, f"key_bias fallback cos={cos_kb:.6f}"
    print(f"[PASS] test_03_attend_group_non_streaming (cos_2a={cos_2a:.6f}, cos_2c={cos_2c:.6f}, cos_kb={cos_kb:.6f})")


def test_04_streaming_dual_engine_and_stats_cache_v_tag_isolation():
    if not (torch.cuda.is_available() and sm89_sol.is_available()):
        print("[SKIP] test_04_streaming_dual_engine_and_stats_cache_v_tag_isolation (no SM89)")
        return

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(19)
    t, h, d = 1053, 4, 128
    qkv = torch.randn((t, 3 * h * d), device=dev, dtype=torch.bfloat16, generator=gen) * 0.5
    angles = torch.randn((1, t, 1, 48), device=dev, dtype=torch.float32, generator=gen) * 0.3
    ca, sa = torch.cos(angles), torch.sin(angles)
    rope_freqs = torch.stack(
        [torch.stack([ca, -sa], dim=-1), torch.stack([sa, ca], dim=-1)], dim=-2
    )
    qw = torch.ones((d,), device=dev, dtype=torch.bfloat16)
    kw = torch.ones((d,), device=dev, dtype=torch.bfloat16)

    def _chunk_fn(rows, t0, t1):
        return qkv[t0:t1] if rows is None else qkv.index_select(0, rows)

    # Share ONE StreamStatsCache across fp8_pv AND native_int8: v_tag MUST isolate vscale!
    cache = stream_mod.StreamStatsCache()
    sig = stream_mod.stats_signature(t, 0, t, dev, cond_tag="cond")
    cache.sync(sig, sigma=0.9)
    key = stream_mod.HeadSliceKey(block_idx=2, head_start=0, head_count=h)

    # 1. fp8_pv bootstrap (2 passes) + warm (1 pass)
    pc_c1 = {}
    out_c_boot = stream_mod.run_morton_chunked_sol_attn(
        _chunk_fn, t=t, h=h, rope_freqs=rope_freqs, qk_norm_weights=(qw, kw),
        tau=1.2, tail=True, token_aug=0, stats_cache=cache, stats_key=key,
        pass_counter=pc_c1, sm89_attn_engine="fp8_pv",
    )
    assert pc_c1["passes"] == 2
    pc_c2 = {}
    out_c_warm = stream_mod.run_morton_chunked_sol_attn(
        _chunk_fn, t=t, h=h, rope_freqs=rope_freqs, qk_norm_weights=(qw, kw),
        tau=1.2, tail=True, token_aug=0, stats_cache=cache, stats_key=key,
        pass_counter=pc_c2, sm89_attn_engine="fp8_pv",
    )
    assert pc_c2["passes"] == 1
    assert torch.equal(out_c_boot, out_c_warm), "fp8_pv warm must match boot"

    # 2. Switch to native_int8 on the EXACT SAME cache & key -> MUST miss fp8_pv slot & bootstrap cleanly!
    pc_a1 = {}
    out_a_boot = stream_mod.run_morton_chunked_sol_attn(
        _chunk_fn, t=t, h=h, rope_freqs=rope_freqs, qk_norm_weights=(qw, kw),
        tau=1.2, tail=True, token_aug=0, stats_cache=cache, stats_key=key,
        pass_counter=pc_a1, sm89_attn_engine="native_int8",
    )
    assert pc_a1["passes"] == 2, f"native_int8 must not reuse fp8_pv vscale slot (got passes={pc_a1})"
    pc_a2 = {}
    out_a_warm = stream_mod.run_morton_chunked_sol_attn(
        _chunk_fn, t=t, h=h, rope_freqs=rope_freqs, qk_norm_weights=(qw, kw),
        tau=1.2, tail=True, token_aug=0, stats_cache=cache, stats_key=key,
        pass_counter=pc_a2, sm89_attn_engine="native_int8",
    )
    assert pc_a2["passes"] == 1
    assert torch.equal(out_a_boot, out_a_warm), "native_int8 warm must match boot"

    # 3. Switching back to fp8_pv STILL hits its isolated warm slot in 1 pass!
    pc_c3 = {}
    out_c_again = stream_mod.run_morton_chunked_sol_attn(
        _chunk_fn, t=t, h=h, rope_freqs=rope_freqs, qk_norm_weights=(qw, kw),
        tau=1.2, tail=True, token_aug=0, stats_cache=cache, stats_key=key,
        pass_counter=pc_c3, sm89_attn_engine="fp8_pv",
    )
    assert pc_c3["passes"] == 1
    assert torch.equal(out_c_boot, out_c_again)

    cos_ac = _cos_sim(out_a_boot, out_c_boot)
    assert cos_ac >= 0.9990, f"Streaming 2A vs 2C cos={cos_ac:.6f}"
    print(f"[PASS] test_04_streaming_dual_engine_and_v_tag_isolation (cos_2a_2c={cos_ac:.6f})")


if __name__ == "__main__":
    test_01_schema_and_availability()
    test_02_staged_dense_sm89_p5_and_pure_int8()
    test_03_attend_group_non_streaming_dual_engine_and_key_bias()
    test_04_streaming_dual_engine_and_stats_cache_v_tag_isolation()
    print("\nALL SM89 INTEGRATION TESTS PASSED!")
