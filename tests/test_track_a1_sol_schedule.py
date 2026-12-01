# -*- coding: utf-8 -*-
# SPDX-License-Identifier: GPL-3.0-or-later
"""Track A1 acceptance: U-shaped per-layer `(tau, token_aug)` Sol-Attn schedule.

Roadmap reference: docs/V3_EXTREME_8GB_EXPLORATION_ROADMAP.md §2 "Track A1".

Part 1 (CPU, < 1 s) — the schedule contract:
  * every returned `token_aug` is on the legal `{0, 64, 128, 192, 256}` grid;
  * `tau_mid > tau_edge`, `aug_mid == 0`, band boundaries == the 50-layer table;
  * `uniform` is a strict identity (this is what keeps `profile=off` bit-identical);
  * garbage inputs degrade to the base pair instead of raising;
  * `_build_sol_context` / `_resolve_sol_layer_params` wiring inside chunked_sage.py.

Part 2 (CUDA, ~5 s) — the real kernel:
  * `sol_attn(T=65,536, h=14)` at `tau=1.60, aug=0` vs `tau=1.30, aug=64`:
    cos >= 0.992 and `ms_mid <= 0.78 * ms_base`;
  * `sol_attn_plan(token_aug=0)["total"] < sol_attn_plan(token_aug=64)["total"]`;
  * `uniform` schedule produces bit-identical tensors to the legacy context dict.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import time

import torch

# This repo's ComfyUI env ships without pytest; keep the suite runnable either way.
try:
    import pytest
except ImportError:  # pragma: no cover - standalone runner

    class _SkipTest(Exception):
        pass

    class _Approx:
        def __init__(self, value, rel=1e-6, abs=1e-12):
            self.value, self.rel, self.abs = value, rel, abs

        def __eq__(self, other):
            return abs(other - self.value) <= max(self.abs, self.rel * abs(self.value))

        def __repr__(self):
            return f"approx({self.value!r})"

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

        @staticmethod
        def approx(value, rel=1e-6, abs=1e-12):
            return _Approx(value, rel, abs)

    pytest = _PytestStub()

COMFY_ROOT = r"D:\comfyui\ComfyUI"
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (COMFY_ROOT, os.path.dirname(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_PKG_NAME = os.path.basename(REPO_ROOT).replace("-", "_")


def _load_chunked_sage():
    """Import `chunked_sage` exactly the way ComfyUI's package loader does.

    Reuses an already-imported module when the legacy suite ran first in the same
    pytest process (avoids executing the 3.5k-line module twice).
    """
    cached = sys.modules.get(f"{_PKG_NAME}.chunked_sage")
    if cached is not None:
        return cached

    if _PKG_NAME not in sys.modules:
        spec_pkg = importlib.util.spec_from_file_location(
            _PKG_NAME,
            os.path.join(REPO_ROOT, "__init__.py"),
            submodule_search_locations=[REPO_ROOT],
        )
        pkg = importlib.util.module_from_spec(spec_pkg)
        sys.modules[_PKG_NAME] = pkg

    spec_cs = importlib.util.spec_from_file_location(
        f"{_PKG_NAME}.chunked_sage", os.path.join(REPO_ROOT, "chunked_sage.py")
    )
    mod = importlib.util.module_from_spec(spec_cs)
    sys.modules[f"{_PKG_NAME}.chunked_sage"] = mod
    spec_cs.loader.exec_module(mod)
    return mod


cs = _load_chunked_sage()

# Bind the *same* module objects chunked_sage imported (avoids a second copy of the
# `seamkit_ext` state latch under a different module name).
seamkit_ext = sys.modules.get(f"{_PKG_NAME}.seamkit_ext")
sol_schedule = sys.modules.get(f"{_PKG_NAME}.seamkit_ext.sol_schedule")
if sol_schedule is None:  # flat-import fallback (non-package loader)
    if REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)
    import importlib

    sol_schedule = importlib.import_module("seamkit_ext.sol_schedule")
    seamkit_ext = importlib.import_module("seamkit_ext")

LEGAL_AUGS = frozenset({0, 64, 128, 192, 256})


# ---------------------------------------------------------------------------
# Part 1 — CPU contract
# ---------------------------------------------------------------------------

def test_align_token_aug_contract():
    cases = {
        0: 0, 1: 0, 63: 0, 64: 64, 65: 64, 127: 64, 128: 128,
        192: 192, 255: 192, 256: 256, 300: 256, -64: 0, None: 0, "64": 64,
    }
    for raw, want in cases.items():
        got = sol_schedule.align_token_aug(raw)
        assert got == want, f"align_token_aug({raw!r}) = {got}, want {want}"
        assert got in LEGAL_AUGS
    assert sol_schedule.align_token_aug(float("nan")) == 0
    assert sol_schedule.align_token_aug(float("inf")) == 0


def test_uniform_schedule_is_identity():
    for num_blocks in (50, 32, 7, 1):
        for base_tau, base_aug in ((1.3, 64), (0.9, 128), (1.65, 0), (2.4, 256), (1.1, 192)):
            for idx in range(num_blocks):
                tau, aug = sol_schedule.resolve_layer_sol_params(
                    idx, num_blocks, base_tau, base_aug, "uniform"
                )
                assert tau == pytest.approx(base_tau)
                assert aug == sol_schedule.align_token_aug(base_aug)
    # Unknown / empty schedule names must also fall through to base (probe-before-use).
    for bad in ("", None, "U_SHAPE_TURBO", 123):
        tau, aug = sol_schedule.resolve_layer_sol_params(5, 50, 1.3, 64, bad)
        assert tau == pytest.approx(1.3) and aug == 64


@pytest.mark.parametrize("schedule", ["u_shape_balanced", "u_shape_fast"])
def test_u_shape_contract_50_layers(schedule):
    num_blocks, base_tau, base_aug = 50, 1.3, 64
    table = [sol_schedule.resolve_layer_sol_params(i, num_blocks, base_tau, base_aug, schedule)
             for i in range(num_blocks)]

    for i, (tau, aug) in enumerate(table):
        assert tau > 0.0, f"layer {i}: non-positive tau {tau}"
        assert aug in LEGAL_AUGS, f"layer {i}: illegal token_aug {aug}"
        assert 0 <= aug <= 256
        assert tau >= sol_schedule.TAU_MIN - 1e-9

    taus = [t for t, _ in table]
    augs = [a for _, a in table]
    # Non-negative delta invariant: edge layers anchor at base_tau (never drop below tau0
    # and slow down Pass-1); interior layers monotonically raise tau to buy speed.
    assert all(t >= base_tau - 1e-9 for t in taus), f"edge layer dipped below base_tau: {taus}"
    assert max(taus[10:40]) > max(taus[:6]) + 0.1
    assert max(taus[10:40]) > max(taus[42:]) + 0.1
    # `aug_mid == 0` everywhere in the middle (this is the 276-553 MB workspace saving).
    assert all(a == 0 for a in augs[10:40]), augs[10:40]
    # Edge anchors keep the full base aug.
    assert all(a == sol_schedule.align_token_aug(base_aug) for a in augs[:6] + augs[42:])


def test_u_shape_band_boundaries_match_roadmap():
    """50-block H3 stack: head 0-5, transition 6-9 + 40-41, mid 10-39, tail 42-49."""
    bands = [sol_schedule.layer_band(i, 50) for i in range(50)]
    assert bands[0:6] == ["head"] * 6
    assert bands[6:10] == ["trans_a"] * 4
    assert bands[10:40] == ["mid"] * 30
    assert bands[40:42] == ["trans_b"] * 2
    assert bands[42:50] == ["tail"] * 8

    # Non-negative deltas: edges stay at baseline (0.00), interior ramps upward.
    for schedule, head_d, trans_d, mid_d in (
        ("u_shape_balanced", 0.00, +0.10, +0.25),
        ("u_shape_fast", 0.00, +0.20, +0.40),
    ):
        for idx, d_tau in ((0, head_d), (6, trans_d), (10, mid_d), (41, trans_d), (49, head_d)):
            tau, _ = sol_schedule.resolve_layer_sol_params(idx, 50, 1.3, 64, schedule)
            assert tau == pytest.approx(1.3 + d_tau), f"{schedule} layer {idx}"


def test_u_shape_token_aug_never_hits_illegal_32():
    """`min(32, a0)` from the roadmap must floor onto the 64 grid, never emit 32."""
    for base_aug in (0, 64, 128, 192, 256):
        for schedule in ("u_shape_balanced", "u_shape_fast"):
            for idx in (6, 9, 40, 41):
                _, aug = sol_schedule.resolve_layer_sol_params(idx, 50, 1.3, base_aug, schedule)
                assert aug in LEGAL_AUGS and aug != 32


def test_garbage_inputs_degrade_safely():
    assert sol_schedule.resolve_layer_sol_params(1, 0, 1.3, 64, "u_shape_fast") == (1.3, 64)
    assert sol_schedule.resolve_layer_sol_params(1, 50, 1.3, 64, "u_shape_fast")[1] in LEGAL_AUGS
    # total functions: no exception, always legal output
    for args in ((None, None, None, None), ("x", "y", "z", "w"), (-3, 50, 1.3, 64)):
        tau, aug = sol_schedule.resolve_layer_sol_params(*args, "u_shape_balanced")
        assert aug in LEGAL_AUGS


def test_max_layer_token_aug_never_exceeds_base():
    for base in (0, 64, 128, 192, 256):
        for schedule in sol_schedule.VALID_SOL_SCHEDULES:
            got = sol_schedule.max_layer_token_aug(50, base, schedule)
            assert got == sol_schedule.align_token_aug(base), f"{schedule} base={base}"
    # The VRAM planner must therefore never over-estimate versus stock sol_attn_plan.
    assert sol_schedule.max_layer_token_aug(50, 64, "u_shape_balanced") == 64


def test_describe_schedule_covers_all_layers():
    rows = sol_schedule.describe_schedule(50, 1.3, 64, "u_shape_balanced")
    assert sum(r["layers"] for r in rows) == 50
    assert rows[0]["start"] == 0 and rows[-1]["end"] == 50


def test_sol_ctx_wiring_in_chunked_sage():
    """`_build_sol_context` must carry the schedule into every `_attend_group` call."""
    if not cs._sol_attn_available:
        pytest.skip("comfy_kitchen.sol_attn unavailable on this machine")

    from comfy.ldm.minimax.model import PackedLayout

    layout = PackedLayout(text_len=64, latent_t=4, latent_h=8, latent_w=8, audio_t=16)
    base_cfg = {
        "attention_mode": "sol_attn_sparse",
        "sol_tau": 1.3,
        "sol_token_aug": 64,
        "sol_topk_ratio": 0.0,
        "sol_sink_mode": "exact_kv_and_rows",
        "sol_min_tokens": 0,
        "sol_dense_blocks_set": frozenset(),
        "sol_max_sigma": 1.0,
        "sol_min_sigma": 0.0,
    }

    # Legacy cfg (no schedule keys at all) -> uniform, exactly like before Track A1.
    legacy_ctx, _ = cs._build_sol_context(layout, layout.seq_len, base_cfg, {})
    assert legacy_ctx["layer_schedule"] == "uniform"
    assert legacy_ctx["num_blocks"] == 0
    for idx in (0, 7, 25, 49):
        assert cs._resolve_sol_layer_params(legacy_ctx, idx) == (1.3, 64)

    ctx, _ = cs._build_sol_context(
        layout,
        layout.seq_len,
        dict(base_cfg, sol_layer_schedule="u_shape_balanced", num_blocks=50),
        {},
    )
    assert ctx["layer_schedule"] == "u_shape_balanced" and ctx["num_blocks"] == 50
    assert ctx["layer_schedule_active"] is True
    assert cs._resolve_sol_layer_params(ctx, 0) == (1.3, 64)
    assert cs._resolve_sol_layer_params(ctx, 7) == (1.4, 0)
    assert cs._resolve_sol_layer_params(ctx, 25) == (1.55, 0)
    assert cs._resolve_sol_layer_params(ctx, 45) == (1.3, 64)
    # Unknown block index (KJ LowVRAM path may omit `block_index`) must not crash.
    assert cs._resolve_sol_layer_params(ctx, None) == (1.3, 64)
    # VRAM planner input stays at the stock worst case.
    assert cs._sol_ctx_max_aug(ctx) == 64
    assert cs._sol_ctx_max_aug(None) == 64

    # Tight-Sol low-sigma refinement must ignore the U shape (max precision there).
    tight_ctx, _ = cs._build_sol_context(
        layout,
        layout.seq_len,
        dict(base_cfg, sol_layer_schedule="u_shape_fast", num_blocks=50, sol_min_sigma=0.5,
             sol_low_sigma_tau=0.90),
        {"sigmas": torch.tensor([0.10])},
    )
    assert tight_ctx is not None and tight_ctx["layer_schedule_active"] is False
    assert cs._resolve_sol_layer_params(tight_ctx, 25) == (0.90, 128)


def test_master_env_gate(monkeypatch=None):
    """`H3_SEAMKIT_PATCH=0` is the highest-priority kill switch. Runs under pytest or standalone."""
    PROFILE_RANK = seamkit_ext.PROFILE_RANK
    master_enabled = seamkit_ext.master_enabled
    resolve_profile = seamkit_ext.resolve_profile
    env_key = seamkit_ext.MASTER_ENV
    saved = os.environ.get(env_key)

    def set_env(value: str) -> None:
        if monkeypatch is not None:
            monkeypatch.setenv(env_key, value)
        else:
            os.environ[env_key] = value

    def clear_env() -> None:
        if monkeypatch is not None:
            monkeypatch.delenv(env_key, raising=False)
        else:
            os.environ.pop(env_key, None)

    try:
        clear_env()
        assert master_enabled() is True
        assert resolve_profile("extreme") == "extreme"

        set_env("0")
        assert master_enabled() is False
        assert resolve_profile("extreme") == "off"
        assert resolve_profile("safe") == "off"

        set_env("1")
        assert resolve_profile("fast") == "fast"
        assert resolve_profile("EXTREME") == "extreme"
        assert resolve_profile("nonsense") == "off"
        assert set(PROFILE_RANK) == {"off", "safe", "fast", "extreme"}
    finally:
        if saved is None:
            os.environ.pop(env_key, None)
        else:
            os.environ[env_key] = saved


# ---------------------------------------------------------------------------
# Part 2 — CUDA kernel: latency + precision at the roadmap's 10s shape
# ---------------------------------------------------------------------------

def _make_lowrank_qkv(t: int, h: int, dim: int, seed: int, logit_scale: float = 2.0):
    """Random low-rank spatio-temporal correlated `q, k, v` (roadmap wording)."""
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(seed)
    rank = 96
    out = []
    for _ in range(3):
        basis = torch.randn(rank, h * dim, device=dev, generator=gen) * 0.5
        mix = torch.randn(t, rank, device=dev, generator=gen)
        mix = torch.cumsum(mix, 0)                      # slow temporal drift
        mix = mix - mix.mean(0, keepdim=True)
        mix = mix / mix.std().clamp_min(1e-6) + 0.6 * torch.randn(
            t, rank, device=dev, generator=gen
        )                                               # + fast local detail
        out.append((mix @ basis).view(1, t, h, dim))
    q, k, v = out
    qn = q.float().norm(dim=-1, keepdim=True).mean()
    kn = k.float().norm(dim=-1, keepdim=True).mean()
    gain = (logit_scale * (dim ** 0.5)) / (qn * kn).clamp_min(1e-6)
    q = (q.float() * gain.sqrt()).bfloat16().contiguous()
    k = (k.float() * gain.sqrt()).bfloat16().contiguous()
    v = v.bfloat16().contiguous()
    return q, k, v


def _time_cuda(fn, warmup: int = 3, reps: int = 10) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / reps


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_sol_attn_plan_aug0_is_smaller_than_aug64():
    if not cs._sol_attn_available:
        pytest.skip("comfy_kitchen.sol_attn unavailable")
    core = cs._ck_cuda._C if cs._ck_cuda is not None else None
    if core is None or not hasattr(core, "sol_attn_plan"):
        pytest.skip("sol_attn_plan unavailable")
    plan0 = int(core.sol_attn_plan(1, 65536, 14, token_aug=0)["total"])
    plan64 = int(core.sol_attn_plan(1, 65536, 14, token_aug=64)["total"])
    assert plan0 < plan64, f"expected aug=0 to shrink workspace: {plan0} vs {plan64}"
    # The saved bytes are the `vRow/tokIdx/tokHist/tokPartO` group (~135 MiB at 10s/14 heads).
    assert plan64 - plan0 >= 64 * 1024 ** 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_mid_layer_sol_attn_latency_and_precision():
    """Roadmap §2 Track A1-3: T=65,536, h=14, BF16, 4060."""
    if not cs._sol_attn_available:
        pytest.skip("comfy_kitchen.sol_attn unavailable")

    t, h, dim = 65536, 14, 128
    q, k, v = _make_lowrank_qkv(t, h, dim, seed=20261129)

    ms_base = _time_cuda(lambda: cs._ck.sol_attn(q, k, v, tau=1.30, tail=True, token_aug=64))
    ms_mid = _time_cuda(lambda: cs._ck.sol_attn(q, k, v, tau=1.60, tail=True, token_aug=0))

    o_base = cs._ck.sol_attn(q, k, v, tau=1.30, tail=True, token_aug=64)
    o_mid = cs._ck.sol_attn(q, k, v, tau=1.60, tail=True, token_aug=0)

    cos = torch.nn.functional.cosine_similarity(
        o_base.float().flatten(), o_mid.float().flatten(), dim=0
    ).item()
    rel = ((o_mid.float() - o_base.float()).norm() / o_base.float().norm()).item()
    del o_base, o_mid
    torch.cuda.empty_cache()

    print(
        f"\n[Track A1] T={t} h={h}: base(tau=1.30,aug=64)={ms_base:.1f} ms  "
        f"mid(tau=1.60,aug=0)={ms_mid:.1f} ms  speedup={ms_base / ms_mid:.2f}x  "
        f"cos={cos:.6f} rel_l2={rel:.4f}"
    )
    assert cos >= 0.992, f"mid-layer config too lossy: cos={cos:.6f} < 0.992"
    assert ms_mid <= 0.78 * ms_base, (
        f"mid-layer config not fast enough: {ms_mid:.1f} ms vs 0.78 x {ms_base:.1f} ms"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_uniform_schedule_is_bit_identical_to_legacy_ctx():
    """`profile=off` (and `safe` + `uniform`) must reproduce the pre-A1 tensors exactly."""
    if not cs._sol_attn_available:
        pytest.skip("comfy_kitchen.sol_attn unavailable")

    t, h, dim = 8192, 4, 128
    q, k, v = _make_lowrank_qkv(t, h, dim, seed=7)
    dtype = torch.bfloat16

    legacy_ctx = {
        "tau": 1.3,
        "topk_ratio": 0.0,
        "token_aug": 64,
        "sink_blocks": [0, 0],
        "sink_q": [0, 0],
        "dense_blocks": frozenset(),
    }
    uniform_ctx = dict(
        legacy_ctx, layer_schedule="uniform", num_blocks=50, layer_schedule_active=True
    )

    def _run(ctx):
        return cs._attend_group(
            q.clone(), k.clone(), lambda: v.clone(), dtype, ctx, 25
        )

    o_legacy = _run(legacy_ctx)
    o_uniform = _run(uniform_ctx)
    assert torch.equal(o_legacy, o_uniform), (
        f"uniform schedule diverged from legacy path: "
        f"max_abs={(o_legacy.float() - o_uniform.float()).abs().max().item()}"
    )
    del o_legacy, o_uniform, q, k, v
    torch.cuda.empty_cache()


if __name__ == "__main__":
    t0 = time.time()

    def _run(fn, *args):
        label = fn.__name__ + (f"{args}" if args else "")
        try:
            fn(*args)
        except _SkipTest as exc:
            print(f"[SKIP] {label}: {exc}")
            return
        print(f"[PASS] {label}")

    def _run_cuda(fn):
        if not torch.cuda.is_available():
            print(f"[SKIP] {fn.__name__}: needs CUDA")
            return
        _run(fn)

    _run(test_align_token_aug_contract)
    _run(test_uniform_schedule_is_identity)
    _run(test_u_shape_contract_50_layers, "u_shape_balanced")
    _run(test_u_shape_contract_50_layers, "u_shape_fast")
    _run(test_u_shape_band_boundaries_match_roadmap)
    _run(test_u_shape_token_aug_never_hits_illegal_32)
    _run(test_garbage_inputs_degrade_safely)
    _run(test_max_layer_token_aug_never_exceeds_base)
    _run(test_describe_schedule_covers_all_layers)
    _run(test_sol_ctx_wiring_in_chunked_sage)
    _run(test_master_env_gate)
    _run_cuda(test_sol_attn_plan_aug0_is_smaller_than_aug64)
    _run_cuda(test_mid_layer_sol_attn_latency_and_precision)
    _run_cuda(test_uniform_schedule_is_bit_identical_to_legacy_ctx)
    print(f"\nALL TRACK A1 TESTS PASSED in {time.time() - t0:.1f}s")
