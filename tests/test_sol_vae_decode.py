# -*- coding: utf-8 -*-
# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression tests for `sol_vae_decode.py` (Bug 3: 8GB Sol-H3-VAE auto-chunk + DiT eviction)."""

from __future__ import annotations

import importlib.util
import os
import sys
import types

import torch

COMFY_ROOT = r"D:\comfyui\ComfyUI"
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (COMFY_ROOT, os.path.dirname(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_PKG_NAME = os.path.basename(REPO_ROOT).replace("-", "_")


def _load_sol_vae():
    cached = sys.modules.get(f"{_PKG_NAME}.sol_vae_decode")
    if cached is not None:
        return cached
    if _PKG_NAME not in sys.modules:
        spec_pkg = importlib.util.spec_from_file_location(
            _PKG_NAME,
            os.path.join(REPO_ROOT, "__init__.py"),
            submodule_search_locations=[REPO_ROOT],
        )
        sys.modules[_PKG_NAME] = importlib.util.module_from_spec(spec_pkg)
    spec = importlib.util.spec_from_file_location(
        f"{_PKG_NAME}.sol_vae_decode", os.path.join(REPO_ROOT, "sol_vae_decode.py")
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f"{_PKG_NAME}.sol_vae_decode"] = mod
    spec.loader.exec_module(mod)
    return mod


sv = _load_sol_vae()


class _FakeSolVAE:
    def __init__(self):
        self.first_stage_model = types.SimpleNamespace(
            noncausal=True,
            decoder=types.SimpleNamespace(dim=2048, ring=2, num_global=5, block=5),
        )
        self.vae_dtype = torch.float16
        self.device = torch.device("cpu")
        self.patcher = object()
        self.calls: list[tuple[int, ...]] = []

    def memory_used_decode(self, shape, dtype):
        d_bytes = 4 if dtype == torch.float32 else 2
        return sv.estimate_sol_vae_decode_bytes(shape[2], shape[3], shape[4], dtype_bytes=d_bytes)

    def decode(self, z):
        self.calls.append(tuple(z.shape))
        f = sv.sol_frames_for_latents(int(z.shape[2]))
        # Deterministic ramp so we verify frame counts + overlap blending
        val = float(z.mean().item())
        return torch.full((f, 4, 4, 3), val, dtype=torch.float32)


def test_estimate_matches_comfy_noncausal_726gib():
    """10s 1080p (T_lat=72, 68x120) FP16 estimate must match ComfyUI's 7.26 GiB."""
    gib = 1024 ** 3
    est_72 = sv.estimate_sol_vae_decode_bytes(72, 68, 120) / gib
    est_35 = sv.estimate_sol_vae_decode_bytes(35, 68, 120) / gib
    assert 7.20 <= est_72 <= 7.32, f"expected ~7.26 GiB for T=72, got {est_72:.3f}"
    assert 5.90 <= est_35 <= 6.05, f"expected ~5.99 GiB for T=35, got {est_35:.3f}"


def test_8gb_auto_chunks_10s_1080p_even_with_legacy_630k_widget():
    """Even when a saved workflow passes legacy max_sol_tokens=630_000, 8GB GPU MUST chunk T=72."""
    vae = _FakeSolVAE()
    z = torch.ones((1, 24, 72, 68, 120), dtype=torch.float16)
    budget_8gb = int(8 * (1024 ** 3) * sv._SOL_VAE_VRAM_BUDGET_RATIO)  # 6.08 GiB

    soft_calls = []
    out = sv.decode_video_sol_safe(
        vae,
        z,
        max_sol_tokens=630_000,   # legacy workflow widget value
        max_chunk_latents=0,
        overlap_blocks=3,
        soft_empty_cache_fn=lambda: soft_calls.append(1),
        vram_budget_bytes=budget_8gb,
    )
    assert len(vae.calls) == 3, f"expected 3 balanced chunks on 8GB, got {vae.calls}"
    assert [c[2] for c in vae.calls] == [35, 35, 32], f"unexpected chunk latents: {vae.calls}"
    assert out.shape[0] == sv.sol_frames_for_latents(72) == 243
    assert len(soft_calls) == 3


def test_8gb_keeps_544p_720p_5s1080p_single_shot():
    """Low-res / short clips fit well under 6.08 GiB and must stay single-shot (0 overhead)."""
    budget_8gb = int(8 * (1024 ** 3) * sv._SOL_VAE_VRAM_BUDGET_RATIO)
    for label, shape in (
        ("10s 544p", (1, 24, 72, 34, 60)),
        ("10s 720p", (1, 24, 72, 45, 80)),
        ("5s 1080p", (1, 24, 37, 68, 120)),
    ):
        vae = _FakeSolVAE()
        out = sv.decode_video_sol_safe(
            vae,
            torch.zeros(shape, dtype=torch.float16),
            max_sol_tokens=sv.DEFAULT_MAX_SOL_TOKENS,
            max_chunk_latents=0,
            vram_budget_bytes=budget_8gb,
        )
        assert len(vae.calls) == 1, f"{label} unexpectedly chunked on 8GB: {vae.calls}"
        assert out.shape[0] == sv.sol_frames_for_latents(shape[2])


def test_12gb_keeps_10s_1080p_single_shot_when_token_cap_allows():
    """12GB+ GPUs have 9.12 GiB > 7.26 GiB budget and stay single-shot if max_sol_tokens >= 600k."""
    vae = _FakeSolVAE()
    budget_12gb = int(12 * (1024 ** 3) * sv._SOL_VAE_VRAM_BUDGET_RATIO)
    out = sv.decode_video_sol_safe(
        vae,
        torch.zeros((1, 24, 72, 68, 120), dtype=torch.float16),
        max_sol_tokens=630_000,
        max_chunk_latents=0,
        vram_budget_bytes=budget_12gb,
    )
    assert len(vae.calls) == 1, f"12GB GPU should stay single-shot, got {vae.calls}"
    assert out.shape[0] == 243


def test_prepare_vram_evicts_dit_with_for_dynamic_false_and_keeps_vae():
    """Bug 3A regression: must call free_memory(..., for_dynamic=False) keeping only video_vae.patcher."""
    vae = _FakeSolVAE()
    dit_entry = types.SimpleNamespace(model=object())
    vae_entry = types.SimpleNamespace(model=vae.patcher)

    calls = {}

    class _FakeMM:
        current_loaded_models = [dit_entry, vae_entry]

        @staticmethod
        def free_memory(mem_req, dev, keep_loaded=None, for_dynamic=True):
            calls["mem_req"] = mem_req
            calls["dev"] = dev
            calls["keep_loaded"] = list(keep_loaded or [])
            calls["for_dynamic"] = for_dynamic
            return [dit_entry]

        @staticmethod
        def soft_empty_cache():
            calls["soft_empty"] = calls.get("soft_empty", 0) + 1

    sv._prepare_vram_for_sol_vae(vae, _FakeMM())
    assert calls["for_dynamic"] is False, "for_dynamic MUST be False so dynamic 20B DiT actually unloads!"
    assert calls["keep_loaded"] == [vae_entry], "must preserve already-loaded video_vae.patcher"
    assert calls["mem_req"] >= 1e20
    assert calls["soft_empty"] == 1


if __name__ == "__main__":
    for fn in (
        test_estimate_matches_comfy_noncausal_726gib,
        test_8gb_auto_chunks_10s_1080p_even_with_legacy_630k_widget,
        test_8gb_keeps_544p_720p_5s1080p_single_shot,
        test_12gb_keeps_10s_1080p_single_shot_when_token_cap_allows,
        test_prepare_vram_evicts_dit_with_for_dynamic_false_and_keeps_vae,
    ):
        fn()
        print(f"[PASS] {fn.__name__}")
    print("\nALL SOL VAE DECODE TESTS PASSED")
