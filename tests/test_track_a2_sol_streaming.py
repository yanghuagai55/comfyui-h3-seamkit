# -*- coding: utf-8 -*-
# SPDX-License-Identifier: GPL-3.0-or-later
"""Track A2 acceptance: `Morton-Before-QKV` x native `sol_attn_chunked`.

Roadmap reference: docs/V3_EXTREME_8GB_EXPLORATION_ROADMAP.md §2 "Track A2".

Part 1 (CPU) — probes, cache lifecycle, row-perm construction.
Part 2 (CUDA) — the math:
  * permutation-exchange theorem: `RoPE(QKNorm(P_φ X W + b), P_φ Θ)` == `P_φ RoPE(...)`
    asserted per-element against the gather-then-project path;
  * streaming == stock at `T=16,384 / g=8` with a real 2d-frame Morton permutation
    (`cos >= 0.9985`, `rel_l2 <= 0.03`), and neither is worse than dense;
  * step 2 with cached `(kmean, vscale)` runs **one** producer pass (`pass_count == 1`);
  * peak allocated VRAM drops `>= 35%` versus materialising Q/K/V.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import time

import torch

try:
    import pytest
except ImportError:  # pragma: no cover - ComfyUI env ships without pytest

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

        @staticmethod
        def approx(value, rel=1e-6, abs=1e-12):
            return value

    pytest = _PytestStub()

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
stream_mod = sys.modules.get(f"{_PKG_NAME}.seamkit_ext.sol_streaming")
if stream_mod is None:  # flat-import fallback
    import importlib

    if REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)
    stream_mod = importlib.import_module("seamkit_ext.sol_streaming")

F = torch.nn.functional


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _require_cuda():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    if not stream_mod.probe_sol_chunked_support():
        pytest.skip(f"sol_attn_chunked unusable: {stream_mod.probe_sol_chunked_support().reason}")


def _correlated_input(t: int, dim_in: int, rank: int, seed: int) -> torch.Tensor:
    """Low-rank, temporally correlated rows — closer to DiT features than iid noise.

    With iid noise the sparse approximation itself collapses (cos vs dense ~0.73), routing
    decisions diverge between the two kernels, and the mutual-cos test measures noise
    instead of the streaming engine. Correlation is what makes the comparison meaningful.
    """
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(seed)
    basis = torch.randn(rank, dim_in, device=dev, generator=gen) * 0.5
    mix = torch.randn(t, rank, device=dev, generator=gen)
    mix = torch.cumsum(mix, 0)
    mix = mix - mix.mean(0, keepdim=True)
    mix = mix / mix.std().clamp_min(1e-6)
    mix = mix + 0.6 * torch.randn(t, rank, device=dev, generator=gen)
    return (mix @ basis).bfloat16().contiguous()


def _rope_table(t: int, seed: int, dim: int = 128) -> torch.Tensor:
    from comfy.ldm.minimax.model import rope_rotation_table

    gen = torch.Generator(device="cuda").manual_seed(seed)
    angles = torch.randn(t, dim * 3 // 4, device="cuda", generator=gen) * 0.3
    return rope_rotation_table(angles, torch.bfloat16)


def _morton(t: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Real 2d-frame Shifted-Morton permutation for a `T = frames*32*32` grid."""
    frames = max(1, t // 1024)
    assert frames * 1024 == t, f"T={t} is not a multiple of 1024"
    perm, inv, _ = cs._morton_perm_aligned((frames, 32, 32), 0, device)
    return perm, inv


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.float() - b.float()).norm() / a.float().norm()).item()


# ---------------------------------------------------------------------------
# Part 1 — CPU
# ---------------------------------------------------------------------------

def test_probe_sol_chunked_support():
    sup = stream_mod.probe_sol_chunked_support(refresh=True)
    assert isinstance(sup.as_dict(), dict)
    if not torch.cuda.is_available():
        assert not sup
    else:
        assert bool(sup) == sup.ok
        if sup.ok:
            assert sup.status == "ok" and sup.sm_major >= 8
        else:
            assert sup.reason, "a failed probe must explain itself"


def test_stats_cache_lifecycle():
    cache = stream_mod.StreamStatsCache()
    sig_pos = stream_mod.stats_signature(45283, 1280, 45283, "cuda:0", cond_tag="[0]")
    sig_neg = stream_mod.stats_signature(41000, 64, 41000, "cuda:0", cond_tag="[1]")

    # Step 1 CFG: cond and uncond each initialize their own slot once without wiping each other
    assert cache.sync(sig_pos, 0.9) is True
    cache.put((0, 0, 8), torch.zeros(8, 128), torch.ones(8, 128))
    assert len(cache) == 1 and cache.resets == 1

    assert cache.sync(sig_neg, 0.9) is True
    cache.put((0, 0, 8), torch.full((8, 128), 2.0), torch.full((8, 128), 3.0))
    assert len(cache) == 1 and cache.resets == 2

    # Step 2 CFG (sigma decreasing): BOTH cond and uncond hit warm cache (zero bootstrap thrash!)
    assert cache.sync(sig_pos, 0.7) is False
    hit_pos = cache.get((0, 0, 8))
    assert hit_pos is not None and float(hit_pos[0][0, 0]) == 0.0

    assert cache.sync(sig_neg, 0.7) is False
    hit_neg = cache.get((0, 0, 8))
    assert hit_neg is not None and float(hit_neg[0][0, 0]) == 2.0
    assert cache.hits == 2 and cache.resets == 2

    # Sigma climbing again on pos -> clears ONLY pos slot, leaves neg slot intact until neg climbs
    assert cache.sync(sig_pos, 0.95) is True
    assert len(cache) == 0 and cache.get((0, 0, 8)) is None and cache.misses >= 1

    # Resolution change -> new empty slot
    assert cache.sync(stream_mod.stats_signature(8192, 0, 8192, "cuda:0"), 0.5) is True
    assert len(cache) == 0


def test_stats_cache_head_slice_survives_hc_change():
    """Bug 1 regression: changing hc (3 -> 4) between Step 2 and Step 3 must still hit 100%."""
    cache = stream_mod.StreamStatsCache()
    sig = stream_mod.stats_signature(152635, 1280, 152635, "cuda:0", cond_tag="[0]")
    assert cache.sync(sig, 0.85) is True

    # Step 1 & 2: hc=3 -> head groups [0:20], [20:40], [40:56]
    km_full = torch.arange(56 * 128, dtype=torch.float32).view(56, 128)
    vsc_full = km_full * 0.01 + 1.0
    hs = 0
    for g in (20, 20, 16):
        key = stream_mod.HeadSliceKey(block_idx=7, head_start=hs, head_count=g)
        assert cache.get(key) is None
        cache.put(key, km_full[hs : hs + g], vsc_full[hs : hs + g])
        hs += g
    assert len(cache) == 1

    # Step 3: hc dynamically bumps to 4 -> head groups [0:14], [14:28], [28:42], [42:56]
    assert cache.sync(sig, 0.20) is False
    hits_before = cache.hits
    misses_before = cache.misses
    for i in range(4):
        hs = i * 14
        key = stream_mod.HeadSliceKey(block_idx=7, head_start=hs, head_count=14)
        got = cache.get(key)
        assert got is not None, f"hc=4 group {i} [{hs}:{hs + 14}] missed after hc=3 warm-up!"
        assert torch.equal(got[0], km_full[hs : hs + 14])
        assert torch.equal(got[1], vsc_full[hs : hs + 14])
        # Mutating returned clone must not corrupt cache
        got[0].zero_()
    assert cache.hits == hits_before + 4
    assert cache.misses == misses_before
    # Verify cache was not mutated by caller's in-place zero_()
    check = cache.get(stream_mod.HeadSliceKey(block_idx=7, head_start=0, head_count=14))
    assert check is not None and torch.equal(check[0], km_full[:14])


def test_dense_blocks_only_disables_streaming_for_those_blocks():
    """Bug 1 & WDDM regression: mixed dense_blocks={0-3,46-49} must keep ONE constant uniform
    `hc` across all 50 blocks of a step (never flip 4->2->4 mid-step or drop hc on dense blocks),
    and A2 streaming must still save a full `hc` tier vs non-streaming Sol-Attn on 8GB."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA for 8GB VRAM plan check")
    dev = torch.device("cuda")
    # Simulate RTX 4060 8GB: S=152,635, LoRA_R=82, sol_dense_blocks={48, 49}
    sol_ctx = {"streaming": True, "dense_blocks": frozenset({48, 49}), "token_aug": 64}
    has_dense = bool(sol_ctx.get("dense_blocks"))
    hcs_seen = set()
    for bidx in (0, 24, 47, 48, 49):
        _, hc_blk, _, _, _, _ = cs._resolve_vram_plan(
            head_chunks=0, token_chunk=16384, out_proj_mode="auto", seq_len=152635,
            hidden=5376, heads=56, head_dim=128, ffn=14336, device=dev,
            use_sol=True, sol_token_aug=64, dtype_bytes=2, lora_rank_sum=82,
            sol_streaming=cs._a2_enabled(sol_ctx),
            sol_chunk_tokens=4096,
            include_dense_peak=has_dense,
        )
        hcs_seen.add(hc_blk)
    assert len(hcs_seen) == 1, f"hc drifted mid-step across dense/sparse blocks: {hcs_seen}"
    hc_sparse = next(iter(hcs_seen))
    # On 8GB GPU WDDM-calibrated budget (5.20 GiB), uniform hc=4 ([14]*4, 4.54 GiB) avoids uneven hc=3.
    assert hc_sparse <= 4, f"10s 1080p streaming unexpectedly bumped to hc={hc_sparse}"

    # Verify dense blocks when sol_streaming=False keep EXACT same hc as sparse blocks
    for seq_len in (152476, 228000):
        sol_ctx_off = {"streaming": False, "dense_blocks": frozenset({48, 49}), "token_aug": 64}
        _, hc_b0, _, _, _, _ = cs._resolve_vram_plan(
            head_chunks=0, token_chunk=16384, out_proj_mode="auto", seq_len=seq_len,
            hidden=5376, heads=56, head_dim=128, ffn=14336, device=dev,
            use_sol=(sol_ctx_off is not None), sol_token_aug=64, dtype_bytes=2, lora_rank_sum=82,
            sol_streaming=cs._a2_enabled(sol_ctx_off),
            sol_chunk_tokens=4096,
            include_dense_peak=True,
        )
        _, hc_b48, _, _, _, _ = cs._resolve_vram_plan(
            head_chunks=0, token_chunk=16384, out_proj_mode="auto", seq_len=seq_len,
            hidden=5376, heads=56, head_dim=128, ffn=14336, device=dev,
            use_sol=(sol_ctx_off is not None), sol_token_aug=64, dtype_bytes=2, lora_rank_sum=82,
            sol_streaming=cs._a2_enabled(sol_ctx_off),
            sol_chunk_tokens=4096,
            include_dense_peak=True,
        )
        assert hc_b48 == hc_b0, f"S={seq_len}: dense block 48 hc={hc_b48} drifted from block 0 hc={hc_b0}!"

    total_vram_gib = torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3)
    if total_vram_gib <= 9.0:
        _, hc_nonstr, _, _, _, _ = cs._resolve_vram_plan(
            head_chunks=0, token_chunk=16384, out_proj_mode="auto", seq_len=152635,
            hidden=5376, heads=56, head_dim=128, ffn=14336, device=dev,
            use_sol=True, sol_token_aug=64, dtype_bytes=2, lora_rank_sum=82,
            sol_streaming=False, sol_chunk_tokens=4096,
            include_dense_peak=True,
        )
        assert hc_nonstr == 7 and hc_sparse == 4, (
            f"expected 8GB A2 streaming to keep uniform hc=4 vs non-streaming hc=7, "
            f"got sparse={hc_sparse} non_stream={hc_nonstr}"
        )


def test_staged_sageattn_releases_qk_before_v_projection():
    """Refcount regression: `_attend_group([q, k], None, make_v, ...)` must free BF16 Q/K BEFORE `make_v()` runs."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    import weakref

    dev = torch.device("cuda")
    torch.cuda.synchronize()
    q = torch.randn(1, 4096, 8, 128, dtype=torch.bfloat16, device=dev)
    k = torch.randn(1, 4096, 8, 128, dtype=torch.bfloat16, device=dev)
    q_ref = weakref.ref(q)
    k_ref = weakref.ref(k)
    qk_bytes = q.nbytes + k.nbytes
    alloc_before = torch.cuda.memory_allocated(dev)
    observed = {}

    def _make_v():
        observed["q_alive"] = q_ref() is not None
        observed["k_alive"] = k_ref() is not None
        observed["alloc_inside_v"] = torch.cuda.memory_allocated(dev)
        return torch.randn(1, 4096, 8, 128, dtype=torch.bfloat16, device=dev)

    qk_box = [q, k]
    del q, k
    out = cs._attend_group(qk_box, None, _make_v, torch.bfloat16, sol_ctx=None, block_idx=48)
    assert out.shape == (1, 4096, 8, 128)
    assert observed["q_alive"] is False and observed["k_alive"] is False, (
        f"BF16 Q/K leaked past quantization into make_v(): {observed}"
    )
    # Q/K BF16 freed (2x) while INT8 Q/K allocated (1x) -> net allocated drops by ~0.5 * qk_bytes
    assert observed["alloc_inside_v"] < alloc_before - int(0.35 * qk_bytes), (
        f"expected VRAM drop before V projection: before={alloc_before}, inside_v={observed['alloc_inside_v']}"
    )


def test_15s_1080p_8gb_avoids_uneven_hc10_and_caps_mlp_tc():
    """WDDM 8GB spill regression: 15s S=224,341 must reject uneven hc=10 ([6]*8+[4]*2) in favor
    of uniform hc=14 ([4]*14) and cap MLP tc=16384 -> 2048 on S>=100k."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    dev = torch.device("cuda")
    total_vram_gib = torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3)
    if total_vram_gib > 9.0:
        pytest.skip(f"8GB-specific test (GPU has {total_vram_gib:.1f} GiB)")

    mode15, hc15, tc15, ap15, mp15, _ = cs._resolve_vram_plan(
        head_chunks=0, token_chunk=16384, out_proj_mode="auto", seq_len=224341,
        hidden=5376, heads=56, head_dim=128, ffn=14336, device=dev,
        use_sol=True, sol_token_aug=64, dtype_bytes=2, lora_rank_sum=82,
        sol_streaming=False, sol_chunk_tokens=4096,
    )
    assert mode15 == "streaming" and hc15 == 14, f"expected uniform hc=14 on 15s 8GB, got hc={hc15}"
    assert tc15 == 2048, f"expected MLP tc capped to 2048 on 15s 8GB, got tc={tc15}"
    assert ap15 < 5.10 and mp15 < 2.50, f"unexpected 15s estimates: attn={ap15:.2f} mlp={mp15:.2f}"

    mode10, hc10, tc10, ap10, mp10, _ = cs._resolve_vram_plan(
        head_chunks=0, token_chunk=16384, out_proj_mode="auto", seq_len=152476,
        hidden=5376, heads=56, head_dim=128, ffn=14336, device=dev,
        use_sol=True, sol_token_aug=64, dtype_bytes=2, lora_rank_sum=82,
        sol_streaming=True, sol_chunk_tokens=4096,
    )
    assert mode10 == "streaming" and hc10 == 4, f"expected uniform hc=4 on 10s 1080p A2 8GB, got hc={hc10}"
    assert tc10 == 2048, f"expected MLP tc capped to 2048 on 10s 8GB, got tc={tc10}"
    assert ap10 < 4.70 and mp10 < 1.80, f"unexpected 10s estimates: attn={ap10:.2f} mlp={mp10:.2f}"


def test_15s_1p3mp_8gb_wddm_safe_uniform_hc4():
    """WDDM 8GB spill regression (Exp 12): 15s 1.33MP (`S=142,809`) MUST pick uniform `hc=4`
    (`[14]*4`) identically across Dense Step 0, Boundary-Dense+Sparse Step 1 (`aug=128`), and
    Sparse Steps 2-11 (`aug=64`), never `hc=2` (7.28 GiB WDDM spill) or uneven `hc=3`, while
    5s/10s (`S<=97k`) remain fast at `hc=2`."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    dev = torch.device("cuda")
    total_vram_gib = torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3)
    if total_vram_gib > 9.0:
        pytest.skip(f"8GB-specific test (GPU has {total_vram_gib:.1f} GiB)")

    # 15s 1.33MP (S=142,809): Step 0 Dense, Step 1 Boundary Dense+Sparse aug=128, Steps 2-11 Sparse aug=64
    for label, use_sol, str_on, aug, inc_dense in [
        ("step0_dense", False, False, 64, False),
        ("step1_mixed_aug128", True, True, 128, True),
        ("step2_sparse_aug64", True, True, 64, False),
    ]:
        mode, hc, tc, ap, mp, budget = cs._resolve_vram_plan(
            head_chunks=0, token_chunk=16384, out_proj_mode="auto", seq_len=142809,
            hidden=5376, heads=56, head_dim=128, ffn=14336, device=dev,
            use_sol=use_sol, sol_token_aug=aug, dtype_bytes=2, lora_rank_sum=0,
            sol_streaming=str_on, sol_chunk_tokens=4096, include_dense_peak=inc_dense,
        )
        assert mode == "streaming" and hc == 4, (
            f"15s 1.33MP {label}: expected uniform hc=4, got hc={hc} (ap={ap:.2f}, budget={budget:.2f})"
        )
        assert tc == 2048 and ap < 4.50 and budget <= 5.30, (
            f"15s 1.33MP {label}: unexpected plan tc={tc} ap={ap:.2f} budget={budget:.2f}"
        )

    # 5s 1.33MP (51k), 5s 1080p (80k), 10s 1.33MP (97k) must all stay fast at hc=2
    for S_fast in (51200, 80138, 97013):
        for use_sol, str_on, inc_dense in ((False, False, False), (True, True, True), (True, True, False)):
            _, hc_fast, _, ap_fast, _, _ = cs._resolve_vram_plan(
                head_chunks=0, token_chunk=16384, out_proj_mode="auto", seq_len=S_fast,
                hidden=5376, heads=56, head_dim=128, ffn=14336, device=dev,
                use_sol=use_sol, sol_token_aug=128, dtype_bytes=2, lora_rank_sum=0,
                sol_streaming=str_on, sol_chunk_tokens=4096, include_dense_peak=inc_dense,
            )
            assert hc_fast == 2, f"S={S_fast} unexpectedly moved off hc=2 -> hc={hc_fast} (ap={ap_fast:.2f})"


def test_sm89_int8_token_chunk_auto_cap():
    """SM89 (<=16 GiB) INT8 auto-tune caps token_chunk 16384 -> 2048; respects off/manual/non-SM89."""
    gib8 = 8 * (1024 ** 3)
    gib24 = 24 * (1024 ** 3)
    # RTX 4060 8GB SM89 INT8 -> caps to 2048
    assert cs._resolve_sm89_int8_token_chunk(
        16384, enable_ext_accel=True, auto_tune=True, is_int8_mlp=True, arch="sm89", total_vram_bytes=gib8
    ) == 2048
    # Preserves smaller explicit tc
    assert cs._resolve_sm89_int8_token_chunk(
        1024, enable_ext_accel=True, auto_tune=True, is_int8_mlp=True, arch="sm89", total_vram_bytes=gib8
    ) == 1024
    # Disabled when accel=off (H3_SEAMKIT_PATCH=0), manual override, non-INT8, non-SM89, or 24GB 4090
    assert cs._resolve_sm89_int8_token_chunk(
        16384, enable_ext_accel=False, auto_tune=True, is_int8_mlp=True, arch="sm89", total_vram_bytes=gib8
    ) == 16384
    assert cs._resolve_sm89_int8_token_chunk(
        16384, enable_ext_accel=True, auto_tune=False, is_int8_mlp=True, arch="sm89", total_vram_bytes=gib8
    ) == 16384
    assert cs._resolve_sm89_int8_token_chunk(
        16384, enable_ext_accel=True, auto_tune=True, is_int8_mlp=False, arch="sm89", total_vram_bytes=gib8
    ) == 16384
    assert cs._resolve_sm89_int8_token_chunk(
        16384, enable_ext_accel=True, auto_tune=True, is_int8_mlp=True, arch="sm80", total_vram_bytes=gib8
    ) == 16384
    assert cs._resolve_sm89_int8_token_chunk(
        16384, enable_ext_accel=True, auto_tune=True, is_int8_mlp=True, arch="sm89", total_vram_bytes=gib24
    ) == 16384


def test_gather_rope_rows_t1_and_6d_safe():
    """`_gather_rope_rows` must pick dim=1 for H3 `[1, T, 1, 48, 2, 2]` even when T == 1."""
    rope_t1 = torch.randn(1, 1, 1, 48, 2, 2)
    perm_t1 = torch.tensor([0], dtype=torch.int64)
    got = stream_mod._gather_rope_rows(rope_t1, perm_t1, 1)
    assert got.shape == rope_t1.shape and torch.equal(got, rope_t1)

    rope_t8 = torch.randn(1, 8, 1, 48, 2, 2)
    perm_t8 = torch.tensor([7, 6, 5, 4, 3, 2, 1, 0], dtype=torch.int64)
    got8 = stream_mod._gather_rope_rows(rope_t8, perm_t8, 8)
    assert torch.equal(got8, rope_t8[:, perm_t8])


def test_row_perm_is_identity_outside_video_span():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t, va, vb = 1024, 128, 1024
    n_vid = vb - va
    perm = torch.randperm(n_vid, device=dev)
    ctx = {"shift_va": va, "shift_vb": vb}
    rows = cs._a2_row_perm(ctx, 1, perm, va, vb, t)

    assert rows.shape == (t,)
    assert torch.equal(rows[:va], torch.arange(va, device=dev)), "prefix rows must stay put"
    assert torch.equal(rows[va:], perm + va), "video rows must follow P_phi"
    assert rows.dtype == torch.int64
    assert sorted(rows.tolist()) == list(range(t)), "must remain a permutation"
    # cached
    assert cs._a2_row_perm(ctx, 1, perm, va, vb, t) is rows


def test_a2_gating_helpers():
    rope = torch.zeros(1, 4, 1, 48, 2, 2)
    assert cs._a2_enabled(None) is False
    assert cs._a2_enabled({}) is False
    assert cs._a2_enabled({"streaming": True}) is True
    # `sol_attn_chunked` fuses RoPE, so a missing table must not enable A2
    assert cs._a2_ready({"streaming": True}, None) is False
    assert cs._a2_ready({"streaming": True}, rope) is True
    assert cs._a2_ready({"streaming": False}, rope) is False
    # `sol_dense_blocks` MUST bypass A2 streaming so dense blocks truly run dense SageAttention!
    ctx_dense = {"streaming": True, "dense_blocks": frozenset({48, 49})}
    assert cs._a2_ready(ctx_dense, rope, block_idx=10) is True
    assert cs._a2_ready(ctx_dense, rope, block_idx=48) is False
    assert cs._a2_ready(ctx_dense, rope, block_idx=49) is False
    # Dtype & head_dim guards
    assert cs._a2_ready(ctx_dense, rope, block_idx=10, dtype=torch.float32) is False
    assert cs._a2_ready(ctx_dense, rope, block_idx=10, dtype=torch.bfloat16, head_dim=64) is False


def test_sol_ctx_carries_streaming_state():
    if not cs._sol_attn_available:
        pytest.skip("comfy_kitchen.sol_attn unavailable")
    from comfy.ldm.minimax.model import PackedLayout

    layout = PackedLayout(text_len=64, latent_t=4, latent_h=8, latent_w=8, audio_t=16)
    cache = stream_mod.StreamStatsCache()
    cfg = {
        "attention_mode": "sol_attn_sparse",
        "sol_tau": 1.3,
        "sol_token_aug": 64,
        "sol_topk_ratio": 0.0,
        "sol_sink_mode": "exact_kv_and_rows",
        "sol_min_tokens": 0,
        "sol_dense_blocks_set": frozenset(),
        "sol_max_sigma": 1.0,
        "sol_min_sigma": 0.0,
        "sol_streaming": True,
        "sol_stream_stats": cache,
    }
    # Default MIN_STREAMING_TOKENS (65536) keeps short sequences (like 45k Pass-1) off streaming
    ctx_short, _ = cs._build_sol_context(layout, layout.seq_len, cfg, {"sigmas": torch.tensor([0.6])})
    assert ctx_short["streaming"] is False
    assert cache.resets == 0

    # Explicit min_tokens=0 arms streaming and syncs with `(seq_len, va, vb, dev, cond_tag)`
    ctx, _ = cs._build_sol_context(
        layout,
        layout.seq_len,
        dict(cfg, sol_stream_min_tokens=0),
        {"sigmas": torch.tensor([0.6]), "cond_or_uncond": [0]},
    )
    assert ctx["streaming"] is True
    assert ctx["stream_stats"] is cache
    assert ctx["stream_chunk_tokens"] == stream_mod.DEFAULT_CHUNK_TOKENS
    assert cache.resets == 1, "one sync per step"

    ctx_off, _ = cs._build_sol_context(
        layout,
        layout.seq_len,
        dict(cfg, sol_streaming=False, sol_stream_min_tokens=0),
        {"sigmas": torch.tensor([0.6])},
    )
    assert ctx_off["streaming"] is False


def test_vram_plan_shrinks_under_streaming():
    """A2 must lower the modelled attention peak, and only there."""
    base_attn, base_mlp = cs._estimate_block_peak_bytes(
        130944, 5376, 56, 128, 14336, 14, 16384, "streaming", True, 64, 2, 0, False
    )
    str_attn, str_mlp = cs._estimate_block_peak_bytes(
        130944, 5376, 56, 128, 14336, 14, 16384, "streaming", True, 64, 2, 0, True, 4096
    )
    assert str_attn < base_attn, "streaming estimate must be lower"
    assert str_mlp == base_mlp, "MLP estimate must not move"
    # Honest accounting includes fused+temp chunk, xq_c, and permuted rope_src + fab (~1.05 GiB net saved at 10s)
    saved_gib = (base_attn - str_attn) / 1024 ** 3
    assert saved_gib > 1.0, f"expected >1.0 GiB modelled saving, got {saved_gib:.2f}"


# ---------------------------------------------------------------------------
# Part 2 — CUDA math
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_permutation_exchange_is_exact():
    """`RoPE(QKNorm(X[P] W + b), Θ[P])` == `P · RoPE(QKNorm(X W + b), Θ)` elementwise."""
    _require_cuda()
    dev = torch.device("cuda")
    t, g, dim, dim_in = 4096, 4, 128, 256
    import comfy_kitchen as ck

    x = _correlated_input(t, dim_in, 32, seed=11)
    gen = torch.Generator(device=dev).manual_seed(12)
    w = torch.randn(3 * g * dim, dim_in, device=dev, generator=gen, dtype=torch.bfloat16) * 0.05
    qw = torch.randn(dim, device=dev, generator=gen, dtype=torch.float32) * 0.1 + 1.0
    kw = torch.randn(dim, device=dev, generator=gen, dtype=torch.float32) * 0.1 + 1.0
    rope = _rope_table(t, seed=13)

    perm = torch.randperm(t, device=dev)
    qkv = x @ w.t()
    q, k, _ = qkv.split(g * dim, dim=-1)
    q = q.view(1, t, g, dim).contiguous()
    k = k.view(1, t, g, dim).contiguous()
    ck.rms_rope_split_half_(q, k, rope, qw, kw, epsilon=1e-5, rot_dim=96)
    q_a = q[0].index_select(0, perm).unsqueeze(0).contiguous()
    k_a = k[0].index_select(0, perm).unsqueeze(0).contiguous()

    xp = x.index_select(0, perm)
    rope_p = stream_mod._gather_rope_rows(rope, perm, t)
    q_b = (xp @ w[: g * dim].t()).view(1, t, g, dim).contiguous()
    k_b = (xp @ w[g * dim : 2 * g * dim].t()).view(1, t, g, dim).contiguous()
    ck.rms_rope_split_half_(q_b, k_b, rope_p, qw, kw, epsilon=1e-5, rot_dim=96)

    for name, a, b in (("q", q_a, q_b), ("k", k_a, k_b)):
        max_abs = (a.float() - b.float()).abs().max().item()
        assert _cos(a, b) >= 0.99999, f"{name}: permutation exchange diverged (cos={_cos(a, b)})"
        assert max_abs <= 1e-3, f"{name}: max_abs={max_abs} > 1e-3"
        print(f"\n[Track A2] exchange {name}: max_abs={max_abs:.2e} cos={_cos(a, b):.7f}")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_streaming_matches_full_path():
    """The roadmap red line: cos >= 0.9985 and rel_l2 <= 0.03 at T=16,384 / g=8."""
    _require_cuda()
    dev = torch.device("cuda")
    t, g, dim, dim_in = 16384, 8, 128, 1536
    import comfy_kitchen as ck

    x = _correlated_input(t, dim_in, 64, seed=21)
    gen = torch.Generator(device=dev).manual_seed(22)
    w = torch.randn(3 * g * dim, dim_in, device=dev, generator=gen, dtype=torch.bfloat16) * 0.05
    qw = torch.randn(dim, device=dev, generator=gen, dtype=torch.float32) * 0.1 + 1.0
    kw = torch.randn(dim, device=dev, generator=gen, dtype=torch.float32) * 0.1 + 1.0
    rope = _rope_table(t, seed=23)
    perm, inv = _morton(t, dev)

    # --- Path A: full QKV -> QK-Norm -> RoPE -> permute -> sol_attn -> inv permute ---
    qkv = x @ w.t()
    q, k, v = qkv.split(g * dim, dim=-1)
    q = q.view(1, t, g, dim).contiguous()
    k = k.view(1, t, g, dim).contiguous()
    v = v.view(1, t, g, dim).contiguous()
    ck.rms_rope_split_half_(q, k, rope, qw, kw, epsilon=1e-5, rot_dim=96)
    for buf in (q, k, v):
        buf[0] = buf[0].index_select(0, perm)
    o_a = ck.sol_attn(q, k, v, tau=1.3, tail=True, token_aug=0)
    o_a[0] = o_a[0].index_select(0, inv)
    del q, k, v, qkv

    # --- Path B: gather X[P] -> QKV chunk -> sol_attn_chunked -> inv permute ---------
    def chunk_fn(rows, t0, t1):
        xs = x[t0:t1] if rows is None else x.index_select(0, rows)
        return xs @ w.t()

    passes = {"passes": 0}
    o_b = stream_mod.run_morton_chunked_sol_attn(
        chunk_fn, t=t, h=g, rope_freqs=rope, qk_norm_weights=(qw, kw),
        row_perm=perm, inv_perm=inv, va=0, vb=t,
        tau=1.3, rope_eps=1e-5, token_aug=0,
        chunk_tokens=stream_mod.DEFAULT_CHUNK_TOKENS, pass_counter=passes,
    )
    assert passes["passes"] == 2, f"cold call must bootstrap (measure + quantise), got {passes['passes']}"

    cos, rel = _cos(o_a, o_b), _rel(o_a, o_b)
    print(f"\n[Track A2] T={t} g={g}: cos={cos:.6f} rel_l2={rel:.5f} passes={passes['passes']}")
    assert cos >= 0.9985, f"streaming diverged from stock: cos={cos:.6f} < 0.9985"
    assert rel <= 0.03, f"streaming rel_l2={rel:.5f} > 0.03"
    del o_a, o_b, x
    torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_phase0_identity_perm_and_ragged_tail():
    """Phase 0 (`shift_rel_fwd[0] is None`) with a T that is not 64-aligned.

    A real 10s single-window run uses `S = 45,283`, so the identity phase and a ragged
    final chunk are the *first* thing the kernel sees — not an edge case. Both were
    missing from the earlier suite, and the identity phase shipped a full-length
    "chunk" that surfaced as `chunk starts must be 64-aligned` inside comfy_kitchen.
    """
    _require_cuda()
    dev = torch.device("cuda")
    t, g, dim, dim_in, chunk_tokens = 1000, 2, 128, 256, 512
    import comfy_kitchen as ck

    x = _correlated_input(t, dim_in, 32, seed=61)
    gen = torch.Generator(device=dev).manual_seed(62)
    w = torch.randn(3 * g * dim, dim_in, device=dev, generator=gen, dtype=torch.bfloat16) * 0.05
    qw = torch.randn(dim, device=dev, generator=gen, dtype=torch.float32) * 0.1 + 1.0
    kw = torch.randn(dim, device=dev, generator=gen, dtype=torch.float32) * 0.1 + 1.0
    rope = _rope_table(t, seed=63)

    qkv = x @ w.t()
    q, k, v = qkv.split(g * dim, dim=-1)
    q = q.view(1, t, g, dim).contiguous()
    k = k.view(1, t, g, dim).contiguous()
    v = v.view(1, t, g, dim).contiguous()
    ck.rms_rope_split_half_(q, k, rope, qw, kw, epsilon=1e-5, rot_dim=96)
    o_a = ck.sol_attn(q, k, v, tau=1.3, tail=True, token_aug=0)
    del q, k, v, qkv

    spans: list[tuple[int, int, int | None]] = []

    def chunk_fn(rows, t0, t1):
        spans.append((t0, t1, None if rows is None else int(rows.numel())))
        xs = x[t0:t1] if rows is None else x.index_select(0, rows)
        return xs @ w.t()

    o_b = stream_mod.run_morton_chunked_sol_attn(
        chunk_fn, t=t, h=g, rope_freqs=rope, qk_norm_weights=(qw, kw),
        row_perm=None, inv_perm=None, va=0, vb=t,
        tau=1.3, rope_eps=1e-5, token_aug=0, chunk_tokens=chunk_tokens,
    )

    # bootstrap runs the producer twice, so the span list repeats
    assert len(spans) == 4, f"expected 2 passes x 2 chunks, got {spans}"
    assert spans[:2] == [(0, 512, None), (512, 1000, None)], f"bad chunking: {spans[:2]}"
    assert sum(b - a for a, b, _ in spans[:2]) == t

    cos, rel = _cos(o_a, o_b), _rel(o_a, o_b)
    print(f"\n[Track A2] phase0 ragged T={t}: spans={spans[:2]} cos={cos:.6f} rel={rel:.5f}")
    assert cos >= 0.9985, f"phase-0 streaming diverged: cos={cos:.6f}"
    assert rel <= 0.03, f"phase-0 streaming rel_l2={rel:.5f}"
    del o_a, o_b, x
    torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_streaming_is_no_worse_than_stock_against_dense():
    """Both are approximations; streaming must not be the *worse* one."""
    _require_cuda()
    dev = torch.device("cuda")
    t, g, dim, dim_in = 8192, 2, 128, 768
    import comfy_kitchen as ck

    x = _correlated_input(t, dim_in, 48, seed=31)
    gen = torch.Generator(device=dev).manual_seed(32)
    w = torch.randn(3 * g * dim, dim_in, device=dev, generator=gen, dtype=torch.bfloat16) * 0.05
    qw = torch.randn(dim, device=dev, generator=gen, dtype=torch.float32) * 0.1 + 1.0
    kw = torch.randn(dim, device=dev, generator=gen, dtype=torch.float32) * 0.1 + 1.0
    rope = _rope_table(t, seed=33)
    perm, inv = _morton(t, dev)

    qkv = x @ w.t()
    q, k, v = qkv.split(g * dim, dim=-1)
    q = q.view(1, t, g, dim).contiguous()
    k = k.view(1, t, g, dim).contiguous()
    v = v.view(1, t, g, dim).contiguous()
    ck.rms_rope_split_half_(q, k, rope, qw, kw, epsilon=1e-5, rot_dim=96)
    for buf in (q, k, v):
        buf[0] = buf[0].index_select(0, perm)
    o_dense = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    ).transpose(1, 2)
    o_a = ck.sol_attn(q, k, v, tau=1.3, tail=True, token_aug=0)
    del q, k, v, qkv

    def chunk_fn(rows, t0, t1):
        xs = x[t0:t1] if rows is None else x.index_select(0, rows)
        return xs @ w.t()

    o_b = stream_mod.run_morton_chunked_sol_attn(
        chunk_fn, t=t, h=g, rope_freqs=rope, qk_norm_weights=(qw, kw),
        row_perm=perm, inv_perm=None, va=0, vb=t,   # keep permuted order: A/dense are too
        tau=1.3, rope_eps=1e-5, token_aug=0,
    )
    cos_stock, cos_stream = _cos(o_a, o_dense), _cos(o_b, o_dense)
    print(
        f"\n[Track A2] vs dense: stock={cos_stock:.6f} streaming={cos_stream:.6f} "
        f"delta={cos_stream - cos_stock:+.2e}"
    )
    assert cos_stream >= cos_stock - 1e-3, (
        f"streaming is worse than stock against dense: {cos_stream:.6f} vs {cos_stock:.6f}"
    )
    del o_a, o_b, o_dense, x
    torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_second_step_is_single_pass():
    """Step 2 must reuse `(kmean, vscale)` and stream in exactly one producer pass."""
    _require_cuda()
    dev = torch.device("cuda")
    t, g, dim, dim_in = 8192, 4, 128, 512

    x = _correlated_input(t, dim_in, 48, seed=41)
    gen = torch.Generator(device=dev).manual_seed(42)
    w = torch.randn(3 * g * dim, dim_in, device=dev, generator=gen, dtype=torch.bfloat16) * 0.05
    qw = torch.randn(dim, device=dev, generator=gen, dtype=torch.float32) * 0.1 + 1.0
    kw = torch.randn(dim, device=dev, generator=gen, dtype=torch.float32) * 0.1 + 1.0
    rope = _rope_table(t, seed=43)
    perm, inv = _morton(t, dev)

    def chunk_fn(rows, t0, t1):
        xs = x[t0:t1] if rows is None else x.index_select(0, rows)
        return xs @ w.t()

    cache = stream_mod.StreamStatsCache()
    key = (0, 0, g)

    def step(counter):
        return stream_mod.run_morton_chunked_sol_attn(
            chunk_fn, t=t, h=g, rope_freqs=rope, qk_norm_weights=(qw, kw),
            row_perm=perm, inv_perm=inv, va=0, vb=t,
            tau=1.3, rope_eps=1e-5, token_aug=0,
            stats_cache=cache, stats_key=key, pass_counter=counter,
        )

    c1 = {"passes": 0}
    o1 = step(c1)
    assert c1["passes"] == 2, f"cold call must run measure+quantise, got {c1['passes']}"
    assert len(cache) == 1

    c2 = {"passes": 0}
    o2 = step(c2)
    assert c2["passes"] == 1, f"warm step must stream once, got {c2['passes']}"
    assert cache.hits >= 1

    cos = _cos(o1, o2)
    print(f"\n[Track A2] warm step: passes={c2['passes']} cos(step1,step2)={cos:.7f}")
    assert cos >= 0.9999, f"cached statistics changed the result: cos={cos:.7f}"
    del o1, o2, x
    torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_second_step_survives_hc_change_cuda():
    """Real CUDA `sol_attn_chunked`: warm step with hc=2 -> hc=4 MUST stay 1-pass per group."""
    _require_cuda()
    dev = torch.device("cuda")
    t, total_h, dim, dim_in = 4096, 8, 128, 512

    x = _correlated_input(t, dim_in, 32, seed=47)
    gen = torch.Generator(device=dev).manual_seed(48)
    w_q = torch.randn(total_h * dim, dim_in, device=dev, generator=gen, dtype=torch.bfloat16) * 0.05
    w_k = torch.randn(total_h * dim, dim_in, device=dev, generator=gen, dtype=torch.bfloat16) * 0.05
    w_v = torch.randn(total_h * dim, dim_in, device=dev, generator=gen, dtype=torch.bfloat16) * 0.05
    qw = torch.randn(dim, device=dev, generator=gen, dtype=torch.float32) * 0.1 + 1.0
    kw = torch.randn(dim, device=dev, generator=gen, dtype=torch.float32) * 0.1 + 1.0
    rope = _rope_table(t, seed=49)
    perm, inv = _morton(t, dev)

    def _run_groups(group_sizes, cache, counter):
        outs = []
        hs = 0
        for g in group_sizes:
            c0, c1 = hs * dim, (hs + g) * dim

            def _chunk(rows, t0, t1, _c0=c0, _c1=c1):
                xs = x[t0:t1] if rows is None else x.index_select(0, rows)
                return torch.cat((xs @ w_q[_c0:_c1].t(), xs @ w_k[_c0:_c1].t(), xs @ w_v[_c0:_c1].t()), dim=-1)

            out_g = stream_mod.run_morton_chunked_sol_attn(
                _chunk, t=t, h=g, rope_freqs=rope, qk_norm_weights=(qw, kw),
                row_perm=perm, inv_perm=inv, va=0, vb=t,
                tau=1.3, rope_eps=1e-5, token_aug=0,
                stats_cache=cache,
                stats_key=stream_mod.HeadSliceKey(block_idx=3, head_start=hs, head_count=g),
                pass_counter=counter,
            )
            outs.append(out_g)
            hs += g
        return torch.cat(outs, dim=2)

    cache = stream_mod.StreamStatsCache()
    sig = stream_mod.stats_signature(t, 0, t, str(dev), cond_tag="[0]")
    cache.sync(sig, 0.85)
    c1 = {"passes": 0}
    o1 = _run_groups((4, 4), cache, c1)
    assert c1["passes"] == 4, f"cold hc=2 must run 2 groups x 2 passes = 4, got {c1['passes']}"

    # Step 2 dynamically switches to hc=4 (groups of 2 heads each)
    cache.sync(sig, 0.20)
    c2 = {"passes": 0}
    o2 = _run_groups((2, 2, 2, 2), cache, c2)
    assert c2["passes"] == 4, (
        f"warm hc=4 after hc=2 MUST run 4 groups x 1 pass = 4 (0 bootstrap!), got {c2['passes']}"
    )
    cos = _cos(o1, o2)
    print(f"\n[Track A2] hc 2->4 warm step: passes={c2['passes']} cos={cos:.7f}")
    assert cos >= 0.9995, f"hc-switch warm output diverged: cos={cos:.7f}"
    del o1, o2, x
    torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_peak_memory_drops_at_least_35_percent():
    """Q/K/V never materialise: measured `max_memory_allocated` must fall >= 35%."""
    _require_cuda()
    dev = torch.device("cuda")
    t, g, dim, dim_in = 16384, 8, 128, 1536
    import comfy_kitchen as ck

    x = _correlated_input(t, dim_in, 64, seed=51)
    gen = torch.Generator(device=dev).manual_seed(52)
    w = torch.randn(3 * g * dim, dim_in, device=dev, generator=gen, dtype=torch.bfloat16) * 0.05
    qw = torch.randn(dim, device=dev, generator=gen, dtype=torch.float32) * 0.1 + 1.0
    kw = torch.randn(dim, device=dev, generator=gen, dtype=torch.float32) * 0.1 + 1.0
    rope = _rope_table(t, seed=53)
    perm, inv = _morton(t, dev)

    def path_a():
        qkv = x @ w.t()
        q, k, v = qkv.split(g * dim, dim=-1)
        q = q.view(1, t, g, dim).contiguous()
        k = k.view(1, t, g, dim).contiguous()
        v = v.view(1, t, g, dim).contiguous()
        ck.rms_rope_split_half_(q, k, rope, qw, kw, epsilon=1e-5, rot_dim=96)
        for buf in (q, k, v):
            buf[0] = buf[0].index_select(0, perm)
        o = ck.sol_attn(q, k, v, tau=1.3, tail=True, token_aug=0)
        o[0] = o[0].index_select(0, inv)
        return o

    def chunk_fn(rows, t0, t1):
        xs = x[t0:t1] if rows is None else x.index_select(0, rows)
        return xs @ w.t()

    def path_b():
        return stream_mod.run_morton_chunked_sol_attn(
            chunk_fn, t=t, h=g, rope_freqs=rope, qk_norm_weights=(qw, kw),
            row_perm=perm, inv_perm=inv, va=0, vb=t,
            tau=1.3, rope_eps=1e-5, token_aug=0,
        )

    peaks = {}
    for tag, fn in (("A", path_a), ("B", path_b)):
        out = fn()
        torch.cuda.synchronize()
        del out
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        out = fn()
        torch.cuda.synchronize()
        peaks[tag] = torch.cuda.max_memory_allocated() / 2 ** 20
        del out

    drop = 1.0 - peaks["B"] / peaks["A"]
    print(
        f"\n[Track A2] T={t} g={g}: peakA={peaks['A']:.1f} MiB  "
        f"peakB={peaks['B']:.1f} MiB  drop={drop:.1%}"
    )
    assert drop >= 0.35, f"peak VRAM only dropped {drop:.1%} (< 35%)"
    del x
    torch.cuda.empty_cache()


CKPT_PATH = (
    r"D:\comfyui\ComfyUI\models\unet"
    r"\dasiwa_minimax_h3_ref2va_v5xs_pruned_graviton_turbo_int8_row-wise_convrot_runtime_mixed.safetensors"
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_block_forward_streaming_matches_stock():
    """End-to-end wiring on the real INT8 `blocks.0`: A2 must not change the block output.

    This is the only test that exercises `_run_chunked_attention_int8`'s streaming branch
    (row-gather + per-chunk QKV GEMM + LoRA addmm), so a silently wrong slice order or a
    double-applied LoRA shows up here and nowhere else.
    """
    _require_cuda()
    if not os.path.exists(CKPT_PATH):
        pytest.skip("dasiwa INT8 checkpoint not present")

    import types

    import comfy.ops
    from comfy.ldm.minimax.model import DiTBlock, rope_rotation_table
    from safetensors import safe_open

    dev = torch.device("cuda")
    dtype = torch.bfloat16
    ops = comfy.ops.mixed_precision_ops(compute_dtype=dtype)
    block = DiTBlock(
        hidden=5376, heads=56, head_dim=128, ffn=14336, t_dim=8,
        eps=1e-5, qk_eps=1e-5, apply_silu=False, adaln_dtype=torch.float32,
        gate_compress=False, dtype=dtype, device="cpu", operations=ops,
    )
    sd = {}
    with safe_open(CKPT_PATH, framework="pt", device="cpu") as f:
        for key in f.keys():
            if key.startswith("blocks.0."):
                sd[key[len("blocks.0."):]] = f.get_tensor(key)
    block.load_state_dict(sd, strict=False)
    del sd
    block.to(device=dev).requires_grad_(False).eval()

    s = 2048
    va = 384
    n_vid = s - va
    gen = torch.Generator(device=dev).manual_seed(77)
    x0 = torch.randn(s, 5376, dtype=dtype, device=dev, generator=gen) * 0.4
    t_emb = torch.randn(2, 8, dtype=dtype, device=dev, generator=gen) * 0.2
    mod_segs = [(0, 128, 1), (128, 384, 5), (384, s, 0)]
    angles = torch.randn(s, 96, dtype=torch.float32, device=dev, generator=gen) * 0.3
    rope = rope_rotation_table(angles, dtype)
    torch.cuda.empty_cache()

    grid = (13, 8, 16)  # 13*8*16 == 1664 == n_vid
    assert grid[0] * grid[1] * grid[2] == n_vid
    rel_fwd, rel_inv = cs._morton_shift_rel_perms(grid, va, dev)

    # `_make_chunked_block_forward` defers to `attn.forward` unless it carries the
    # `_is_chunked_sage_attn` marker, so patch it the way the node does (chained order).
    block.attn.forward = types.MethodType(
        cs._make_chunked_attn_forward(head_chunks=14, token_chunk=2048), block.attn
    )
    block.forward = types.MethodType(
        cs._make_chunked_block_forward(head_chunks=14, out_proj_mode="exact", token_chunk=2048), block
    )

    base_ctx = {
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
    }

    cache = stream_mod.StreamStatsCache()
    passes = {"passes": 0}

    def _run(streaming: bool, block_index: int):
        ctx = dict(base_ctx)
        ctx.update(
            layer_schedule="uniform",
            num_blocks=50,
            layer_schedule_active=True,
            streaming=streaming,
            stream_stats=cache if streaming else None,
            stream_chunk_tokens=512,   # force several chunks so the gather path runs repeatedly
            _a2_pass_counter=passes,
        )
        return block(
            x0.clone(), t_emb, mod_segs, rope,
            transformer_options={
                "_chunked_sage_sol_ctx": ctx,
                "block_index": block_index,
                "sigmas": torch.tensor([0.4]),
            },
        )

    # block_index 0 is the identity phase (`shift_rel_fwd[0] is None`), 1 is a real
    # Morton phase — both must reach the streaming branch and agree with the stock path.
    for bidx in (0, 1):
        with torch.inference_mode():
            passes["passes"] = 0
            cache.clear()
            out_stock = _run(False, bidx)
            assert passes["passes"] == 0, "stock path must not touch the streaming engine"
            out_stream = _run(True, bidx)
            # 14 head groups x 2 passes (cold bootstrap) — proves the branch really ran.
            assert passes["passes"] == 28, f"block {bidx}: expected 14 groups x 2 passes, got {passes['passes']}"

        cos, rel = _cos(out_stream, out_stock), _rel(out_stream, out_stock)
        phase = "identity" if bidx % 4 == 0 else "morton"
        print(f"\n[Track A2] block.0 S={s} block_index={bidx} ({phase}): cos={cos:.6f} rel_l2={rel:.5f}")
        assert cos >= 0.999, f"block {bidx} A2 wiring changed the output: cos={cos:.6f}"
        assert rel <= 0.03, f"block {bidx} A2 wiring rel_l2={rel:.5f}"
        del out_stock, out_stream

    del block, x0
    torch.cuda.empty_cache()


if __name__ == "__main__":
    t0 = time.time()

    def _run(fn):
        label = fn.__name__
        try:
            fn()
        except _SkipTest as exc:
            print(f"[SKIP] {label}: {exc}")
            return
        print(f"[PASS] {label}")

    def _run_cuda(fn):
        if not torch.cuda.is_available():
            print(f"[SKIP] {fn.__name__}: needs CUDA")
            return
        _run(fn)

    _run(test_probe_sol_chunked_support)
    _run(test_stats_cache_lifecycle)
    _run(test_stats_cache_head_slice_survives_hc_change)
    _run_cuda(test_dense_blocks_only_disables_streaming_for_those_blocks)
    _run_cuda(test_staged_sageattn_releases_qk_before_v_projection)
    _run_cuda(test_15s_1080p_8gb_avoids_uneven_hc10_and_caps_mlp_tc)
    _run_cuda(test_15s_1p3mp_8gb_wddm_safe_uniform_hc4)
    _run(test_sm89_int8_token_chunk_auto_cap)
    _run(test_gather_rope_rows_t1_and_6d_safe)
    _run(test_row_perm_is_identity_outside_video_span)
    _run(test_a2_gating_helpers)
    _run(test_sol_ctx_carries_streaming_state)
    _run(test_vram_plan_shrinks_under_streaming)
    _run_cuda(test_permutation_exchange_is_exact)
    _run_cuda(test_streaming_matches_full_path)
    _run_cuda(test_phase0_identity_perm_and_ragged_tail)
    _run_cuda(test_streaming_is_no_worse_than_stock_against_dense)
    _run_cuda(test_second_step_is_single_pass)
    _run_cuda(test_second_step_survives_hc_change_cuda)
    _run_cuda(test_peak_memory_drops_at_least_35_percent)
    _run_cuda(test_block_forward_streaming_matches_stock)
    print(f"\nALL TRACK A2 TESTS PASSED in {time.time() - t0:.1f}s")
