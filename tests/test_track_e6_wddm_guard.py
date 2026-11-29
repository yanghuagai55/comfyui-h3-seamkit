# -*- coding: utf-8 -*-
# SPDX-License-Identifier: GPL-3.0-or-later
"""Track E6 acceptance: WDDM / system-RAM / AIMDO survival guard.

Covers the three pieces from docs/V3_EXTREME_8GB_EXPLORATION_ROADMAP.md §3 Track E6:

1. `preflight_high_res` — gc + empty_cache, real Windows available-RAM read, low-RAM
   yellow warning, conservative `head_chunks` / `out_proj=streaming` fallback;
2. `WddmSentinel` — samples only at block 0 / 25, warns on reserved > limit and on
   package power below the compute floor;
3. `PrefetchSlot` — one-slot pinned double buffer whose `wait()` is **bit-identical**
   to a synchronous `.to(device)`.
"""

from __future__ import annotations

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

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import importlib

guard = importlib.import_module("seamkit_ext.wddm_guard")


class _FakeRam:
    def __init__(self, avail):
        self.avail_gib = avail
        self.total_gib = 32.0
        self.pagefile_avail_gib = 30.0
        self.ok = avail >= guard.MIN_RAM_GIB
        self.source = "fake"


# ---------------------------------------------------------------------------
# 1. RAM read + release
# ---------------------------------------------------------------------------

def test_system_ram_status_is_plausible():
    st = guard.system_ram_status()
    assert st.total_gib > 0.0, f"total RAM not detected: {st.as_dict()}"
    assert st.avail_gib >= 0.0
    assert st.avail_gib <= st.total_gib + 0.5, f"avail > total: {st.as_dict()}"
    d = st.as_dict()
    assert {"avail_gib", "total_gib", "ok", "source"} <= set(d)
    print(f"\n[Track E6] RAM: {st.avail_gib:.1f}/{st.total_gib:.1f} GiB via {st.source}")


def test_release_memory_returns_stats():
    out = guard.release_memory()
    assert set(out) == {"gc_collected", "reserved_before", "reserved_after"}
    assert out["reserved_before"] >= 0 and out["reserved_after"] >= 0


def test_bump_head_chunks_is_monotonic_and_bounded():
    for heads in (1, 4, 56):
        prev = 1
        hc = 1
        for _ in range(6):
            nxt = guard.bump_head_chunks(hc, heads)
            assert nxt >= hc, f"bump went backwards: {hc} -> {nxt}"
            assert nxt <= heads, f"bump exceeded heads: {nxt} > {heads}"
            if nxt == hc:
                break
            hc = nxt
    assert guard.bump_head_chunks(28, 56) == 56
    assert guard.bump_head_chunks(56, 56) == 56


# ---------------------------------------------------------------------------
# 2. Pre-flight decisions
# ---------------------------------------------------------------------------

def test_preflight_skips_short_sequences():
    res = guard.preflight_high_res(45283, 2, "auto", 56, emit=False)
    assert res.applied is False
    assert res.head_chunks == 2 and res.out_proj_mode == "auto"
    assert res.warning == ""
    # 45k Pass-1 must never be touched, even with zero RAM
    res2 = guard.preflight_high_res(45283, 2, "auto", 56, ram_probe=lambda: _FakeRam(0.5), emit=False)
    assert res2.applied is False and res2.changed is False


def test_preflight_healthy_ram_changes_nothing():
    res = guard.preflight_high_res(155443, 3, "auto", 56, ram_probe=lambda: _FakeRam(20.0), emit=False)
    assert res.applied is True
    assert res.head_chunks == 3 and res.out_proj_mode == "auto"
    assert res.changed is False and res.warning == ""


def test_preflight_low_ram_forces_streaming_only():
    """Default policy: shape-neutral change only (hc bump off => AIMDO graph stays valid)."""
    res = guard.preflight_high_res(155443, 3, "auto", 56, ram_probe=lambda: _FakeRam(3.0), emit=False)
    assert res.applied is True
    assert res.forced_streaming is True and res.out_proj_mode == "streaming"
    assert res.bumped is False and res.head_chunks == 3
    assert "VBAR" in res.warning and "3.0 GiB" in res.warning


def test_preflight_low_ram_with_opt_in_bump():
    res = guard.preflight_high_res(
        155443, 3, "auto", 56, ram_probe=lambda: _FakeRam(1.5), allow_hc_bump=True, emit=False
    )
    assert res.bumped is True and res.head_chunks > 3
    assert res.forced_streaming is True


def test_preflight_respects_explicit_out_proj_mode():
    res = guard.preflight_high_res(
        155443, 4, "exact", 56, ram_probe=lambda: _FakeRam(1.0), allow_hc_bump=False, emit=False
    )
    assert res.out_proj_mode == "exact", "explicit exact must not be silently overridden"
    assert res.forced_streaming is False


# ---------------------------------------------------------------------------
# 3. WDDM sentinel
# ---------------------------------------------------------------------------

def test_wddm_sentinel_samples_only_on_configured_blocks():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA for memory_reserved()")
    s = guard.WddmSentinel(enabled=True)
    assert s.sample(7) is None, "must ignore blocks outside SENTINEL_BLOCKS"
    snap = s.sample(0)
    assert snap is not None and snap["block"] == 0
    assert snap["reserved_gib"] >= 0.0
    assert s.status()["samples"] == 1
    assert s.sample(25)["block"] == 25


def test_wddm_sentinel_warns_on_tight_limit():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    held = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    try:
        s = guard.WddmSentinel(limit_gib=0.01, enabled=True)  # impossible limit -> must warn
        snap = s.sample(0)
        assert snap is not None
        assert snap["warnings"], "expected a reserved-limit warning"
        assert s.status()["warnings"] >= 1
    finally:
        del held
        torch.cuda.empty_cache()


def test_wddm_sentinel_disabled_is_inert():
    s = guard.WddmSentinel(enabled=False)
    assert s.sample(0) is None and s.status()["samples"] == 0


# ---------------------------------------------------------------------------
# 4. Prefetch slot
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_prefetch_slot_is_bit_identical_to_sync_copy():
    src = torch.randn(1 << 20, dtype=torch.bfloat16, device="cpu")
    slot = guard.PrefetchSlot(nbytes=8 * 1024 * 1024)
    slot.preload(src)
    assert slot.ready
    got = slot.wait()
    ref = src.to("cuda", non_blocking=False)
    assert got.numel() == ref.numel()
    assert torch.equal(got, ref), "prefetched buffer differs from a synchronous copy"
    # reused slot must adopt a new shape/dtype without leaking the old one
    src2 = torch.randn(4096, dtype=torch.float32)
    slot.preload(src2)
    assert torch.equal(slot.wait(), src2.to("cuda"))
    del got, ref, src, src2
    torch.cuda.empty_cache()


def test_prefetch_slot_rejects_wait_before_preload():
    slot = guard.PrefetchSlot(nbytes=1024)
    try:
        slot.wait()
    except RuntimeError as exc:
        assert "before preload" in str(exc)
    else:
        raise AssertionError("wait() before preload() must raise")


if __name__ == "__main__":
    t0 = time.time()

    def _run(fn):
        try:
            fn()
        except _SkipTest as exc:
            print(f"[SKIP] {fn.__name__}: {exc}")
            return
        print(f"[PASS] {fn.__name__}")

    for f in (
        test_system_ram_status_is_plausible,
        test_release_memory_returns_stats,
        test_bump_head_chunks_is_monotonic_and_bounded,
        test_preflight_skips_short_sequences,
        test_preflight_healthy_ram_changes_nothing,
        test_preflight_low_ram_forces_streaming_only,
        test_preflight_low_ram_with_opt_in_bump,
        test_preflight_respects_explicit_out_proj_mode,
        test_wddm_sentinel_samples_only_on_configured_blocks,
        test_wddm_sentinel_warns_on_tight_limit,
        test_wddm_sentinel_disabled_is_inert,
        test_prefetch_slot_is_bit_identical_to_sync_copy,
        test_prefetch_slot_rejects_wait_before_preload,
    ):
        _run(f)
    print(f"\nALL TRACK E6 TESTS PASSED in {time.time() - t0:.1f}s")
