# -*- coding: utf-8 -*-
# SPDX-License-Identifier: GPL-3.0-or-later
"""Track E5a acceptance: fused SwiGLU + ConvRot-256 + row-wise INT8.

Roadmap §3 Track E5a red lines:
  * `cos >= 0.9999` against the two-pass PyTorch reference (dequantised)
  * `scale` relative error `<= 1e-3`
  * `99.5%` of elements with `|q_cuda - q_ref| <= 1`
  * `>= 1.8x` faster than the two-pass chain on `[8192, 28672]` BF16
  * `>= 220 MB` lower peak VRAM
"""

from __future__ import annotations

import importlib
import os
import sys
import time

import torch
import torch.nn.functional as F

try:
    import pytest
except ImportError:  # pragma: no cover

    class _SkipTest(Exception):
        pass

    class _Mark:
        @staticmethod
        def skipif(*_a, **_k):
            return lambda f: f

    class _PytestStub:
        mark = _Mark()

        @staticmethod
        def skip(reason=""):
            raise _SkipTest(reason)

    pytest = _PytestStub()

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

ops = importlib.import_module("seamkit_ext.swiglu_convrot_ops")

K_DEFAULT = 14336  # 56 x 256, the real H3 MLP width


def _deq(q, s):
    return q.float() * s


def _require_cuda():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")


# ---------------------------------------------------------------------------
# Build / probe
# ---------------------------------------------------------------------------

def test_backend_is_cuda_dll():
    _require_cuda()
    lib = ops.load_swiglu_lib()
    assert lib is not None, f"DLL unavailable: {ops._LIB_CACHE.get('reason')}"
    assert ops.active_backend() == "cuda"
    assert ops.cuda_max_k() >= K_DEFAULT, (
        f"GPU shared memory only allows K<={ops.cuda_max_k()}, need {K_DEFAULT}"
    )
    print(f"\n[Track E5a] backend=cuda max_k={ops.cuda_max_k()}")


# ---------------------------------------------------------------------------
# Numerics
# ---------------------------------------------------------------------------

def test_convrot256_is_orthonormal():
    """`H_256 = H_4^{x4}/16` must preserve the row L2 norm (that's what makes INT8 safe)."""
    torch.manual_seed(0)
    y = torch.randn(8, 256, dtype=torch.float32)
    rot = ops.convrot256_eager(y)
    assert torch.allclose(rot.norm(dim=-1), y.norm(dim=-1), rtol=1e-5, atol=1e-5), (
        f"norm drift: {(rot.norm(dim=-1) - y.norm(dim=-1)).abs().max()}"
    )
    # H_256 is symmetric and an involution
    again = ops.convrot256_eager(rot)
    assert torch.allclose(again, y, rtol=1e-5, atol=1e-5), "H_256 is not an involution"


def test_kernel_matches_eager_reference():
    _require_cuda()
    torch.manual_seed(1234)
    m = 256
    x = torch.randn(m, 2 * K_DEFAULT, device="cuda", dtype=torch.bfloat16) * 1.5

    xq, s = ops.swiglu_convrot_int8(x)
    rq, rs = ops.swiglu_convrot_int8_eager(x)

    assert xq.shape == (m, K_DEFAULT) and xq.dtype == torch.int8
    assert s.shape == (m, 1) and s.dtype == torch.float32

    cos = F.cosine_similarity(_deq(xq, s).flatten(), _deq(rq, rs).flatten(), dim=0).item()
    rel_scale = ((s - rs).abs() / rs.abs().clamp_min(1e-8)).max().item()
    dq = (xq.to(torch.int16) - rq.to(torch.int16)).abs()
    frac_le1 = (dq <= 1).float().mean().item()

    print(
        f"\n[Track E5a] M={m} K={K_DEFAULT}: cos={cos:.7f} scale_relerr={rel_scale:.2e} "
        f"|dq|<=1 {frac_le1 * 100:.2f}% max|dq|={int(dq.max())}"
    )
    assert cos >= 0.9999, f"kernel diverged: cos={cos:.7f}"
    assert rel_scale <= 1e-3, f"scale rel err {rel_scale:.2e} > 1e-3"
    assert frac_le1 >= 0.995, f"only {frac_le1 * 100:.2f}% within |dq|<=1"


def test_eager_matches_itself_and_rejects_bad_width():
    torch.manual_seed(7)
    x = torch.randn(16, 512, dtype=torch.bfloat16)
    a, sa = ops.swiglu_convrot_int8_eager(x)
    b, sb = ops.swiglu_convrot_int8_eager(x)
    assert torch.equal(a, b) and torch.equal(sa, sb)
    try:
        ops.swiglu_convrot_int8_eager(torch.randn(4, 300))
    except ValueError:
        pass
    else:
        raise AssertionError("non-multiple-of-256 width must raise")


def test_fallback_path_is_used_for_non_bf16():
    _require_cuda()
    x = torch.randn(8, 512, device="cuda", dtype=torch.float32)
    xq, s = ops.swiglu_convrot_int8(x)
    rq, rs = ops.swiglu_convrot_int8_eager(x)
    assert torch.equal(xq, rq) and torch.allclose(s, rs)


# ---------------------------------------------------------------------------
# Performance + VRAM
# ---------------------------------------------------------------------------

def test_fc2_rotated_lora_matches_bf16():
    _require_cuda()
    from rot_lora_ops import load_rot_lora_cuda_lib, pre_rotate_lora_down, rot_int8_lora_down

    assert load_rot_lora_cuda_lib() is not None
    rng = torch.Generator(device="cuda").manual_seed(14336)
    kw = {"device": "cuda", "dtype": torch.bfloat16, "generator": rng}
    fc1 = torch.randn(128, 2 * K_DEFAULT, **kw)
    a = torch.randn(64, K_DEFAULT, **kw) * 0.02
    b = torch.randn(5376, 64, **kw) * 0.02
    gate, up = fc1.float().chunk(2, dim=-1)
    act = (F.silu(gate) * up).to(fc1.dtype)
    reference = F.linear(F.linear(act, a), b)

    x_q, x_scale = ops.swiglu_convrot_int8(fc1)
    a_rot = pre_rotate_lora_down(a, group_size=256)
    actual = F.linear(rot_int8_lora_down(x_q, x_scale, a_rot, backend="cuda"), b)
    cos = float(F.cosine_similarity(actual.float().flatten(), reference.float().flatten(), dim=0))
    print(f"\n[Track E5a] fc2 LoRA cos vs BF16={cos:.7f}")
    assert cos >= 0.999


def _bench(fn, reps=8):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(reps):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / reps


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_kitchen_quantizer_matches_dll():
    _require_cuda()
    from unittest.mock import patch

    if ops._kitchen_swiglu_quantizer() is None:
        pytest.skip("installed Comfy Kitchen has no fused SwiGLU quantizer")
    torch.manual_seed(29)
    x = torch.randn(2, 19, 2 * K_DEFAULT, dtype=torch.bfloat16, device="cuda")
    ref_q, ref_s = ops.swiglu_convrot_int8(x, allow_eager_fallback=False)
    with patch.object(ops, "_swiglu_convrot_int8_cuda", side_effect=AssertionError("expected Kitchen")):
        q, s = ops.swiglu_convrot_int8(x, prefer_kitchen=True, allow_eager_fallback=False)
    assert q.shape == ref_q.shape and q.dtype == torch.int8
    assert s.shape == ref_s.shape and s.dtype == torch.float32
    assert (q.short() - ref_q.short()).abs().max().item() <= 1
    torch.testing.assert_close(s, ref_s, rtol=1e-3, atol=1e-8)
    with patch.object(ops, "_kitchen_swiglu_quantizer", return_value=None):
        fallback_q, fallback_s = ops.swiglu_convrot_int8(x, prefer_kitchen=True, allow_eager_fallback=False)
    torch.testing.assert_close(fallback_q, ref_q)
    torch.testing.assert_close(fallback_s, ref_s)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_speedup_and_vram_vs_two_pass():
    _require_cuda()
    m = 8192
    x = torch.randn(m, 2 * K_DEFAULT, device="cuda", dtype=torch.bfloat16)

    def two_pass():
        g, u = x.chunk(2, dim=-1)
        y = (F.silu(g.float()) * u.float()).to(torch.bfloat16)   # lands in HBM
        yrot = ops.convrot256_eager(y)                            # read back
        s = (yrot.abs().amax(-1, keepdim=True) / 127.0).clamp_min(1e-8)
        return torch.round(yrot / s).clamp_(-127.0, 127.0).to(torch.int8), s

    def fused():
        return ops.swiglu_convrot_int8(x)

    ms, peak = {}, {}
    for tag, fn in (("two-pass", two_pass), ("fused", fused)):
        out = fn()
        torch.cuda.synchronize()
        del out
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        ms[tag] = _bench(fn)
        peak[tag] = torch.cuda.max_memory_allocated() / 2 ** 20

    speedup = ms["two-pass"] / ms["fused"]
    drop = peak["two-pass"] - peak["fused"]
    print(
        f"\n[Track E5a] M={m} K={K_DEFAULT}: two-pass {ms['two-pass']:.2f} ms / "
        f"{peak['two-pass']:.0f} MiB -> fused {ms['fused']:.2f} ms / {peak['fused']:.0f} MiB "
        f"= {speedup:.2f}x, -{drop:.0f} MiB"
    )
    assert speedup >= 1.8, f"only {speedup:.2f}x faster than two-pass"
    assert drop >= 220.0, f"peak VRAM only dropped {drop:.0f} MiB"
    del x
    torch.cuda.empty_cache()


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
        test_backend_is_cuda_dll,
        test_convrot256_is_orthonormal,
        test_kernel_matches_eager_reference,
        test_eager_matches_itself_and_rejects_bad_width,
        test_fallback_path_is_used_for_non_bf16,
        test_fc2_rotated_lora_matches_bf16,
        test_kitchen_quantizer_matches_dll,
        test_speedup_and_vram_vs_two_pass,
    ):
        _run(f)
    print(f"\nALL TRACK E5a TESTS PASSED in {time.time() - t0:.1f}s")
