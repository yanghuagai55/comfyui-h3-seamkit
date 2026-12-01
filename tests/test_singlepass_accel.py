# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for single-pass 1080p acceleration: hybrid INT8 probe, singlepass_15_fast, Morton-safe StepCache."""

from __future__ import annotations

import os
import sys
import types

import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_COMFY_ROOT = os.path.dirname(os.path.dirname(_REPO_ROOT))
for p in (_REPO_ROOT, _COMFY_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import chunked_sage as cs
from seamkit_ext import step_cache as scache
from seamkit_ext import step_schedule as ssched


def test_singlepass_15_fast_schedule():
    assert "singlepass_15_fast" in ssched.STEP_PROFILES
    d_high = ssched.resolve_step_decision(
        "singlepass_15_fast", "", cur_sigma=0.98, base_tau=1.30, base_aug=64, base_schedule="uniform"
    )
    d_mid = ssched.resolve_step_decision(
        "singlepass_15_fast", "", cur_sigma=0.86, base_tau=1.30, base_aug=64, base_schedule="uniform"
    )
    d_low = ssched.resolve_step_decision(
        "singlepass_15_fast", "", cur_sigma=0.65, base_tau=1.30, base_aug=64, base_schedule="uniform"
    )
    d_end = ssched.resolve_step_decision(
        "singlepass_15_fast", "", cur_sigma=0.46, base_tau=1.30, base_aug=64, base_schedule="uniform"
    )
    assert d_high is not None and not d_high.force_dense and d_high.tau <= 1.20 and d_high.token_aug >= 64
    assert d_mid is not None and not d_mid.force_dense and d_mid.layer_schedule == "u_shape_balanced" and d_mid.token_aug >= 64
    assert d_low is not None and not d_low.force_dense and d_low.layer_schedule == "uniform" and d_low.extra_dense_spec == "0-1,48-49"
    assert d_end is not None and d_end.force_dense
    print(f"[PASS] singlepass_15_fast: high={d_high.tau}/{d_high.layer_schedule}, mid={d_mid.tau}/{d_mid.layer_schedule}, low={d_low.tau}/{d_low.extra_dense_spec}, end=dense")


def test_hybrid_keep_b0_probe():
    import comfy.quant_ops as qops
    from comfy_kitchen.tensor import TensorWiseINT8Layout

    def _make_bf16_block():
        lin = torch.nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)
        return types.SimpleNamespace(attn=types.SimpleNamespace(qkv_proj=lin), mlp=types.SimpleNamespace(fc1=lin))

    def _make_int8_block():
        qdata = torch.zeros((256, 256), dtype=torch.int8)
        scale = torch.ones((256, 1), dtype=torch.float32)
        params = TensorWiseINT8Layout.Params(
            scale=scale, orig_dtype=torch.bfloat16, orig_shape=(256, 256), convrot=True, convrot_groupsize=256
        )
        qt = qops.QuantizedTensor(qdata, "TensorWiseINT8Layout", params)
        lin = types.SimpleNamespace(weight=qt)
        return types.SimpleNamespace(attn=types.SimpleNamespace(qkv_proj=lin), mlp=types.SimpleNamespace(fc1=lin))

    blocks = [_make_bf16_block(), _make_bf16_block(), _make_int8_block(), _make_int8_block(), _make_bf16_block()]
    assert not cs._block_qkv_supports_a2(blocks[0], True)
    assert not cs._block_qkv_supports_a2(blocks[4], True)
    assert cs._block_qkv_supports_a2(blocks[2], True)
    assert any(cs._block_qkv_supports_a2(b, True) for b in blocks)
    assert any(cs._is_int8_tensorwise(getattr(b.mlp.fc1, "weight", None)) for b in blocks)
    print("[PASS] hybrid keepB0-1-49 per-block & whole-model INT8 probe")


def test_step_cache_morton_canonical_replay():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = scache.StepCacheConfig(mode="fbcache", threshold=0.10, max_consecutive_hits=2, metric_stride=4, col_stride=4)
    cache = scache.H3StepCache(cfg)
    sigmas = torch.linspace(1.0, 0.0, 16)

    S, D = 256, 64
    va, vb = 32, 224
    perm = torch.randperm(vb - va, device=dev)
    inv = torch.argsort(perm)
    morton = (va, vb, inv)

    torch.manual_seed(0)
    h_in_canon = torch.randn(S, D, device=dev, dtype=torch.bfloat16)
    b0_delta = torch.randn(S, D, device=dev, dtype=torch.bfloat16) * 0.2
    tail_delta = torch.randn(S, D, device=dev, dtype=torch.bfloat16) * 0.5

    key = cache.make_stream_key(h_in_canon, {"cond_or_uncond": [0]})

    # Step 2 (full step, NO Morton)
    h0 = h_in_canon.clone()
    ind_before = cache.sample_indicator(h0, None)
    h0_after = h0 + b0_delta
    ind_step2 = cache.sample_indicator(h0_after, None) - ind_before
    hit2, _, _ = cache.try_replay(key, ind_step2, float(sigmas[2]), sigmas, h0_after, None)
    assert not hit2
    anchor = cache.snapshot_anchor(h0_after, None)
    h0_final = h0_after + tail_delta
    cache.store_full_step(key, ind_step2, float(sigmas[2]), h0_final, anchor)

    # Step 3 (WITH Morton permutation, nearly identical Block-0 residual -> MUST HIT and return canonical order!)
    h1_perm = h_in_canon.clone()
    h1_perm[va:vb] = h1_perm[va:vb].index_select(0, perm)
    ind_before1 = cache.sample_indicator(h1_perm, morton)
    # Apply exact same b0_delta in permuted order
    b0_perm = b0_delta.clone()
    b0_perm[va:vb] = b0_perm[va:vb].index_select(0, perm)
    h1_after_perm = h1_perm + b0_perm
    ind_step3 = cache.sample_indicator(h1_after_perm, morton) - ind_before1

    hit3, kind3, score3 = cache.try_replay(key, ind_step3, float(sigmas[3]), sigmas, h1_after_perm, morton)
    assert hit3 and kind3 == "fbcache" and score3 < 1e-4, f"Expected exact hit, got {hit3}, {kind3}, {score3}"
    expected = h_in_canon + b0_delta + tail_delta
    max_diff = (h1_after_perm.float() - expected.float()).abs().max().item()
    assert max_diff < 1e-2, f"Morton canonical replay mismatch: {max_diff}"
    print(f"[PASS] Morton-safe canonical replay across dense->morton transition (max_diff={max_diff:.6f})")


def test_step_cache_chebyshev_spectrum_forecast():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = scache.StepCacheConfig(mode="spectrum", threshold=0.20, max_consecutive_hits=2, metric_stride=4, col_stride=4)
    cache = scache.H3StepCache(cfg)
    sigmas = torch.linspace(1.0, 0.0, 16)
    S, D = 128, 32

    torch.manual_seed(1)
    A = torch.randn(S, D, device=dev, dtype=torch.bfloat16)
    B = torch.randn(S, D, device=dev, dtype=torch.bfloat16) * 0.5
    C = torch.randn(S, D, device=dev, dtype=torch.bfloat16) * 0.3

    def true_tail(s_val: float) -> torch.Tensor:
        return (A.float() + s_val * B.float() + (s_val ** 2) * C.float()).to(torch.bfloat16)

    h_base = torch.randn(S, D, device=dev, dtype=torch.bfloat16)
    key = cache.make_stream_key(h_base, {"cond_or_uncond": [0]})
    ind_const = torch.ones(S // 4, D // 4, dtype=torch.float32)

    # Feed 3 full anchor steps (indices 0, 1, 2 -> step 0,1 outside window, force store at 0, 1, 2)
    for idx in (0, 1, 2):
        sv = float(sigmas[idx])
        h_b0 = h_base.clone()
        cache.try_replay(key, ind_const * (1.0 + 0.5 * idx), sv, sigmas, h_b0, None)
        anc = cache.snapshot_anchor(h_b0, None)
        cache.store_full_step(key, ind_const, sv, h_b0 + true_tail(sv), anc)

    # Step 3 (inside window, matching indicator -> MUST hit with 'spectrum')
    sv3 = float(sigmas[3])
    h3 = h_base.clone()
    hit3, kind3, _ = cache.try_replay(key, ind_const, sv3, sigmas, h3, None)
    assert hit3 and kind3 == "spectrum", f"Expected spectrum hit, got {hit3}, {kind3}"
    pred_tail = (h3 - h_base).float()
    gold_tail = true_tail(sv3).float()
    cos_spec = torch.nn.functional.cosine_similarity(pred_tail.flatten(), gold_tail.flatten(), dim=0).item()
    # Compare against naive constant last-step tail (sigmas[2])
    cos_const = torch.nn.functional.cosine_similarity(true_tail(float(sigmas[2])).float().flatten(), gold_tail.flatten(), dim=0).item()
    assert cos_spec > 0.999, f"Spectrum quadratic forecast cos too low: {cos_spec}"
    assert cos_spec >= cos_const, f"Spectrum ({cos_spec}) should beat constant ({cos_const})"

    # Non-monotonic sigma (new sampling run) must reset history cleanly!
    h_new = h_base.clone()
    hit_new, kind_new, _ = cache.try_replay(key, ind_const, 0.95, sigmas, h_new, None)
    assert not hit_new and kind_new == "cold", f"Expected cold reset on new run, got {hit_new}, {kind_new}"
    print(f"[PASS] Chebyshev Spectrum forecast: cos={cos_spec:.6f} (vs const={cos_const:.6f}) + non-monotonic reset OK")


def test_dense_bf16_streaming_multi_hc_parity():
    """Regression test: BF16 dense streaming (`keepB0-1-49`) must NOT alias `x` across head groups `hc >= 2`."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16
    torch.manual_seed(42)
    s, hidden, heads, head_dim = 256, 256, 4, 128
    inner = heads * head_dim

    qkv = torch.nn.Linear(hidden, 3 * inner, bias=True, device=dev, dtype=dtype)
    out_p = torch.nn.Linear(inner, hidden, bias=True, device=dev, dtype=dtype)
    # Give non-trivial weight scale so any in-place `x` mutation blows up immediately
    with torch.no_grad():
        qkv.weight.mul_(0.5)
        out_p.weight.mul_(0.5)

    attn = types.SimpleNamespace(
        heads=heads,
        head_dim=head_dim,
        qkv_proj=qkv,
        out_proj=out_p,
        q_norm=torch.nn.RMSNorm(head_dim, eps=1e-6, device=dev, dtype=dtype),
        k_norm=torch.nn.RMSNorm(head_dim, eps=1e-6, device=dev, dtype=dtype),
    )
    block = types.SimpleNamespace(
        norm1=torch.nn.RMSNorm(hidden, eps=1e-6, device=dev, dtype=dtype),
        attn=attn,
    )
    x0 = torch.randn(s, hidden, device=dev, dtype=dtype)
    shift_msa = torch.randn(2, hidden, device=dev, dtype=dtype) * 0.1
    scale_msa = torch.randn(2, hidden, device=dev, dtype=dtype) * 0.1
    gate_msa = torch.ones(2, hidden, device=dev, dtype=dtype) * 0.8
    mod_segments = [(0, 32, 0), (32, s, 1)]

    x_exact = x0.clone()
    cs._run_chunked_attention_dense(
        block, attn, x_exact, shift_msa, scale_msa, gate_msa, mod_segments,
        rope_freqs=None, w_qkv=qkv.weight, b_qkv=qkv.bias,
        head_chunks=1, token_chunk=64, eff_mode="exact",
    )

    for hc in (2, 4):
        x_stream = x0.clone()
        cs._run_chunked_attention_dense(
            block, attn, x_stream, shift_msa, scale_msa, gate_msa, mod_segments,
            rope_freqs=None, w_qkv=qkv.weight, b_qkv=qkv.bias,
            head_chunks=hc, token_chunk=64, eff_mode="streaming",
        )
        diff = (x_stream.float() - x_exact.float()).abs().max().item()
        cos = torch.nn.functional.cosine_similarity(
            x_stream.float().flatten(), x_exact.float().flatten(), dim=0
        ).item()
        assert cos > 0.9999 and diff < 0.05, (
            f"BF16 dense streaming hc={hc} diverged from exact! cos={cos:.6f}, max_diff={diff:.4f}"
        )
        print(f"[PASS] BF16 dense streaming hc={hc} vs exact: cos={cos:.6f}, max_diff={diff:.5f}")


if __name__ == "__main__":
    test_singlepass_15_fast_schedule()
    test_hybrid_keep_b0_probe()
    test_step_cache_morton_canonical_replay()
    test_step_cache_chebyshev_spectrum_forecast()
    test_dense_bf16_streaming_multi_hc_parity()
    print("ALL test_singlepass_accel TESTS PASSED!")
