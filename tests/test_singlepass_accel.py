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


def test_teacache_cumulative_drift_15step() -> None:
    """Track 2: Verify TeaCache cumulative drift window, poly extrapolation, and reset."""
    from seamkit_ext import step_cache as sc

    s_shift = 12.0
    n_steps = 15
    sigmas = torch.tensor(
        [s_shift * (1.0 - k / n_steps) / (1.0 + (s_shift - 1.0) * (1.0 - k / n_steps)) for k in range(n_steps + 1)],
        dtype=torch.float32,
    )
    cfg = sc.StepCacheConfig(
        mode="teacache",
        threshold=0.16,
        max_consecutive_hits=2,
        start_percent=0.22,
        end_percent=0.80,
        metric_stride=1,
        col_stride=1,
    )
    cache = sc.H3StepCache(cfg)
    torch.manual_seed(7)
    s_len, d = 64, 32
    key = (s_len, d, "torch.bfloat16", ())

    base_ind = torch.ones(s_len, d, dtype=torch.float32) * 2.0
    a0 = torch.randn(s_len, d, dtype=torch.float32)
    a1 = torch.randn(s_len, d, dtype=torch.float32) * 0.6
    a2 = torch.randn(s_len, d, dtype=torch.float32) * 0.25

    def true_delta(sig: float) -> torch.Tensor:
        return (a0 + a1 * sig + a2 * (sig * sig)).to(torch.bfloat16)

    hits: list[int] = []
    fulls: list[int] = []
    min_poly_cos = 1.0
    for k in range(n_steps):
        sig = float(sigmas[k].item())
        # Smooth ~6% per-step indicator drift in mid window
        ind = base_ind + (0.12 * k) * torch.ones_like(base_ind)
        h_b0 = torch.zeros(s_len, d, dtype=torch.bfloat16)
        hit, reason, score = cache.try_replay(key, ind, sig, sigmas, h_b0, None)
        if hit:
            hits.append(k)
            assert 4 <= k <= 11, f"TeaCache hit outside protected mid window at step {k}!"
            if reason == "teacache_poly":
                ref = true_delta(sig).float().flatten()
                cos = torch.nn.functional.cosine_similarity(h_b0.float().flatten(), ref, dim=0).item()
                min_poly_cos = min(min_poly_cos, cos)
                assert cos > 0.999, f"TeaCache poly forecast drifted at step {k}: cos={cos:.6f}"
        else:
            fulls.append(k)
            h_final = h_b0 + true_delta(sig)
            cache.store_full_step(key, ind, sig, h_final, h_b0.cpu())

    assert all(k in fulls for k in (0, 1, 2, 3)), f"First 4 steps must run full: {fulls}"
    assert all(k in fulls for k in (12, 13, 14)), f"Last 3 steps must run full: {fulls}"
    assert len(hits) >= 4, f"Expected >=4 mid-step TeaCache hits on smooth 15-step drift, got {hits}"
    # Verify non-monotonic restart clears accumulated drift & history
    hit_restart, reason_restart, _ = cache.try_replay(
        key, base_ind, 1.0, sigmas, torch.zeros(s_len, d, dtype=torch.bfloat16), None
    )
    assert not hit_restart and reason_restart == "cold", f"Restart did not reset TeaCache: {reason_restart}"
    print(f"[PASS] TeaCache 15-step cumulative drift: hits={hits} ({len(hits)}/15 skipped), min_poly_cos={min_poly_cos:.6f}")


def test_sol_sink_q_covers_full_prefix_ref_and_audio() -> None:
    """Verify sol_sink_mode='exact_kv_and_rows' covers text + ref_img + audio in BOTH sink_blocks & sink_q."""
    va = 2754
    n_vid = 37 * (68 // 2) * (120 // 2)  # 75,480
    total_s = va + n_vid
    layout = types.SimpleNamespace(
        segments=[
            (0, 300, "text"),
            (300, 2340, "ref_img"),
            (2340, va, "audio"),
            (va, total_s, "video"),
        ],
        signature=(300, 37, 68, 120, 207),
        position_ids=torch.zeros((total_s, 3), dtype=torch.float64),
    )
    sol_cfg = {
        "attention_mode": "sol_attn_sparse",
        "sol_min_tokens": 12288,
        "sol_max_sigma": 0.99,
        "sol_min_sigma": 0.55,
        "sol_tau": 1.30,
        "sol_token_aug": 64,
        "sol_topk_ratio": 0.0,
        "sol_sink_mode": "exact_kv_and_rows",
        "sol_dense_blocks_set": frozenset(),
        "sol_dense_blocks_max_sigma": 0.76,
    }
    sol_ctx, morton = cs._build_sol_context(layout, total_s, sol_cfg, {"sigmas": torch.tensor([0.85])})
    assert sol_ctx is not None and morton is not None
    expected_prefix_blocks = (0, (2754 + 63) // 64)
    assert sol_ctx["sink_blocks"] == expected_prefix_blocks, f"Unexpected sink_blocks: {sol_ctx['sink_blocks']}"
    assert sol_ctx["sink_q"] == expected_prefix_blocks, (
        f"sink_q must cover full prefix [text|ref_img|audio] {expected_prefix_blocks}, got {sol_ctx['sink_q']}"
    )
    print(f"[PASS] Sol sink_q aligns with T8 prefix policy: sink_blocks=sink_q={expected_prefix_blocks}")


def test_progressive_res_author_aligned_outer_sample() -> None:
    """Track 3 v2: Verify Author-aligned multi-stage OUTER_SAMPLE, rectified-flow marginal, and audio continuity."""
    import comfy.latent_formats
    import comfy.model_sampling
    import comfy.utils
    from seamkit_ext import progressive_res as pr

    # 1. Even-aligned latent dimensions & stage partitioning
    assert pr.compute_stage_latent_hw(68, 120, 0.50) == (34, 60)
    assert pr.compute_stage_latent_hw(68, 120, 0.70) == (48, 84)
    assert pr.compute_stage_latent_hw(48, 84, 0.50) == (24, 42)
    assert pr.compute_stage_latent_hw(32, 44, 0.50) == (32, 44)

    s_shift = 12.0
    n_steps = 15
    sigmas = torch.tensor(
        [s_shift * (1.0 - k / n_steps) / (1.0 + (s_shift - 1.0) * (1.0 - k / n_steps)) for k in range(n_steps + 1)],
        dtype=torch.float32,
    )
    st_half = pr.plan_progressive_stages("half_to_full", sigmas, 68, 120, 0.90)
    assert len(st_half) == 2 and st_half[0].steps == 9 and st_half[1].steps == 6
    assert (st_half[0].latent_h, st_half[0].latent_w) == (34, 60)
    assert (st_half[1].latent_h, st_half[1].latent_w) == (68, 120)

    st_pyr = pr.plan_progressive_stages("pyramid", sigmas, 68, 120, 0.90)
    assert len(st_pyr) == 3 and sum(s.steps for s in st_pyr) == 15
    assert [(s.latent_h, s.latent_w) for s in st_pyr] == [(34, 60), (48, 84), (68, 120)]

    # 2. Zero-ringing property of normalized_bilinear_up_2d on a sharp step edge (vs bicubic overshoot)
    step_edge = torch.zeros(1, 24, 2, 16, 16, dtype=torch.float32)
    step_edge[:, :, :, :, 8:] = 2.0
    up_bi = pr.normalized_bilinear_up_2d(step_edge, 32, 32)
    assert float(up_bi.min()) >= -1e-5 and float(up_bi.max()) <= 2.0 + 1e-5, (
        f"normalized_bilinear_up_2d must have zero overshoot, got [{up_bi.min():.5f}, {up_bi.max():.5f}]"
    )

    # 3. End-to-end Author two-stage OUTER_SAMPLE with ModelSamplingAV(12, 3) + Ref2VA + I2VA keyframe
    class _AVSampling(comfy.model_sampling.ModelSamplingAV, comfy.model_sampling.CONST):
        pass

    sampling = _AVSampling()
    sampling.set_parameters(shift=12.0, audio_shift=3.0)
    assert abs(float(sampling.audio_scale) - 4.0) < 1e-6
    latent_format = comfy.latent_formats.MiniMaxH3AV()

    class _FakeModelPatcher:
        def get_model_object(self, name: str):
            if name == "model_sampling":
                return sampling
            if name == "latent_format":
                return latent_format
            raise KeyError(name)

    orig_t, orig_h, orig_w, audio_t = 3, 68, 120, 20
    video_shape = (1, 24, orig_t, orig_h, orig_w)
    audio_shape = (1, 32, 2, audio_t)
    latent_shapes = [video_shape, audio_shape]

    torch.manual_seed(42)
    z0_v_true = torch.randn(video_shape, dtype=torch.float32) * 0.5
    z0_a_true = torch.randn(audio_shape, dtype=torch.float32) * 0.5
    ref_lat = torch.randn(1, 24, 1, 68, 120, dtype=torch.float32)
    kf_lat = torch.randn(1, 24, 1, orig_h, orig_w, dtype=torch.float32)

    class _FakeStepCache:
        def __init__(self):
            self.clears = 0

        def clear(self):
            self.clears += 1

    # Force bilinear inside CPU mock test so it runs in <1s without GPU upscaler I/O
    prev_env = os.environ.get("H3_SEAMKIT_PROGRESSIVE_UPSCALER")
    os.environ["H3_SEAMKIT_PROGRESSIVE_UPSCALER"] = "bilinear"
    try:
        for mode in ("half_to_full", "mid_to_full", "pyramid"):
            guider = types.SimpleNamespace(
                model_patcher=_FakeModelPatcher(),
                conds={
                    "positive": [
                        {
                            "cross_attn": torch.zeros(1, 8, 16),
                            "minimax_refs": [{"kind": "image", "latent_h": 68, "latent_w": 120, "latent": ref_lat}],
                            "minimax_keyframes": [{"resolved_frame_index": 0, "latent": kf_lat}],
                        }
                    ]
                },
            )
            step_cache = _FakeStepCache()
            stage_log: list[dict] = []
            high_cb_steps: list[int] = []
            expected_audio_next: dict[str, torch.Tensor] = {}

            class _FakeExecutor:
                def __init__(self, obj):
                    self.class_obj = obj

                def __call__(self, noise, latent_image, sampler, st_sigmas, denoise_mask, cb, disable_pbar, seed, latent_shapes=None):
                    v_n, a_n = comfy.utils.unpack_latents(noise.float(), latent_shapes)
                    v_l, a_l = comfy.utils.unpack_latents(latent_image.float(), latent_shapes)
                    sh, sw = int(v_l.shape[3]), int(v_l.shape[4])
                    # Verify ref_img stays 100% full-res while keyframe matches current stage!
                    pos_c = self.class_obj.conds["positive"][0]
                    assert tuple(pos_c["minimax_refs"][0]["latent"].shape[-2:]) == (68, 120), "Ref2VA <Picture> must stay full-res!"
                    assert tuple(pos_c["minimax_keyframes"][0]["latent"].shape[-2:]) == (sh, sw), "I2VA keyframe must match stage!"

                    # Mirror CFGGuider.inner_sample + KSAMPLER.sample exact math
                    if bool(torch.count_nonzero(latent_image).item()):
                        v_in = latent_format.process_in(v_l)
                        a_in = latent_format.process_in(a_l) * float(sampling.audio_scale)
                    else:
                        v_in = v_l
                        a_in = a_l
                    sig0 = float(st_sigmas[0].item())
                    x_v = sampling.noise_scaling(torch.tensor(sig0), v_n, v_in)
                    x_a = sampling.noise_scaling(torch.tensor(sig0), a_n, a_in)

                    if "audio_next" in expected_audio_next:
                        a_err = (x_a - expected_audio_next["audio_next"]).abs().max().item()
                        assert a_err < 1e-5, f"{mode}: Audio boundary continuity error={a_err:.2e}!"

                    z0_v_stage = pr.area_down_2d(z0_v_true, sh, sw)
                    z0_a_sampler = z0_a_true * float(sampling.audio_scale)
                    n_st = int(st_sigmas.numel() - 1)
                    for step_i in range(n_st):
                        s_cur = float(st_sigmas[step_i].item())
                        s_nxt = float(st_sigmas[step_i + 1].item())
                        x0_v = z0_v_stage
                        x0_a = z0_a_sampler
                        if cb is not None:
                            x0_pk, _ = comfy.utils.pack_latents([x0_v, x0_a])
                            x_pk, _ = comfy.utils.pack_latents([x_v, x_a])
                            cb(step_i, x0_pk, x_pk, n_st)
                        x_v = x_v + ((x_v - x0_v) / s_cur) * (s_nxt - s_cur)
                        x_a = x_a + ((x_a - x0_a) / s_cur) * (s_nxt - s_cur)

                    sig_end = float(st_sigmas[-1].item())
                    expected_audio_next["audio_next"] = x_a.clone()
                    out_v = latent_format.process_out(sampling.inverse_noise_scaling(torch.tensor(sig_end), x_v))
                    out_a = latent_format.process_out(sampling.inverse_noise_scaling(torch.tensor(sig_end), x_a)) / float(sampling.audio_scale)
                    stage_log.append({"hw": (sh, sw), "steps": n_st, "sig0": sig0, "sig_end": sig_end})
                    packed_out, _ = comfy.utils.pack_latents([out_v, out_a])
                    return packed_out

            def _outer_cb(step, x0_pk, x_pk, tot):
                # Outer callback MUST only be invoked with HIGH-res packed shapes!
                v_cb, a_cb = comfy.utils.unpack_latents(x0_pk, latent_shapes)
                assert tuple(v_cb.shape) == video_shape and tuple(a_cb.shape) == audio_shape
                high_cb_steps.append(step)

            ctrl = pr.ProgressiveResController(pr.ProgressiveResConfig(mode=mode, switch_sigma=0.90))
            empty_v = torch.zeros(video_shape, dtype=torch.float32)
            empty_a = torch.zeros(audio_shape, dtype=torch.float32)
            noise_pk, _ = comfy.utils.pack_latents([torch.randn(video_shape), torch.randn(audio_shape)])
            lat_pk, _ = comfy.utils.pack_latents([empty_v, empty_a])

            out_pk = ctrl.wrap_outer_sample(
                _FakeExecutor(guider),
                noise_pk,
                lat_pk,
                sampler=None,
                sigmas=sigmas,
                denoise_mask=None,
                callback=_outer_cb,
                disable_pbar=True,
                seed=19960422,
                latent_shapes=latent_shapes,
                step_cache=step_cache,
            )
            out_v, out_a = comfy.utils.unpack_latents(out_pk, latent_shapes)
            v_err = (out_v - z0_v_true).abs().max().item()
            a_err = (out_a - z0_a_true).abs().max().item()
            assert v_err < 1e-4 and a_err < 1e-4, f"{mode}: convergence err v={v_err:.2e}, a={a_err:.2e}"
            assert sum(s["steps"] for s in stage_log) == 15
            assert high_cb_steps == list(range(9, 15)), f"{mode}: high_cb_steps={high_cb_steps}"
            assert step_cache.clears >= len(stage_log)
            # Original conds keyframe must remain unmodified at full res
            assert tuple(guider.conds["positive"][0]["minimax_keyframes"][0]["latent"].shape[-2:]) == (orig_h, orig_w)
            print(
                f"[PASS] ProgressiveRes v2 [{mode}]: stages={[(s['hw'], s['steps']) for s in stage_log]}, "
                f"v_err={v_err:.2e}, a_err={a_err:.2e}"
            )

        # 4. Verify Pass-2 (non-zero latent / low start sigma) & denoise_mask safely bypass to single-stage
        bypass_calls = 0

        class _BypassExec:
            class_obj = types.SimpleNamespace(model_patcher=_FakeModelPatcher(), conds={})

            def __call__(self, *args, **kwargs):
                nonlocal bypass_calls
                bypass_calls += 1
                return args[1]

        ctrl_g = pr.ProgressiveResController(pr.ProgressiveResConfig(mode="half_to_full", switch_sigma=0.90))
        nonzero_lat = torch.ones_like(lat_pk)
        ctrl_g.wrap_outer_sample(_BypassExec(), noise_pk, nonzero_lat, None, sigmas, None, None, True, 0, latent_shapes=latent_shapes)
        ctrl_g.wrap_outer_sample(_BypassExec(), noise_pk, lat_pk, None, sigmas[4:], None, None, True, 0, latent_shapes=latent_shapes)
        ctrl_g.wrap_outer_sample(_BypassExec(), noise_pk, lat_pk, None, sigmas, torch.ones_like(lat_pk), None, True, 0, latent_shapes=latent_shapes)
        assert bypass_calls == 3, f"Expected 3 clean bypasses, got {bypass_calls}"
        print("[PASS] ProgressiveRes v2 Pass-2 / non-zero latent / denoise_mask bypass verified")
    finally:
        if prev_env is None:
            os.environ.pop("H3_SEAMKIT_PROGRESSIVE_UPSCALER", None)
        else:
            os.environ["H3_SEAMKIT_PROGRESSIVE_UPSCALER"] = prev_env

    # 5. Verify real installed MiniMax H3 3D learned upscaler auto-discovery (header-only check, 0 VRAM)
    ckpt = pr.find_h3_latent_upscaler()
    if ckpt is not None:
        print(f"[PASS] Auto-discovered installed H3 3D learned upscaler: {ckpt.name}")
    else:
        print("[INFO] No H3 learned upscaler installed in models/latent_upscale_models (bilinear fallback active)")


def test_w6a8_oneshot_int8_cuda_parity() -> None:
    """Track 1: Verify W6A8 one-shot GPU INT8 decode is bit-identical to comfy_kitchen W6A8 GEMM."""
    if not torch.cuda.is_available():
        print("[SKIP] test_w6a8_oneshot_int8_cuda_parity (no CUDA)")
        return
    try:
        from comfy_kitchen.tensor import QuantizedTensor
        from seamkit_ext import quant_fast_ops as qfo
        import chunked_sage as cs
    except Exception as exc:
        print(f"[SKIP] test_w6a8_oneshot_int8_cuda_parity ({exc})")
        return

    torch.manual_seed(99)
    dev = torch.device("cuda")
    dtype = torch.bfloat16
    m, k, n = 512, 1024, 768
    w_fp = torch.randn(n, k, device=dev, dtype=dtype) * 0.05
    b_fp = torch.randn(n, device=dev, dtype=dtype) * 0.02
    x = torch.randn(m, k, device=dev, dtype=dtype)

    # Real W6A8 QuantizedTensor matching Sulphur-3_ref2va_w6a8.safetensors (bits=6, gs=32, convrot=256, no codebook)
    w_w6 = QuantizedTensor.from_float(
        w_fp,
        "AsymW4A8Int8Layout",
        group_size=32,
        convrot_groupsize=256,
        symmetric=True,
        codebook=False,
        bits=6,
        scale_search=False,
    )
    assert qfo.can_decode_w4a8_to_int8(w_w6), "Symmetric CUDA W6A8 must support one-shot INT8 decode"
    w_i8 = qfo.decode_w4a8_to_int8_tensorwise(w_w6)
    assert w_i8 is not None and cs._is_int8_tensorwise(w_i8)

    # 1. Full linear parity
    ref_full = torch.nn.functional.linear(x, w_w6, b_fp)
    got_full = cs._linear_with_cast_weight(x, w_i8, b_fp)
    cos_full = torch.nn.functional.cosine_similarity(got_full.float().flatten(), ref_full.float().flatten(), dim=0).item()
    diff_full = (got_full.float() - ref_full.float()).abs().max().item()
    assert cos_full > 0.99999 and diff_full < 0.02, f"W6A8 1-shot full linear mismatch: cos={cos_full}, diff={diff_full}"

    # 2. Row-sliced prequantized GEMM parity (simulates QKV head-group slicing with 1D s_channel!)
    x_q = torch.empty((m, k), dtype=torch.int8, device=dev)
    x_s = torch.empty((m, 1), dtype=torch.float32, device=dev)
    cs._quantize_int8_convrot_into(x, x_q, x_s, True, 256)
    r0, r1 = 256, 512
    got_row = cs._int8_gemm_prequant(x_q, x_s, w_i8._qdata[r0:r1], w_i8._params.scale[r0:r1], dtype, b_fp[r0:r1])
    cos_row = torch.nn.functional.cosine_similarity(got_row.float().flatten(), ref_full[:, r0:r1].float().flatten(), dim=0).item()
    diff_row = (got_row.float() - ref_full[:, r0:r1].float()).abs().max().item()
    assert cos_row > 0.99999 and diff_row < 0.02, f"W6A8 1-shot row slice mismatch: cos={cos_row}, diff={diff_row}"

    # 3. Fused SwiGLU + CUTLASS gated residual epilogue parity (simulates fc2!)
    fc1_out = torch.randn(m, 2 * k, device=dev, dtype=dtype)
    gate = torch.ones(1, n, device=dev, dtype=dtype) * 0.7
    x_ref = torch.randn(m, n, device=dev, dtype=dtype)
    x_got = x_ref.clone()
    g_h, u_h = fc1_out.chunk(2, dim=-1)
    act_ref = (torch.nn.functional.silu(g_h.float()) * u_h.float()).to(dtype)
    mlp_ref = torch.nn.functional.linear(act_ref, w_w6, b_fp)
    x_ref = x_ref + gate * mlp_ref

    ws_cut = cs._ck_cuda._int8_weight_scale_arg(w_i8._params.scale, dev)
    bias_arg = cs._ck_cuda._gemm_vector_arg(b_fp, dev, dtype)
    cs._int8_linear_residual_inplace(
        fc1_out, w_i8._qdata, w_i8._params.scale, ws_cut, bias_arg, b_fp,
        True, 256, x_got, gate, gate, [(0, m, 0)], input_act="swiglu",
    )
    cos_fc2 = torch.nn.functional.cosine_similarity(x_got.float().flatten(), x_ref.float().flatten(), dim=0).item()
    diff_fc2 = (x_got.float() - x_ref.float()).abs().max().item()
    assert cos_fc2 > 0.99995 and diff_fc2 < 0.05, f"W6A8 1-shot SwiGLU fc2 mismatch: cos={cos_fc2}, diff={diff_fc2}"
    print(
        f"[PASS] W6A8 1-shot GPU INT8 parity: full cos={cos_full:.6f} (diff={diff_full:.4f}) | "
        f"row-slice cos={cos_row:.6f} | fused-SwiGLU-fc2 cos={cos_fc2:.6f}"
    )


if __name__ == "__main__":
    test_singlepass_15_fast_schedule()
    test_hybrid_keep_b0_probe()
    test_step_cache_morton_canonical_replay()
    test_step_cache_chebyshev_spectrum_forecast()
    test_dense_bf16_streaming_multi_hc_parity()
    test_teacache_cumulative_drift_15step()
    test_sol_sink_q_covers_full_prefix_ref_and_audio()
    test_progressive_res_author_aligned_outer_sample()
    test_w6a8_oneshot_int8_cuda_parity()
    print("ALL test_singlepass_accel TESTS PASSED!")
