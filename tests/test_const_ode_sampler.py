# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 comfyui-h3-seamkit contributors
"""Unit & convergence tests for Top-1 architecture-native CONST-2M ODE sampler & preset."""

from __future__ import annotations

import asyncio
import importlib.util
import math
import pathlib
import sys
import time

import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
COMFY_ROOT = REPO_ROOT.parent.parent
if str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import comfy.model_sampling as ms
import comfy.nested_tensor as nt
import comfy.samplers as cs_samplers

from seamkit_ext import const_ode_sampler as cos_mod
from seamkit_ext import step_schedule as ss


def _load_pkg():
    spec = importlib.util.spec_from_file_location(
        "h3_seamkit_const_test_pkg",
        str(REPO_ROOT / "__init__.py"),
        submodule_search_locations=[str(REPO_ROOT)],
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["h3_seamkit_const_test_pkg"] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_h3_beta_sigmas(steps: int, shift: float = 12.0) -> torch.Tensor:
    class _H3MS(ms.ModelSamplingAV, ms.CONST):
        pass

    m = _H3MS()
    m.set_parameters(shift=shift, audio_shift=3.0)
    return cs_samplers.calculate_sigmas(m, "beta", steps)


def _make_h3_simple_sigmas(steps: int, shift: float = 12.0) -> torch.Tensor:
    class _H3MS(ms.ModelSamplingAV, ms.CONST):
        pass

    m = _H3MS()
    m.set_parameters(shift=shift, audio_shift=3.0)
    return cs_samplers.calculate_sigmas(m, "simple", steps)


def test_exact_linear_const_trajectory():
    """On a straight Rectified Flow trajectory x(s) = (1-s)*x0 + s*eps, all solvers must be exact."""
    gen = torch.Generator().manual_seed(42)
    x0 = torch.randn((1, 4, 4, 8), generator=gen, dtype=torch.float32)
    eps = torch.randn((1, 4, 4, 8), generator=gen, dtype=torch.float32)
    sigmas = _make_h3_beta_sigmas(12)

    seen_sigmas = []

    def linear_model(x, s, **_):
        sv = float(s.reshape(-1)[0])
        seen_sigmas.append(sv)
        return x0.clone()

    for solver_fn, kwargs in [
        (cos_mod.sample_h3_const_2m, {"solver_type": "midpoint", "max_order2_ratio": 1.5}),
        (cos_mod.sample_h3_const_2m, {"solver_type": "heun", "max_order2_ratio": 1.5}),
        (cos_mod.sample_h3_ipndm_v2, {"max_order2_ratio": 2.0}),
    ]:
        seen_sigmas.clear()
        out = solver_fn(linear_model, eps.clone(), sigmas, disable=True, **kwargs)
        assert len(seen_sigmas) == 12, f"Expected strictly 12 NFEs (1 NFE/step), got {len(seen_sigmas)}"
        assert abs(seen_sigmas[0] - 1.0) < 1e-6, f"Step 0 sigma must stay exact 1.0, got {seen_sigmas[0]}"
        err = (out - x0).abs().max().item()
        assert err < 1e-5, f"Straight-flow error too high ({err:.3e}) for {solver_fn.__name__} {kwargs}"
    print("[PASS] test_exact_linear_const_trajectory")


def test_curved_const_ode_beats_15step_simple_euler():
    """On a curved CONST ODE, 12-step beta + CONST-2M / IPNDM_v2 must beat 15-step simple Euler."""
    x0_true = torch.tensor([[[1.2, -0.7, 0.5, 2.0]]], dtype=torch.float64)
    eps_true = torch.tensor([[[-0.4, 0.9, -1.1, 0.3]]], dtype=torch.float64)
    amp = torch.tensor([[[0.35, -0.45, 0.25, 0.50]]], dtype=torch.float64)

    def true_x(s: float) -> torch.Tensor:
        return (1.0 - s) * x0_true + s * eps_true + amp * (s * (1.0 - s) * math.sin(3.5 * s))

    def true_dx_ds(s: float) -> torch.Tensor:
        return (eps_true - x0_true) + amp * (
            (1.0 - 2.0 * s) * math.sin(3.5 * s) + 3.5 * s * (1.0 - s) * math.cos(3.5 * s)
        )

    def curved_model(x: torch.Tensor, s_t: torch.Tensor, **_) -> torch.Tensor:
        s = float(s_t.reshape(-1)[0])
        return x - s * true_dx_ds(s)

    s_simp15 = _make_h3_simple_sigmas(15).double()
    s_beta12 = _make_h3_beta_sigmas(12).double()

    # Baseline 15-step simple Euler (max_order2_ratio=0.0 -> pure 1st-order Euler)
    out_e15 = cos_mod.sample_h3_const_2m(
        curved_model, true_x(1.0), s_simp15, disable=True, max_order2_ratio=0.0
    )
    err_e15 = (out_e15 - x0_true).norm().item()

    out_mid12 = cos_mod.sample_h3_const_2m(
        curved_model, true_x(1.0), s_beta12, disable=True, solver_type="midpoint", max_order2_ratio=1.5
    )
    err_mid12 = (out_mid12 - x0_true).norm().item()

    out_heun12 = cos_mod.sample_h3_const_2m(
        curved_model, true_x(1.0), s_beta12, disable=True, solver_type="heun", max_order2_ratio=1.5
    )
    err_heun12 = (out_heun12 - x0_true).norm().item()

    out_ab2_12 = cos_mod.sample_h3_ipndm_v2(
        curved_model, true_x(1.0), s_beta12, disable=True, max_order2_ratio=2.0
    )
    err_ab2_12 = (out_ab2_12 - x0_true).norm().item()

    print(
        f"  [ODE 12 vs 15] simple15_Euler={err_e15:.5f} | "
        f"beta12_CONST2M(mid)={err_mid12:.5f} | beta12_CONST2M(heun)={err_heun12:.5f} | beta12_IPNDM_v2={err_ab2_12:.5f}"
    )
    assert err_mid12 < err_e15 * 0.5, f"CONST-2M midpoint failed to beat 15-step Euler ({err_mid12} vs {err_e15})"
    assert err_heun12 < err_e15 * 0.5, f"CONST-2M heun failed to beat 15-step Euler ({err_heun12} vs {err_e15})"
    assert err_ab2_12 < err_e15 * 0.5, f"IPNDM_v2 failed to beat 15-step Euler ({err_ab2_12} vs {err_e15})"
    print("[PASS] test_curved_const_ode_beats_15step_simple_euler")


def test_nested_tensor_av_pack_and_node_schema():
    """Verify MiniMax H3 NestedTensor((video, audio)) compatibility and V3 node registration."""
    vid = torch.randn((1, 24, 2, 4, 4), dtype=torch.float32)
    aud = torch.randn((1, 32, 2, 16), dtype=torch.float32)
    pack = nt.NestedTensor((vid, aud))
    target = nt.NestedTensor((torch.zeros_like(vid), torch.zeros_like(aud)))
    sigmas = _make_h3_beta_sigmas(12)

    def av_model(x, s, **_):
        return target

    for solver in cos_mod.CONST_ODE_SOLVERS:
        ks = cos_mod.build_const_ode_sampler(solver=solver, max_order2_ratio=1.5)
        assert isinstance(ks, cs_samplers.KSAMPLER)
        out = ks.sampler_function(av_model, pack, sigmas, disable=True, **ks.extra_options)
        assert isinstance(out, nt.NestedTensor)
        v_out, a_out = out.unbind()
        assert v_out.shape == vid.shape and a_out.shape == aud.shape
        assert v_out.abs().max().item() < 1e-5 and a_out.abs().max().item() < 1e-5

    pkg = _load_pkg()
    node_classes = asyncio.run(pkg.comfy_entrypoint().get_node_list())
    ids = [c.define_schema().node_id for c in node_classes]
    assert "MiniMaxH3Const2MSampler" in ids
    res = cos_mod.MiniMaxH3Const2MSampler.execute("const_2m_midpoint", 1.5)
    assert isinstance(res.result[0], cs_samplers.KSAMPLER)
    print("[PASS] test_nested_tensor_av_pack_and_node_schema")


def test_singlepass_12_const_safe_schedule_knots():
    """Verify every knot of Comfy beta(0.6,0.6) 12-step and 11-step hits exact Top-1 bands."""
    assert "singlepass_12_const_safe" in ss.STEP_PROFILES
    assert "singlepass_12_const_safe" in ss.SELF_GOVERNING_PROFILES

    for n_steps in (12, 11):
        sigmas = _make_h3_beta_sigmas(n_steps)
        for k in range(n_steps):
            sig = float(sigmas[k])
            dec = ss.resolve_step_decision(
                "singlepass_12_const_safe",
                "",
                cur_sigma=sig,
                base_tau=1.3,
                base_aug=64,
                base_schedule="uniform",
            )
            assert dec is not None, f"Missing decision at step {k} (σ={sig:.4f})"
            if k == 0:
                assert dec.force_dense is True
            elif k == 1:
                assert dec.force_dense is False
                assert abs(dec.tau - 1.00) < 1e-6 and dec.token_aug == 128
                assert dec.layer_schedule == "uniform"
                assert dec.extra_dense_spec == "0-3,46-49"
                assert dec.sink_q_mode == "full"
                assert dec.q_outlier_guard >= 0.08
            elif k in (2, 3, 4):
                assert dec.force_dense is False
                assert abs(dec.tau - 1.10) < 1e-6 and dec.token_aug == 64
                assert dec.layer_schedule == "uniform"
                assert dec.sink_q_mode == "full"
                assert dec.q_outlier_guard >= 0.08
            elif k == n_steps - 1:
                assert dec.force_dense is False
                assert abs(dec.tau - 0.90) < 1e-6 and dec.token_aug == 128
                assert dec.layer_schedule == "uniform"
                assert dec.extra_dense_spec == "0-3,46-49"
                assert dec.sink_q_mode == "full"
                assert dec.q_outlier_guard >= 0.10
            else:
                assert dec.force_dense is False and dec.sink_q_mode == "full"
                assert dec.layer_schedule == "uniform" and dec.token_aug >= 64
                assert dec.q_outlier_guard >= 0.08
    print("[PASS] test_singlepass_12_const_safe_schedule_knots")


def test_singlepass_6_pika_safe_schedule_knots():
    """Verify every knot of Pika H3 Flex 6-step official sigmas hits exact P0 bands."""
    assert "singlepass_6_pika_safe" in ss.STEP_PROFILES
    assert "singlepass_6_pika_safe" in ss.SELF_GOVERNING_PROFILES
    pika_sigmas = [1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333]
    for k, sig in enumerate(pika_sigmas):
        dec = ss.resolve_step_decision(
            "singlepass_6_pika_safe",
            "",
            cur_sigma=sig,
            base_tau=1.3,
            base_aug=64,
            base_schedule="uniform",
        )
        assert dec is not None
        if k == 0:
            assert dec.force_dense is True
        elif k == 1:
            assert not dec.force_dense and abs(dec.tau - 1.00) < 1e-6 and dec.token_aug == 128
            assert dec.extra_dense_spec == "0-3,46-49" and dec.q_outlier_guard >= 0.10
        elif k in (2, 3):
            assert not dec.force_dense and abs(dec.tau - 1.15) < 1e-6 and dec.token_aug == 64
            assert dec.extra_dense_spec == "" and dec.q_outlier_guard >= 0.10
        elif k == 4:
            assert not dec.force_dense and abs(dec.tau - 1.00) < 1e-6 and dec.token_aug == 64
            assert dec.extra_dense_spec == "0-3,46-49" and dec.q_outlier_guard >= 0.10
        else:
            assert not dec.force_dense and abs(dec.tau - 0.90) < 1e-6 and dec.token_aug == 128
            assert dec.extra_dense_spec == "0-3,46-49" and dec.q_outlier_guard >= 0.12
    print("[PASS] test_singlepass_6_pika_safe_schedule_knots")


if __name__ == "__main__":
    t0 = time.time()
    test_exact_linear_const_trajectory()
    test_curved_const_ode_beats_15step_simple_euler()
    test_nested_tensor_av_pack_and_node_schema()
    test_singlepass_12_const_safe_schedule_knots()
    test_singlepass_6_pika_safe_schedule_knots()
    print(f"\nALL test_const_ode_sampler TESTS PASSED in {time.time() - t0:.2f}s")
