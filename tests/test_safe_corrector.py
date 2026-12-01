# SPDX-License-Identifier: GPL-3.0-or-later
"""CUDA & CPU unit tests for `safe_corrector.py` (8GB streaming Corrector + SageAttention2++)."""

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

import safe_corrector as sc


def _make_mini_corrector(depth: int = 3, width: int = 256, heads: int = 4) -> sc.H3Corrector:
    torch.manual_seed(42)
    cfg = sc.CorrectorConfig(
        video_channels=24,
        text_dim=128,
        width=width,
        depth=depth,
        heads=heads,
        head_dim=width // heads,  # 64 -> exact head_dim of real s3_corrector!
        mlp_ratio=4,
        time_embed_dim=64,
        patch=(1, 2, 2),
        norm_eps=1e-5,
    )
    net = sc.H3Corrector(cfg).eval().requires_grad_(False)
    return net


def test_streaming_parity_and_head_chunks():
    net = _make_mini_corrector(depth=3, width=256, heads=4)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(7)
    z = torch.randn(1, 24, 4, 8, 8, dtype=torch.float32)
    vel = torch.randn_like(z)
    txt = torch.randn(1, 12, 128, dtype=torch.float32)

    # Reference run (on dev with autocast BF16 if CUDA)
    ref_net = _make_mini_corrector(depth=3, width=256, heads=4).to(dev)
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        ref_out = ref_net(z.to(dev), vel.to(dev), 0.75, 0.50, txt.to(dev)).float().cpu()
    del ref_net

    # Streaming run 1: single head group, sdpa
    out1, bk1 = sc.run_corrector_safe(
        net, z, vel, 0.75, 0.50, txt,
        compute_device=dev, attn_backend="sdpa", head_chunks=1, token_chunk_size=16, stream_from_cpu=True,
    )
    cos1 = torch.nn.functional.cosine_similarity(ref_out.flatten(), out1.float().cpu().flatten(), dim=0).item()
    assert bk1 == "sdpa"
    assert cos1 >= 0.9995, f"fp32_stream sdpa hc=1 cos too low: {cos1}"
    # Master network MUST remain on CPU after streaming!
    assert next(net.parameters()).device.type == "cpu"

    # Streaming run 2: multi head group (head_chunks=2), sdpa
    out2, bk2 = sc.run_corrector_safe(
        net, z, vel, 0.75, 0.50, txt,
        compute_device=dev, attn_backend="sdpa", head_chunks=2, token_chunk_size=16, stream_from_cpu=True,
    )
    cos2 = torch.nn.functional.cosine_similarity(ref_out.flatten(), out2.float().cpu().flatten(), dim=0).item()
    assert cos2 >= 0.9995, f"fp32_stream sdpa hc=2 cos too low: {cos2}"

    # Streaming run 3: sage_auto on CUDA (D=64 SageAttention2++)
    if dev.type == "cuda" and sc._sageattn_fn is not None:
        out3, bk3 = sc.run_corrector_safe(
            net, z, vel, 0.75, 0.50, txt,
            compute_device=dev, attn_backend="sage_auto", head_chunks=2, token_chunk_size=16, stream_from_cpu=True,
        )
        cos3 = torch.nn.functional.cosine_similarity(ref_out.flatten(), out3.float().cpu().flatten(), dim=0).item()
        assert bk3 == "sage", f"Expected sage backend on CUDA SM89, got {bk3}"
        assert cos3 >= 0.995, f"sage_auto cos too low: {cos3}"
        print(f"[PASS] parity CUDA: sdpa_hc1={cos1:.6f}, sdpa_hc2={cos2:.6f}, sage_hc2={cos3:.6f}")
    else:
        print(f"[PASS] parity CPU: sdpa_hc1={cos1:.6f}, sdpa_hc2={cos2:.6f}")


def test_bf16_linear_policy():
    net = _make_mini_corrector(depth=2, width=256, heads=4)
    bf16_keys = sc._linear_conv_param_keys(net)
    assert "patch_in.weight" in bf16_keys
    assert "blocks.0.self_attention.qkv.weight" in bf16_keys
    assert "blocks.0.mlp.fc1.weight" in bf16_keys
    assert "blocks.0.norm_self.weight" not in bf16_keys
    assert "final_norm.weight" not in bf16_keys
    assert "text_norm.weight" not in bf16_keys
    print(f"[PASS] bf16_linear_policy: {len(bf16_keys)} Linear/Conv3d keys, all LayerNorms kept FP32")


def test_step_window_and_sparse_interval():
    net = _make_mini_corrector(depth=1, width=128, heads=2)
    bundle = {"network": net, "name": "mini", "storage_mode": "fp32_stream"}
    hook = sc.SafeCorrectorPostCFG(
        bundle,
        strength=1.0,
        budget_fraction=0.5,
        velocity_floor=0.001,
        start_step=0,
        end_step=-1,
        correction_interval=2,
        always_correct_last=True,
        attn_backend="sdpa",
        head_chunks=1,
        token_chunk_size=64,
        fallback_sigmas=None,
    )
    # 10 steps (indices 0..9): interval=2 + always_correct_last -> {0, 2, 4, 6, 8, 9}
    picked = [i for i in range(10) if hook.should_correct_step(i, 10)]
    assert picked == [0, 2, 4, 6, 8, 9], f"Unexpected sparse schedule: {picked}"

    # Bounded window start=2, end=6, interval=2 -> {2, 4, 6}
    hook2 = sc.SafeCorrectorPostCFG(
        bundle,
        strength=1.0,
        budget_fraction=0.5,
        velocity_floor=0.001,
        start_step=2,
        end_step=6,
        correction_interval=2,
        always_correct_last=True,
        attn_backend="sdpa",
        head_chunks=1,
        token_chunk_size=64,
        fallback_sigmas=None,
    )
    picked2 = [i for i in range(10) if hook2.should_correct_step(i, 10)]
    assert picked2 == [2, 4, 6], f"Unexpected bounded schedule: {picked2}"
    print(f"[PASS] sparse_interval & window: {picked}, {picked2}")


def test_post_cfg_audio_byte_preservation():
    import comfy.utils

    net = _make_mini_corrector(depth=1, width=128, heads=2)
    bundle = {"network": net, "name": "mini", "storage_mode": "fp32_stream"}
    sigmas = torch.tensor([1.0, 0.7, 0.4, 0.0], dtype=torch.float32)
    hook = sc.SafeCorrectorPostCFG(
        bundle,
        strength=1.0,
        budget_fraction=0.5,
        velocity_floor=0.001,
        start_step=0,
        end_step=-1,
        correction_interval=1,
        always_correct_last=True,
        attn_backend="sdpa",
        head_chunks=1,
        token_chunk_size=32,
        fallback_sigmas=sigmas,
    )
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vid_x = torch.randn(1, 24, 2, 4, 4, device=dev, dtype=torch.float32)
    vid_d = torch.randn(1, 24, 2, 4, 4, device=dev, dtype=torch.float32)
    aud_x = torch.randn(1, 32, 2, 10, device=dev, dtype=torch.float32)
    aud_d = torch.randn(1, 32, 2, 10, device=dev, dtype=torch.float32)
    packed_x, shapes = comfy.utils.pack_latents([vid_x, aud_x])
    packed_d, _ = comfy.utils.pack_latents([vid_d, aud_d])
    fake_model = types.SimpleNamespace(latent_shapes=shapes)
    txt = torch.randn(1, 8, 128, device=dev, dtype=torch.float32)

    out = hook(
        {
            "denoised": packed_d,
            "input": packed_x,
            "sigma": torch.tensor([0.7], device=dev),
            "model": fake_model,
            "model_options": {"transformer_options": {"sample_sigmas": sigmas}},
            "cond": [{"cross_attn": txt}],
        }
    )
    out_v, out_a = comfy.utils.unpack_latents(out, shapes)
    assert torch.equal(out_a, aud_d), "Audio slice must be byte-for-byte identical!"
    assert not torch.equal(out_v, vid_d), "Video slice should be corrected!"
    print("[PASS] post_cfg audio byte-exact preservation & video residual applied")


if __name__ == "__main__":
    test_streaming_parity_and_head_chunks()
    test_bf16_linear_policy()
    test_step_window_and_sparse_interval()
    test_post_cfg_audio_byte_preservation()
    print("ALL test_safe_corrector TESTS PASSED!")
