# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 comfyui-h3-seamkit contributors
"""Track 3: Author-Aligned Native Two/Multi-Stage Progressive Resolution for MiniMax H3 / Sulphur-3.

Architecture aligned with ComfyUI Core (`comfy/ldm/minimax/latent_upscaler.py` + `ModelSamplingAV`)
and T8's native progressive sampler (`progressive_sampling_runtime.py`), executed transparently
inside `WrappersMP.OUTER_SAMPLE` so standard `SamplerCustomAdvanced` / `BasicGuider` / `CFGGuider`
workflows (including Ref2VA `<Picture 1>` and I2VA keyframes) need ZERO graph rewiring:

  1. Pure Native Low-Res Stage (`sigmas[:K+1]`):
       Runs native Euler/sampler on `(1, 24, T, H_low, W_low)` + full-length native audio with
       fresh low-res noise from `seed`, ZERO per-step down/up round-trip distortion, and `<Picture>`
       references kept at 100% native resolution (`PackedLayout` handles each ref independently).
  2. Single Official 3D Learned Boundary Lift (at boundary `K`, once per stage transition):
       Captures the clean `x0` prediction (`denoised`) at the final step of the low stage and
       lifts it ONCE via ComfyUI Core's official slabbed `MiniMaxH3LatentUpscaler`
       (`SLAB=16`, `channels_last_3d`, exact double `LATENTS_MEAN`/`LATENTS_STD` normalization,
       ~1.8 GiB peak VRAM on 5s 1080p, immediately unloaded to 0 VRAM before the high stage).
       If no H3 learned upscaler checkpoint is installed in `models/latent_upscale_models/`,
       falls back gracefully to zero-ringing normalized 2D `bilinear` (never `bicubic`).
  3. Exact Rectified-Flow Marginal Re-Noising & Continuous Audio Handoff:
       * Video: `clean_high = latent_format.process_in(lifted_vae)`, fresh i.i.d. `high_noise`
         from `(seed + stage_idx) % 2**64`, `high_state = sampling.noise_scaling(sigma_K, high_noise, clean_high)`,
         `restart_video = latent_format.process_out(sampling.inverse_noise_scaling(sigma_K, high_state))`.
       * Audio: carried seamlessly from Stage 1's unpacked `process_latent_out(inverse_noise_scaling(sigma_K, x_next))`
         output (algebraically identical to T8's `euler_sampler_space_step / ((1 - sigma_K) * audio_scale)`,
         and exact for higher-order samplers too) with zero-noise restart.
  4. Native 1080p High-Res Refinement Stage (`sigmas[K:]`):
       Runs pure native 1080p denoising on the exact rectified-flow marginal to `sigma = 0.0`.
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import logging
import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

logger = logging.getLogger("comfyui-h3-seamkit.seamkit_ext.progressive_res")

__all__ = [
    "PROGRESSIVE_RES_MODES",
    "ProgressiveResConfig",
    "ProgressiveStage",
    "ProgressiveResController",
    "normalize_progressive_res_mode",
    "resolve_stage_scale",
    "compute_stage_latent_hw",
    "plan_progressive_stages",
    "normalized_bilinear_up_2d",
    "find_h3_latent_upscaler",
    "lift_video_latent",
    # Backwards-compatible helper aliases kept for any external callers/tests
    "area_down_2d",
    "bicubic_up_2d",
]

PROGRESSIVE_RES_MODES: tuple[str, ...] = ("off", "half_to_full", "mid_to_full", "pyramid")

# Official MiniMax H3 24-channel VAE latent statistics (matching comfy/ldm/minimax/vae.py).
_H3_LATENTS_MEAN: tuple[float, ...] = (
    0.858090341091156,
    -0.9606591463088989,
    1.0661640167236328,
    -0.5090325474739075,
    -0.2727581858634949,
    -1.3675414323806763,
    -0.2553254961967468,
    -0.26907554268836975,
    -0.5376840829849243,
    -0.0464097298681736,
    0.6657370328903198,
    0.19690127670764923,
    -0.5460608005523682,
    -0.4035342037677765,
    -0.23683024942874908,
    0.25928452610969543,
    -0.30133944749832153,
    0.211341992020607,
    -1.1206848621368408,
    0.3581933379173279,
    -0.04225143790245056,
    0.2604829967021942,
    0.22864092886447906,
    0.7056031823158264,
)
_H3_LATENTS_STD: tuple[float, ...] = (
    1.2223774194717407,
    1.2767263650894165,
    1.6831774711608887,
    1.7549455165863037,
    1.5636216402053833,
    2.194143533706665,
    0.9653137922286987,
    1.0569885969161987,
    0.841948926448822,
    0.7729952931404114,
    1.8955937623977661,
    0.946841835975647,
    0.7996809482574463,
    0.44988900423049927,
    0.7197399735450745,
    0.6936293244361877,
    2.961095094680786,
    2.7694199085235596,
    3.0496184825897217,
    2.1088054180145264,
    3.276226282119751,
    3.1627357006073,
    2.2816812992095947,
    2.6127843856811523,
)


def normalize_progressive_res_mode(mode: str | None) -> str:
    m = str(mode or "off").strip().lower()
    return m if m in PROGRESSIVE_RES_MODES else "off"


def resolve_stage_scale(mode: str, sigma: float, switch_sigma: float) -> float:
    """Return spatial latent scale (`0.50`, `0.70`, or `1.00`) for the given `sigma`."""
    m = normalize_progressive_res_mode(mode)
    if m == "off" or not math.isfinite(sigma) or sigma < float(switch_sigma) - 1e-6:
        return 1.0
    if m == "half_to_full":
        return 0.50
    if m == "mid_to_full":
        return 0.70
    if m == "pyramid":
        high_cut = max(float(switch_sigma) + 0.05, 0.95)
        return 0.50 if sigma >= high_cut - 1e-6 else 0.70
    return 1.0


def compute_stage_latent_hw(orig_h: int, orig_w: int, scale: float) -> tuple[int, int]:
    """Compute even-aligned latent `(H_s, W_s)` (32px canvas alignment for H3 `2x2` patchify)."""
    if scale >= 0.999 or orig_h < 36 or orig_w < 48:
        return int(orig_h), int(orig_w)
    h_s = max(16, int(round((float(orig_h) * float(scale)) / 2.0)) * 2)
    w_s = max(16, int(round((float(orig_w) * float(scale)) / 2.0)) * 2)
    if h_s >= orig_h or w_s >= orig_w:
        return int(orig_h), int(orig_w)
    return int(h_s), int(w_s)


def area_down_2d(video_lat: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
    """Per-frame 2D spatial area downsample `[B, C, T, H, W]` -> `[B, C, T, target_h, target_w]`."""
    b, c, t, h, w = video_lat.shape
    if h == target_h and w == target_w:
        return video_lat
    flat = video_lat.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    down = F.interpolate(flat, size=(int(target_h), int(target_w)), mode="area")
    return down.reshape(b, t, c, int(target_h), int(target_w)).permute(0, 2, 1, 3, 4).contiguous()


def bicubic_up_2d(video_lat: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
    """Legacy helper: per-frame 2D spatial bicubic upsample (retained only for API compat)."""
    b, c, t, h, w = video_lat.shape
    if h == target_h and w == target_w:
        return video_lat
    flat = video_lat.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    up = F.interpolate(flat, size=(int(target_h), int(target_w)), mode="bicubic", align_corners=False)
    return up.reshape(b, t, c, int(target_h), int(target_w)).permute(0, 2, 1, 3, 4).contiguous()


def normalized_bilinear_up_2d(video_lat: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
    """Zero-ringing per-frame 2D bilinear upsample in channel-normalized H3 latent space."""
    b, c, t, h, w = video_lat.shape
    if h == target_h and w == target_w:
        return video_lat
    work = video_lat.float()
    if c == 24:
        mean = work.new_tensor(_H3_LATENTS_MEAN).view(1, 24, 1, 1, 1)
        std = work.new_tensor(_H3_LATENTS_STD).view(1, 24, 1, 1, 1)
        work = (work - mean) / std
    else:
        mean = std = None
    flat = work.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    up = F.interpolate(flat, size=(int(target_h), int(target_w)), mode="bilinear", align_corners=False)
    out = up.reshape(b, t, c, int(target_h), int(target_w)).permute(0, 2, 1, 3, 4)
    if mean is not None and std is not None:
        out = out * std + mean
    return out.to(dtype=video_lat.dtype).contiguous()


def _resize_keyframe_bilinear(kf_lat: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
    """Resize I2VA keyframe latent `[B, C, T, H, W]` with bilinear (matches T8 `legacy_bilinear`)."""
    b, c, t, h, w = kf_lat.shape
    if h == target_h and w == target_w:
        return kf_lat
    flat = kf_lat.float().permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    resized = F.interpolate(flat, size=(int(target_h), int(target_w)), mode="bilinear", align_corners=False)
    return resized.reshape(b, t, c, int(target_h), int(target_w)).permute(0, 2, 1, 3, 4).to(kf_lat.dtype).contiguous()


@dataclass(frozen=True)
class ProgressiveStage:
    """One contiguous sampling stage over `sigmas[start_idx : end_idx + 1]` at `(latent_h, latent_w)`."""

    start_idx: int
    end_idx: int  # exclusive step index; stage sigmas are sigmas[start_idx : end_idx + 1]
    latent_h: int
    latent_w: int
    scale: float

    @property
    def steps(self) -> int:
        return self.end_idx - self.start_idx


@dataclass(frozen=True)
class ProgressiveResConfig:
    mode: str = "off"
    switch_sigma: float = 0.90
    min_start_sigma: float = 0.985


def plan_progressive_stages(
    mode: str,
    sigmas: torch.Tensor | list[float] | tuple[float, ...],
    orig_h: int,
    orig_w: int,
    switch_sigma: float,
) -> list[ProgressiveStage]:
    """Partition a complete descending sigma ladder `[s_0, ..., s_N=0]` into non-shrinking stages.

    Guarantees:
      * Total steps across all stages == `len(sigmas) - 1` (never drops or duplicates steps).
      * Final stage always runs at native `(orig_h, orig_w)` with at least 1 step.
      * Returns at most 1 stage (caller bypasses progressive path) if disabled or no shrinking occurs.
    """
    m = normalize_progressive_res_mode(mode)
    if torch.is_tensor(sigmas):
        vals = [float(v) for v in sigmas.detach().to(device="cpu", dtype=torch.float64).reshape(-1).tolist()]
    else:
        vals = [float(v) for v in sigmas]
    n_steps = len(vals) - 1
    if m == "off" or n_steps < 2 or orig_h < 36 or orig_w < 48:
        return [ProgressiveStage(0, max(0, n_steps), int(orig_h), int(orig_w), 1.0)]

    # Verify strictly descending ladder ending at 0.
    if vals[-1] > 1e-6 or any(a <= b for a, b in zip(vals, vals[1:])):
        return [ProgressiveStage(0, n_steps, int(orig_h), int(orig_w), 1.0)]

    per_step: list[tuple[int, int, float]] = []
    for i in range(n_steps):
        sc = resolve_stage_scale(m, vals[i], float(switch_sigma))
        sh, sw = compute_stage_latent_hw(orig_h, orig_w, sc)
        per_step.append((sh, sw, 1.0 if (sh == orig_h and sw == orig_w) else sc))

    # Guarantee final step always runs at native full resolution.
    if per_step[-1][0] != orig_h or per_step[-1][1] != orig_w:
        per_step[-1] = (int(orig_h), int(orig_w), 1.0)

    stages: list[ProgressiveStage] = []
    cur_start = 0
    cur_hw_sc = per_step[0]
    for i in range(1, n_steps):
        if per_step[i][:2] != cur_hw_sc[:2]:
            stages.append(ProgressiveStage(cur_start, i, cur_hw_sc[0], cur_hw_sc[1], cur_hw_sc[2]))
            cur_start = i
            cur_hw_sc = per_step[i]
    stages.append(ProgressiveStage(cur_start, n_steps, cur_hw_sc[0], cur_hw_sc[1], cur_hw_sc[2]))

    # Enforce monotonic non-shrinking spatial axes and valid boundary sigmas `0 < sigma_K < 0.999`.
    if len(stages) > 1:
        for prev_st, next_st in zip(stages, stages[1:]):
            if next_st.latent_h < prev_st.latent_h or next_st.latent_w < prev_st.latent_w:
                return [ProgressiveStage(0, n_steps, int(orig_h), int(orig_w), 1.0)]
            boundary_sigma = vals[next_st.start_idx]
            if not (1e-4 < boundary_sigma < 0.999):
                return [ProgressiveStage(0, n_steps, int(orig_h), int(orig_w), 1.0)]
    return stages


def _is_h3_upscaler_checkpoint(path: Path) -> bool:
    """Header-only check (0 weight allocation) matching ComfyUI Core's `MiniMaxH3LatentUpscaler`."""
    try:
        from safetensors import safe_open

        with safe_open(str(path), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            if not (
                "in_blocks.0.emb_layers.1.weight" in keys
                and "conv_in.weight" in keys
                and "in_blocks.1.dwconv.weight" in keys
                and "conv_out.weight" in keys
            ):
                return False
            cin_shape = tuple(f.get_slice("conv_in.weight").get_shape())
            cout_shape = tuple(f.get_slice("conv_out.weight").get_shape())
            return len(cin_shape) == 5 and cin_shape[1] == 24 and len(cout_shape) == 5 and cout_shape[0] == 24
    except Exception:
        return False


def find_h3_latent_upscaler() -> Path | None:
    """Locate an installed official/compatible H3 3D learned latent upscaler in `latent_upscale_models`.

    Honors optional env override `H3_SEAMKIT_PROGRESSIVE_UPSCALER`:
      * `"bilinear"` / `"none"` / `"off"`: skip learned upscaler (use zero-ringing normalized bilinear).
      * filename or full path: select that specific checkpoint if valid.
    Default auto-discovery prefers official `minimax_h3_latent_upscaler_3d_fp16.safetensors`
    (658 MB, fast 1.8 GiB peak VRAM with `SLAB=16`), then any other compatible 24-ch H3 3D upscaler.
    """
    override = os.environ.get("H3_SEAMKIT_PROGRESSIVE_UPSCALER", "").strip()
    if override.lower() in ("bilinear", "none", "off"):
        return None

    candidates: list[Path] = []
    try:
        import folder_paths

        if override:
            p_override = Path(override)
            if p_override.is_file():
                candidates.append(p_override)
            else:
                try:
                    resolved = folder_paths.get_full_path("latent_upscale_models", override)
                    if resolved and Path(resolved).is_file():
                        candidates.append(Path(resolved))
                except Exception:
                    pass
        if not candidates:
            for name in folder_paths.get_filename_list("latent_upscale_models"):
                if not str(name).lower().endswith(".safetensors"):
                    continue
                resolved = folder_paths.get_full_path("latent_upscale_models", name)
                if resolved and Path(resolved).is_file():
                    candidates.append(Path(resolved))
    except Exception:
        return None

    def _priority(p: Path) -> tuple[int, int, str]:
        low = p.name.lower()
        is_official_name = 0 if ("minimax_h3_latent_upscaler" in low or "minimax-h3-latent-upscaler" in low) else 1
        is_fp16 = 0 if ("fp16" in low or "bf16" in low) else 1
        return (is_official_name, is_fp16, low)

    for cand in sorted(candidates, key=_priority):
        if _is_h3_upscaler_checkpoint(cand):
            return cand
    return None


def lift_video_latent(
    clean_vae_video: torch.Tensor,
    target_h: int,
    target_w: int,
    *,
    upscaler_path: Path | None = None,
) -> tuple[torch.Tensor, str]:
    """Lift a clean H3 video latent `[1, 24, T, H, W]` to `(target_h, target_w)` once at a stage boundary.

    Uses ComfyUI Core's official slabbed `MiniMaxH3LatentUpscaler` (`SLAB=16`, `channels_last_3d`,
    exact double-normalization with `LATENTS_MEAN`/`LATENTS_STD`) when an H3 upscaler checkpoint is
    installed, immediately unloading it afterwards so 0 MB VRAM remains before the next DiT stage.
    Falls back cleanly to `normalized_bilinear_up_2d` if no checkpoint is available.
    """
    if tuple(clean_vae_video.shape[-2:]) == (int(target_h), int(target_w)):
        return clean_vae_video, "noop"

    ckpt = upscaler_path if upscaler_path is not None else find_h3_latent_upscaler()
    if ckpt is None:
        return normalized_bilinear_up_2d(clean_vae_video, target_h, target_w), "normalized_bilinear"

    patcher = None
    model = None
    try:
        import comfy.model_management as mm
        import comfy.model_patcher
        import comfy.ops
        import comfy.utils
        from comfy.ldm.minimax.latent_upscaler import MiniMaxH3LatentUpscaler

        sd = comfy.utils.load_torch_file(str(ckpt), safe_load=True)
        in_blocks = len({k.split(".")[1] for k in sd if k.startswith("in_blocks.") and ".in_layers." in k})
        out_blocks = len({k.split(".")[1] for k in sd if k.startswith("out_blocks.") and ".in_layers." in k})
        temporal_kernel = int(sd["in_blocks.1.dwconv.weight"].shape[2])
        run_dtype = torch.float16 if mm.get_torch_device().type == "cuda" else torch.float32

        model = MiniMaxH3LatentUpscaler(
            in_channels=int(sd["conv_in.weight"].shape[1]),
            channels=int(sd["conv_in.weight"].shape[0]),
            in_blocks=in_blocks,
            out_blocks=out_blocks,
            temporal_kernel=temporal_kernel,
            dtype=run_dtype,
            operations=comfy.ops.disable_weight_init,
        )
        mm.archive_model_dtypes(model)
        patcher = comfy.model_patcher.CoreModelPatcher(
            model,
            load_device=mm.get_torch_device(),
            offload_device=mm.unet_offload_device(),
        )
        model.load_state_dict(sd, assign=patcher.is_dynamic())
        del sd

        target_size = (int(clean_vae_video.shape[2]), int(target_h), int(target_w))
        mem_req = model.memory_required(clean_vae_video.shape, target_size)
        mm.load_models_gpu([patcher], memory_required=mem_req)
        with torch.inference_mode():
            x_dev = clean_vae_video.to(device=patcher.load_device, dtype=run_dtype)
            lifted = model(x_dev, target_size)
            del x_dev
            lifted_cpu = lifted.to(device="cpu", dtype=torch.float32)
            del lifted
        if not bool(torch.isfinite(lifted_cpu).all()):
            raise RuntimeError(f"MiniMaxH3LatentUpscaler ({ckpt.name}) produced NaN/Inf")
        return lifted_cpu.to(dtype=clean_vae_video.dtype), f"learned_3d:{ckpt.name}"
    except Exception as exc:
        logger.warning(
            "ProgressiveRes learned 3D upscaler (%s) failed (%s: %s); falling back to normalized bilinear",
            ckpt.name,
            type(exc).__name__,
            exc,
        )
        return normalized_bilinear_up_2d(clean_vae_video, target_h, target_w), f"normalized_bilinear_fallback({type(exc).__name__})"
    finally:
        if patcher is not None:
            try:
                import comfy.model_management as mm

                mm.unload_model_and_clones(patcher)
            except Exception:
                pass
        del patcher, model
        gc.collect()
        try:
            import comfy.model_management as mm

            mm.soft_empty_cache()
        except Exception:
            pass


def _clone_conds_for_stage(
    orig_conds: dict[str, list[dict[str, Any]]],
    stage_h: int,
    stage_w: int,
    orig_h: int,
    orig_w: int,
) -> dict[str, list[dict[str, Any]]]:
    """Clone `CFGGuider.conds` for a progressive stage.

    * `minimax_refs` (`<Picture 1>`, ref videos, ref audio) stay 100% untouched at full native
      resolution (`PackedLayout` assigns each ref its own independent spatial grid).
    * `minimax_keyframes` (I2VA first/last frames) are bilinear-resized to `(stage_h, stage_w)`
      on low stages and restored verbatim on the full-resolution stage (matching T8).
    """
    need_kf_resize = (int(stage_h) != int(orig_h)) or (int(stage_w) != int(orig_w))
    out: dict[str, list[dict[str, Any]]] = {}
    for branch_key, items in orig_conds.items():
        cloned_list: list[dict[str, Any]] = []
        for entry in items:
            c = entry.copy()
            if "model_conds" in c and isinstance(c["model_conds"], dict):
                c["model_conds"] = c["model_conds"].copy()
            if need_kf_resize and c.get("minimax_keyframes"):
                new_kfs = []
                for kf in c["minimax_keyframes"]:
                    kf_copy = kf.copy()
                    kf_lat = kf_copy.get("latent")
                    if isinstance(kf_lat, torch.Tensor) and kf_lat.ndim == 5:
                        kf_copy["latent"] = _resize_keyframe_bilinear(kf_lat, stage_h, stage_w)
                    new_kfs.append(kf_copy)
                c["minimax_keyframes"] = new_kfs
            cloned_list.append(c)
        out[branch_key] = cloned_list
    return out


def _build_stage_noise(
    video_template: torch.Tensor,
    audio_template: torch.Tensor,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate native CPU AV noise matching ComfyUI Core / T8 (`prepare_noise` on NestedTensor)."""
    try:
        import comfy.nested_tensor
        import comfy.sample

        nested = comfy.nested_tensor.NestedTensor((video_template, audio_template))
        packed_noise = comfy.sample.prepare_noise(nested, int(seed))
        v_noise, a_noise = packed_noise.unbind()
        return v_noise, a_noise
    except Exception:
        gen = torch.Generator(device="cpu").manual_seed(int(seed) % (2**63 - 1))
        v_noise = torch.randn(video_template.shape, generator=gen, dtype=video_template.dtype, device="cpu")
        a_noise = torch.randn(audio_template.shape, generator=gen, dtype=audio_template.dtype, device="cpu")
        return v_noise, a_noise


def _build_video_noise(video_template: torch.Tensor, seed: int) -> torch.Tensor:
    """Generate fresh i.i.d. CPU video noise for high-res boundary re-noising (`seed + stage_idx`)."""
    try:
        import comfy.sample

        return comfy.sample.prepare_noise(video_template, int(seed))
    except Exception:
        gen = torch.Generator(device="cpu").manual_seed(int(seed) % (2**63 - 1))
        return torch.randn(video_template.shape, generator=gen, dtype=video_template.dtype, device="cpu")


class ProgressiveResController:
    """Author-aligned two/multi-stage progressive resolution controller for `WrappersMP.OUTER_SAMPLE`."""

    def __init__(self, config: ProgressiveResConfig):
        self.config = config

    def clear(self) -> None:
        """Reset transient state between runs (stateless per `outer_sample` invocation)."""
        return None

    def wrap_outer_sample(
        self,
        executor,
        noise,
        latent_image,
        sampler,
        sigmas,
        denoise_mask=None,
        callback=None,
        disable_pbar=False,
        seed=None,
        latent_shapes=None,
        *,
        step_cache=None,
    ):
        """`WrappersMP.OUTER_SAMPLE` hook executing Author-aligned native multi-stage sampling.

        Cleanly bypasses to `executor(...)` whenever disabled, non-AV, partial/img2img, masked,
        low-res, or incompatible with CONST flow sampling.
        """
        mode = normalize_progressive_res_mode(self.config.mode)
        if (
            mode == "off"
            or denoise_mask is not None
            or latent_shapes is None
            or not isinstance(latent_shapes, (list, tuple))
            or len(latent_shapes) != 2
        ):
            return executor(
                noise, latent_image, sampler, sigmas, denoise_mask,
                callback, disable_pbar, seed, latent_shapes=latent_shapes,
            )

        video_shape, audio_shape = tuple(latent_shapes[0]), tuple(latent_shapes[1])
        if (
            len(video_shape) != 5
            or video_shape[0] != 1
            or video_shape[1] != 24
            or len(audio_shape) != 4
            or audio_shape[0] != 1
            or audio_shape[1] != 32
        ):
            return executor(
                noise, latent_image, sampler, sigmas, denoise_mask,
                callback, disable_pbar, seed, latent_shapes=latent_shapes,
            )

        # First-pass empty-latent contract (matches T8): never hijack Pass-2 img2img / non-zero latent.
        if latent_image is None or bool(torch.count_nonzero(latent_image).item()):
            return executor(
                noise, latent_image, sampler, sigmas, denoise_mask,
                callback, disable_pbar, seed, latent_shapes=latent_shapes,
            )

        if not torch.is_tensor(sigmas) or sigmas.ndim != 1 or sigmas.numel() < 3:
            return executor(
                noise, latent_image, sampler, sigmas, denoise_mask,
                callback, disable_pbar, seed, latent_shapes=latent_shapes,
            )

        start_sigma = float(sigmas[0].item())
        if not math.isfinite(start_sigma) or start_sigma < float(self.config.min_start_sigma):
            return executor(
                noise, latent_image, sampler, sigmas, denoise_mask,
                callback, disable_pbar, seed, latent_shapes=latent_shapes,
            )

        guider = getattr(executor, "class_obj", None)
        model_patcher = getattr(guider, "model_patcher", None)
        if guider is None or model_patcher is None or not hasattr(guider, "conds"):
            return executor(
                noise, latent_image, sampler, sigmas, denoise_mask,
                callback, disable_pbar, seed, latent_shapes=latent_shapes,
            )

        try:
            sampling = model_patcher.get_model_object("model_sampling")
            latent_format = model_patcher.get_model_object("latent_format")
        except Exception:
            return executor(
                noise, latent_image, sampler, sigmas, denoise_mask,
                callback, disable_pbar, seed, latent_shapes=latent_shapes,
            )

        if not (hasattr(sampling, "noise_scaling") and hasattr(sampling, "inverse_noise_scaling")):
            return executor(
                noise, latent_image, sampler, sigmas, denoise_mask,
                callback, disable_pbar, seed, latent_shapes=latent_shapes,
            )

        orig_t, orig_h, orig_w = int(video_shape[2]), int(video_shape[3]), int(video_shape[4])
        stages = plan_progressive_stages(mode, sigmas, orig_h, orig_w, float(self.config.switch_sigma))
        if len(stages) <= 1:
            return executor(
                noise, latent_image, sampler, sigmas, denoise_mask,
                callback, disable_pbar, seed, latent_shapes=latent_shapes,
            )

        import comfy.utils
        import time as _time

        upscaler_path = find_h3_latent_upscaler()
        upscaler_desc = upscaler_path.name if upscaler_path is not None else "normalized_bilinear (未找到 H3 学习型放大模型)"
        total_steps = int(sigmas.numel() - 1)
        base_seed = int(seed) if seed is not None else 0
        orig_conds = _clone_conds_for_stage(guider.conds, orig_h, orig_w, orig_h, orig_w)

        stage_plan_str = " → ".join(
            f"{st.latent_w * 16}×{st.latent_h * 16}({st.steps}步, σ={float(sigmas[st.start_idx]):.3f}→{float(sigmas[st.end_idx]):.3f})"
            for st in stages
        )
        print(
            f"[SeamKit] ProgressiveRes v2 (Author两段架构) [{mode}] | {stage_plan_str} | "
            f"升维器={upscaler_desc}",
            flush=True,
        )

        # Unpack original empty latent template to match dtype/device conventions.
        video_tpl_hi, audio_tpl_hi = comfy.utils.unpack_latents(latent_image, latent_shapes)
        work_device = video_tpl_hi.device
        work_dtype = video_tpl_hi.dtype

        cur_noise_packed: torch.Tensor | None = None
        cur_latent_packed: torch.Tensor | None = None
        cur_shapes: list[tuple[int, ...]] | None = None

        try:
            for st_idx, st in enumerate(stages):
                is_last = st_idx == len(stages) - 1
                st_sigmas = sigmas[st.start_idx : st.end_idx + 1]
                st_video_shape = (1, 24, orig_t, st.latent_h, st.latent_w)
                st_shapes = [st_video_shape, audio_shape]

                if st_idx == 0:
                    low_v = torch.zeros(st_video_shape, dtype=work_dtype, device=work_device)
                    low_a = torch.zeros(audio_shape, dtype=audio_tpl_hi.dtype, device=audio_tpl_hi.device)
                    v_noise_cpu, a_noise_cpu = _build_stage_noise(low_v.cpu(), low_a.cpu(), base_seed)
                    cur_noise_packed, cur_shapes = comfy.utils.pack_latents(
                        [v_noise_cpu.to(device=work_device, dtype=work_dtype), a_noise_cpu.to(device=audio_tpl_hi.device, dtype=audio_tpl_hi.dtype)]
                    )
                    cur_latent_packed, _ = comfy.utils.pack_latents([low_v, low_a])
                    del low_v, low_a, v_noise_cpu, a_noise_cpu

                if step_cache is not None:
                    step_cache.clear()

                guider.conds = _clone_conds_for_stage(orig_conds, st.latent_h, st.latent_w, orig_h, orig_w)

                boundary: dict[str, torch.Tensor] = {}
                if not is_last:
                    def _stage_cb(step, x0_packed, x_packed, stage_total, _st=st, _shapes=st_shapes, _bnd=boundary):
                        if step + 1 == _st.steps:
                            pred_v, _ = comfy.utils.unpack_latents(x0_packed, _shapes)
                            _bnd["clean_video"] = pred_v.detach().to(device="cpu", dtype=torch.float32, copy=True)

                    stage_cb = _stage_cb
                else:
                    if callback is not None:
                        def _high_cb(step, x0_packed, x_packed, stage_total, _off=st.start_idx, _tot=total_steps, _cb=callback):
                            return _cb(step + _off, x0_packed, x_packed, _tot)

                        stage_cb = _high_cb
                    else:
                        stage_cb = None

                tok_pct = 100.0 * (st.latent_h * st.latent_w) / float(max(1, orig_h * orig_w))
                print(
                    f"[SeamKit] ProgressiveRes Stage {st_idx + 1}/{len(stages)}: "
                    f"{st.latent_w * 16}×{st.latent_h * 16} ({st.scale:.2f}×, {tok_pct:.0f}% 视频 token, "
                    f"步 {st.start_idx}..{st.end_idx - 1}, σ={float(st_sigmas[0]):.4f}→{float(st_sigmas[-1]):.4f})",
                    flush=True,
                )

                stage_out = executor(
                    cur_noise_packed,
                    cur_latent_packed,
                    sampler,
                    st_sigmas,
                    None,
                    stage_cb,
                    disable_pbar,
                    base_seed,
                    latent_shapes=cur_shapes,
                )

                if is_last:
                    return stage_out

                # Stage boundary transition (Author architecture: single 3D learned lift + fresh seed+k marginal)
                next_st = stages[st_idx + 1]
                resume_sigma = float(sigmas[next_st.start_idx].item())
                stage_out_v, stage_out_a = comfy.utils.unpack_latents(
                    stage_out.detach().to(device="cpu", dtype=torch.float32), st_shapes
                )
                del stage_out

                clean_video = boundary.pop("clean_video", None)
                if clean_video is None:
                    # Fallback if a custom sampler skipped callback: estimate clean from unpacked output.
                    clean_video = stage_out_v
                del stage_out_v

                t_lift0 = _time.perf_counter()
                clean_vae = latent_format.process_out(clean_video)
                del clean_video
                lifted_vae, lift_backend = lift_video_latent(
                    clean_vae,
                    next_st.latent_h,
                    next_st.latent_w,
                    upscaler_path=upscaler_path,
                )
                del clean_vae
                t_lift = _time.perf_counter() - t_lift0

                clean_next = latent_format.process_in(lifted_vae.to(device="cpu", dtype=torch.float32))
                del lifted_vae

                next_seed = (base_seed + st_idx + 1) % (2**64)
                next_noise_v = _build_video_noise(clean_next, next_seed).to(device="cpu", dtype=torch.float32)
                sig_t = torch.tensor(resume_sigma, dtype=torch.float32, device="cpu")
                high_state_v = sampling.noise_scaling(sig_t, next_noise_v, clean_next)
                del clean_next, next_noise_v
                restart_video = latent_format.process_out(sampling.inverse_noise_scaling(sig_t, high_state_v))
                del high_state_v

                # Continuous native AV audio stream: Stage 1's output is already
                # `inverse_noise_scaling(resume_sigma, audio_next) / audio_scale`, so Stage 2's
                # `process_latent_in` + zero-noise `noise_scaling` reconstructs `audio_next` exactly.
                restart_audio = stage_out_a.to(device=audio_tpl_hi.device, dtype=audio_tpl_hi.dtype)
                del stage_out_a
                restart_video_dev = restart_video.to(device=work_device, dtype=work_dtype)
                del restart_video

                cur_latent_packed, cur_shapes = comfy.utils.pack_latents([restart_video_dev, restart_audio])
                cur_noise_packed, _ = comfy.utils.pack_latents(
                    [torch.zeros_like(restart_video_dev), torch.zeros_like(restart_audio)]
                )
                del restart_video_dev, restart_audio

                print(
                    f"[SeamKit] ProgressiveRes Boundary {st_idx + 1}→{st_idx + 2} (σ={resume_sigma:.4f}): "
                    f"{st.latent_w * 16}×{st.latent_h * 16} → {next_st.latent_w * 16}×{next_st.latent_h * 16} "
                    f"[{lift_backend}, {t_lift:.2f}s, fresh_noise seed={next_seed}, 音轨连续无损交接]",
                    flush=True,
                )
        finally:
            if step_cache is not None:
                step_cache.clear()
            guider.conds = orig_conds

        # Unreachable because `is_last` returns inside the loop.
        return executor(
            noise, latent_image, sampler, sigmas, denoise_mask,
            callback, disable_pbar, seed, latent_shapes=latent_shapes,
        )
