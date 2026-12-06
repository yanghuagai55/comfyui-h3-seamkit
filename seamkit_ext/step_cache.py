# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 comfyui-h3-seamkit contributors
"""8GB-safe, Morton-aware First-Block Cache & Chebyshev Spectrum Forecasting for MiniMax H3.

Designed specifically for multi-step Single-Pass H3 (e.g., Sulphur-3 12-20 steps @ native 1080p):
  * Evaluates Block 0 (~2% of a step) and measures relative L1 change of Block 0's residual
    on a lightweight canonical-order subsample (< 1 MiB CPU).
  * When change is below `threshold` inside the middle denoising window (`progress in [0.15, 0.88]`):
      - `fbcache`: reuses the latest full step's deep residual `Δ_tail = h_49 - h_0`.
      - `spectrum`: fits a stabilized degree-2 Chebyshev ridge polynomial over the last
        3-4 full steps `(sigma_k, Δ_tail_k)` to extrapolate velocity curvature (TaylorSeer-style),
        falling back to `fbcache` while history < 3.
  * 100% Morton-safe: always stores & replays `Δ_tail` in canonical (un-permuted) video token
    order, so dense <-> sparse Morton transitions across steps never scramble tokens.
  * Zero VRAM overhead: stores residual history in CPU RAM (bounded by `max_cache_mb`) and
    streams chunked additions (4096 tokens/chunk, < 20 MiB GPU scratch).
  * Cleanly unpins ComfyUI's `prefetch_queue` on early exit without prefetching Block 1.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import math
import time

import torch

__all__ = [
    "STEP_CACHE_MODES",
    "StepCacheConfig",
    "H3StepCache",
    "normalize_step_cache_mode",
    "chebyshev_forecast_weights",
    "finish_prefetch_early",
]

STEP_CACHE_MODES: tuple[str, ...] = ("off", "fbcache", "spectrum", "teacache", "dna_ref_auto", "dna_ref")


def normalize_step_cache_mode(mode: str | None) -> str:
    m = str(mode or "off").strip().lower()
    return m if m in STEP_CACHE_MODES else "off"


@dataclass(frozen=True)
class StepCacheConfig:
    mode: str = "off"               # "off" | "fbcache" | "spectrum" | "teacache"
    threshold: float = 0.06         # Per-step (fbcache/spectrum) or cumulative drift budget (teacache)
    max_consecutive_hits: int = 2   # Hard cap on back-to-back skipped steps
    start_percent: float = 0.15     # Keep first ~15% pure-noise steps full (0.22 for teacache 15-step)
    end_percent: float = 0.88       # Keep final ~12% detail steps full (0.80 for teacache 15-step)
    history_size: int = 4           # Max anchors for Chebyshev degree-2 forecast
    degree: int = 2                 # Chebyshev polynomial degree
    ridge: float = 0.01             # Ridge stabilization for polynomial solve
    metric_stride: int = 16         # Row stride for lightweight Block-0 indicator
    col_stride: int = 8             # Hidden-dim stride for lightweight Block-0 indicator
    max_cache_mb: int = 3600        # CPU RAM ceiling for cached tail residuals
    replay_chunk_tokens: int = 4096 # GPU streaming chunk size (< 20 MiB scratch)


@dataclass
class _StreamState:
    last_sigma: float | None = None
    last_indicator: torch.Tensor | None = None
    prev_step_indicator: torch.Tensor | None = None
    accumulated_drift: float = 0.0
    history: list[tuple[float, torch.Tensor]] = field(default_factory=list)
    consecutive_hits: int = 0
    full_steps: int = 0
    hit_steps: int = 0

    def clear(self) -> None:
        self.last_indicator = None
        self.prev_step_indicator = None
        self.accumulated_drift = 0.0
        self.history.clear()
        self.consecutive_hits = 0


def _chebyshev_row(x: float, degree: int) -> list[float]:
    row = [1.0]
    if degree >= 1:
        row.append(float(x))
    for _ in range(2, degree + 1):
        row.append(2.0 * float(x) * row[-1] - row[-2])
    return row


def chebyshev_forecast_weights(
    sigmas: list[float],
    target_sigma: float,
    degree: int = 2,
    ridge: float = 0.01,
    max_l1_norm: float = 8.0,
) -> list[float] | None:
    """Compute stabilized Chebyshev ridge extrapolation weights for `target_sigma`."""
    n = len(sigmas)
    if n < 2:
        return None
    eff_deg = min(int(degree), n - 1)
    lo, hi = min(sigmas), max(sigmas)
    span = hi - lo
    if span <= 1e-8:
        return None
    # Guard against wild extrapolation far beyond anchor span
    if target_sigma < lo - span * 0.75 or target_sigma > hi + span * 0.75:
        return None
    design = torch.tensor(
        [_chebyshev_row(2.0 * (s - lo) / span - 1.0, eff_deg) for s in sigmas],
        dtype=torch.float64,
    )
    query = torch.tensor(
        _chebyshev_row(2.0 * (float(target_sigma) - lo) / span - 1.0, eff_deg),
        dtype=torch.float64,
    )
    pen = torch.eye(eff_deg + 1, dtype=torch.float64) * float(ridge)
    pen[0, 0] = 0.0
    try:
        weights = design @ torch.linalg.solve(design.T @ design + pen, query)
    except Exception:
        return None
    if not torch.isfinite(weights).all() or float(weights.abs().sum().item()) > float(max_l1_norm):
        return None
    return [float(w) for w in weights.tolist()]


def finish_prefetch_early(prefetch_queue, device: torch.device) -> None:
    """Cleanly release Block 0's VBAR pins without triggering prefetch of Block 1."""
    if prefetch_queue is None:
        return
    try:
        import comfy.model_prefetch as _mp

        if len(prefetch_queue) >= 1:
            # Keep only the already-pinned head (block 0) followed by sentinel None,
            # so `prefetch_queue_pop(..., None)` unpins block 0 and skips block 1.
            head = prefetch_queue[0]
            prefetch_queue[:] = [head, None]
        _mp.prefetch_queue_pop(prefetch_queue, device, None, malloc_scope="block")
    except Exception:
        pass


def _canonical_slice_to_cpu(
    h: torch.Tensor,
    active_morton: tuple[int, int, torch.Tensor] | None,
    chunk_tokens: int = 4096,
) -> torch.Tensor:
    """Copy `h [S, D]` onto CPU in canonical (un-permuted) order with low scratch overhead.

    When `active_morton` is active on CUDA, un-permutes on GPU in small `chunk_tokens` slices
    (~42 MiB) instead of allocating a second full 822 MiB CPU tensor for slow CPU `index_select`.
    """
    if active_morton is None or h.ndim != 2 or not h.is_cuda:
        out = h.detach().to(device="cpu", copy=True).contiguous()
        if active_morton is not None:
            va, vb, inv_dev = active_morton
            if out.ndim == 2 and out.shape[0] >= vb:
                inv_cpu = inv_dev.detach().to(device="cpu")
                out[va:vb] = out[va:vb].index_select(0, inv_cpu)
        return out

    va, vb, inv_dev = active_morton
    s_len = int(h.shape[0])
    if s_len < vb or vb <= va:
        return h.detach().to(device="cpu", copy=True).contiguous()

    out = torch.empty(h.shape, dtype=h.dtype, device="cpu")
    h_det = h.detach()
    if va > 0:
        out[:va].copy_(h_det[:va])
    tc = max(1024, int(chunk_tokens))
    vid_h = h_det[va:vb]
    vid_len = vb - va
    for off in range(0, vid_len, tc):
        end = min(off + tc, vid_len)
        gathered = vid_h.index_select(0, inv_dev[off:end])
        out[va + off : va + end].copy_(gathered)
        del gathered
    if vb < s_len:
        out[vb:].copy_(h_det[vb:])
    return out


def _sample_canonical_indicator(
    h: torch.Tensor,
    active_morton: tuple[int, int, torch.Tensor] | None,
    row_stride: int,
    col_stride: int,
) -> torch.Tensor:
    """Lightweight canonical FP32 CPU subsample of `h [S, D]` (< 1 MiB) for Block-0 diff."""
    s = int(h.shape[0])
    rs = max(1, int(row_stride))
    cs = max(1, int(col_stride))
    if active_morton is None:
        return h[::rs, ::cs].detach().float().to(device="cpu", copy=True).contiguous()

    va, vb, inv_dev = active_morton
    # Map canonical row indices `0, rs, 2*rs, ...` to their current permuted positions in `h`
    canon_idx = torch.arange(0, s, rs, dtype=torch.long, device=h.device)
    in_vid = (canon_idx >= va) & (canon_idx < vb)
    src_idx = canon_idx.clone()
    if bool(in_vid.any()):
        # `inv_dev[k]` is the permuted offset inside `[va, vb)` holding canonical token `k`
        src_idx[in_vid] = va + inv_dev[canon_idx[in_vid] - va]
    return h.index_select(0, src_idx)[:, ::cs].detach().float().to(device="cpu", copy=True).contiguous()


def _in_step_window(
    sigma: float | None,
    sample_sigmas: torch.Tensor | None,
    start_percent: float,
    end_percent: float,
) -> bool:
    if sigma is None or not math.isfinite(sigma) or sigma <= 0.0:
        return False
    if isinstance(sample_sigmas, torch.Tensor) and sample_sigmas.numel() >= 3:
        vals = sample_sigmas.detach().to(device="cpu", dtype=torch.float64).flatten()
        n_steps = int(vals.numel()) - 1
        # Locate current step index in descending schedule
        idx = int((vals[:-1] >= float(sigma) - 1e-6).sum().item()) - 1
        idx = max(0, min(idx, n_steps - 1))
        progress = idx / float(max(1, n_steps - 1))
        return float(start_percent) <= progress <= float(end_percent)
    # Fallback sigma bounds when sampler did not pass `sample_sigmas`
    return 0.16 <= float(sigma) <= 0.93


def _has_future_window_step(
    sigma: float | None,
    sample_sigmas: torch.Tensor | None,
    end_percent: float,
) -> bool:
    """True when at least one FUTURE step after `sigma` can still enter the replay window.

    Avoids synchronously copying 1.64+ GiB of anchor/delta tensors to CPU on final steps
    (e.g. Steps 12-14 past `end_percent=0.80`) that can never be replayed.
    """
    if sigma is None or not math.isfinite(sigma) or sigma <= 0.0:
        return False
    if isinstance(sample_sigmas, torch.Tensor) and sample_sigmas.numel() >= 3:
        vals = sample_sigmas.detach().to(device="cpu", dtype=torch.float64).flatten()
        n_steps = int(vals.numel()) - 1
        idx = int((vals[:-1] >= float(sigma) - 1e-6).sum().item()) - 1
        idx = max(0, min(idx, n_steps - 1))
        if idx >= n_steps - 1:
            return False
        next_progress = (idx + 1) / float(max(1, n_steps - 1))
        return next_progress <= float(end_percent) + 1e-6
    return float(sigma) >= 0.16


class H3StepCache:
    """Per-model Morton-safe CPU-backed First-Block Cache & Spectrum Forecaster."""

    def __init__(self, config: StepCacheConfig):
        self.config = config
        self._streams: OrderedDict[tuple, _StreamState] = OrderedDict()

    def clear(self) -> None:
        self._streams.clear()

    def _get_stream(self, key: tuple, sigma: float | None) -> _StreamState:
        st = self._streams.pop(key, None)
        if st is None:
            st = _StreamState()
        # Non-monotonic sigma means a brand-new generation or Pass-1 -> Pass-2 restart
        if sigma is not None and st.last_sigma is not None and sigma >= st.last_sigma - 1e-7:
            st.clear()
        if sigma is not None:
            st.last_sigma = float(sigma)
        self._streams[key] = st
        while len(self._streams) > 2:
            self._streams.popitem(last=False)
        return st

    def _max_history_entries(self, tensor_bytes: int) -> int:
        if tensor_bytes <= 0:
            return 1
        budget_bytes = max(tensor_bytes, int(self.config.max_cache_mb) * 1024 * 1024)
        if self.config.mode == "fbcache":
            return 1
        cap = 3 if self.config.mode == "teacache" else int(self.config.history_size)
        return max(1, min(cap, budget_bytes // tensor_bytes))

    def sample_indicator(
        self,
        h: torch.Tensor,
        active_morton: tuple[int, int, torch.Tensor] | None,
    ) -> torch.Tensor:
        return _sample_canonical_indicator(
            h, active_morton, self.config.metric_stride, self.config.col_stride
        )

    @staticmethod
    def relative_diff(cur: torch.Tensor, prev: torch.Tensor) -> float:
        denom = float(prev.abs().mean().clamp_min(1e-6).item())
        return float((cur - prev).abs().mean().item()) / denom

    def make_stream_key(
        self,
        h: torch.Tensor,
        transformer_options: dict | None,
    ) -> tuple:
        opts = transformer_options or {}
        cond_tag = tuple(opts.get("cond_or_uncond", ()))
        return (int(h.shape[0]), int(h.shape[1]), str(h.dtype), cond_tag)

    def try_replay(
        self,
        stream_key: tuple,
        indicator: torch.Tensor,
        sigma: float | None,
        sample_sigmas: torch.Tensor | None,
        h_after_b0: torch.Tensor,
        active_morton: tuple[int, int, torch.Tensor] | None,
    ) -> tuple[bool, str, float]:
        """Attempt to skip Blocks 1..N-1. If HIT, mutates `h_after_b0` in-place into canonical final `h`."""
        st = self._get_stream(stream_key, sigma)
        if not st.history or st.last_indicator is None or sigma is None:
            return False, "cold", float("inf")
        if st.consecutive_hits >= int(self.config.max_consecutive_hits):
            return False, "max_hits", float("inf")
        if not _in_step_window(sigma, sample_sigmas, self.config.start_percent, self.config.end_percent):
            return False, "window", float("inf")

        is_teacache = self.config.mode == "teacache"
        if is_teacache:
            ref_ind = st.prev_step_indicator if st.prev_step_indicator is not None else st.last_indicator
            step_diff = self.relative_diff(indicator, ref_ind)
            score = st.accumulated_drift + step_diff
        else:
            score = self.relative_diff(indicator, st.last_indicator)
        if not math.isfinite(score) or score >= float(self.config.threshold):
            return False, "miss", score

        # Determine replay mode:
        # - `teacache`: degree-1/2 Chebyshev ridge extrapolation as soon as >=2 anchors exist
        # - `spectrum`: degree-2 Chebyshev ridge extrapolation when >=3 anchors exist
        # - `fbcache`: latest deep residual reuse
        weights: list[float] | None = None
        replay_kind = "teacache_reuse" if is_teacache else "fbcache"
        if (is_teacache and len(st.history) >= 2) or (self.config.mode == "spectrum" and len(st.history) >= 3):
            weights = chebyshev_forecast_weights(
                [s for s, _ in st.history],
                float(sigma),
                degree=self.config.degree,
                ridge=self.config.ridge,
            )
            if weights is not None:
                replay_kind = "teacache_poly" if is_teacache else "spectrum"

        # Unpermute `h_after_b0` into canonical order first (if Morton was active)
        if active_morton is not None:
            va, vb, inv_dev = active_morton
            if h_after_b0.ndim == 2 and h_after_b0.shape[0] >= vb:
                h_after_b0[va:vb].copy_(h_after_b0[va:vb].index_select(0, inv_dev))

        # Stream chunked residual addition from CPU -> GPU (< 20 MiB GPU scratch)
        s_len = int(h_after_b0.shape[0])
        tc = max(1024, int(self.config.replay_chunk_tokens))
        dev = h_after_b0.device
        dt = h_after_b0.dtype

        if weights is None:
            last_delta = st.history[-1][1]
            for t0 in range(0, s_len, tc):
                t1 = min(t0 + tc, s_len)
                h_after_b0[t0:t1].add_(last_delta[t0:t1].to(device=dev, dtype=dt, non_blocking=True))
        else:
            if not all(math.isfinite(float(w)) for w in weights):
                return False, "nonfinite", score
            all_finite = torch.tensor(True, dtype=torch.bool, device=dev)
            for t0 in range(0, s_len, tc):
                t1 = min(t0 + tc, s_len)
                acc = torch.zeros((t1 - t0, h_after_b0.shape[1]), dtype=torch.float32, device=dev)
                for w, (_, delta_cpu) in zip(weights, st.history):
                    acc.add_(delta_cpu[t0:t1].to(device=dev, dtype=torch.float32, non_blocking=True), alpha=w)
                all_finite = all_finite & torch.isfinite(acc).all()
                h_after_b0[t0:t1].add_(acc.to(dtype=dt))
                del acc
            if not bool(all_finite.item()):
                return False, "nonfinite", score

        if is_teacache:
            st.accumulated_drift = float(score)
            st.prev_step_indicator = indicator
        st.consecutive_hits += 1
        st.hit_steps += 1
        return True, replay_kind, score

    def should_capture_step(
        self,
        sigma: float | None,
        sample_sigmas: torch.Tensor | None,
    ) -> bool:
        """True if storing this step's residual can still serve a future cache HIT."""
        return _has_future_window_step(sigma, sample_sigmas, self.config.end_percent)

    def snapshot_anchor(
        self,
        h_after_b0: torch.Tensor,
        active_morton: tuple[int, int, torch.Tensor] | None,
    ) -> torch.Tensor | None:
        tensor_bytes = int(h_after_b0.numel()) * int(h_after_b0.element_size())
        if tensor_bytes > int(self.config.max_cache_mb) * 1024 * 1024:
            return None
        return _canonical_slice_to_cpu(
            h_after_b0, active_morton, chunk_tokens=self.config.replay_chunk_tokens
        )

    def store_full_step(
        self,
        stream_key: tuple,
        indicator: torch.Tensor,
        sigma: float | None,
        h_final_canonical: torch.Tensor,
        anchor_cpu: torch.Tensor | None,
    ) -> None:
        st = self._streams.get(stream_key)
        if st is None:
            st = self._get_stream(stream_key, sigma)
        st.full_steps += 1
        st.consecutive_hits = 0
        st.accumulated_drift = 0.0
        st.prev_step_indicator = indicator
        if anchor_cpu is None or sigma is None:
            return
        # Compute `delta_tail = h_final_canonical - anchor_cpu` in small chunks.
        # On CUDA, do subtraction + `isfinite` reduction on GPU (~42 MiB scratch) so we avoid
        # 430M-element CPU subtraction and CPU `isfinite` scan (1 GPU->CPU bool sync total).
        s_len = int(h_final_canonical.shape[0])
        tc = max(1024, int(self.config.replay_chunk_tokens))
        delta_cpu = torch.empty_like(anchor_cpu)
        h_det = h_final_canonical.detach()
        if h_det.is_cuda:
            dev = h_det.device
            all_finite = torch.tensor(True, dtype=torch.bool, device=dev)
            for t0 in range(0, s_len, tc):
                t1 = min(t0 + tc, s_len)
                anc_g = anchor_cpu[t0:t1].to(device=dev, dtype=h_det.dtype, non_blocking=True)
                diff_g = h_det[t0:t1] - anc_g
                all_finite = all_finite & torch.isfinite(diff_g).all()
                delta_cpu[t0:t1].copy_(diff_g.to(dtype=anchor_cpu.dtype))
                del anc_g, diff_g
            if not bool(all_finite.item()):
                st.clear()
                return
        else:
            for t0 in range(0, s_len, tc):
                t1 = min(t0 + tc, s_len)
                fin_c = h_det[t0:t1].to(device="cpu", dtype=anchor_cpu.dtype)
                delta_cpu[t0:t1] = fin_c - anchor_cpu[t0:t1]
                del fin_c
            if not torch.isfinite(delta_cpu).all():
                st.clear()
                return
        max_keep = self._max_history_entries(int(delta_cpu.numel()) * int(delta_cpu.element_size()))
        st.history.append((float(sigma), delta_cpu))
        if len(st.history) > max_keep:
            del st.history[:-max_keep]
        st.last_indicator = indicator
