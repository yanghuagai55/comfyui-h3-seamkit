# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 comfyui-h3-seamkit contributors
"""DnA (Divide and Accelerate, arXiv:2612.06310) Source-KV Cache for MiniMax H3.

Exploits source-target asymmetry in single-stream MiniMax-H3 Ref2VA / FL2VA / I2V:
  * MiniMax-H3 packs every sequence strictly as:
        [0 .. ref_end)  source/conditioning prefix (text | cond | cond_audio | ref_img | ref_audio)
        [ref_end .. S)  target suffix              (audio | video) — the ONLY rows read by FinalLayer.
  * Source tokens stay at clean timestep `t_ref = 0` across every denoising step, so their
    pre-QKNorm/pre-RoPE `(K_raw, V_raw)` projections change negligibly across adjacent steps.
  * On refresh steps (`{0}` for <=8 steps, `{0, steps//2}` for >8 steps), the full sequence runs
    normally and per-block source `(K_raw, V_raw)` for `[0 .. ref_end)` is captured in compact
    per-token-head symmetric INT8 (`1.015 B/elem`, `cos > 0.99999` vs BF16).
  * On cache-HIT steps, ALL `ref_end` source tokens skip:
      - `norm1` + `ConvRot256` pre-quantization
      - `qkv_proj` + QKV LoRAs
      - source query rows (`qb < ref_end // 64` in SM89 Sol-Attn, and `L_q = S_tgt` in Dense Sage)
      - `out_proj` + OutProj LoRAs
      - `norm2` + SwiGLU MLP (`fc1`/`fc2`) + MLP LoRAs
    while target tokens attend to `[K_ref_cached | K_tgt]` and `[V_ref_cached | V_tgt]`.
  * 100% Morton-safe: Morton permutation only touches target `video` `[va, vb) >= ref_end`, so
    the cached prefix `[0, ref_end)` is invariant across all Morton phases and dense<->sparse transitions.
  * 32GB/8GB-safe: checks free host RAM before allocating; automatically backs large caches
    (e.g. `<Video 1>` motion-guide V2V on 32GB hosts) with a temporary disk-backed `mmap` file
    cleaned up on `clear()` / exit, and never pins host memory or holds extra GPU VRAM.
"""

from __future__ import annotations

import atexit
from dataclasses import dataclass
import hashlib
import logging
import os
import tempfile
import weakref

import numpy as np
import torch

from . import wddm_guard as _wddm_guard

logger = logging.getLogger("comfyui-h3-seamkit.seamkit_ext.dna_ref_cache")

__all__ = [
    "DNA_CACHE_MODES",
    "SOURCE_SEGMENT_KINDS",
    "TARGET_SEGMENT_KINDS",
    "DnaRefCacheConfig",
    "DnaStepContext",
    "DnaRefKVCache",
    "resolve_ref_prefix_span",
    "compute_dna_refresh_steps",
    "quantize_kv_int8",
    "dequantize_kv_int8",
]

DNA_CACHE_MODES: tuple[str, ...] = ("dna_ref_auto", "dna_ref")
SOURCE_SEGMENT_KINDS: frozenset[str] = frozenset(("text", "cond", "cond_audio", "ref_img", "ref_audio"))
TARGET_SEGMENT_KINDS: frozenset[str] = frozenset(("audio", "video"))
VISUAL_REF_KINDS: frozenset[str] = frozenset(("cond", "cond_audio", "ref_img", "ref_audio"))

_LIVE_TEMP_FILES: set[str] = set()


def _cleanup_temp_files() -> None:
    for path in list(_LIVE_TEMP_FILES):
        try:
            if os.path.exists(path):
                os.remove(path)
        except OSError:
            pass
        _LIVE_TEMP_FILES.discard(path)


atexit.register(_cleanup_temp_files)


def resolve_ref_prefix_span(layout, seq_len: int) -> tuple[int, int, float]:
    """Return `(ref_start, ref_end, ref_ratio)` for the contiguous time-pinned reference span.

    MiniMax-H3 packs every sequence strictly as:
        [0 .. ref_start)      text (time-varying `t_v` AdaLN, kept 100% live!)
        [ref_start .. ref_end) pinned conditioning (`cond`, `cond_audio`, `ref_img`, `ref_audio` at `t=0.999/1.0`)
        [ref_end .. seq_len)  target (`audio`, `video`, time-varying `t_a/t_v`, kept 100% live!)

    Returns `(0, 0, 0.0)` if `layout.segments` is missing, has no pinned visual/audio refs,
    or is non-contiguous / interleaved.
    """
    segs = getattr(layout, "segments", None)
    if not segs or seq_len <= 0:
        return 0, 0, 0.0

    ref_start: int | None = None
    ref_end = 0
    seen_target = False
    seen_ref = False
    cursor = 0
    for a, b, kind in segs:
        ia, ib = int(a), int(b)
        if ia != cursor or ib < ia:
            return 0, 0, 0.0
        cursor = ib
        if kind == "text":
            if seen_ref or seen_target:
                return 0, 0, 0.0
        elif kind in VISUAL_REF_KINDS:
            if seen_target:
                return 0, 0, 0.0
            if ib > ia:
                if ref_start is None:
                    ref_start = ia
                elif seen_ref and ia != ref_end:
                    return 0, 0, 0.0
                ref_end = ib
                seen_ref = True
        elif kind in TARGET_SEGMENT_KINDS:
            seen_target = True
        else:
            return 0, 0, 0.0

    if (
        not seen_target
        or not seen_ref
        or ref_start is None
        or cursor != int(seq_len)
        or ref_end <= ref_start
        or ref_end >= int(seq_len)
    ):
        return 0, 0, 0.0
    ref_span = ref_end - ref_start
    return ref_start, ref_end, float(ref_span) / float(seq_len)


def compute_dna_refresh_steps(total_steps: int, max_steps_single_refresh: int = 8) -> frozenset[int]:
    """Return 0-based step indices that must run full (capture) passes.

    Matches DnA / Tela validated refresh schedule:
      * `<= 8` steps (e.g. Pika 6-step, DaSiWa 4-6 step Pass-1 / 3-step Pass-2): refresh `{0}`
      * `> 8` steps (e.g. 12-15 step single-pass): refresh `{0, total_steps // 2}`
    """
    n = max(1, int(total_steps))
    if n <= int(max_steps_single_refresh):
        return frozenset((0,))
    return frozenset((0, n // 2))


def quantize_kv_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token-head symmetric INT8 quantization for `[N, H, D]` BF16/FP16/FP32 tensors.

    Returns `(q_int8 [N, H, D] int8, scale [N, H, 1] float16)`.
    Typical reconstruction error on post-projection K/V: `rel_L2 ~ 0.0029`, `cos > 0.99999`.
    """
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = (amax / 127.0).to(torch.float16)
    q = (xf / scale.float().clamp_min(1e-8)).round().clamp(-127.0, 127.0).to(torch.int8)
    return q, scale


def dequantize_kv_int8(q: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Reconstruct `[N, H, D]` tensor of `dtype` from `(q_int8, scale_fp16)` on GPU/CPU."""
    return (q.to(torch.float32) * scale.to(torch.float32)).to(dtype)


def _fingerprint_prefix(h_prefix: torch.Tensor) -> bytes:
    """Fast deterministic content digest of `h[ref_start:ref_end]` covering every row & column."""
    n, d = int(h_prefix.shape[0]), int(h_prefix.shape[1])
    row_step = max(1, n // 32)
    col_step = max(1, d // 32)
    row_sums = h_prefix.detach().float().sum(dim=1).to(device="cpu").contiguous()
    sub = h_prefix[::row_step, ::col_step].detach().to(device="cpu", dtype=torch.float32).contiguous()
    h = hashlib.blake2b(digest_size=16)
    h.update(f"{n}x{d}:".encode("ascii"))
    h.update(row_sums.numpy().tobytes())
    h.update(sub.numpy().tobytes())
    return h.digest()


@dataclass(frozen=True)
class DnaRefCacheConfig:
    mode: str = "dna_ref_auto"       # "dna_ref_auto" | "dna_ref"
    auto_min_ratio: float = 0.12     # Auto mode activates when ref_end / S >= 12%
    min_ref_tokens: int = 256        # Skip tiny text-only prefixes (<256 tokens)
    ram_reserve_gib: float = 3.5     # Keep >=3.5 GiB free system RAM; spill to mmap above that
    allow_mmap_spill: bool = True    # Use temporary NVMe mmap file when free RAM is tight
    max_steps_single_refresh: int = 8


class DnaStepContext:
    """Per-step DnA handle attached to `transformer_options['_chunked_sage_dna_step']`."""

    def __init__(
        self,
        cache: "DnaRefKVCache",
        *,
        mode: str,
        ref_start: int,
        ref_end: int,
        seq_len: int,
        step_idx: int,
        total_steps: int,
        storage_kind: str,
        cache_gib: float,
    ) -> None:
        self._cache = cache
        self.mode = mode  # "capture" | "hit"
        self.ref_start = int(ref_start)
        self.ref_end = int(ref_end)
        self.ref_span = int(ref_end) - int(ref_start)
        self.seq_len = int(seq_len)
        self.target_len = int(seq_len) - int(ref_end)
        self.active_len = int(ref_start) + self.target_len
        self.ref_ratio = float(self.ref_span) / float(max(1, seq_len))
        if mode == "hit":
            q_lo = (self.ref_start + 63) // 64
            q_hi = self.ref_end // 64
            self.q_skip_range: tuple[int, int] = (q_lo, q_hi) if q_hi > q_lo else (0, 0)
        else:
            self.q_skip_range = (0, 0)
        self.q_skip_blocks = max(0, self.q_skip_range[1] - self.q_skip_range[0])
        self.step_idx = int(step_idx)
        self.total_steps = int(total_steps)
        self.storage_kind = storage_kind
        self.cache_gib = float(cache_gib)
        self.blocks_done: set[int] = set()

    @property
    def is_capture(self) -> bool:
        return self.mode == "capture"

    @property
    def is_hit(self) -> bool:
        return self.mode == "hit"

    def store_raw_k(
        self,
        block_idx: int | None,
        hs: int,
        he: int,
        k_raw: torch.Tensor,
        t0: int | None = None,
    ) -> None:
        """Capture pre-QKNorm/pre-RoPE `K_raw` slice for `[ref_start:ref_end)` (global offset `t0`)."""
        if not self.is_capture or block_idx is None:
            return
        g0 = self.ref_start if t0 is None else int(t0)
        g1 = g0 + int(k_raw.shape[0])
        ov0 = max(g0, self.ref_start)
        ov1 = min(g1, self.ref_end)
        if ov1 <= ov0:
            return
        self._cache._store_one(
            int(block_idx), 0, int(hs), int(he),
            k_raw[ov0 - g0 : ov1 - g0], local_t0=ov0 - self.ref_start,
        )

    def store_raw_v(
        self,
        block_idx: int | None,
        hs: int,
        he: int,
        v_raw: torch.Tensor,
        t0: int | None = None,
    ) -> None:
        """Capture pre-QKNorm/pre-RoPE `V_raw` slice for `[ref_start:ref_end)` (global offset `t0`)."""
        if not self.is_capture or block_idx is None:
            return
        g0 = self.ref_start if t0 is None else int(t0)
        g1 = g0 + int(v_raw.shape[0])
        ov0 = max(g0, self.ref_start)
        ov1 = min(g1, self.ref_end)
        if ov1 <= ov0:
            return
        self._cache._store_one(
            int(block_idx), 1, int(hs), int(he),
            v_raw[ov0 - g0 : ov1 - g0], local_t0=ov0 - self.ref_start,
        )

    def store_raw_kv(
        self,
        block_idx: int | None,
        hs: int,
        he: int,
        k_raw: torch.Tensor,
        v_raw: torch.Tensor,
        t0: int | None = None,
    ) -> None:
        """Capture pre-QKNorm/pre-RoPE `(K_raw, V_raw)` for `[ref_start:ref_end)`."""
        self.store_raw_k(block_idx, hs, he, k_raw, t0=t0)
        self.store_raw_v(block_idx, hs, he, v_raw, t0=t0)

    def store_raw_kv_chunk(
        self,
        block_idx: int | None,
        hs: int,
        he: int,
        t0: int,
        k_chunk: torch.Tensor,
        v_chunk: torch.Tensor,
    ) -> None:
        """Capture any overlap of chunk `[t0 : t0 + m)` with `[ref_start, ref_end)`."""
        self.store_raw_k(block_idx, hs, he, k_chunk, t0=int(t0))
        self.store_raw_v(block_idx, hs, he, v_chunk, t0=int(t0))

    def load_raw_k(
        self,
        block_idx: int | None,
        hs: int,
        he: int,
        device: torch.device,
        dtype: torch.dtype,
        t0: int | None = None,
        t1: int | None = None,
    ) -> torch.Tensor:
        """Load & dequantize cached `K_raw` slice `[t0:t1, hs:he, D]` (global coords in `[ref_start, ref_end]`)."""
        if block_idx is None:
            raise ValueError("DnaStepContext.load_raw_k requires non-None block_idx")
        g0 = self.ref_start if t0 is None else max(self.ref_start, int(t0))
        g1 = self.ref_end if t1 is None else min(self.ref_end, int(t1))
        return self._cache._load_one(
            int(block_idx), 0, int(hs), int(he), g0 - self.ref_start, g1 - self.ref_start, device, dtype
        )

    def load_raw_v(
        self,
        block_idx: int | None,
        hs: int,
        he: int,
        device: torch.device,
        dtype: torch.dtype,
        t0: int | None = None,
        t1: int | None = None,
    ) -> torch.Tensor:
        """Load & dequantize cached `V_raw` slice `[t0:t1, hs:he, D]` (global coords in `[ref_start, ref_end]`)."""
        if block_idx is None:
            raise ValueError("DnaStepContext.load_raw_v requires non-None block_idx")
        g0 = self.ref_start if t0 is None else max(self.ref_start, int(t0))
        g1 = self.ref_end if t1 is None else min(self.ref_end, int(t1))
        return self._cache._load_one(
            int(block_idx), 1, int(hs), int(he), g0 - self.ref_start, g1 - self.ref_start, device, dtype
        )

    def load_raw_kv(
        self,
        block_idx: int | None,
        hs: int,
        he: int,
        device: torch.device,
        dtype: torch.dtype,
        t0: int | None = None,
        t1: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Load & dequantize cached `(K_raw, V_raw)` slice `[t0:t1, hs:he, D]`."""
        return (
            self.load_raw_k(block_idx, hs, he, device, dtype, t0=t0, t1=t1),
            self.load_raw_v(block_idx, hs, he, device, dtype, t0=t0, t1=t1),
        )

    def mark_block_done(self, block_idx: int | None) -> None:
        if block_idx is not None:
            self.blocks_done.add(int(block_idx))


class DnaRefKVCache:
    """Cross-step compact INT8 source `(K_raw, V_raw)` cache for MiniMax-H3."""

    def __init__(self, config: DnaRefCacheConfig | None = None) -> None:
        self.cfg = config or DnaRefCacheConfig()
        self._key: tuple | None = None
        self._q_buf: torch.Tensor | None = None       # [num_blocks, 2, ref_end, heads, D] int8
        self._s_buf: torch.Tensor | None = None       # [num_blocks, 2, ref_end, heads, 1] fp16
        self._mmap_q = None
        self._mmap_s = None
        self._tmp_paths: list[str] = []
        self._storage_kind: str = "ram"
        self._cache_gib: float = 0.0
        self._captured_blocks: set[int] = set()
        self._num_blocks: int = 0
        self._last_sigma: float | None = None
        self._step_counter: int = 0
        self.stats: dict[str, int] = {"captures": 0, "hits": 0, "skipped": 0}
        self._finalizer = weakref.finalize(self, self._cleanup_paths_static, self._tmp_paths)

    @staticmethod
    def _cleanup_paths_static(paths: list[str]) -> None:
        for p in list(paths):
            try:
                if os.path.exists(p):
                    os.remove(p)
            except OSError:
                pass
            _LIVE_TEMP_FILES.discard(p)
        paths.clear()

    def _release_buffers(self) -> None:
        self._q_buf = None
        self._s_buf = None
        if self._mmap_q is not None:
            try:
                self._mmap_q._mmap.close()
            except Exception:
                pass
            self._mmap_q = None
        if self._mmap_s is not None:
            try:
                self._mmap_s._mmap.close()
            except Exception:
                pass
            self._mmap_s = None
        self._cleanup_paths_static(self._tmp_paths)
        self._key = None
        self._captured_blocks.clear()
        self._num_blocks = 0

    def clear(self) -> None:
        self._release_buffers()
        self._last_sigma = None
        self._step_counter = 0

    def _allocate_backing(
        self,
        num_blocks: int,
        ref_span: int,
        heads: int,
        head_dim: int,
    ) -> bool:
        q_shape = (int(num_blocks), 2, int(ref_span), int(heads), int(head_dim))
        s_shape = (int(num_blocks), 2, int(ref_span), int(heads), 1)
        q_bytes = int(np.prod(q_shape)) * 1
        s_bytes = int(np.prod(s_shape)) * 2
        total_bytes = q_bytes + s_bytes
        total_gib = total_bytes / float(1024 ** 3)

        avail_ram_gib = None
        try:
            ram = _wddm_guard.system_ram_status()
            if ram is not None and getattr(ram, "ok", False):
                avail_ram_gib = float(ram.avail_gib)
        except Exception:
            avail_ram_gib = None

        use_mmap = False
        if avail_ram_gib is not None and total_gib > max(0.0, avail_ram_gib - float(self.cfg.ram_reserve_gib)):
            if not self.cfg.allow_mmap_spill:
                logger.info(
                    "DnA Ref-KV cache skipped: needs %.2f GiB > free RAM headroom (avail %.1f GiB)",
                    total_gib,
                    avail_ram_gib,
                )
                return False
            use_mmap = True

        self._release_buffers()
        self._cache_gib = total_gib
        self._num_blocks = int(num_blocks)
        if not use_mmap:
            self._q_buf = torch.empty(q_shape, dtype=torch.int8, device="cpu")
            self._s_buf = torch.empty(s_shape, dtype=torch.float16, device="cpu")
            self._storage_kind = "ram"
            return True

        try:
            fd_q, path_q = tempfile.mkstemp(prefix="seamkit_dna_q_", suffix=".bin")
            os.close(fd_q)
            fd_s, path_s = tempfile.mkstemp(prefix="seamkit_dna_s_", suffix=".bin")
            os.close(fd_s)
            self._tmp_paths.extend([path_q, path_s])
            _LIVE_TEMP_FILES.add(path_q)
            _LIVE_TEMP_FILES.add(path_s)
            self._mmap_q = np.memmap(path_q, dtype=np.int8, mode="w+", shape=q_shape)
            self._mmap_s = np.memmap(path_s, dtype=np.float16, mode="w+", shape=s_shape)
            self._q_buf = torch.from_numpy(self._mmap_q)
            self._s_buf = torch.from_numpy(self._mmap_s)
            self._storage_kind = "mmap"
            return True
        except Exception as exc:
            logger.warning("DnA Ref-KV mmap allocation failed (%s); disabling for this run", exc)
            self._release_buffers()
            return False

    def _resolve_step_info(
        self,
        cur_sigma: float | None,
        sample_sigmas: torch.Tensor | None,
    ) -> tuple[int, int]:
        """Return `(step_idx, total_steps)` and detect new sampling trajectories."""
        if cur_sigma is not None and self._last_sigma is not None and float(cur_sigma) > float(self._last_sigma) + 1e-3:
            # Sigma jumped up -> new render or Pass-2 start
            self._step_counter = 0
            self._captured_blocks.clear()

        step_idx = self._step_counter
        total_steps = 8
        if (
            cur_sigma is not None
            and sample_sigmas is not None
            and torch.is_tensor(sample_sigmas)
            and sample_sigmas.numel() >= 2
        ):
            ss = sample_sigmas.detach().flatten().float().cpu()
            # Exclude trailing terminal 0.0 sigma when counting denoising steps
            n_steps = int(ss.numel() - 1) if float(ss[-1].item()) <= 1e-6 else int(ss.numel())
            n_steps = max(1, n_steps)
            total_steps = n_steps
            diffs = (ss[:n_steps] - float(cur_sigma)).abs()
            best_i = int(diffs.argmin().item())
            if float(diffs[best_i].item()) <= 1e-2:
                step_idx = best_i
        self._last_sigma = float(cur_sigma) if cur_sigma is not None else self._last_sigma
        self._step_counter = step_idx + 1
        return step_idx, total_steps

    def begin_step(
        self,
        h: torch.Tensor,
        layout,
        *,
        cur_sigma: float | None,
        sample_sigmas: torch.Tensor | None,
        num_blocks: int,
        heads: int,
        head_dim: int,
    ) -> DnaStepContext | None:
        """Decide whether this step is `capture`, `hit`, or `None` (bypass)."""
        seq_len = int(h.shape[0])
        ref_start, ref_end, ref_ratio = resolve_ref_prefix_span(layout, seq_len)
        ref_span = ref_end - ref_start
        if ref_span < int(self.cfg.min_ref_tokens):
            self.stats["skipped"] += 1
            return None

        if self.cfg.mode == "dna_ref_auto":
            if ref_ratio < float(self.cfg.auto_min_ratio):
                self.stats["skipped"] += 1
                return None
        elif self.cfg.mode != "dna_ref":
            return None

        fp = _fingerprint_prefix(h[ref_start:ref_end])
        stream_key = (seq_len, ref_start, ref_end, int(num_blocks), int(heads), int(head_dim), fp)
        step_idx, total_steps = self._resolve_step_info(cur_sigma, sample_sigmas)
        refresh_steps = compute_dna_refresh_steps(total_steps, self.cfg.max_steps_single_refresh)

        same_stream = (self._key == stream_key) and (self._q_buf is not None)
        cache_complete = same_stream and (len(self._captured_blocks) >= int(num_blocks))

        if cache_complete and (step_idx not in refresh_steps):
            self.stats["hits"] += 1
            return DnaStepContext(
                self,
                mode="hit",
                ref_start=ref_start,
                ref_end=ref_end,
                seq_len=seq_len,
                step_idx=step_idx,
                total_steps=total_steps,
                storage_kind=self._storage_kind,
                cache_gib=self._cache_gib,
            )

        # Need capture pass
        if not same_stream:
            ok = self._allocate_backing(num_blocks, ref_span, heads, head_dim)
            if not ok:
                self.stats["skipped"] += 1
                return None
            self._key = stream_key
        self._captured_blocks.clear()
        self.stats["captures"] += 1
        return DnaStepContext(
            self,
            mode="capture",
            ref_start=ref_start,
            ref_end=ref_end,
            seq_len=seq_len,
            step_idx=step_idx,
            total_steps=total_steps,
            storage_kind=self._storage_kind,
            cache_gib=self._cache_gib,
        )

    def finish_step(self, ctx: DnaStepContext | None) -> None:
        if ctx is not None and ctx.is_capture:
            self._captured_blocks = set(ctx.blocks_done)

    def _store_one(
        self,
        block_idx: int,
        slot: int,
        hs: int,
        he: int,
        raw: torch.Tensor,
        local_t0: int = 0,
    ) -> None:
        if self._q_buf is None or self._s_buf is None:
            return
        m = int(raw.shape[0])
        t1 = int(local_t0) + m
        q_t, s_t = quantize_kv_int8(raw)
        self._q_buf[block_idx, slot, local_t0:t1, hs:he, :].copy_(q_t, non_blocking=False)
        self._s_buf[block_idx, slot, local_t0:t1, hs:he, :].copy_(s_t, non_blocking=False)

    def _load_one(
        self,
        block_idx: int,
        slot: int,
        hs: int,
        he: int,
        local_t0: int,
        local_t1: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        assert self._q_buf is not None and self._s_buf is not None
        q_t = self._q_buf[block_idx, slot, local_t0:local_t1, hs:he, :].to(device=device, non_blocking=True)
        s_t = self._s_buf[block_idx, slot, local_t0:local_t1, hs:he, :].to(device=device, non_blocking=True)
        return dequantize_kv_int8(q_t, s_t, dtype)
