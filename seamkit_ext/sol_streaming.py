# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 comfyui-h3-seamkit contributors
"""Track A2: `Morton-Before-QKV` x native `sol_attn_chunked` streaming engine.

The stock path materialises three full `[1, S, h, 128]` BF16 tensors (`q`, `k`, `v`),
then permutes all three, then lets `sol_attn` re-quantise them into its workspace. At
15s 1080p that is `3.17 GiB` of Q/K/V plus `2.00 GiB` of workspace.

Permutation-exchange theorem (roadmap §2 Track A2)
--------------------------------------------------
`qkv_proj`, `QK-Norm` and per-token `RoPE` are all row-local. So for the phase-φ
Shifted-Morton permutation `P_φ`:

    RoPE(QKNorm((P_φ X) W_qkv^T + b), P_φ Θ)  ==  P_φ RoPE(QKNorm(X W_qkv^T + b), Θ)

`sol_attn_chunked` consumes `[M, 3*h*128]` BF16 chunks directly and performs
`QK-Norm -> Split-Half RoPE -> INT8 quantise -> 64-token block pooling` inside one CUDA
kernel. So we gather `X[P_φ[t0:t1]]`, run the QKV GEMM on that chunk only, and never
instantiate full Q/K/V. The only tensor that still has to be materialised is the output.

Cross-step statistics
---------------------
`sol_attn_chunked` needs `(kmean, vscale)` to quantise K/V. When they are `None` the
producer runs **twice** (measure, then quantise). :class:`StreamStatsCache` keeps the
previous step's `[h, 128] fp32` pair per `(block, group)` — ~14 KB each, ~2.8 MB for a
50-block/4-group model — so only step 1 pays the bootstrap and steps `2..N` stream in a
single pass (:class:`StreamPassCounter` asserts it).

No `comfy_kitchen` file is read-write here; everything below is a call into its public
`backends.cuda` surface.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch

from .capability import get_capabilities, probe_property

logger = logging.getLogger("comfyui-h3-seamkit.seamkit_ext.sol_streaming")

__all__ = [
    "DEFAULT_CHUNK_TOKENS",
    "MIN_STREAMING_TOKENS",
    "ChunkedSupport",
    "HeadSliceKey",
    "StreamStatsCache",
    "probe_sol_chunked_support",
    "run_morton_chunked_sol_attn",
    "stats_signature",
]

#: Chunk length fed to `sol_attn_chunked` (roadmap: M = 4096, 64-aligned starts).
DEFAULT_CHUNK_TOKENS = 4096

#: Minimum sequence length to auto-arm A2 streaming. Below 65,536 tokens (e.g. 544p Pass-1
#: `S=45,283` at `hc=2`), BF16 Q/K/V already fits comfortably in 8GB VRAM (`min_safe_hc=2`),
#: so chunking buys zero `hc` reduction while adding micro-GEMM + copy overhead.
MIN_STREAMING_TOKENS = 65536

_SOL_HD = 128

_CHUNKED_REQUIRED: tuple[str, ...] = (
    "qkv_chunks", "t", "h", "rope_freqs", "qk_norm_weights", "kmean", "vscale",
    "tau", "topk_ratio", "scale", "sink_blocks", "sink_q", "tail", "token_aug",
)
_PRODUCER_SYMBOLS: tuple[str, ...] = (
    "sol_attn_plan", "sol_producer_begin", "sol_producer_chunk", "sol_attn_core",
)


@dataclass(frozen=True)
class ChunkedSupport:
    """Result of the A2 pre-flight probe (truthy only when every piece is present)."""

    ok: bool
    status: str  # "ok" | "missing" | "unsupported_device"
    reason: str = ""
    missing: tuple[str, ...] = ()
    sm_major: int = 0

    def __bool__(self) -> bool:
        return self.ok

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "status": self.status,
            "reason": self.reason,
            "missing": list(self.missing),
            "sm_major": self.sm_major,
        }


def probe_sol_chunked_support(refresh: bool = False) -> ChunkedSupport:
    """Verify the whole `sol_attn_chunked` surface before the first streaming call.

    Probe-Before-Use: a renamed parameter or a stripped `_C` disables A2 only — the
    caller keeps running the A1/stock path with one `logger.warning`.
    """
    caps = get_capabilities(refresh=refresh)
    sm_major = int(caps.sm_major)

    chunked_probe = caps.sol_attn_chunked
    if chunked_probe.status == "missing":
        return ChunkedSupport(
            ok=False,
            status="missing",
            reason=f"sol_attn_chunked unusable: {chunked_probe.note or list(chunked_probe.missing)}",
            missing=tuple(chunked_probe.missing),
            sm_major=sm_major,
        )

    missing: list[str] = []
    try:
        import comfy_kitchen.backends.cuda as cuda_backend

        core = getattr(cuda_backend, "_C", None)
        if core is None:
            missing.append("_C")
        else:
            for sym in _PRODUCER_SYMBOLS:
                if not hasattr(core, sym):
                    missing.append(sym)
    except Exception as exc:
        return ChunkedSupport(
            ok=False,
            status="missing",
            reason=f"cuda backend import failed: {type(exc).__name__}",
            sm_major=sm_major,
        )

    # Signature-level check on the Python wrapper (the `_C` dispatchers are pybind).
    probe = probe_property("ck.sol_attn_chunked", _chunked_callable(), _CHUNKED_REQUIRED)
    if probe.status == "missing":
        return ChunkedSupport(
            ok=False,
            status="missing",
            reason=f"sol_attn_chunked signature changed: missing {list(probe.missing)}",
            missing=tuple(probe.missing),
            sm_major=sm_major,
        )

    if missing:
        return ChunkedSupport(
            ok=False,
            status="missing",
            reason=f"_C producer symbols missing: {missing}",
            missing=tuple(missing),
            sm_major=sm_major,
        )

    if sm_major and sm_major < 8:
        return ChunkedSupport(
            ok=False,
            status="unsupported_device",
            reason=f"sol_attn needs sm_80+ (cp.async + INT8 MMA), this GPU is sm_{sm_major}0",
            sm_major=sm_major,
        )

    return ChunkedSupport(ok=True, status="ok", sm_major=sm_major)


def _chunked_callable():
    try:
        import comfy_kitchen.backends.cuda as cuda_backend

        fn = getattr(cuda_backend, "sol_attn_chunked", None)
        if fn is not None:
            return fn
    except Exception:
        pass
    try:
        import comfy_kitchen as ck

        return getattr(ck, "sol_attn_chunked", None)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Cross-step `(kmean, vscale)` cache
# ---------------------------------------------------------------------------

def stats_signature(
    t: int,
    va: int,
    vb: int,
    device: torch.device | str | None = None,
    cond_tag: str = "",
) -> tuple:
    """Identity of one streaming layout + CFG branch (`cond` vs `uncond`).

    Including `cond_tag` alongside `(t, va, vb, device)` prevents positive Ref2VA and
    negative T2VA CFG branches inside the same denoising step from thrashing each other's
    `(kmean, vscale)` slots (which otherwise forces 2-pass bootstrap on every single step!).
    """
    dev = "" if device is None else str(device)
    return (int(t), int(va), int(vb), dev, str(cond_tag or ""))


@dataclass(frozen=True)
class HeadSliceKey:
    """Head-group-agnostic cache key `(block_idx, head_start, head_count[, v_tag])`.

    `StreamStatsCache` stores one per-block `[H, 128]` `(kmean, vscale)` buffer per
    `(block_idx, v_tag)` and slices `[head_start : head_start + head_count]` on lookup.
    If `head_chunks` changes between steps (e.g. `hc=3 [20,20,16]` on Step 2 ->
    `hc=4 [14,14,14,14]` on Step 3), every head range STILL hits warm stats in 1 producer
    pass with zero bootstrap thrashing. `v_tag` isolates incompatible `vscale` units
    (e.g. SM89 `fp8_pv` `amax/2.25` vs `native_int8` / stock `amax/127`).
    """

    block_idx: int
    head_start: int
    head_count: int
    v_tag: str = ""


class StreamStatsCache:
    """Multi-slot per-block `(kmean, vscale)` cache carried across denoise steps.

    Keeps up to `max_slots` (default 4) independent layout/CFG slots (e.g. `cond` Ref2VA
    and `uncond` T2VA alternate cleanly every step with 100% warm hits from step 2 onward!).
    Supports both flat keys `(block, c0, h)` and head-sliceable :class:`HeadSliceKey` keys
    so dynamic `head_chunks` changes across steps never invalidate cached per-head stats.
    Each slot holds `[H, 128] fp32` pairs (~2.8 MB per slot for 50 blocks x 56 heads) and
    is cleared independently when THAT slot's `sigma` moves upward (new pass / restart).
    """

    __slots__ = ("_max_slots", "_slots", "_active_sig", "hits", "misses", "resets")

    def __init__(self, max_slots: int = 4) -> None:
        self._max_slots = max(1, int(max_slots))
        # Ordered insertion/LRU map: signature -> {"last_sigma": float | None, "data": dict, "heads": dict}
        self._slots: dict[tuple | None, dict] = {}
        self._active_sig: tuple | None = None
        self.hits = 0
        self.misses = 0
        self.resets = 0

    def _active_slot(self) -> dict:
        slot = self._slots.get(self._active_sig)
        if slot is None:
            slot = {"last_sigma": None, "data": {}, "heads": {}}
            self._slots[self._active_sig] = slot
        return slot

    def sync(self, signature: tuple, sigma: float | None = None) -> bool:
        """Select (or reset) the slot for `signature`. Returns `True` when the slot was cleared."""
        slot = self._slots.get(signature)
        reset = slot is None
        if not reset and sigma is not None and slot["last_sigma"] is not None:
            reset = float(sigma) > float(slot["last_sigma"]) + 1e-3

        if reset:
            slot = {"last_sigma": None, "data": {}, "heads": {}}
            self._slots.pop(signature, None)
            self._slots[signature] = slot
            while len(self._slots) > self._max_slots:
                oldest_key = next(iter(self._slots))
                if oldest_key == signature:
                    break
                del self._slots[oldest_key]
            self.resets += 1
        else:
            # Refresh LRU position
            self._slots.pop(signature, None)
            self._slots[signature] = slot

        self._active_sig = signature
        if sigma is not None:
            slot["last_sigma"] = float(sigma)
        return reset

    def get(self, key) -> tuple[torch.Tensor, torch.Tensor] | None:
        slot = self._slots.get(self._active_sig)
        if isinstance(key, HeadSliceKey):
            hkey = (int(key.block_idx), str(key.v_tag))
            entry = slot["heads"].get(hkey) if slot is not None else None
            hs = int(key.head_start)
            he = hs + int(key.head_count)
            if (
                entry is not None
                and hs >= 0
                and he > hs
                and he <= len(entry["valid"])
                and all(entry["valid"][hs:he])
            ):
                self.hits += 1
                return (entry["km"][hs:he].clone(), entry["vsc"][hs:he].clone())
            self.misses += 1
            return None

        hit = slot["data"].get(key) if slot is not None else None
        if hit is None:
            self.misses += 1
        else:
            self.hits += 1
        return hit

    def put(self, key, kmean: torch.Tensor, vscale: torch.Tensor) -> None:
        if kmean is None or vscale is None:
            return
        if isinstance(key, HeadSliceKey):
            slot = self._active_slot()
            hkey = (int(key.block_idx), str(key.v_tag))
            hs = int(key.head_start)
            g = int(kmean.shape[0])
            d = int(kmean.shape[1])
            he = hs + g
            entry = slot["heads"].get(hkey)
            if (
                entry is None
                or entry["km"].shape[1] != d
                or entry["km"].device != kmean.device
                or entry["km"].dtype != kmean.dtype
                or entry["vsc"].dtype != vscale.dtype
            ):
                km_buf = torch.empty((he, d), dtype=kmean.dtype, device=kmean.device)
                vsc_buf = torch.empty((he, d), dtype=vscale.dtype, device=vscale.device)
                valid = [False] * he
                entry = {"km": km_buf, "vsc": vsc_buf, "valid": valid}
                slot["heads"][hkey] = entry
            elif he > entry["km"].shape[0]:
                old_h = int(entry["km"].shape[0])
                km_new = torch.empty((he, d), dtype=kmean.dtype, device=kmean.device)
                vsc_new = torch.empty((he, d), dtype=vscale.dtype, device=vscale.device)
                km_new[:old_h].copy_(entry["km"])
                vsc_new[:old_h].copy_(entry["vsc"])
                entry["km"] = km_new
                entry["vsc"] = vsc_new
                entry["valid"].extend([False] * (he - old_h))
            entry["km"][hs:he].copy_(kmean)
            entry["vsc"][hs:he].copy_(vscale)
            for hi in range(hs, he):
                entry["valid"][hi] = True
            return

        self._active_slot()["data"][key] = (kmean, vscale)

    def clear(self) -> None:
        self._slots.clear()
        self._active_sig = None

    def __len__(self) -> int:
        slot = self._slots.get(self._active_sig)
        return (len(slot["data"]) + len(slot["heads"])) if slot is not None else 0


# ---------------------------------------------------------------------------
# Streaming entry point
# ---------------------------------------------------------------------------

def _permute_nhd_span_inplace(
    tensor: torch.Tensor,
    start: int,
    stop: int,
    idx: torch.Tensor,
    head_chunk: int = 2,
) -> None:
    """In-place token permutation of `[1, S, g, D]` over `start:stop` (mirrors chunked_sage)."""
    if stop <= start or idx is None:
        return
    view = tensor[0, start:stop]
    g = view.shape[1]
    step = max(1, int(head_chunk))
    for h0 in range(0, g, step):
        h1 = min(h0 + step, g)
        view[:, h0:h1, :] = view[:, h0:h1, :].index_select(0, idx)


def _gather_rope_rows(rope_freqs: torch.Tensor, row_perm: torch.Tensor, t: int) -> torch.Tensor:
    """Row-gather a rotation table laid out as `[..., T, ..., rot/2, 2, 2]`.

    H3 hands us `[1, T, 1, rot/2, 2, 2]` (see `rope_rotation_table`), so the token axis
    is **dim 1**, not dim 0 — indexing dim 0 silently touches the batch axis (and would
    mis-fire even for `T == 1` if dim 0 were checked first!).
    """
    t = int(t)
    idx = row_perm if row_perm.device == rope_freqs.device else row_perm.to(rope_freqs.device)
    if rope_freqs.ndim == 6 and rope_freqs.shape[1] == t:
        return rope_freqs.index_select(1, idx)
    # Prefer non-batch axes (dim >= 1) when batch dim is singleton so T == 1 stays safe.
    lead = rope_freqs.dim() - 3
    search_dims = list(range(1, lead)) + [0] if (lead >= 2 and rope_freqs.shape[0] == 1) else list(range(lead))
    for dim in search_dims:
        if rope_freqs.shape[dim] == t:
            return rope_freqs.index_select(dim, idx)
    raise ValueError(
        f"sol_streaming: rope_freqs {tuple(rope_freqs.shape)} has no axis of length T={t}"
    )


def run_morton_chunked_sol_attn(
    qkv_chunk_fn,
    *,
    t: int,
    h: int,
    rope_freqs: torch.Tensor,
    qk_norm_weights: tuple[torch.Tensor, torch.Tensor],
    row_perm: torch.Tensor | None = None,
    inv_perm: torch.Tensor | None = None,
    va: int = 0,
    vb: int = 0,
    tau: float = 1.0,
    topk_ratio: float = 0.0,
    scale: float | None = None,
    sink_blocks=None,
    sink_q=None,
    tail: bool = True,
    token_aug: int = 0,
    rope_eps: float = 1e-5,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    stats_cache: StreamStatsCache | None = None,
    stats_key=None,
    pass_counter: dict | None = None,
    rope_already_permuted: bool = False,
    defer_inv_perm: bool = False,
    sm89_attn_engine: str = "off",
    q_outlier_guard: float = 0.0,
    q_skip_blocks: int = 0,
    q_skip_range: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Run one head group through `sol_attn_chunked` without materialising Q/K/V.

    ``qkv_chunk_fn(rows, t0, t1) -> [m, 3*h*128] bf16`` must produce the fused QKV
    projection of the **already-permuted** rows. ``rows`` is the global gather index
    (or ``None`` when the phase permutation is the identity, so the caller can slice).

    ``rope_freqs`` arrives in base order unless ``rope_already_permuted=True`` (used when
    a block reuses one permuted rotation table across all `hc` head groups so `comfy_kitchen`'s
    single-entry `_ROPE_FAB_CACHE` hits on groups `1..hc-1`).

    When ``sm89_attn_engine`` is ``"auto"``, ``"fp8_pv"``, or ``"native_int8"`` and the
    standalone SM89 ``sm89_sol_ops`` DLL is available, dispatches to
    ``sm89_sol_ops.sm89_sol_attn_chunked`` (with automatic `vscale` cache-slot isolation
    between `fp8_pv` and `native_int8`/stock). Otherwise uses stock ``comfy_kitchen``.

    Returns the output **already inverse-permuted** back to base order, unless
    ``defer_inv_perm=True`` (in which case the caller fuses inverse permutation into
    downstream `out_proj` ConvRot quantization).
    """
    t = int(t)
    h = int(h)
    chunk = max(64, (int(chunk_tokens) // 64) * 64)

    # Phase-φ rotation table: same row order as the QKV chunks we are about to build.
    if row_perm is None or rope_already_permuted:
        rope_src = rope_freqs
    else:
        rope_src = _gather_rope_rows(rope_freqs, row_perm, t)

    eng_req = str(sm89_attn_engine or "off").strip().lower()
    use_sm89_sol = False
    chosen_sm89_eng = "off"
    _sm89_sol_mod = None
    if eng_req != "off":
        try:
            from . import sm89_sol_ops as _sm89_sol_mod  # type: ignore[no-redef]
        except Exception:
            try:
                import seamkit_ext.sm89_sol_ops as _sm89_sol_mod  # type: ignore[no-redef]
            except Exception:
                _sm89_sol_mod = None
        if _sm89_sol_mod is not None and _sm89_sol_mod.is_available():
            chosen_sm89_eng = _sm89_sol_mod.resolve_engine(eng_req)
            use_sm89_sol = chosen_sm89_eng in ("fp8_pv", "native_int8")

    # Isolate `vscale` cache slots when `fp8_pv` (`amax/2.25`) is active vs INT8 (`amax/127`).
    v_tag = "fp8_pv" if (use_sm89_sol and chosen_sm89_eng == "fp8_pv") else ""
    eff_stats_key = stats_key
    if v_tag and stats_key is not None:
        if isinstance(stats_key, HeadSliceKey):
            eff_stats_key = HeadSliceKey(
                stats_key.block_idx, stats_key.head_start, stats_key.head_count, v_tag=v_tag
            )
        else:
            eff_stats_key = (stats_key, v_tag)

    cached = stats_cache.get(eff_stats_key) if (stats_cache is not None and eff_stats_key is not None) else None
    kmean = cached[0] if cached is not None else None
    vscale = cached[1] if cached is not None else None

    def _factory():
        # `sol_attn_chunked` calls this once per producer pass (twice on bootstrap).
        if pass_counter is not None:
            pass_counter["passes"] = int(pass_counter.get("passes", 0)) + 1
        for t0 in range(0, t, chunk):
            t1 = min(t0 + chunk, t)
            rows = None if row_perm is None else row_perm[t0:t1]
            block = qkv_chunk_fn(rows, t0, t1)
            got = int(block.shape[-2])
            if got != t1 - t0:
                # Guard rail: a callback that forgets to slice produces a full-length
                # "chunk", and the kernel only complains later with a confusing
                # "chunk starts must be 64-aligned". Fail with the real cause instead.
                raise ValueError(
                    f"run_morton_chunked_sol_attn: chunk [{t0},{t1}) produced {got} rows; "
                    "the callback must slice rows [t0:t1) (or gather exactly t1-t0 rows)"
                )
            yield block

    eff_sink_q = None if sink_q is None else list(sink_q)
    if q_skip_range is not None:
        q_skip_lo, q_skip_hi = max(0, int(q_skip_range[0])), max(0, int(q_skip_range[1]))
    else:
        q_skip_lo, q_skip_hi = 0, max(0, int(q_skip_blocks))
    if q_skip_lo == 0 and q_skip_hi > 0 and eff_sink_q is not None and len(eff_sink_q) >= 2:
        eff_sink_q = [max(int(eff_sink_q[0]), q_skip_hi), max(int(eff_sink_q[1]), q_skip_hi)]

    if use_sm89_sol and _sm89_sol_mod is not None:
        out, km_next, vsc_next = _sm89_sol_mod.sm89_sol_attn_chunked(
            _factory,
            t,
            h,
            rope_src,
            qk_norm_weights,
            kmean=kmean,
            vscale=vscale,
            tau=float(tau),
            topk_ratio=float(topk_ratio),
            scale=scale,
            sink_blocks=None if sink_blocks is None else list(sink_blocks),
            sink_q=eff_sink_q,
            rope_eps=float(rope_eps),
            tail=bool(tail),
            token_aug=int(token_aug),
            engine=chosen_sm89_eng,
            q_outlier_guard=float(q_outlier_guard),
            q_skip_range=(q_skip_lo, q_skip_hi) if q_skip_hi > q_skip_lo else None,
        )
    else:
        import comfy_kitchen.backends.cuda as cuda_backend

        out, km_next, vsc_next = cuda_backend.sol_attn_chunked(
            _factory,
            t,
            h,
            rope_src,
            qk_norm_weights,
            kmean=kmean,
            vscale=vscale,
            tau=float(tau),
            topk_ratio=float(topk_ratio),
            scale=scale,
            sink_blocks=None if sink_blocks is None else list(sink_blocks),
            sink_q=eff_sink_q,
            rope_eps=float(rope_eps),
            tail=bool(tail),
            token_aug=int(token_aug),
        )

    if stats_cache is not None and eff_stats_key is not None:
        stats_cache.put(eff_stats_key, km_next, vsc_next)

    if not defer_inv_perm and inv_perm is not None and int(vb) > int(va):
        _permute_nhd_span_inplace(out, int(va), int(vb), inv_perm)
    return out
