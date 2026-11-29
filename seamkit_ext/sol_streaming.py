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
    "ChunkedSupport",
    "StreamStatsCache",
    "probe_sol_chunked_support",
    "run_morton_chunked_sol_attn",
    "stats_signature",
]

#: Chunk length fed to `sol_attn_chunked` (roadmap: M = 4096, 64-aligned starts).
DEFAULT_CHUNK_TOKENS = 4096

_SOL_HD = 128

_CHUNKED_REQUIRED: tuple[str, ...] = (
    "qkv_chunks", "t", "h", "rope_freqs", "qk_norm_weights", "kmean", "vscale",
    "tau", "scale", "sink_blocks", "sink_q", "tail", "token_aug",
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

def stats_signature(t: int, va: int, vb: int, device: torch.device | str | None = None) -> tuple:
    """Identity of one streaming layout; a change invalidates every cached statistic.

    The group width is part of the per-entry key instead, because one step streams several
    head groups with different `h` through the same cache.
    """
    dev = "" if device is None else str(device)
    return (int(t), int(va), int(vb), dev)


class StreamStatsCache:
    """Per `(block, group)` `(kmean, vscale)` carried across denoise steps.

    Both tensors are `[h, 128] fp32` (~7 KB for `h=14`), so a 50-block / 4-group model
    holds ~2.8 MB. Cleared when:

    * the streaming shape changes (`t`, group width, video span, device) — new resolution,
      a different head split, or a re-layout;
    * `sigma` moves **upward**, which inside one sampler run never happens — it means a
      new pass or a restart, and last run's quantisation scales must not leak into it.
    """

    __slots__ = ("_signature", "_last_sigma", "_data", "hits", "misses", "resets")

    def __init__(self) -> None:
        self._signature: tuple | None = None
        self._last_sigma: float | None = None
        self._data: dict = {}
        self.hits = 0
        self.misses = 0
        self.resets = 0

    def sync(self, signature: tuple, sigma: float | None = None) -> bool:
        """Align the cache with the current step. Returns `True` when it was cleared."""
        reset = signature != self._signature
        if not reset and sigma is not None and self._last_sigma is not None:
            reset = float(sigma) > float(self._last_sigma) + 1e-3
        if reset:
            self._data.clear()
            self._signature = signature
            self.resets += 1
        if sigma is not None:
            self._last_sigma = float(sigma)
        return reset

    def get(self, key) -> tuple[torch.Tensor, torch.Tensor] | None:
        hit = self._data.get(key)
        if hit is None:
            self.misses += 1
        else:
            self.hits += 1
        return hit

    def put(self, key, kmean: torch.Tensor, vscale: torch.Tensor) -> None:
        self._data[key] = (kmean, vscale)

    def clear(self) -> None:
        self._data.clear()
        self._signature = None
        self._last_sigma = None

    def __len__(self) -> int:
        return len(self._data)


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
    is **dim 1**, not dim 0 — indexing dim 0 silently touches the batch axis and lands
    out of bounds inside the CUDA gather kernel.
    """
    for dim in range(rope_freqs.dim() - 3):
        if rope_freqs.shape[dim] == int(t):
            return rope_freqs.index_select(dim, row_perm)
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
) -> torch.Tensor:
    """Run one head group through `sol_attn_chunked` without materialising Q/K/V.

    ``qkv_chunk_fn(rows, t0, t1) -> [m, 3*h*128] bf16`` must produce the fused QKV
    projection of the **already-permuted** rows. ``rows`` is the global gather index
    (or ``None`` when the phase permutation is the identity, so the caller can slice).

    ``rope_freqs`` arrives in base order (the caller permutes `X` rows), so it is
    gathered here with the same ``row_perm`` before the packed-FAB build.

    Returns the output **already inverse-permuted** back to base order.
    """
    import comfy_kitchen.backends.cuda as cuda_backend

    t = int(t)
    h = int(h)
    chunk = max(64, (int(chunk_tokens) // 64) * 64)

    # Phase-φ rotation table: same row order as the QKV chunks we are about to build.
    rope_src = rope_freqs if row_perm is None else _gather_rope_rows(rope_freqs, row_perm, t)

    cached = stats_cache.get(stats_key) if (stats_cache is not None and stats_key is not None) else None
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

    out, km_next, vsc_next = cuda_backend.sol_attn_chunked(
        _factory,
        t,
        h,
        rope_src,
        qk_norm_weights,
        kmean=kmean,
        vscale=vscale,
        tau=float(tau),
        scale=scale,
        sink_blocks=None if sink_blocks is None else list(sink_blocks),
        sink_q=None if sink_q is None else list(sink_q),
        rope_eps=float(rope_eps),
        tail=bool(tail),
        token_aug=int(token_aug),
    )

    if stats_cache is not None and stats_key is not None:
        stats_cache.put(stats_key, km_next, vsc_next)

    if inv_perm is not None and int(vb) > int(va):
        _permute_nhd_span_inplace(out, int(va), int(vb), inv_perm)
    return out
