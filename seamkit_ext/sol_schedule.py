# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 comfyui-h3-seamkit contributors
"""Track A1: U-shaped per-layer `(tau, token_aug)` schedule for Sol-Attn.

Why a U shape
-------------
MiniMax-H3's 50 DiT blocks do not share one optimal sparsity level:

* **head (0-5)** binds camera pose, multi-reference identity and global geometry;
* **tail (42-49)** owns high-frequency contours, eye highlights and the seams of our
  chunked windows;
* **middle (10-39)** is smooth, cross-frame redundant, and is exactly where
  `token_aug=64` costs a second histogram pass plus `276 MiB` (10s) / `553 MiB` (15s)
  of extra workspace inside `sol_attn_plan`.

So we spend precision at the edges and buy speed in the middle, keeping the base
`sol_tau` / `sol_token_aug` node widgets as the center of the schedule.

Hard constraint (verified against `comfy_kitchen` 0.2.x on this machine)
-----------------------------------------------------------------------
`sol_attn` validates `token_aug` as **a multiple of 64 up to 256**; passing 32 raises
``RuntimeError: sol_attn: token_aug must be a multiple of 64 up to 256, got 32``.
The roadmap's "transition = ``min(32, a0)``" row therefore *cannot* be emitted verbatim.
We floor it to the 64-grid, i.e. transition layers land on **0** (the only legal value
below 64). :func:`align_token_aug` is the single place that enforces this, and every
return path is asserted by `tests/test_track_a1_sol_schedule.py`.

Why floor (0) rather than ceil (64) — measured on this box, T=65,536 / h=14 / BF16:

    transition (tau=1.35)   per-layer   cos vs base(tau=1.30, aug=64)
    aug = 0                  39.3 ms     0.997911
    aug = 64                 55.3 ms     0.999908

`aug=64` costs **+40.7%** on those 6 blocks for `+0.0020` cos, and buys nothing in VRAM
because the step peak is pinned by the 14 edge layers that keep `aug0`. Flooring is worth
~4.5% of total Sol-Attn time (≈1.6% end-to-end at 10s, where attention is ~36% of a step).
These are single-layer synthetic-tensor numbers: real-video A/B is still the gate before
anyone should trust the schedule on a shipped workflow.
"""

from __future__ import annotations

import math

__all__ = [
    "AUG_STEP",
    "AUG_MAX",
    "TAU_MIN",
    "VALID_SOL_SCHEDULES",
    "align_token_aug",
    "layer_band",
    "resolve_layer_sol_params",
    "max_layer_token_aug",
    "describe_schedule",
]

#: `sol_attn` requires `token_aug % 64 == 0`.
AUG_STEP = 64
#: `sol_attn` caps `token_aug` at 256.
AUG_MAX = 256
#: Node widget `sol_tau` minimum; keep scheduled tau inside the legal range.
TAU_MIN = 0.30

VALID_SOL_SCHEDULES: tuple[str, ...] = ("uniform", "u_shape_balanced", "u_shape_fast")

# Band geometry is defined for the 50-block H3 stack and scaled proportionally for any
# other depth: head 6, transition-a 4, middle 30, transition-b 2, tail 8 (sums to 50).
_BAND_WEIGHTS: tuple[tuple[str, int], ...] = (
    ("head", 6),
    ("trans_a", 4),
    ("mid", 30),
    ("trans_b", 2),
    ("tail", 8),
)
_REF_DEPTH = sum(w for _, w in _BAND_WEIGHTS)

# (tau delta vs base, token_aug policy) per band.
#   "base" -> keep base_aug
#   "zero" -> 0
#
# Invariant: `d_tau >= 0` on EVERY band. Edge layers (head 0-5, tail 42-49) anchor at the
# user's baseline `(tau0, aug0)` instead of dipping below `tau0`: because the Gaussian tail
# `1 - Phi(tau)` is strictly convex for `tau > 0`, lowering `tau` at the edges adds MORE
# exact blocks per unit delta than raising `tau` in the interior saves (e.g. on Pass-1 at
# `tau0=1.10`, `-0.10` inflates edge exact blocks 13.6% -> 15.9% on 28% of the network!).
_SCHEDULE_TABLE: dict[str, dict[str, tuple[float, str]]] = {
    "u_shape_balanced": {
        "head": (0.00, "base"),
        "trans_a": (+0.10, "zero"),
        "mid": (+0.25, "zero"),
        "trans_b": (+0.10, "zero"),
        "tail": (0.00, "base"),
    },
    "u_shape_fast": {
        "head": (0.00, "base"),
        "trans_a": (+0.20, "zero"),
        "mid": (+0.40, "zero"),
        "trans_b": (+0.20, "zero"),
        "tail": (0.00, "base"),
    },
}


def align_token_aug(aug: object) -> int:
    """Floor `aug` onto the legal `{0, 64, 128, 192, 256}` grid.

    Non-numeric / NaN / negative inputs collapse to 0. Never returns an illegal value,
    even if a future node widget sends something unexpected.
    """
    try:
        val = float(aug)  # accepts numpy scalars / strings
    except (TypeError, ValueError):
        return 0
    if not math.isfinite(val) or val <= 0.0:
        return 0
    steps = int(val // AUG_STEP)
    return int(min(AUG_MAX, max(0, steps * AUG_STEP)))


def _band_ranges(num_blocks: int) -> dict[str, tuple[int, int]] | None:
    """Resolve proportional band boundaries; `None` when depth is unknown."""
    n = int(num_blocks)
    if n <= 0:
        return None

    counts: dict[str, int] = {}
    for name, weight in _BAND_WEIGHTS:
        counts[name] = max(1, int(round(n * weight / _REF_DEPTH)))

    # Squeeze into `n` slots: head and transition-a come first, tail and transition-b last.
    head_n = counts["head"]
    t1_n = counts["trans_a"]
    tail_n = counts["tail"]
    t2_n = counts["trans_b"]
    while head_n + t1_n + t2_n + tail_n > n:
        # Shrink interior bands first; never drop the head/tail anchors entirely.
        if t1_n >= max(t2_n, tail_n) and t1_n > 0:
            t1_n -= 1
        elif tail_n > 1:
            tail_n -= 1
        elif t2_n > 0:
            t2_n -= 1
        elif head_n > 1:
            head_n -= 1
        else:  # pragma: no cover - n <= 0 already returned
            break

    head_end = head_n
    t1_end = min(n, head_n + t1_n)
    tail_start = max(t1_end, n - tail_n)
    t2_start = max(t1_end, tail_start - t2_n)
    t2_end = max(t2_start, tail_start)
    return {
        "head": (0, head_end),
        "trans_a": (head_end, t1_end),
        "mid": (t1_end, t2_start),
        "trans_b": (t2_start, t2_end),
        "tail": (t2_end, n),
    }


def layer_band(block_idx: object, num_blocks: object) -> str:
    """Classify one block into `head|trans_a|mid|trans_b|tail` (`unknown` if depth is 0)."""
    try:
        depth = int(num_blocks)
    except (TypeError, ValueError):
        depth = 0
    ranges = _band_ranges(depth)
    if ranges is None:
        return "unknown"
    n = ranges["tail"][1]
    try:
        i = int(block_idx) % n
    except (TypeError, ValueError):
        return "unknown"
    for name in ("head", "trans_a", "mid", "trans_b", "tail"):
        lo, hi = ranges[name]
        if lo <= i < hi:
            return name
    return "unknown"  # pragma: no cover - ranges tile [0, n)


def _aug_for_policy(policy: str, base_aug: int) -> int:
    if policy == "base":
        return align_token_aug(base_aug)
    return 0


def resolve_layer_sol_params(
    block_idx: int,
    num_blocks: int,
    base_tau: float,
    base_aug: int,
    schedule: str = "uniform",
    sigma: float | None = None,
) -> tuple[float, int]:
    """Return the `(tau, token_aug)` a given block should use.

    ``schedule="uniform"`` (or an unknown schedule / unknown depth) returns the base pair
    unchanged, which is what makes ``seamkit_accel_profile=safe`` + ``uniform`` bit-identical
    to the pre-Track-A1 path.

    ``sigma`` is accepted for forward compatibility with per-step schedules (e.g. pulling
    `tau` back on the last refinement step). It is deliberately **unused** in Sprint 1 so
    the mapping stays a pure function of the layer index and is trivially testable.
    """
    del sigma  # reserved; Sprint 1 keeps the schedule step-invariant

    try:
        tau0 = float(base_tau)
    except (TypeError, ValueError):
        tau0 = TAU_MIN
    if not math.isfinite(tau0):
        tau0 = TAU_MIN
    aug0 = align_token_aug(base_aug)

    name = str(schedule or "uniform").strip().lower()
    if name not in _SCHEDULE_TABLE:
        return tau0, aug0

    band = layer_band(block_idx, num_blocks)
    entry = _SCHEDULE_TABLE[name].get(band)
    if entry is None:
        return tau0, aug0

    d_tau, policy = entry
    tau = max(TAU_MIN, round(tau0 + d_tau, 4))
    return tau, _aug_for_policy(policy, aug0)


def max_layer_token_aug(num_blocks: int, base_aug: int, schedule: str = "uniform") -> int:
    """Largest `token_aug` any layer will request this step (VRAM planner input).

    Edge layers keep the base value, so the U-shape never *raises* the workspace above
    the stock `sol_attn_plan(..., token_aug=base)` estimate; middle layers dropping to 0
    only frees memory. Depth is irrelevant here, but kept in the signature so callers do
    not have to special-case `uniform`.
    """
    aug0 = align_token_aug(base_aug)
    name = str(schedule or "uniform").strip().lower()
    table = _SCHEDULE_TABLE.get(name)
    if table is None:
        return aug0
    return max(_aug_for_policy(policy, aug0) for _, policy in table.values())


def describe_schedule(
    num_blocks: int,
    base_tau: float,
    base_aug: int,
    schedule: str = "uniform",
) -> list[dict]:
    """Human-readable band table (used by the node printout and the contract tests)."""
    ranges = _band_ranges(int(num_blocks)) or {}
    out: list[dict] = []
    for name, _ in _BAND_WEIGHTS:
        lo, hi = ranges.get(name, (0, 0))
        if hi <= lo:
            continue
        tau, aug = resolve_layer_sol_params(lo, num_blocks, base_tau, base_aug, schedule)
        out.append(
            {
                "band": name,
                "start": lo,
                "end": hi,
                "layers": hi - lo,
                "tau": tau,
                "token_aug": aug,
            }
        )
    return out
