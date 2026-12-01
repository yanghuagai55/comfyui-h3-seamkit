# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 comfyui-h3-seamkit contributors
"""SeamKit external acceleration layer (zero-intrusion plugin for `comfy_kitchen`).

Design contract (docs/V3_EXTREME_8GB_EXPLORATION_ROADMAP.md §1.2/§1.3):

* Nothing in here ever imports or patches `site-packages/comfy_kitchen` files. All probes are
  read-only `inspect`/`hasattr` checks, all hooks are called *from* our own patched forwards.
* Three-level switch, highest priority first:
    1. ``H3_SEAMKIT_PATCH=0``  -> global escape hatch, forces profile ``off`` (stock path);
    2. node widget ``seamkit_accel_profile`` (``off``/``safe``/``fast``/``extreme``);
    3. ``seamkit_ext.set_enabled(False)`` -> best-effort registry disable + state latch.
* Every public helper here is total: it never raises into the sampling loop.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger("comfyui-h3-seamkit.seamkit_ext")

__all__ = [
    "MASTER_ENV",
    "DEFAULT_PROFILE",
    "PROFILES",
    "PROFILE_RANK",
    "master_enabled",
    "normalize_profile",
    "resolve_profile",
    "profile_rank",
    "profile_at_least",
    "set_enabled",
    "is_enabled",
    "get_state",
]

#: Global escape hatch. `H3_SEAMKIT_PATCH=0` -> pure stock `comfy_kitchen` path.
MASTER_ENV = "H3_SEAMKIT_PATCH"

#: Conservative default: legacy workflows keep byte-identical behavior until opted in.
DEFAULT_PROFILE = "off"

#: Ordered from cheapest/safest to most aggressive.
PROFILES: tuple[str, ...] = ("off", "safe", "fast", "extreme")
PROFILE_RANK: dict[str, int] = {name: idx for idx, name in enumerate(PROFILES)}

#: Values accepted as "disabled" for `H3_SEAMKIT_PATCH` (case-insensitive).
_FALSEY = frozenset({"0", "false", "off", "no", "n", "disable", "disabled"})

#: Process-local latch, flipped by `set_enabled(False)`.
_STATE: dict[str, object] = {"enabled": True, "reason": None}

#: Backend name we (will) register in `ck.registry` from Sprint 2 onward.
REGISTRY_BACKEND = "seamkit_cuda"


def master_enabled() -> bool:
    """`True` unless `H3_SEAMKIT_PATCH` is explicitly falsy (unset/empty = enabled)."""
    raw = os.environ.get(MASTER_ENV)
    if raw is None:
        return True
    return str(raw).strip().lower() not in _FALSEY


def normalize_profile(name: object) -> str:
    """Coerce any widget value into one of :data:`PROFILES` (unknown -> ``off``)."""
    s = str(name if name is not None else "").strip().lower()
    return s if s in PROFILE_RANK else "off"


def resolve_profile(requested: object = None) -> str:
    """Apply the master gate on top of the requested node profile."""
    if not master_enabled():
        return "off"
    if not _STATE["enabled"]:
        return "off"
    return normalize_profile(DEFAULT_PROFILE if requested is None else requested)


def profile_rank(profile: object) -> int:
    return PROFILE_RANK.get(normalize_profile(profile), 0)


def profile_at_least(profile: object, minimum: str) -> bool:
    """`True` when `profile` is at least as aggressive as `minimum`."""
    return profile_rank(profile) >= PROFILE_RANK.get(normalize_profile(minimum), 0)


def set_enabled(enabled: bool) -> bool:
    """Runtime kill-switch.

    ``set_enabled(False)`` latches the layer off and best-effort calls
    ``ck.registry.disable("seamkit_cuda")`` so a registered named backend stops being
    dispatched. Returns ``True`` when the registry call succeeded (or was unnecessary).
    """
    if enabled:
        _STATE["enabled"] = True
        _STATE["reason"] = None
        return True

    _STATE["enabled"] = False
    _STATE["reason"] = "set_enabled(False)"
    ok = True
    try:
        import comfy_kitchen as ck  # local import: keep module import side-effect free

        registry = getattr(ck, "registry", None)
        if registry is None:
            ok = False
        elif REGISTRY_BACKEND in {str(k) for k in (registry.list_backends() or {})}:
            registry.disable(REGISTRY_BACKEND)
        else:
            ok = True  # nothing registered -> nothing to undo
    except Exception as exc:  # pragma: no cover - defensive
        ok = False
        logger.warning(
            "seamkit_ext: registry disable failed (%s); local latch still applied",
            type(exc).__name__,
        )
    return ok


def is_enabled() -> bool:
    return bool(_STATE["enabled"]) and master_enabled()


def get_state() -> dict:
    """Snapshot for node summaries / test assertions."""
    return {
        "enabled": is_enabled(),
        "master_env": MASTER_ENV,
        "master_env_value": os.environ.get(MASTER_ENV),
        "master_enabled": master_enabled(),
        "latch_enabled": bool(_STATE["enabled"]),
        "reason": _STATE["reason"],
    }
