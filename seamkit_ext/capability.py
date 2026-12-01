# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 comfyui-h3-seamkit contributors
"""Probe-Before-Use capability layer for the SeamKit external plugin.

Roadmap §1.3 rule 3: every upstream symbol we touch is verified with
`inspect.signature` *before* use. When `comfy_kitchen` renames a parameter or drops a
symbol we only disable the affected sub-feature and emit **one** `logger.warning` line —
we never raise into the sampling loop.

Probe statuses
--------------
``ok``            signature inspected and all required parameters present
``missing``       symbol absent, or a required parameter is gone  -> feature must be off
``unverifiable``  C-extension `(*args, **kwargs)` with no usable docstring; the numeric
                  self-test (``numeric_selftest``) is the only honest gate, so we let the
                  call site try/except decide instead of disabling the feature

All helpers are total: exceptions are caught and converted into status strings.
"""

from __future__ import annotations

import inspect
import logging
import time
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("comfyui-h3-seamkit.seamkit_ext.capability")

__all__ = [
    "ProbeResult",
    "Capabilities",
    "get_capabilities",
    "numeric_selftest",
    "sol_trusted",
    "reset_cache",
    "probe_property",
]

# Parameters our call sites actually pass. Missing any of them = feature off.
_SOL_ATTN_REQUIRED: tuple[str, ...] = (
    "q", "k", "v", "tau", "scale", "sink_blocks", "sink_q", "topk_ratio", "tail", "token_aug",
)
_SOL_ATTN_CHUNKED_REQUIRED: tuple[str, ...] = (
    "qkv_chunks", "t", "h", "rope_freqs", "qk_norm_weights", "kmean", "vscale",
    "tau", "topk_ratio", "scale", "sink_blocks", "sink_q", "tail", "token_aug",
)
_SOL_PLAN_REQUIRED: tuple[str, ...] = ("total",)
_W4A8_REQUIRED: tuple[str, ...] = ("x", "qdata", "s_rel", "s_channel", "bias")
_REGISTRY_METHODS: tuple[str, ...] = (
    "register", "disable", "enable", "list_backends", "is_available", "set_priority",
)

_PROBE_CACHE: dict[str, Any] = {}
_SELFTEST: dict[str, Any] = {"status": "unknown", "cos": None, "rel_l2": None, "ms": None, "device": ""}


# ---------------------------------------------------------------------------
# Signature probing
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ProbeResult:
    """Outcome of one `inspect.signature` check."""

    name: str
    status: str  # "ok" | "unverifiable" | "missing"
    params: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    note: str = ""

    @property
    def usable(self) -> bool:
        return self.status != "missing"

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "status": self.status,
            "missing": list(self.missing),
            "note": self.note,
        }


def _describe(target: Any) -> tuple[tuple[str, ...], bool]:
    """Return `(named_parameters, has_var_keyword)`; `((), False)` when not inspectable."""
    try:
        sig = inspect.signature(target)
    except (TypeError, ValueError):
        return (), False
    names: list[str] = []
    var_kw = False
    for p in sig.parameters.values():
        if p.kind is p.VAR_KEYWORD:
            var_kw = True
        elif p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY):
            names.append(p.name)
    return tuple(names), var_kw


def _docstring_mentions(target: Any) -> frozenset[str]:
    """Cheap keyword harvest for pybind functions that hide behind `*args, **kwargs`."""
    try:
        doc = inspect.getdoc(target) or ""
    except Exception:
        return frozenset()
    if not doc:
        return frozenset()
    return frozenset({w.strip("`,:()[]'\"") for w in doc.split()})


def probe_property(name: str, target: Any, required: tuple[str, ...]) -> ProbeResult:
    """Verify `required` parameters exist on `target` without calling it."""
    if target is None:
        return ProbeResult(name=name, status="missing", missing=tuple(required), note="symbol absent")

    params, var_kw = _describe(target)
    if params:
        missing = tuple(p for p in required if p not in params)
    elif var_kw:
        # C-extension dispatcher: signature is opaque. Fall back to docstring keywords.
        words = _docstring_mentions(target)
        if not words:
            return ProbeResult(
                name=name,
                status="unverifiable",
                params=(" *args", "**kwargs"),
                note="C-extension signature opaque; gated by numeric auto-test + call-site try/except",
            )
        missing = tuple(p for p in required if p not in words)
    else:
        missing = tuple(required)

    if missing:
        return ProbeResult(
            name=name,
            status="missing",
            params=params,
            missing=missing,
            note="upstream signature changed",
        )
    return ProbeResult(name=name, status="ok", params=params)


def _probe_registry(ck: Any) -> ProbeResult:
    registry = getattr(ck, "registry", None)
    if registry is None:
        return ProbeResult(name="ck.registry", status="missing", missing=_REGISTRY_METHODS, note="symbol absent")
    have = {n for n in _REGISTRY_METHODS if hasattr(registry, n)}
    missing = tuple(n for n in _REGISTRY_METHODS if n not in have)
    if missing:
        return ProbeResult(name="ck.registry", status="missing", params=tuple(sorted(have)), missing=missing)
    return ProbeResult(name="ck.registry", status="ok", params=tuple(_REGISTRY_METHODS))


# ---------------------------------------------------------------------------
# Aggregate capability report
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Capabilities:
    """One-shot, cacheable snapshot of everything the plugin needs upstream."""

    ck_version: str = "unknown"
    torch_version: str = ""
    cuda_version: str = ""
    device_name: str = ""
    sm_major: int = 0
    sol_attn: ProbeResult = field(default_factory=lambda: ProbeResult("ck.sol_attn", "missing"))
    sol_attn_chunked: ProbeResult = field(default_factory=lambda: ProbeResult("ck.sol_attn_chunked", "missing"))
    sol_attn_plan: ProbeResult = field(default_factory=lambda: ProbeResult("_C.sol_attn_plan", "missing"))
    w4a8_int8_linear: ProbeResult = field(default_factory=lambda: ProbeResult("ck.w4a8_int8_linear", "missing"))
    registry: ProbeResult = field(default_factory=lambda: ProbeResult("ck.registry", "missing"))
    plan_bytes: dict = field(default_factory=dict)
    notes: tuple[str, ...] = ()

    @property
    def tracks(self) -> tuple[str, ...]:
        """Which roadmap tracks this runtime can actually run."""
        out: list[str] = []
        if self.sol_attn.usable and self.sol_attn.status == "ok":
            out.append("A1")
        if self.sol_attn_chunked.usable and self.sol_attn_chunked.status == "ok":
            out.append("A2")
        if self.w4a8_int8_linear.usable and self.w4a8_int8_linear.status == "ok":
            out.append("E3")
        return tuple(out)

    def summary_line(self) -> str:
        return (
            f"ck={self.ck_version} sm{self.sm_major} "
            f"sol_attn={self.sol_attn.status} sol_chunked={self.sol_attn_chunked.status} "
            f"w4a8={self.w4a8_int8_linear.status} registry={self.registry.status} "
            f"tracks={','.join(self.tracks) or 'none'}"
        )

    def as_dict(self) -> dict:
        return {
            "ck_version": self.ck_version,
            "torch_version": self.torch_version,
            "cuda_version": self.cuda_version,
            "device_name": self.device_name,
            "sm_major": self.sm_major,
            "sol_attn": self.sol_attn.as_dict(),
            "sol_attn_chunked": self.sol_attn_chunked.as_dict(),
            "sol_attn_plan": self.sol_attn_plan.as_dict(),
            "w4a8_int8_linear": self.w4a8_int8_linear.as_dict(),
            "registry": self.registry.as_dict(),
            "tracks": list(self.tracks),
        }


def _ck_version() -> str:
    try:
        from importlib.metadata import version

        return str(version("comfy_kitchen"))
    except Exception:
        return str(getattr(__import__("comfy_kitchen"), "__version__", "unknown"))


def _probe_plan_bytes(cuda_backend: Any, h: int = 2, t: int = 4096) -> dict:
    """Query `_C.sol_attn_plan` for `token_aug=0` vs `64` (0 VRAM, CPU-side sizing)."""
    out: dict[str, int] = {}
    core = getattr(cuda_backend, "_C", None)
    plan = getattr(core, "sol_attn_plan", None) if core is not None else None
    if plan is None:
        return out
    for aug in (0, 64):
        try:
            res = plan(1, int(t), int(h), token_aug=int(aug))
            total = res.get("total") if isinstance(res, dict) else None
            if total is not None:
                out[str(aug)] = int(total)
        except Exception:
            return {}
    return out


def get_capabilities(refresh: bool = False) -> Capabilities:
    """Build (and cache) the capability snapshot. Never raises."""
    if not refresh and "caps" in _PROBE_CACHE:
        return _PROBE_CACHE["caps"]

    notes: list[str] = []
    try:
        import torch

        torch_version = str(torch.__version__)
        cuda_version = str(torch.version.cuda or "")
    except Exception:
        torch_version, cuda_version = "", ""

    ck = None
    cuda_backend = None
    try:
        import comfy_kitchen as ck  # type: ignore[no-redef]
    except Exception as exc:
        notes.append(f"comfy_kitchen import failed: {type(exc).__name__}")
        ck = None
    if ck is not None:
        try:
            import comfy_kitchen.backends.cuda as cuda_backend  # type: ignore[no-redef]
        except Exception as exc:
            notes.append(f"cuda backend import failed: {type(exc).__name__}")
            cuda_backend = None

    device_name, sm_major = "", 0
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            device_name = str(getattr(props, "name", ""))
            sm_major = int(getattr(props, "major", 0))
    except Exception:
        pass

    if ck is None:
        caps = Capabilities(
            ck_version="unknown",
            torch_version=torch_version,
            cuda_version=cuda_version,
            device_name=device_name,
            sm_major=sm_major,
            notes=tuple(notes),
        )
        _PROBE_CACHE["caps"] = caps
        return caps

    sol_attn = probe_property("ck.sol_attn", getattr(ck, "sol_attn", None), _SOL_ATTN_REQUIRED)
    chunked_target = None
    if cuda_backend is not None:
        chunked_target = getattr(cuda_backend, "sol_attn_chunked", None)
    if chunked_target is None:
        chunked_target = getattr(ck, "sol_attn_chunked", None)
    sol_chunked = probe_property("ck.sol_attn_chunked", chunked_target, _SOL_ATTN_CHUNKED_REQUIRED)

    core = getattr(cuda_backend, "_C", None) if cuda_backend is not None else None
    sol_plan = probe_property(
        "_C.sol_attn_plan", getattr(core, "sol_attn_plan", None), _SOL_PLAN_REQUIRED
    )
    w4a8 = probe_property("ck.w4a8_int8_linear", getattr(ck, "w4a8_int8_linear", None), _W4A8_REQUIRED)
    registry = _probe_registry(ck)

    plan_bytes = _probe_plan_bytes(cuda_backend) if sol_plan.usable else {}

    for probe in (sol_attn, sol_chunked, w4a8, registry):
        if probe.status == "missing":
            notes.append(f"{probe.name}: missing {list(probe.missing)}")
        elif probe.status == "unverifiable":
            notes.append(f"{probe.name}: {probe.note}")

    caps = Capabilities(
        ck_version=_ck_version(),
        torch_version=torch_version,
        cuda_version=cuda_version,
        device_name=device_name,
        sm_major=sm_major,
        sol_attn=sol_attn,
        sol_attn_chunked=sol_chunked,
        sol_attn_plan=sol_plan,
        w4a8_int8_linear=w4a8,
        registry=registry,
        plan_bytes=plan_bytes,
        notes=tuple(notes),
    )
    _PROBE_CACHE["caps"] = caps

    for note in caps.notes:
        logger.warning("seamkit capability: %s (sub-feature disabled, generation continues)", note)
    return caps


# ---------------------------------------------------------------------------
# First-call numeric self-test (ABI sanity, not quality calibration)
# ---------------------------------------------------------------------------

def numeric_selftest(device: Any = None, refresh: bool = False, t: int = 4096, h: int = 2) -> dict:
    """Run `sol_attn` once against dense SDPA on a tiny low-rank tensor.

    Catches the real failure mode that signatures cannot see: a rebuilt/renamed `_C`
    whose semantics drifted (bad `scale` default, FP8 overflow, wrong sink offset).
    Returns a dict with `status` in ``pass|fail|skip``; never raises.
    """
    if not refresh and _SELFTEST["status"] in ("pass", "fail", "skip"):
        return dict(_SELFTEST)

    state = {"status": "skip", "cos": None, "rel_l2": None, "ms": None, "device": ""}
    try:
        import torch
        import torch.nn.functional as F

        import comfy_kitchen as ck

        if not torch.cuda.is_available():
            _SELFTEST.update(state)
            return dict(_SELFTEST)
        dev = torch.device(device or "cuda")
        state["device"] = str(dev)

        gen = torch.Generator(device=dev).manual_seed(20261129)
        dim = 128
        k_rank = 64
        tensors = []
        for _ in range(3):
            basis = torch.randn(k_rank, h * dim, device=dev, generator=gen)
            mix = torch.randn(t, k_rank, device=dev, generator=gen)
            mix = mix + 0.5 * torch.randn(t, k_rank, device=dev, generator=gen)
            tensors.append((mix @ basis).view(1, t, h, dim))

        q, k, v = tensors
        qn = q.float().norm(dim=-1, keepdim=True).mean()
        kn = k.float().norm(dim=-1, keepdim=True).mean()
        gain = (2.0 * (dim ** 0.5)) / (qn * kn).clamp_min(1e-6)
        q = (q.float() * gain.sqrt()).bfloat16().contiguous()
        k = (k.float() * gain.sqrt()).bfloat16().contiguous()
        v = v.bfloat16().contiguous()

        start = time.perf_counter()
        o_sol = ck.sol_attn(q, k, v, tau=1.3, tail=True, token_aug=0)
        torch.cuda.synchronize()
        state["ms"] = round((time.perf_counter() - start) * 1e3, 2)

        o_ref = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        ).transpose(1, 2)

        cos = F.cosine_similarity(o_sol.float().flatten(), o_ref.float().flatten(), dim=0).item()
        rel = ((o_sol.float() - o_ref.float()).norm() / o_ref.float().norm().clamp_min(1e-6)).item()
        state["cos"] = round(float(cos), 6)
        state["rel_l2"] = round(float(rel), 6)
        state["status"] = "pass" if (cos >= 0.95 and rel <= 0.35) else "fail"
        if state["status"] == "fail":
            logger.warning(
                "seamkit capability: sol_attn numeric self-test FAILED (cos=%.4f rel_l2=%.4f); "
                "falling back to dense SageAttention",
                cos,
                rel,
            )
        del o_sol, o_ref, q, k, v, tensors
    except Exception as exc:
        state["status"] = "skip" if type(exc).__name__ in ("OutOfMemoryError", "CudaError") else "fail"
        state["note"] = f"{type(exc).__name__}: {exc}"[:200]
        if state["status"] == "fail":
            logger.warning(
                "seamkit capability: sol_attn numeric self-test raised %s; using dense fallback",
                type(exc).__name__,
            )

    _SELFTEST.update(state)
    return dict(_SELFTEST)


def sol_trusted() -> bool:
    """`False` only when the numeric self-test positively failed."""
    return _SELFTEST.get("status") != "fail"


def reset_cache() -> None:
    """Drop cached probes (tests / after a runtime upgrade)."""
    _PROBE_CACHE.clear()
    _SELFTEST.update({"status": "unknown", "cos": None, "rel_l2": None, "ms": None, "device": ""})
