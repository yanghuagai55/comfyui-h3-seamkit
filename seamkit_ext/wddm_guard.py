# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 comfyui-h3-seamkit contributors
"""Track E6: WDDM / system-RAM / AIMDO survival guard for 8GB + 32GB machines.

Why this exists
---------------
The 1080p Pass-2 run (`S = 155,443`, `hc=3`, ~19.4 GB of staged INT8 weights) dies on
32 GB machines with

    aimdo: cuMemSetAccess(vaddr, size, &accessDesc, 1): device not ready (600)
    aimdo: VRAM Allocation failed (non OOM)
    RuntimeError: aimdo memory compile error

whenever another process (an IDE, a browser, this agent) grabs system RAM at the wrong
moment. That is a **VBAR mapping** failure, not an OOM and not a kernel bug: fewer free
physical pages means fewer pages the driver can pin for the virtual aliasing AIMDO does.

Three independent pieces, each with its own switch:

1. :func:`preflight_high_res` — before the first high-resolution forward: `gc.collect()`
   + `torch.cuda.empty_cache()`, then read real Windows available RAM. Below
   :data:`MIN_RAM_GIB` it prints a yellow warning and *recommends* a more conservative
   layout (bump `head_chunks`, force `out_proj=streaming`).
2. :class:`WddmSentinel` — samples `memory_reserved()` (and package power when `pynvml`
   is present) at block 0 / block 25, warning when the card is about to spill into
   shared memory (the 21x slowdown trap).
3. :class:`PrefetchSlot` — a 387 MB pinned 1-slot double buffer on its own CUDA stream
   for weight prefetch. It never touches `aimdo` internals; `wait()` returns a tensor
   bit-identical to a synchronous `.to(device)`.

Every public helper is total: it never raises into the sampling loop.
"""

from __future__ import annotations

import ctypes
import gc
import logging
import os
from dataclasses import dataclass

import torch

logger = logging.getLogger("comfyui-h3-seamkit.seamkit_ext.wddm_guard")

__all__ = [
    "MIN_RAM_GIB",
    "HIGH_RES_SEQ",
    "RESERVED_LIMIT_GIB",
    "POWER_FLOOR_W",
    "PREFETCH_BYTES",
    "SENTINEL_BLOCKS",
    "RamStatus",
    "PreflightResult",
    "system_ram_status",
    "release_memory",
    "release_idle_models_before_sampling",
    "bump_head_chunks",
    "preflight_high_res",
    "WddmSentinel",
    "PrefetchSlot",
]

#: Below this much *available physical* RAM we warn and go conservative.
MIN_RAM_GIB = 6.0
#: Only apply the pre-flight to sequences that actually stress VBAR (1080p Pass-2).
HIGH_RES_SEQ = 65536
#: 8 GB card: reserved above this means WDDM has already spilled or is about to.
RESERVED_LIMIT_GIB = 7.2
#: A compute-bound step on this GPU sits well above 45 W; below it the card is idle-waiting.
POWER_FLOOR_W = 45.0
#: One INT8 block of MiniMax-H3 (~21504 x 1792 bytes + scales).
PREFETCH_BYTES = 387 * 1024 * 1024
#: Sample only at the head and the middle of the 50-block stack.
SENTINEL_BLOCKS = (0, 25)

_YELLOW = "\033[93m"
_RESET = "\033[0m"


def _yellow(msg: str) -> str:
    return f"{_YELLOW}[SeamKit][WARN] {msg}{_RESET}"


# ---------------------------------------------------------------------------
# 1. Host RAM
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RamStatus:
    avail_gib: float
    total_gib: float
    pagefile_avail_gib: float
    ok: bool
    source: str = ""

    def as_dict(self) -> dict:
        return {
            "avail_gib": round(self.avail_gib, 2),
            "total_gib": round(self.total_gib, 2),
            "pagefile_avail_gib": round(self.pagefile_avail_gib, 2),
            "ok": self.ok,
            "source": self.source,
        }


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def system_ram_status() -> RamStatus:
    """Real available physical RAM (Windows `GlobalMemoryStatusEx`), never raises."""
    gib = float(1024 ** 3)
    if os.name == "nt":
        try:
            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return RamStatus(
                    avail_gib=stat.ullAvailPhys / gib,
                    total_gib=stat.ullTotalPhys / gib,
                    pagefile_avail_gib=stat.ullAvailPageFile / gib,
                    ok=stat.ullAvailPhys / gib >= MIN_RAM_GIB,
                    source="GlobalMemoryStatusEx",
                )
        except Exception:
            pass
    try:  # POSIX / fallback
        with open("/proc/meminfo", encoding="ascii") as fh:
            info = {k.strip(":"): int(v.split()[0]) for k, v in (l.split(":", 1) for l in fh) if v.strip()}
        avail = info.get("MemAvailable", 0) * 1024 / gib
        total = info.get("MemTotal", 0) * 1024 / gib
        return RamStatus(avail, total, 0.0, avail >= MIN_RAM_GIB, "/proc/meminfo")
    except Exception:
        return RamStatus(0.0, 0.0, 0.0, True, "unavailable")


def release_memory(device=None) -> dict:
    """`gc.collect()` + `torch.cuda.empty_cache()`; returns before/after numbers."""
    before = 0
    try:
        if torch.cuda.is_available():
            before = int(torch.cuda.memory_reserved(device) if device is not None
                         else torch.cuda.memory_reserved())
    except Exception:
        before = 0
    collected = gc.collect()
    after = before
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            after = int(torch.cuda.memory_reserved(device) if device is not None
                        else torch.cuda.memory_reserved())
    except Exception:
        pass
    return {"gc_collected": int(collected), "reserved_before": before, "reserved_after": after}


_TE_CLASS_HINTS = ("clip", "temodel", "qwen", "t5", "llama", "bert", "textencoder")
_VAE_CLASS_HINTS = ("vae",)


def _unwrap_loaded_inner(entry):
    """Return `(patcher, inner_module)` for a ComfyUI `LoadedModel` or mock entry."""
    patcher = getattr(entry, "model", None)
    if patcher is None:
        return None, None
    inner = getattr(patcher, "model", None)
    return patcher, (inner if inner is not None else patcher)


def _matches_model_hints(inner, hints: tuple[str, ...]) -> bool:
    if inner is None:
        return False
    if hints is _TE_CLASS_HINTS:
        try:
            import comfy.sd1_clip as sd1
            if isinstance(inner, sd1.SD1ClipModel):
                return True
        except Exception:
            pass
    name = type(inner).__name__.lower()
    return any(h in name for h in hints)


def release_idle_models_before_sampling(
    active_patcher=None,
    *,
    min_ram_gib: float = 10.0,
    max_total_ram_gib: float = 48.0,
    unload_vae_if_low: bool = True,
    emit: bool = True,
) -> list[str]:
    """Unload idle text encoders (and VAEs if RAM is still tight) before DiT sampling.

    On 32 GB machines, ComfyUI's DynamicVRAM keeps Qwen3-VL TE (~14.6 GiB) and VideoVAE
    (~3.4 GiB) staged alongside the 20.6 GiB H3 DiT + 3.7 GiB SafeCorrector (~42 GiB total),
    starving physical RAM (< 2-3 GiB) and causing severe WDDM/pagefile thrashing.
    Conditioning is already computed before sampling starts, so unloading the TE (and idle
    VAEs when RAM stays below `min_ram_gib`) frees ~15-18 GiB immediately without touching
    the active diffusion model. Never raises.
    """
    if os.environ.get("H3_SEAMKIT_KEEP_IDLE_MODELS", "0") not in ("0", "", "false", "False"):
        return []
    freed: list[str] = []
    try:
        st_before = system_ram_status()
        if st_before.total_gib > float(max_total_ram_gib) and st_before.avail_gib >= float(min_ram_gib):
            return []

        import comfy.model_management as mm

        loaded = getattr(mm, "current_loaded_models", None)
        if not isinstance(loaded, list) or not loaded:
            return []

        active_inner = getattr(active_patcher, "model", None) if active_patcher is not None else None

        def _unload_matching(hints: tuple[str, ...]) -> None:
            for i in range(len(loaded) - 1, -1, -1):
                entry = loaded[i]
                patcher, inner = _unwrap_loaded_inner(entry)
                if patcher is None:
                    continue
                if active_patcher is not None and (patcher is active_patcher or inner is active_inner):
                    continue
                if not _matches_model_hints(inner, hints):
                    continue
                cls_name = type(inner).__name__
                try:
                    entry.model_unload()
                    loaded.pop(i)
                    freed.append(cls_name)
                except Exception as exc:
                    logger.debug("Skipping unload of %s: %s", cls_name, exc)

        _unload_matching(_TE_CLASS_HINTS)
        if freed:
            gc.collect()

        if unload_vae_if_low:
            st_mid = system_ram_status()
            # On <=48 GiB hosts, unload idle Video/Audio VAE (~3.4 GiB) too before staging the
            # 20.6 GiB DiT + 3.7 GiB SafeCorrector; VAE reloads in ~1s at decode time.
            if st_mid.total_gib <= float(max_total_ram_gib) or st_mid.avail_gib < float(min_ram_gib):
                _unload_matching(_VAE_CLASS_HINTS)

        if freed:
            gc.collect()
            try:
                mm.soft_empty_cache()
            except Exception:
                pass
            st_after = system_ram_status()
            msg = (
                f"[SeamKit] 采样前释放闲置模型 ({', '.join(freed)}): "
                f"可用 RAM {st_before.avail_gib:.1f} -> {st_after.avail_gib:.1f} GiB"
            )
            if emit:
                print(msg, flush=True)
            logger.info(msg)
    except Exception as exc:
        logger.debug("release_idle_models_before_sampling skipped: %s", exc)
    return freed


# ---------------------------------------------------------------------------
# 2. Conservative layout
# ---------------------------------------------------------------------------

def bump_head_chunks(head_chunks: int, heads: int, factor: int = 2) -> int:
    """One conservative step up: more groups -> fewer heads per group -> lower peak."""
    heads = max(1, int(heads))
    hc = max(1, int(head_chunks or 1))
    return int(min(heads, max(hc + 1, hc * max(1, int(factor)))))


@dataclass(frozen=True)
class PreflightResult:
    applied: bool
    avail_gib: float
    head_chunks: int
    out_proj_mode: str
    bumped: bool
    forced_streaming: bool
    warning: str = ""

    @property
    def changed(self) -> bool:
        return self.bumped or self.forced_streaming

    def as_dict(self) -> dict:
        return {
            "applied": self.applied,
            "avail_gib": round(self.avail_gib, 2),
            "head_chunks": self.head_chunks,
            "out_proj_mode": self.out_proj_mode,
            "bumped": self.bumped,
            "forced_streaming": self.forced_streaming,
            "warning": self.warning,
        }


def preflight_high_res(
    seq_len: int,
    head_chunks: int,
    out_proj_mode: str,
    heads: int,
    *,
    min_seq: int = HIGH_RES_SEQ,
    min_ram_gib: float = MIN_RAM_GIB,
    device=None,
    ram_probe=None,
    allow_hc_bump: bool = False,
    override_exact: bool = False,
    emit: bool = True,
) -> PreflightResult:
    """Guard the first high-resolution forward against AIMDO VBAR mapping failures.

    `allow_hc_bump` defaults to **False** on purpose: changing `head_chunks` changes every
    activation shape, which forces AIMDO to recompile its malloc graph — the very thing we
    are trying to protect. Forcing `out_proj=streaming` is shape-neutral and therefore safe
    to apply automatically. Set `H3_SEAMKIT_AUTO_HC_BUMP=1` to opt into the bump.
    `override_exact` also forces streaming for an explicit exact request under low RAM.
    """
    seq_len = int(seq_len)
    hc = max(0, int(head_chunks or 0))
    mode = str(out_proj_mode or "auto")

    if seq_len < int(min_seq):
        return PreflightResult(False, 0.0, hc, mode, False, False)

    try:
        release_memory(device)
    except Exception:
        pass

    probe = ram_probe or system_ram_status
    status = probe()
    avail = float(getattr(status, "avail_gib", 0.0))

    bump = False
    forced = False
    warn = ""
    if avail < float(min_ram_gib):
        want_bump = bool(allow_hc_bump) or os.environ.get("H3_SEAMKIT_AUTO_HC_BUMP", "0") not in (
            "0", "", "false", "False",
        )
        if want_bump and hc > 0:
            hc = bump_head_chunks(hc, heads)
            bump = True
        if mode == "auto" or (override_exact and mode == "exact"):
            mode = "streaming"
            forced = True
        warn = (
            f"high-res preflight: only {avail:.1f} GiB RAM available "
            f"(< {min_ram_gib:.1f}); AIMDO VBAR may fail with "
            f"'cuMemSetAccess device not ready / malloc_graph'. "
            f"Close background apps. -> head_chunks={hc or 'auto'} out_proj={mode}"
        )
        if emit:
            print(_yellow(warn), flush=True)
        logger.warning(warn)

    return PreflightResult(True, avail, hc, mode, bump, forced, warn)


# ---------------------------------------------------------------------------
# 3. WDDM spill sentinel
# ---------------------------------------------------------------------------

_NVML_STATE: dict[str, object] = {"tried": False, "mod": None, "handle": None}


def _cached_nvml_power_w() -> float | None:
    if not _NVML_STATE["tried"]:
        _NVML_STATE["tried"] = True
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            _NVML_STATE["mod"] = pynvml
            _NVML_STATE["handle"] = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            _NVML_STATE["mod"] = None
            _NVML_STATE["handle"] = None
    mod = _NVML_STATE["mod"]
    handle = _NVML_STATE["handle"]
    if mod is None or handle is None:
        return None
    try:
        return float(mod.nvmlDeviceGetPowerUsage(handle)) / 1000.0
    except Exception:
        return None


class WddmSentinel:
    """Warn when reserved VRAM nears the 8 GB ceiling or the GPU stops doing work."""

    __slots__ = ("_limit", "_floor", "_enabled", "_total", "_samples", "_last", "warnings")

    def __init__(self, total_vram_bytes: int | None = None, *, limit_gib: float = RESERVED_LIMIT_GIB,
                 power_floor_w: float = POWER_FLOOR_W, enabled: bool = True) -> None:
        self._limit = float(limit_gib)
        self._floor = float(power_floor_w)
        self._enabled = bool(enabled)
        self._total = int(total_vram_bytes or 0)
        self._samples: list[dict] = []
        self._last: dict | None = None
        self.warnings: list[str] = []

    def _power_w(self) -> float | None:
        return _cached_nvml_power_w()

    def sample(self, block_idx: int | None, device=None, *, blocks: tuple[int, ...] = SENTINEL_BLOCKS) -> dict | None:
        """Sample only at the configured block indices (cheap, once or twice per step)."""
        if not self._enabled or block_idx is None or int(block_idx) not in blocks:
            return None
        try:
            reserved = float(torch.cuda.memory_reserved(device))
        except Exception:
            return None
        snap = {
            "block": int(block_idx),
            "reserved_gib": reserved / 1024 ** 3,
            "power_w": self._power_w(),
            "limit_gib": self._limit,
        }
        self._samples.append(snap)
        self._last = snap

        msgs: list[str] = []
        if snap["reserved_gib"] > self._limit:
            msgs.append(
                f"block {block_idx}: reserved {snap['reserved_gib']:.2f} GiB > {self._limit:.1f} GiB — "
                "WDDM is about to spill into shared memory (21x slowdown)"
            )
        # Only warn on low package power at steady-state blocks (block > 0): block 0 runs
        # immediately after step-boundary/preflight idle and produces false PCIe alarms.
        if int(block_idx) > 0 and snap["power_w"] is not None and snap["power_w"] < self._floor:
            msgs.append(
                f"block {block_idx}: package power {snap['power_w']:.0f} W < {self._floor:.0f} W — "
                "GPU is idle-waiting on PCIe/WDDM rather than computing"
            )
        for msg in msgs:
            print(_yellow(msg), flush=True)
            logger.warning(msg)
            self.warnings.append(msg)
        snap["warnings"] = msgs
        return snap

    @property
    def last(self) -> dict | None:
        return self._last

    def status(self) -> dict:
        return {
            "enabled": self._enabled,
            "limit_gib": self._limit,
            "power_floor_w": self._floor,
            "samples": len(self._samples),
            "warnings": len(self.warnings),
            "last": self._last,
        }


# ---------------------------------------------------------------------------
# 4. One-slot pinned double buffer
# ---------------------------------------------------------------------------

class PrefetchSlot:
    """387 MB pinned staging + private copy stream (bit-identical to a sync copy).

    Deliberately **not** wired into the H3 weight path: those weights live inside AIMDO's
    VBAR, so there is no CPU pinned replica for us to prefetch, and allocating 387 MB
    would compete with the very budget we are protecting. The class is a tested building
    block for a future explicit weight source.
    """

    __slots__ = ("bytes", "device", "_cpu", "_gpu", "_stream", "_event", "_ready", "_shapes", "_dtype")

    def __init__(self, nbytes: int = PREFETCH_BYTES, device="cuda") -> None:
        self.bytes = int(nbytes)
        self.device = torch.device(device)
        self._cpu = None
        self._gpu = None
        self._stream = None
        self._event = None
        self._ready = False
        self._shapes: tuple | None = None
        self._dtype = None

    def _ensure(self, numel: int, dtype) -> None:
        if self._gpu is not None and self._shapes == (numel,) and self._dtype == dtype:
            return
        self._cpu = torch.empty(numel, dtype=dtype, pin_memory=True)
        self._gpu = torch.empty(numel, dtype=dtype, device=self.device)
        self._stream = torch.cuda.Stream(device=self.device)
        self._event = torch.cuda.Event()
        self._shapes = (numel,)
        self._dtype = dtype
        self._ready = False

    def preload(self, src: torch.Tensor) -> None:
        """Copy `src` into the pinned buffer and start the async H2D on a private stream."""
        flat = src.detach().reshape(-1)
        self._ensure(int(flat.numel()), flat.dtype)
        self._cpu.copy_(flat)  # synchronous CPU->pinned
        with torch.cuda.stream(self._stream):
            self._gpu.copy_(self._cpu, non_blocking=True)
            self._event.record(self._stream)
        self._ready = True

    def wait(self) -> torch.Tensor:
        """Block on the copy event and return the GPU buffer."""
        if not self._ready:
            raise RuntimeError("PrefetchSlot.wait() before preload()")
        torch.cuda.current_stream(self.device).wait_event(self._event)
        return self._gpu

    @property
    def ready(self) -> bool:
        return self._ready
