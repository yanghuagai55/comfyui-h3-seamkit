# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 comfyui-h3-seamkit contributors
"""SM89 standalone Sol-Attn ctypes CUDA DLL wrapper with dual-engine dispatch.

Compiles ``csrc/seamkit_sm89_sol.cu`` on first use into
``build/seamkit_sm89_sol_sm{arch}_{sha12}.dll`` (or ``.so`` on Linux) using
``E:/cuda`` (CUDA 13.2) + MSVC with zero PyTorch C++ ABI and zero CUTLASS
dependencies.

Dual-engine execution on one shared workspace (0 B extra VRAM):
  * ``engine="native_int8"`` (Engine 2A): 100% Native Pure-INT8 (``u8 x s8``)
    ``sm89_sol_exact_int8_v2`` (BQ=64, BK=64, 3 CTAs/SM, <=168 regs, 0 spill,
    ``ldmatrix.x4``, ping-pong PV, ``STG.E.128`` epilogue).
  * ``engine="fp8_pv"`` (Engine 2C): Cross-artery fusion producing 16-row
    permuted ``fp8_e4m3`` ``vTi`` + unpermuted ``Q/K`` + 4-group ``K_scale`` in
    the exact same workspace slots, then dispatching to
    ``seamkit_ext.sm89_sage_ops.launch_sm89_sparse_fp8_pv`` (P3 / P5).
  * ``engine="auto"``: selects ``fp8_pv`` when ``sm89_sage_ops`` is available
    and ``key_bias is None``; otherwise transparently runs ``native_int8``
    (and falls back to ``comfy_kitchen`` if the SM89 DLL cannot be built).
"""

from __future__ import annotations

import ctypes
import glob
import hashlib
import logging
import math
import os
import shutil
import subprocess
import weakref
from pathlib import Path

import torch

logger = logging.getLogger("comfyui-h3-seamkit.seamkit_ext.sm89_sol")

__all__ = [
    "load_sm89_sol_lib",
    "loaded_lib_path",
    "is_available",
    "active_backend",
    "resolve_engine",
    "sm89_sol_plan",
    "sm89_sol_attn",
    "sm89_sol_attn_chunked",
]

_SOL_HD = 128
_LOG2E = 1.4426950408889634
_SOL_VSCALE_MARGIN = 1.1
_FP8_V_MAX = 2.25
_TOPK_SLICE_BYTES = 64 << 20

_PLAN_KEYS: tuple[str, ...] = (
    "Tp", "NTB", "NPAD", "NQ", "NG", "W",
    "qiP", "qs", "kiP", "ksc", "kbiasP",
    "vTi", "vsc", "kciP", "kcs", "vcT",
    "thr", "idx", "cnt", "cen8", "cens",
    "oPart", "mPart", "lPart", "statsV", "qmean",
    "vRow", "tokRef", "tokBits", "gCen8", "gCens",
    "gRef", "gBits", "tokIdx", "tokCnt",
    "tokHist", "tokTiles", "tokTileCnt",
    "scratch", "total",
)

_LIB_CACHE: dict[str, object] = {
    "lib": None,
    "tried": False,
    "reason": "",
    "path": "",
}

_ROPE_FAB_CACHE: dict[tuple[int, int, int], tuple[weakref.ref, torch.Tensor]] = {}


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def find_nvcc() -> str | None:
    cands: list[str] = []
    for key in ("CUDA_HOME", "CUDA_PATH"):
        val = os.environ.get(key)
        if val:
            cands.append(os.path.join(val, "bin", "nvcc.exe" if os.name == "nt" else "nvcc"))
    if os.name == "nt":
        cands.append("E:/cuda/bin/nvcc.exe")
    which = shutil.which("nvcc")
    if which:
        cands.append(which)
    for c in cands:
        if c and os.path.isfile(c):
            return os.path.normpath(c)
    return None


def _find_vcvars64() -> str | None:
    if os.name != "nt":
        return None
    patterns = [
        "C:/Program Files (x86)/Microsoft Visual Studio/**/VC/Auxiliary/Build/vcvars64.bat",
        "C:/Program Files/Microsoft Visual Studio/**/VC/Auxiliary/Build/vcvars64.bat",
        "D:/Program Files (x86)/Microsoft Visual Studio/**/VC/Auxiliary/Build/vcvars64.bat",
        "D:/Program Files/Microsoft Visual Studio/**/VC/Auxiliary/Build/vcvars64.bat",
    ]
    for pat in patterns:
        hits = sorted(glob.glob(pat, recursive=True))
        if hits:
            return hits[-1]
    return None


def _build(lib_path: Path, cu_path: Path, nvcc: str, sm_tag: str) -> tuple[bool, str]:
    build_dir = lib_path.parent
    tmp = build_dir / f"{lib_path.stem}_{os.getpid()}{lib_path.suffix}"
    cuda_root = str(Path(nvcc).resolve().parent.parent)
    vcvars = _find_vcvars64() if os.name == "nt" else None

    try:
        if os.name == "nt":
            bat = build_dir / f"build_sm89_sol_{os.getpid()}.bat"
            lines = "@echo off\r\n"
            if vcvars:
                lines += f'call "{vcvars}" >nul\r\n'
            lines += (
                f'set "CUDA_PATH={cuda_root}"\r\n'
                f'set "PATH={cuda_root}\\bin;{cuda_root}\\bin\\x64;%PATH%"\r\n'
                f'"{nvcc}" -O3 -std=c++17 --use_fast_math --compress-mode=size '
                f'-allow-unsupported-compiler '
                f'-Xcompiler "/utf-8 /MD" -Xlinker "/OPT:REF,/OPT:ICF" -shared '
                f'-gencode arch=compute_{sm_tag},code=sm_{sm_tag} '
                f'"{cu_path}" -o "{tmp}"\r\n'
            )
            bat.write_bytes(lines.encode("gbk"))
            try:
                proc = subprocess.run(
                    ["cmd.exe", "/c", str(bat)],
                    capture_output=True,
                    text=True,
                    encoding="gbk",
                    errors="replace",
                    timeout=300,
                )
            finally:
                bat.unlink(missing_ok=True)
        else:
            proc = subprocess.run(
                [
                    nvcc,
                    "-O3",
                    "-std=c++17",
                    "--use_fast_math",
                    "--compress-mode=size",
                    "-Xcompiler",
                    "-fPIC",
                    "-shared",
                    "-gencode",
                    f"arch=compute_{sm_tag},code=sm_{sm_tag}",
                    str(cu_path),
                    "-o",
                    str(tmp),
                ],
                capture_output=True,
                text=True,
                timeout=300,
            )
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"

    if proc.returncode != 0 or not tmp.is_file():
        tail = (proc.stderr or proc.stdout or "")[-800:]
        tmp.unlink(missing_ok=True)
        for ext in (".exp", ".lib"):
            tmp.with_suffix(ext).unlink(missing_ok=True)
        return False, f"nvcc rc={proc.returncode}: {tail}"

    for ext in (".exp", ".lib"):
        tmp.with_suffix(ext).unlink(missing_ok=True)

    if proc.stderr and proc.stderr.strip():
        logger.debug("seamkit_sm89_sol nvcc stderr: %s", proc.stderr.strip()[-400:])

    os.replace(tmp, lib_path)
    return True, ""


def _bind_symbols(lib: ctypes.CDLL) -> None:
    lib.h3_sm89_sol_plan.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64), ctypes.c_int,
    ]
    lib.h3_sm89_sol_plan.restype = ctypes.c_int

    lib.h3_sm89_sol_producer_begin.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.h3_sm89_sol_producer_begin.restype = ctypes.c_int

    lib.h3_sm89_sol_producer_chunk.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.h3_sm89_sol_producer_chunk.restype = ctypes.c_int

    lib.h3_sm89_sol_preprocess.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_void_p,
    ]
    lib.h3_sm89_sol_preprocess.restype = ctypes.c_int

    lib.h3_sm89_sol_finish.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_void_p,
    ]
    lib.h3_sm89_sol_finish.restype = ctypes.c_int

    lib.h3_sm89_sol_apply_q_outlier_guard.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_void_p,
    ]
    lib.h3_sm89_sol_apply_q_outlier_guard.restype = ctypes.c_int

    lib.h3_sm89_sol_mask_q_prefix.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.h3_sm89_sol_mask_q_prefix.restype = ctypes.c_int

    lib.h3_sm89_sol_route_and_token.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.h3_sm89_sol_route_and_token.restype = ctypes.c_int

    lib.h3_sm89_sol_exact_int8_v2.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_void_p,
    ]
    lib.h3_sm89_sol_exact_int8_v2.restype = ctypes.c_int


def load_sm89_sol_lib(force_rebuild: bool = False):
    """Compile-on-first-use and return the ``ctypes.CDLL``, or ``None`` when unavailable."""
    if not force_rebuild and _LIB_CACHE["tried"]:
        return _LIB_CACHE["lib"]
    _LIB_CACHE["tried"] = True
    _LIB_CACHE["reason"] = ""
    _LIB_CACHE["lib"] = None
    _LIB_CACHE["path"] = ""

    if not torch.cuda.is_available():
        _LIB_CACHE["reason"] = "cuda unavailable"
        return None
    if getattr(torch.version, "hip", None) is not None:
        _LIB_CACHE["reason"] = "ROCm build"
        return None

    major, minor = torch.cuda.get_device_capability()
    if (major, minor) < (8, 9):
        _LIB_CACHE["reason"] = f"sm_{major}{minor} < sm_89"
        return None

    root = _repo_root()
    cu_path = root / "csrc" / "seamkit_sm89_sol.cu"
    if not cu_path.is_file():
        _LIB_CACHE["reason"] = f"missing {cu_path.name}"
        return None

    nvcc = find_nvcc()
    if nvcc is None:
        _LIB_CACHE["reason"] = "nvcc not found"
        return None
    if os.name == "nt" and _find_vcvars64() is None and shutil.which("cl") is None:
        _LIB_CACHE["reason"] = "MSVC cl.exe / vcvars64.bat not found"
        return None

    sm_tag = f"{major}{minor}"
    sha = hashlib.sha256(cu_path.read_bytes()).hexdigest()[:12]
    ext = ".dll" if os.name == "nt" else ".so"
    build_dir = root / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    lib_path = build_dir / f"seamkit_sm89_sol_sm{sm_tag}_{sha}{ext}"

    if force_rebuild or not lib_path.is_file():
        ok, why = _build(lib_path, cu_path, nvcc, sm_tag)
        if not ok:
            logger.warning("seamkit_sm89_sol nvcc build failed, falling back: %s", why)
            _LIB_CACHE["reason"] = why[:400]
            return None

    try:
        lib = ctypes.CDLL(str(lib_path))
        _bind_symbols(lib)
    except Exception as exc:
        _LIB_CACHE["reason"] = f"CDLL: {exc}"
        return None

    _LIB_CACHE["lib"] = lib
    _LIB_CACHE["path"] = str(lib_path)
    return lib


def loaded_lib_path() -> str:
    load_sm89_sol_lib()
    return str(_LIB_CACHE.get("path") or "")


def is_available() -> bool:
    return load_sm89_sol_lib() is not None


def _sage_sparse_module():
    try:
        from . import sm89_sage_ops as sage_ops

        if (
            getattr(sage_ops, "is_available", None) is not None
            and sage_ops.is_available()
            and hasattr(sage_ops, "launch_sm89_sparse_fp8_pv")
        ):
            return sage_ops
    except Exception:
        pass
    return None


def resolve_engine(engine: str = "auto", *, key_bias: torch.Tensor | None = None) -> str:
    """Resolve ``"auto" | "fp8_pv" | "native_int8"`` to concrete ``"fp8_pv"`` or ``"native_int8"``."""
    eng = str(engine or "auto").lower().strip()
    if eng not in ("auto", "fp8_pv", "native_int8"):
        raise ValueError(f"sm89_sol_ops: unknown engine {engine!r} (expected auto|fp8_pv|native_int8)")
    if eng == "native_int8":
        return "native_int8"
    if key_bias is not None:
        if eng == "fp8_pv":
            logger.debug("sm89_sol_ops: key_bias provided; routing to native_int8 Engine 2A")
        return "native_int8"
    if _sage_sparse_module() is not None:
        return "fp8_pv"
    if eng == "fp8_pv":
        logger.warning("sm89_sol_ops: sm89_sage_ops unavailable; falling back to native_int8 Engine 2A")
    return "native_int8"


def active_backend(engine: str = "auto") -> str:
    if not is_available():
        return "fallback"
    return f"sm89_{resolve_engine(engine)}"


def sm89_sol_plan(t: int, h: int, token_aug: int = 0) -> dict[str, int]:
    lib = load_sm89_sol_lib()
    if lib is None:
        raise RuntimeError(f"seamkit_sm89_sol DLL unavailable: {_LIB_CACHE.get('reason')}")
    buf = (ctypes.c_int64 * len(_PLAN_KEYS))()
    n = int(lib.h3_sm89_sol_plan(int(t), int(h), int(token_aug), buf, len(_PLAN_KEYS)))
    if n != len(_PLAN_KEYS):
        raise ValueError(f"h3_sm89_sol_plan failed (rc={n}) for T={t}, H={h}, token_aug={token_aug}")
    return {k: int(buf[i]) for i, k in enumerate(_PLAN_KEYS)}


# ---------------------------------------------------------------------------
# Pure-PyTorch small helpers (RoPE fab packing, top-k threshold, block lengths)
# ---------------------------------------------------------------------------

def _packed_rope_fab(freqs: torch.Tensor, t: int, rot: int) -> torch.Tensor:
    key = (id(freqs), int(t), int(rot))
    hit = _ROPE_FAB_CACHE.get(key)
    if hit is not None and hit[0]() is freqs:
        return hit[1]
    f = freqs.reshape(-1, rot // 2, 2, 2)
    if f.shape[0] != t:
        raise ValueError(f"sm89_sol: rope_freqs covers {f.shape[0]} tokens, T={t}")
    fab = torch.empty((t, rot, 2), device=freqs.device, dtype=torch.float32)
    fab[:, : rot // 2, 0] = f[:, :, 0, 0]
    fab[:, : rot // 2, 1] = f[:, :, 0, 1]
    fab[:, rot // 2 :, 0] = f[:, :, 1, 1]
    fab[:, rot // 2 :, 1] = f[:, :, 1, 0]
    _ROPE_FAB_CACHE.clear()
    _ROPE_FAB_CACHE[key] = (weakref.ref(freqs), fab)
    return fab


def _sink_pair(val) -> tuple[int, int]:
    if val is None:
        return (0, 0)
    return (int(val[0]), int(val[1]))


def _block_lengths(t: int, ntb: int, device: torch.device, block_len: torch.Tensor | None) -> torch.Tensor:
    if block_len is not None:
        bl = block_len.to(device=device, dtype=torch.int32).contiguous()
        if bl.ndim != 1 or bl.numel() != ntb:
            raise ValueError(f"sm89_sol: block_len must have shape ({ntb},), got {tuple(bl.shape)}")
        return bl.float().clamp(1.0, 64.0)
    lens = torch.full((ntb,), 64.0, device=device, dtype=torch.float32)
    rem = t % 64
    if rem:
        lens[-1] = float(rem)
    return lens


def _sink_count(n: int, s0: int, s1: int) -> int:
    lo = max(0, min(n, int(s0)))
    hi = max(lo, min(n, int(s1)))
    return hi - lo


def _topk_count(avail: int, ratio: float) -> int:
    if avail <= 0 or ratio <= 0.0:
        return 0
    if ratio >= 1.0:
        return avail
    return max(1, min(avail, int(math.ceil(avail * float(ratio)))))


def _topk_from_pooled_unperm(
    c8: torch.Tensor,
    csc: torch.Tensor,
    kc: torch.Tensor,
    topk_ratio: float,
    log2s: float,
    sinks: tuple[int, int],
) -> torch.Tensor:
    n = int(kc.shape[1])
    ksc = (kc.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-12)
    k8 = torch.round(kc / ksc).clamp_(-127.0, 127.0)
    s0, s1 = sinks
    kk = _topk_count(n - _sink_count(n, s0, s1), topk_ratio)
    if kk == 0:
        return torch.full(c8.shape[:-1], float("inf"), device=c8.device, dtype=torch.float32)
    step = max(1, _TOPK_SLICE_BYTES // max(1, n * n * 4))
    row_scale = (csc * log2s).unsqueeze(-1)
    col_scale = ksc.squeeze(-1).unsqueeze(-2)
    kth = torch.empty(c8.shape[:-1], device=c8.device, dtype=torch.float32)
    for a in range(0, int(c8.shape[0]), step):
        b = min(a + step, int(c8.shape[0]))
        s = torch.bmm(c8[a:b], k8[a:b].transpose(1, 2))
        s.mul_(row_scale[a:b]).mul_(col_scale[a:b])
        if s1 > s0:
            s[..., max(0, s0) : min(n, s1)] = float("-inf")
        kth[a:b] = s.topk(kk, dim=-1, sorted=False).values.min(dim=-1).values
    return (kth - kth.abs() * 1e-5).contiguous()


def _ws_ksums(ws: torch.Tensor, p: dict[str, int], h: int) -> torch.Tensor:
    npad, ntb = p["NPAD"], p["NTB"]
    return (
        ws[p["scratch"] : p["scratch"] + h * npad * _SOL_HD * 4]
        .view(torch.float32)
        .view(h, npad, _SOL_HD)[:, :ntb]
    )


def _topk_threshold_from_ws(
    ws: torch.Tensor,
    p: dict[str, int],
    h: int,
    topk_ratio: float,
    scale: float,
    lengths: torch.Tensor,
    sinks: tuple[int, int],
    *,
    kc_is_means: bool = False,
) -> torch.Tensor:
    ntb = p["NTB"]
    cen8 = ws[p["cen8"] : p["cen8"] + h * ntb * _SOL_HD].view(torch.int8).view(h, ntb, _SOL_HD).float()
    cens = ws[p["cens"] : p["cens"] + h * ntb * 4].view(torch.float32).view(h, ntb)
    kc = _ws_ksums(ws, p, h)
    if not kc_is_means:
        kc = kc / lengths.view(1, -1, 1)
    kc = kc - kc.mean(dim=1, keepdim=True)
    return _topk_from_pooled_unperm(cen8, cens, kc, topk_ratio, scale * _LOG2E, sinks)


def _vscale_of(vamax: torch.Tensor, v_mode: int, margin: float) -> torch.Tensor:
    denom = _FP8_V_MAX if v_mode == 1 else 127.0
    return (vamax / denom * float(margin)).clamp_min(1e-8)


def _dispatch_exact(
    lib,
    ws: torch.Tensor,
    p: dict[str, int],
    out: torch.Tensor,
    blen_ptr: int,
    *,
    has_bias: bool,
    t: int,
    h: int,
    n_tok: int,
    scale: float,
    v_mode: int,
    fp8_mode: str,
    stream: int,
) -> None:
    ws_ptr = int(ws.data_ptr())
    if v_mode == 1:
        sage_ops = _sage_sparse_module()
        if sage_ops is None:
            raise RuntimeError("sm89_sol_ops: fp8_pv selected but seamkit_ext.sm89_sage_ops is unavailable")
        sage_ops.launch_sm89_sparse_fp8_pv(
            ws_ptr + p["qiP"],
            ws_ptr + p["qs"],
            ws_ptr + p["kiP"],
            ws_ptr + p["ksc"],
            ws_ptr + p["vTi"],
            ws_ptr + p["vsc"],
            ws_ptr + p["idx"],
            ws_ptr + p["cnt"],
            ws_ptr + p["oPart"],
            ws_ptr + p["mPart"],
            ws_ptr + p["lPart"],
            (ws_ptr + p["vRow"]) if n_tok > 0 else 0,
            (ws_ptr + p["tokIdx"]) if n_tok > 0 else 0,
            (ws_ptr + p["tokCnt"]) if n_tok > 0 else 0,
            int(out.data_ptr()),
            int(t),
            int(p["Tp"]),
            int(h),
            int(p["NQ"]),
            int(p["NTB"]),
            int(n_tok),
            float(scale),
            mode=str(fp8_mode),
            stream_ptr=int(stream),
        )
        return

    rc = lib.h3_sm89_sol_exact_int8_v2(
        ctypes.c_void_p(ws_ptr),
        ctypes.c_void_p(int(out.data_ptr())),
        ctypes.c_void_p(int(blen_ptr)),
        ctypes.c_int(1 if has_bias else 0),
        ctypes.c_int(int(t)),
        ctypes.c_int(int(h)),
        ctypes.c_int(int(n_tok)),
        ctypes.c_float(float(scale)),
        ctypes.c_void_p(int(stream)),
    )
    if rc != 0:
        raise RuntimeError(f"h3_sm89_sol_exact_int8_v2 failed with rc={rc}")


# ---------------------------------------------------------------------------
# Public Entry 1: Streaming Chunked Sol-Attn (B=1, D=128, BF16)
# ---------------------------------------------------------------------------

def sm89_sol_attn_chunked(
    qkv_chunks,
    t: int,
    h: int,
    rope_freqs: torch.Tensor,
    qk_norm_weights: tuple[torch.Tensor, torch.Tensor],
    kmean: torch.Tensor | None = None,
    vscale: torch.Tensor | None = None,
    tau: float = 1.0,
    topk_ratio: float = 0.0,
    scale: float | None = None,
    sink_blocks: list[int] | tuple[int, int] | None = None,
    sink_q: list[int] | tuple[int, int] | None = None,
    rope_eps: float = 1e-6,
    tail: bool = True,
    block_len: torch.Tensor | None = None,
    coarse_gate: torch.Tensor | None = None,
    token_aug: int = 0,
    *,
    engine: str = "auto",
    fp8_mode: str = "p5",
    tok_delta: float = 0.0,
    p1_stride: int = 1,
    diag_span: int = 2,
    q_outlier_guard: float = 0.0,
    q_skip_blocks: int = 0,
    q_skip_range: tuple[int, int] | None = None,
    allow_kitchen_fallback: bool = True,
):
    """SM89 standalone chunked-producer Sol-Attn with dual-engine (2A / 2C) dispatch.

    Drop-in compatible with ``comfy_kitchen.backends.cuda.sol_attn_chunked``.
    Returns ``(out [1, T, H, 128] bf16, kmean_next [H, 128] f32, vscale_next [H, 128] f32)``.
    """
    lib = load_sm89_sol_lib()
    if lib is None or coarse_gate is not None:
        if not allow_kitchen_fallback:
            raise RuntimeError(f"sm89_sol_attn_chunked unavailable: {_LIB_CACHE.get('reason')}")
        import comfy_kitchen.backends.cuda as ck_cuda

        return ck_cuda.sol_attn_chunked(
            qkv_chunks, t, h, rope_freqs, qk_norm_weights,
            kmean=kmean, vscale=vscale, tau=tau, topk_ratio=topk_ratio, scale=scale,
            sink_blocks=None if sink_blocks is None else list(sink_blocks),
            sink_q=None if sink_q is None else list(sink_q),
            rope_eps=rope_eps, tail=tail, block_len=block_len,
            coarse_gate=coarse_gate, token_aug=token_aug,
        )

    t = int(t)
    h = int(h)
    n_tok = int(token_aug)
    d = _SOL_HD
    rot = int(rope_freqs.shape[-3]) * 2
    if rot % 8 or not (0 < rot <= d):
        raise ValueError(f"sm89_sol_attn_chunked: rot_dim must be a multiple of 8 in (0, {d}], got {rot}")
    if scale is None:
        scale = d ** -0.5

    chosen = resolve_engine(engine)
    v_mode = 1 if chosen == "fp8_pv" else 0

    fab = _packed_rope_fab(rope_freqs, t, rot)
    dev = fab.device
    blen_t = None
    blen_ptr = 0
    if block_len is not None:
        blen_t = block_len.to(device=dev, dtype=torch.int32).contiguous()
        blen_ptr = int(blen_t.data_ptr())
    lengths = _block_lengths(t, (t + 63) // 64, dev, blen_t)

    qw, kw = (w.to(device=dev, dtype=torch.bfloat16).contiguous() for w in qk_norm_weights)
    if qw.numel() != d or kw.numel() != d:
        raise ValueError(f"sm89_sol_attn_chunked: qw/kw must have {d} elements, got {qw.numel()}/{kw.numel()}")

    factory = qkv_chunks if callable(qkv_chunks) else None
    if factory is None and (kmean is None or vscale is None):
        qkv_chunks = list(qkv_chunks)
        factory = lambda: iter(qkv_chunks)  # noqa: E731

    p = sm89_sol_plan(t, h, n_tok)
    ws = torch.empty((p["total"],), dtype=torch.uint8, device=dev)
    stream = int(torch.cuda.current_stream(dev).cuda_stream)
    width = 3 * h * d

    def produce(km: torch.Tensor, vsc: torch.Tensor, cur_v_mode: int) -> None:
        rc = lib.h3_sm89_sol_producer_begin(
            ctypes.c_void_p(int(ws.data_ptr())), ctypes.c_int(t), ctypes.c_int(h),
            ctypes.c_int(n_tok), ctypes.c_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"h3_sm89_sol_producer_begin rc={rc}")
        t0 = 0
        for chunk in (factory() if factory is not None else qkv_chunks):
            m = int(chunk.shape[-2])
            if (t0 % 64) != 0 and m:
                raise ValueError("sm89_sol_attn_chunked: chunk starts must be 64-aligned")
            if int(chunk.shape[-1]) != width or chunk.dtype != torch.bfloat16 or chunk.device != dev:
                raise ValueError(
                    f"sm89_sol_attn_chunked: chunks must be [M, {width}] bf16 on {dev}, "
                    f"got {tuple(chunk.shape)} {chunk.dtype} on {chunk.device}"
                )
            c_c = chunk if chunk.is_contiguous() else chunk.contiguous()
            rc = lib.h3_sm89_sol_producer_chunk(
                ctypes.c_void_p(int(ws.data_ptr())),
                ctypes.c_void_p(int(c_c.data_ptr())),
                ctypes.c_void_p(int(fab.data_ptr())),
                ctypes.c_void_p(int(qw.data_ptr())),
                ctypes.c_void_p(int(kw.data_ptr())),
                ctypes.c_void_p(int(km.data_ptr())),
                ctypes.c_void_p(int(vsc.data_ptr())),
                ctypes.c_void_p(blen_ptr),
                ctypes.c_float(float(rope_eps)),
                ctypes.c_int(rot),
                ctypes.c_int(t0),
                ctypes.c_int(m),
                ctypes.c_int(t),
                ctypes.c_int(h),
                ctypes.c_int(n_tok),
                ctypes.c_int(cur_v_mode),
                ctypes.c_void_p(stream),
            )
            if rc != 0:
                raise RuntimeError(f"h3_sm89_sol_producer_chunk rc={rc} at t0={t0}, M={m}")
            t0 += m
        if t0 != t:
            raise ValueError(f"sm89_sol_attn_chunked: chunks cover {t0} tokens, T={t}")

    if kmean is None or vscale is None:
        produce(torch.zeros((h, d), dtype=torch.float32, device=dev),
                torch.ones((h, d), dtype=torch.float32, device=dev),
                v_mode)
        kmean = _ws_ksums(ws, p, h).sum(dim=1) / lengths.sum()
        vamax_boot = ws[p["statsV"] : p["statsV"] + h * d * 4].view(torch.float32).view(h, d)
        vscale = _vscale_of(vamax_boot, v_mode, _SOL_VSCALE_MARGIN)

    kmean_c = kmean.to(device=dev, dtype=torch.float32).contiguous()
    vscale_c = vscale.to(device=dev, dtype=torch.float32).clamp_min(1e-8).contiguous()
    produce(kmean_c, vscale_c, v_mode)

    sb, sq = _sink_pair(sink_blocks), _sink_pair(sink_q)
    if q_skip_range is not None:
        q_skip_lo, q_skip_hi = max(0, int(q_skip_range[0])), max(0, int(q_skip_range[1]))
    else:
        q_skip_lo, q_skip_hi = 0, max(0, int(q_skip_blocks))
    has_q_skip = q_skip_hi > q_skip_lo
    if has_q_skip and q_skip_lo == 0:
        sq = (max(sq[0], q_skip_hi), max(sq[1], q_skip_hi))
    out = torch.empty((1, t, h, d), dtype=torch.bfloat16, device=dev)
    kmean_next = torch.empty((h, d), dtype=torch.float32, device=dev)
    vamax_out = torch.empty((h, d), dtype=torch.float32, device=dev)

    thr_t = (
        _topk_threshold_from_ws(ws, p, h, topk_ratio, float(scale), lengths, sb, kc_is_means=False)
        if float(topk_ratio) > 0.0
        else None
    )

    rc = lib.h3_sm89_sol_finish(
        ctypes.c_void_p(int(ws.data_ptr())),
        ctypes.c_void_p(int(vscale_c.data_ptr())),
        ctypes.c_void_p(int(kmean_next.data_ptr())),
        ctypes.c_void_p(int(vamax_out.data_ptr())),
        ctypes.c_void_p(blen_ptr),
        ctypes.c_int(t),
        ctypes.c_int(h),
        ctypes.c_int(n_tok),
        ctypes.c_float(float(tau)),
        ctypes.c_float(float(scale)),
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"h3_sm89_sol_finish rc={rc}")

    if float(q_outlier_guard) > 0.0 and thr_t is None:
        if has_q_skip:
            sq_guard_lo = min(sq[0], q_skip_lo) if sq[1] > sq[0] else q_skip_lo
            sq_guard_hi = max(sq[1], q_skip_hi)
        else:
            sq_guard_lo, sq_guard_hi = sq[0], sq[1]
        rc = lib.h3_sm89_sol_apply_q_outlier_guard(
            ctypes.c_void_p(int(ws.data_ptr())),
            ctypes.c_int(t),
            ctypes.c_int(h),
            ctypes.c_int(n_tok),
            ctypes.c_int(sq_guard_lo),
            ctypes.c_int(sq_guard_hi),
            ctypes.c_float(float(q_outlier_guard)),
            ctypes.c_float(0.55),
            ctypes.c_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"h3_sm89_sol_apply_q_outlier_guard rc={rc}")

    if has_q_skip and thr_t is None:
        rc = lib.h3_sm89_sol_mask_q_prefix(
            ctypes.c_void_p(int(ws.data_ptr())),
            ctypes.c_int(t),
            ctypes.c_int(h),
            ctypes.c_int(n_tok),
            ctypes.c_int(q_skip_lo),
            ctypes.c_int(q_skip_hi),
            ctypes.c_int(0),
            ctypes.c_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"h3_sm89_sol_mask_q_prefix(pre) rc={rc}")

    rc = lib.h3_sm89_sol_route_and_token(
        ctypes.c_void_p(int(ws.data_ptr())),
        ctypes.c_void_p(int(thr_t.data_ptr()) if thr_t is not None else 0),
        ctypes.c_void_p(blen_ptr),
        ctypes.c_int(1 if tail else 0),
        ctypes.c_int(t),
        ctypes.c_int(h),
        ctypes.c_int(sb[0]),
        ctypes.c_int(sb[1]),
        ctypes.c_int(sq[0]),
        ctypes.c_int(sq[1]),
        ctypes.c_int(-1),
        ctypes.c_int(int(diag_span)),
        ctypes.c_float(float(scale)),
        ctypes.c_int(n_tok),
        ctypes.c_int(v_mode),
        ctypes.c_float(float(tok_delta)),
        ctypes.c_int(max(1, int(p1_stride))),
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"h3_sm89_sol_route_and_token rc={rc}")

    if has_q_skip:
        rc = lib.h3_sm89_sol_mask_q_prefix(
            ctypes.c_void_p(int(ws.data_ptr())),
            ctypes.c_int(t),
            ctypes.c_int(h),
            ctypes.c_int(n_tok),
            ctypes.c_int(q_skip_lo),
            ctypes.c_int(q_skip_hi),
            ctypes.c_int(1),
            ctypes.c_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"h3_sm89_sol_mask_q_prefix(post) rc={rc}")

    _dispatch_exact(
        lib, ws, p, out, blen_ptr,
        has_bias=False, t=t, h=h, n_tok=n_tok, scale=float(scale),
        v_mode=v_mode, fp8_mode=fp8_mode, stream=stream,
    )
    return out, kmean_next, _vscale_of(vamax_out, v_mode, _SOL_VSCALE_MARGIN)


# ---------------------------------------------------------------------------
# Public Entry 2: Direct (Non-Chunked) Sol-Attn (B=1, D=128, BF16)
# ---------------------------------------------------------------------------

def sm89_sol_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tau: float = 1.0,
    scale: float | None = None,
    sink_blocks: list[int] | tuple[int, int] | None = None,
    sink_q: list[int] | tuple[int, int] | None = None,
    key_bias: torch.Tensor | None = None,
    topk_ratio: float = 0.0,
    tail: bool = True,
    block_len: torch.Tensor | None = None,
    coarse_gate: torch.Tensor | None = None,
    token_aug: int = 0,
    *,
    engine: str = "auto",
    fp8_mode: str = "p5",
    tok_delta: float = 0.0,
    p1_stride: int = 1,
    diag_span: int = 2,
    q_outlier_guard: float = 0.0,
    q_skip_blocks: int = 0,
    q_skip_range: tuple[int, int] | None = None,
    allow_kitchen_fallback: bool = True,
) -> torch.Tensor:
    """SM89 standalone direct Sol-Attn over ``[1, T, H, 128]`` BF16 tensors."""
    lib = load_sm89_sol_lib()
    eligible = (
        lib is not None
        and q.is_cuda
        and q.ndim == 4
        and int(q.shape[0]) == 1
        and int(q.shape[3]) == _SOL_HD
        and q.dtype == torch.bfloat16
        and k.shape == q.shape
        and v.shape == q.shape
        and k.dtype == torch.bfloat16
        and v.dtype == torch.bfloat16
        and coarse_gate is None
    )
    if not eligible:
        if not allow_kitchen_fallback:
            raise RuntimeError(f"sm89_sol_attn ineligible or DLL unavailable: {_LIB_CACHE.get('reason')}")
        import comfy_kitchen.backends.cuda as ck_cuda

        return ck_cuda.sol_attn(
            q, k, v, tau=tau, scale=scale,
            sink_blocks=None if sink_blocks is None else list(sink_blocks),
            sink_q=None if sink_q is None else list(sink_q),
            key_bias=key_bias, topk_ratio=topk_ratio, tail=tail,
            block_len=block_len, coarse_gate=coarse_gate, token_aug=token_aug,
        )

    _, t, h, d = (int(x) for x in q.shape)
    n_tok = int(token_aug)
    if scale is None:
        scale = d ** -0.5

    def _align_tensor(x: torch.Tensor) -> torch.Tensor:
        if x.stride(-1) != 1 or (x.data_ptr() % 16) != 0 or (x.stride(1) % 8) != 0 or (x.stride(2) % 8) != 0:
            return x.contiguous()
        return x

    q_a = _align_tensor(q)
    k_a = _align_tensor(k)
    v_a = _align_tensor(v)
    dev = q_a.device

    chosen = resolve_engine(engine, key_bias=key_bias)
    v_mode = 1 if chosen == "fp8_pv" else 0

    kb_t = None
    kb_ptr = 0
    if key_bias is not None:
        kb = key_bias.to(device=dev, dtype=torch.float32)
        if kb.ndim == 2 and kb.shape == (1, t):
            kb = kb.squeeze(0)
        elif kb.ndim != 1 or kb.numel() != t:
            raise ValueError(f"sm89_sol_attn: key_bias must have {t} elements, got {tuple(key_bias.shape)}")
        kb_t = (kb * _LOG2E).contiguous()
        kb_ptr = int(kb_t.data_ptr())

    blen_t = None
    blen_ptr = 0
    if block_len is not None:
        blen_t = block_len.to(device=dev, dtype=torch.int32).contiguous()
        blen_ptr = int(blen_t.data_ptr())
    lengths = _block_lengths(t, (t + 63) // 64, dev, blen_t)

    p = sm89_sol_plan(t, h, n_tok)
    ws = torch.empty((p["total"],), dtype=torch.uint8, device=dev)
    out = torch.empty((1, t, h, d), dtype=torch.bfloat16, device=dev)
    stream = int(torch.cuda.current_stream(dev).cuda_stream)

    rc = lib.h3_sm89_sol_preprocess(
        ctypes.c_void_p(int(q_a.data_ptr())),
        ctypes.c_void_p(int(k_a.data_ptr())),
        ctypes.c_void_p(int(v_a.data_ptr())),
        ctypes.c_void_p(int(ws.data_ptr())),
        ctypes.c_void_p(kb_ptr),
        ctypes.c_void_p(blen_ptr),
        ctypes.c_int(t),
        ctypes.c_int(h),
        ctypes.c_int(n_tok),
        ctypes.c_int(v_mode),
        ctypes.c_float(float(tau)),
        ctypes.c_float(float(scale)),
        ctypes.c_int64(int(q_a.stride(1))),
        ctypes.c_int64(int(q_a.stride(2))),
        ctypes.c_int64(int(k_a.stride(1))),
        ctypes.c_int64(int(k_a.stride(2))),
        ctypes.c_int64(int(v_a.stride(1))),
        ctypes.c_int64(int(v_a.stride(2))),
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"h3_sm89_sol_preprocess rc={rc}")

    sb, sq = _sink_pair(sink_blocks), _sink_pair(sink_q)
    if q_skip_range is not None:
        q_skip_lo, q_skip_hi = max(0, int(q_skip_range[0])), max(0, int(q_skip_range[1]))
    else:
        q_skip_lo, q_skip_hi = 0, max(0, int(q_skip_blocks))
    has_q_skip = q_skip_hi > q_skip_lo
    if has_q_skip and q_skip_lo == 0:
        sq = (max(sq[0], q_skip_hi), max(sq[1], q_skip_hi))
    thr_t = (
        _topk_threshold_from_ws(ws, p, h, topk_ratio, float(scale), lengths, sb, kc_is_means=True)
        if float(topk_ratio) > 0.0
        else None
    )

    if float(q_outlier_guard) > 0.0 and thr_t is None:
        if has_q_skip:
            sq_guard_lo = min(sq[0], q_skip_lo) if sq[1] > sq[0] else q_skip_lo
            sq_guard_hi = max(sq[1], q_skip_hi)
        else:
            sq_guard_lo, sq_guard_hi = sq[0], sq[1]
        rc = lib.h3_sm89_sol_apply_q_outlier_guard(
            ctypes.c_void_p(int(ws.data_ptr())),
            ctypes.c_int(t),
            ctypes.c_int(h),
            ctypes.c_int(n_tok),
            ctypes.c_int(sq_guard_lo),
            ctypes.c_int(sq_guard_hi),
            ctypes.c_float(float(q_outlier_guard)),
            ctypes.c_float(0.55),
            ctypes.c_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"h3_sm89_sol_apply_q_outlier_guard rc={rc}")

    if has_q_skip and thr_t is None:
        rc = lib.h3_sm89_sol_mask_q_prefix(
            ctypes.c_void_p(int(ws.data_ptr())),
            ctypes.c_int(t),
            ctypes.c_int(h),
            ctypes.c_int(n_tok),
            ctypes.c_int(q_skip_lo),
            ctypes.c_int(q_skip_hi),
            ctypes.c_int(0),
            ctypes.c_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"h3_sm89_sol_mask_q_prefix(pre) rc={rc}")

    rc = lib.h3_sm89_sol_route_and_token(
        ctypes.c_void_p(int(ws.data_ptr())),
        ctypes.c_void_p(int(thr_t.data_ptr()) if thr_t is not None else 0),
        ctypes.c_void_p(blen_ptr),
        ctypes.c_int(1 if tail else 0),
        ctypes.c_int(t),
        ctypes.c_int(h),
        ctypes.c_int(sb[0]),
        ctypes.c_int(sb[1]),
        ctypes.c_int(sq[0]),
        ctypes.c_int(sq[1]),
        ctypes.c_int(-1),
        ctypes.c_int(int(diag_span)),
        ctypes.c_float(float(scale)),
        ctypes.c_int(n_tok),
        ctypes.c_int(v_mode),
        ctypes.c_float(float(tok_delta)),
        ctypes.c_int(max(1, int(p1_stride))),
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"h3_sm89_sol_route_and_token rc={rc}")

    if has_q_skip:
        rc = lib.h3_sm89_sol_mask_q_prefix(
            ctypes.c_void_p(int(ws.data_ptr())),
            ctypes.c_int(t),
            ctypes.c_int(h),
            ctypes.c_int(n_tok),
            ctypes.c_int(q_skip_lo),
            ctypes.c_int(q_skip_hi),
            ctypes.c_int(1),
            ctypes.c_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"h3_sm89_sol_mask_q_prefix(post) rc={rc}")

    _dispatch_exact(
        lib, ws, p, out, blen_ptr,
        has_bias=(kb_t is not None), t=t, h=h, n_tok=n_tok, scale=float(scale),
        v_mode=v_mode, fp8_mode=fp8_mode, stream=stream,
    )
    return out
