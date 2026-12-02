# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 comfyui-h3-seamkit contributors
"""Tracks 1B/1C: SM89 fused `RMSNorm + AdaLN + Gather + ConvRot-256 + INT8` &
`Gather + ConvRot-256 + INT8` ctypes CUDA DLL wrapper with graceful fallback.

Compiles `csrc/fused_convrot_cuda.cu` on first use into
`build/fused_convrot_sm{arch}_{sha12}.dll` (or `.so` on Linux) with zero
PyTorch C++ ABI coupling. When nvcc/MSVC/CUDA is unavailable, `is_available()`
returns `False` and callers transparently fall back to the existing paths.
"""

from __future__ import annotations

import ctypes
import glob
import hashlib
import logging
import os
import shutil
import subprocess
from pathlib import Path

import torch

logger = logging.getLogger("comfyui-h3-seamkit.seamkit_ext.fused_convrot")

__all__ = [
    "load_fused_convrot_lib",
    "loaded_lib_path",
    "cuda_max_k",
    "is_available",
    "active_backend",
    "fused_rms_adaln_gather_convrot256_int8",
    "fused_gather_convrot256_int8",
]

_LIB_CACHE: dict[str, object] = {
    "lib": None,
    "tried": False,
    "reason": "",
    "path": "",
    "max_k": 0,
}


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
            bat = build_dir / f"build_fused_convrot_{os.getpid()}.bat"
            lines = "@echo off\r\n"
            if vcvars:
                lines += f'call "{vcvars}" >nul\r\n'
            lines += (
                f'set "CUDA_PATH={cuda_root}"\r\n'
                f'set "PATH={cuda_root}\\bin;{cuda_root}\\bin\\x64;%PATH%"\r\n'
                f'"{nvcc}" -O3 -std=c++17 -allow-unsupported-compiler '
                f'-Xcompiler "/utf-8 /MD" -shared '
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
        logger.debug("fused_convrot nvcc stderr: %s", proc.stderr.strip()[-400:])

    os.replace(tmp, lib_path)
    return True, ""


def load_fused_convrot_lib(force_rebuild: bool = False):
    """Compile-on-first-use and return the `ctypes.CDLL`, or `None` when unavailable."""
    if not force_rebuild and _LIB_CACHE["tried"]:
        return _LIB_CACHE["lib"]
    _LIB_CACHE["tried"] = True
    _LIB_CACHE["reason"] = ""
    _LIB_CACHE["lib"] = None
    _LIB_CACHE["path"] = ""
    _LIB_CACHE["max_k"] = 0

    if not torch.cuda.is_available():
        _LIB_CACHE["reason"] = "cuda unavailable"
        return None
    if getattr(torch.version, "hip", None) is not None:
        _LIB_CACHE["reason"] = "ROCm build"
        return None

    root = _repo_root()
    cu_path = root / "csrc" / "fused_convrot_cuda.cu"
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

    major, minor = torch.cuda.get_device_capability()
    sm_tag = f"{major}{minor}"
    sha = hashlib.sha256(cu_path.read_bytes()).hexdigest()[:12]
    ext = ".dll" if os.name == "nt" else ".so"
    build_dir = root / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    lib_path = build_dir / f"fused_convrot_sm{sm_tag}_{sha}{ext}"

    if force_rebuild or not lib_path.is_file():
        ok, why = _build(lib_path, cu_path, nvcc, sm_tag)
        if not ok:
            logger.warning("fused_convrot nvcc build failed, falling back: %s", why)
            _LIB_CACHE["reason"] = why[:400]
            return None

    try:
        lib = ctypes.CDLL(str(lib_path))
    except Exception as exc:
        _LIB_CACHE["reason"] = f"CDLL: {exc}"
        return None

    lib.h3_fused_convrot256_max_k.argtypes = []
    lib.h3_fused_convrot256_max_k.restype = ctypes.c_int

    lib.h3_rms_adaln_gather_convrot256_int8.argtypes = [
        ctypes.c_void_p,  # x
        ctypes.c_void_p,  # eff_scale
        ctypes.c_void_p,  # shift
        ctypes.c_void_p,  # mod_row_idx (int32* or NULL)
        ctypes.c_int,     # uniform_mod_row
        ctypes.c_void_p,  # gather_rows (int64* or NULL)
        ctypes.c_void_p,  # xq
        ctypes.c_void_p,  # sx
        ctypes.c_int,     # M_out
        ctypes.c_int,     # K
        ctypes.c_float,   # eps
        ctypes.c_void_p,  # stream
    ]
    lib.h3_rms_adaln_gather_convrot256_int8.restype = ctypes.c_int

    lib.h3_gather_convrot256_int8.argtypes = [
        ctypes.c_void_p,  # x
        ctypes.c_void_p,  # gather_rows (int64* or NULL)
        ctypes.c_void_p,  # xq
        ctypes.c_void_p,  # sx
        ctypes.c_int,     # M_out
        ctypes.c_int,     # K
        ctypes.c_void_p,  # stream
    ]
    lib.h3_gather_convrot256_int8.restype = ctypes.c_int

    _LIB_CACHE["lib"] = lib
    _LIB_CACHE["path"] = str(lib_path)
    try:
        _LIB_CACHE["max_k"] = int(lib.h3_fused_convrot256_max_k())
    except Exception:
        _LIB_CACHE["max_k"] = 8192
    return lib


def loaded_lib_path() -> str:
    load_fused_convrot_lib()
    return str(_LIB_CACHE.get("path") or "")


def cuda_max_k() -> int:
    if load_fused_convrot_lib() is None:
        return 0
    return int(_LIB_CACHE.get("max_k") or 0)


def is_available() -> bool:
    return load_fused_convrot_lib() is not None


def active_backend() -> str:
    return "cuda" if is_available() else "fallback"


def fused_rms_adaln_gather_convrot256_int8(
    x: torch.Tensor,
    eff_scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float,
    *,
    mod_row_idx: torch.Tensor | None = None,
    uniform_mod_row: int = 0,
    gather_rows: torch.Tensor | None = None,
    q_out: torch.Tensor | None = None,
    s_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Single-pass `Gather -> RMSNorm -> AdaLN(1+eff_scale, shift) -> ConvRot-256 -> INT8`.

    When `gather_rows` is provided (`[M_out]` int64), `x` is the full `[S_src, K]` BF16 source
    and output row `r` reads `x[gather_rows[r]]`. When `gather_rows is None`, reads rows
    `0..M_out-1` directly from `x` (`M_out = x.shape[0]`).
    Returns `(xq, sx)` or `None` if the CUDA DLL is unavailable / arguments ineligible.
    """
    lib = load_fused_convrot_lib()
    if lib is None:
        return None
    if not (x.is_cuda and x.dtype == torch.bfloat16 and x.ndim == 2):
        return None
    k = int(x.shape[1])
    if k <= 0 or (k & 255) != 0 or k > int(_LIB_CACHE["max_k"]):
        return None

    x_c = x if x.is_contiguous() else x.contiguous()
    sc_c = eff_scale if (eff_scale.is_contiguous() and eff_scale.dtype == torch.bfloat16 and eff_scale.device == x_c.device) else eff_scale.to(device=x_c.device, dtype=torch.bfloat16).contiguous()
    sh_c = shift if (shift.is_contiguous() and shift.dtype == torch.bfloat16 and shift.device == x_c.device) else shift.to(device=x_c.device, dtype=torch.bfloat16).contiguous()

    if sc_c.ndim == 1:
        sc_c = sc_c.unsqueeze(0)
    if sh_c.ndim == 1:
        sh_c = sh_c.unsqueeze(0)
    if int(sc_c.shape[1]) != k or int(sh_c.shape[1]) != k:
        return None

    gr_ptr = 0
    if gather_rows is not None:
        gr_c = gather_rows if (gather_rows.is_contiguous() and gather_rows.dtype == torch.int64 and gather_rows.device == x_c.device) else gather_rows.to(device=x_c.device, dtype=torch.int64).contiguous()
        m_out = int(gr_c.numel())
        gr_ptr = gr_c.data_ptr()
    else:
        gr_c = None
        m_out = int(x_c.shape[0])

    mr_ptr = 0
    if mod_row_idx is not None:
        mr_c = mod_row_idx if (mod_row_idx.is_contiguous() and mod_row_idx.dtype == torch.int32 and mod_row_idx.device == x_c.device) else mod_row_idx.to(device=x_c.device, dtype=torch.int32).contiguous()
        if int(mr_c.numel()) != m_out:
            return None
        mr_ptr = mr_c.data_ptr()
    else:
        mr_c = None

    if q_out is None:
        q_dst = torch.empty((m_out, k), dtype=torch.int8, device=x_c.device)
    else:
        if q_out.shape != (m_out, k) or q_out.dtype != torch.int8 or not q_out.is_contiguous() or q_out.device != x_c.device:
            return None
        q_dst = q_out

    if s_out is None:
        s_dst = torch.empty((m_out, 1), dtype=torch.float32, device=x_c.device)
    else:
        if int(s_out.numel()) != m_out or s_out.dtype != torch.float32 or not s_out.is_contiguous() or s_out.device != x_c.device:
            return None
        s_dst = s_out

    if m_out == 0:
        return q_dst, s_dst

    rc = lib.h3_rms_adaln_gather_convrot256_int8(
        ctypes.c_void_p(x_c.data_ptr()),
        ctypes.c_void_p(sc_c.data_ptr()),
        ctypes.c_void_p(sh_c.data_ptr()),
        ctypes.c_void_p(mr_ptr),
        ctypes.c_int(int(uniform_mod_row)),
        ctypes.c_void_p(gr_ptr),
        ctypes.c_void_p(q_dst.data_ptr()),
        ctypes.c_void_p(s_dst.data_ptr()),
        ctypes.c_int(m_out),
        ctypes.c_int(k),
        ctypes.c_float(float(eps)),
        ctypes.c_void_p(torch.cuda.current_stream(x_c.device).cuda_stream),
    )
    if rc != 0:
        logger.warning("h3_rms_adaln_gather_convrot256_int8 rc=%d (M=%d, K=%d)", rc, m_out, k)
        return None
    return q_dst, s_dst


def fused_gather_convrot256_int8(
    x: torch.Tensor,
    *,
    gather_rows: torch.Tensor | None = None,
    q_out: torch.Tensor | None = None,
    s_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Single-pass `Gather -> ConvRot-256 -> row-wise INT8`.

    When `gather_rows` is provided (`[M_out]` int64), `x` is the full `[S_src, K]` BF16 source
    and output row `r` reads `x[gather_rows[r]]`. When `gather_rows is None`, reads rows
    `0..M_out-1` directly from `x`.
    Returns `(xq, sx)` or `None` if unavailable / ineligible.
    """
    lib = load_fused_convrot_lib()
    if lib is None:
        return None
    if not (x.is_cuda and x.dtype == torch.bfloat16 and x.ndim == 2):
        return None
    k = int(x.shape[1])
    if k <= 0 or (k & 255) != 0 or k > int(_LIB_CACHE["max_k"]):
        return None

    x_c = x if x.is_contiguous() else x.contiguous()
    gr_ptr = 0
    if gather_rows is not None:
        gr_c = gather_rows if (gather_rows.is_contiguous() and gather_rows.dtype == torch.int64 and gather_rows.device == x_c.device) else gather_rows.to(device=x_c.device, dtype=torch.int64).contiguous()
        m_out = int(gr_c.numel())
        gr_ptr = gr_c.data_ptr()
    else:
        gr_c = None
        m_out = int(x_c.shape[0])

    if q_out is None:
        q_dst = torch.empty((m_out, k), dtype=torch.int8, device=x_c.device)
    else:
        if q_out.shape != (m_out, k) or q_out.dtype != torch.int8 or not q_out.is_contiguous() or q_out.device != x_c.device:
            return None
        q_dst = q_out

    if s_out is None:
        s_dst = torch.empty((m_out, 1), dtype=torch.float32, device=x_c.device)
    else:
        if int(s_out.numel()) != m_out or s_out.dtype != torch.float32 or not s_out.is_contiguous() or s_out.device != x_c.device:
            return None
        s_dst = s_out

    if m_out == 0:
        return q_dst, s_dst

    rc = lib.h3_gather_convrot256_int8(
        ctypes.c_void_p(x_c.data_ptr()),
        ctypes.c_void_p(gr_ptr),
        ctypes.c_void_p(q_dst.data_ptr()),
        ctypes.c_void_p(s_dst.data_ptr()),
        ctypes.c_int(m_out),
        ctypes.c_int(k),
        ctypes.c_void_p(torch.cuda.current_stream(x_c.device).cuda_stream),
    )
    if rc != 0:
        logger.warning("h3_gather_convrot256_int8 rc=%d (M=%d, K=%d)", rc, m_out, k)
        return None
    return q_dst, s_dst
