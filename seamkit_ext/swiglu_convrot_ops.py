# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 comfyui-h3-seamkit contributors
"""Track E5a: `SwiGLU + ConvRot-256 + row-wise INT8` — ctypes DLL with eager fallback.

Three backends behind one call:

* **Comfy Kitchen** — optional native CUDA SwiGLU quantizer, selected by the
  model path when the installed backend supports `input_act`.
* **cuda** — `csrc/swiglu_convrot_cuda.cu` compiled by nvcc into an independent DLL
  (no PyTorch C++ ABI, no `comfy_kitchen` headers). One CTA per row, the rotated row
  lives in dynamic shared memory, so `silu(g)*u` never lands in HBM.
* **eager** — a pure-PyTorch reference that is numerically identical in definition
  (same `H_256 = H_4^{x4} / 16`, same row-wise absmax) and is what the tests grade
  the kernel against. Used automatically when nvcc/MSVC is unavailable.

The DLL is cached by `sha256(source) + sm_arch`, exactly like `rot_lora_ops.py`.
"""

from __future__ import annotations

import ctypes
import glob
import inspect
import hashlib
import logging
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import torch

logger = logging.getLogger("comfyui-h3-seamkit.seamkit_ext.swiglu_convrot")

__all__ = [
    "HADAMARD_ROT",
    "load_swiglu_lib",
    "cuda_max_k",
    "swiglu_convrot_int8_eager",
    "swiglu_convrot_int8",
    "active_backend",
]

#: 4 radix-4 stages of 1/2 each.
HADAMARD_ROT = 16.0

_LIB_CACHE: dict[str, object] = {"lib": None, "tried": False, "reason": ""}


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
    which = None
    try:
        import shutil

        which = shutil.which("nvcc")
    except Exception:
        which = None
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
    root = _repo_root()
    build_dir = lib_path.parent
    tmp = build_dir / f"{lib_path.stem}_{os.getpid()}{lib_path.suffix}"
    cuda_root = str(Path(nvcc).resolve().parent.parent)
    vcvars = _find_vcvars64() if os.name == "nt" else None

    try:
        if os.name == "nt":
            bat = build_dir / f"build_swiglu_{os.getpid()}.bat"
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
                proc = subprocess.run(["cmd.exe", "/c", str(bat)], capture_output=True,
                                      text=True, encoding="gbk", errors="replace", timeout=300)
            finally:
                bat.unlink(missing_ok=True)
        else:
            proc = subprocess.run(
                [nvcc, "-O3", "-std=c++17", "-Xcompiler", "-fPIC", "-shared",
                 "-gencode", f"arch=compute_{sm_tag},code=sm_{sm_tag}",
                 str(cu_path), "-o", str(tmp)],
                capture_output=True, text=True, timeout=300,
            )
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"

    if proc.returncode != 0 or not tmp.is_file():
        tail = (proc.stderr or proc.stdout or "")[-600:]
        tmp.unlink(missing_ok=True)
        return False, f"nvcc rc={proc.returncode}: {tail}"
    os.replace(tmp, lib_path)
    return True, ""


def load_swiglu_lib(force_rebuild: bool = False):
    """Compile-on-first-use and return the `ctypes.CDLL`, or `None` when unavailable."""
    if not force_rebuild and _LIB_CACHE["tried"]:
        return _LIB_CACHE["lib"]
    _LIB_CACHE["tried"] = True
    _LIB_CACHE["reason"] = ""

    if not torch.cuda.is_available():
        _LIB_CACHE["reason"] = "cuda unavailable"
        return None
    if getattr(torch.version, "hip", None) is not None:
        _LIB_CACHE["reason"] = "ROCm build"
        return None

    root = _repo_root()
    cu_path = root / "csrc" / "swiglu_convrot_cuda.cu"
    if not cu_path.is_file():
        _LIB_CACHE["reason"] = f"missing {cu_path.name}"
        return None

    nvcc = find_nvcc()
    if nvcc is None:
        _LIB_CACHE["reason"] = "nvcc not found"
        return None
    if os.name == "nt" and _find_vcvars64() is None:
        import shutil

        if shutil.which("cl") is None:
            _LIB_CACHE["reason"] = "MSVC cl.exe / vcvars64.bat not found"
            return None

    major, minor = torch.cuda.get_device_capability()
    sm_tag = f"{major}{minor}"
    sha = hashlib.sha256(cu_path.read_bytes()).hexdigest()[:12]
    ext = ".dll" if os.name == "nt" else ".so"
    build_dir = root / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    lib_path = build_dir / f"swiglu_convrot_sm{sm_tag}_{sha}{ext}"

    if force_rebuild or not lib_path.is_file():
        ok, why = _build(lib_path, cu_path, nvcc, sm_tag)
        if not ok:
            logger.warning("swiglu_convrot nvcc build failed, using eager fallback: %s", why)
            _LIB_CACHE["reason"] = why[:300]
            return None

    try:
        lib = ctypes.CDLL(str(lib_path))
    except Exception as exc:
        _LIB_CACHE["reason"] = f"CDLL: {exc}"
        return None

    lib.h3_swiglu_convrot256_int8_quant.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.h3_swiglu_convrot256_int8_quant.restype = ctypes.c_int
    lib.h3_swiglu_convrot256_max_k.restype = ctypes.c_int

    _LIB_CACHE["lib"] = lib
    return lib


def cuda_max_k() -> int:
    lib = load_swiglu_lib()
    if lib is None:
        return 0
    try:
        return int(lib.h3_swiglu_convrot256_max_k())
    except Exception:
        return 0


def active_backend() -> str:
    return "cuda" if load_swiglu_lib() is not None else "eager"


# ---------------------------------------------------------------------------
# Eager reference (the numerical definition the kernel must match)
# ---------------------------------------------------------------------------

def convrot256_eager(y: torch.Tensor) -> torch.Tensor:
    """`y @ H_256` with `H_256 = H_4^{x4} / 16`, applied along the last dim."""
    x = y.float()
    k = x.shape[-1]
    if k % 256:
        raise ValueError(f"convrot256_eager: last dim {k} is not a multiple of 256")
    shape = x.shape
    flat = x.reshape(-1, k)
    for stride in (1, 4, 16, 64):
        v = flat.view(-1, k // (4 * stride), 4, stride)
        s = v.sum(dim=2, keepdim=True)
        flat = (s - 2.0 * v.flip(2)).reshape(-1, k)
    return (flat / HADAMARD_ROT).reshape(shape)


def swiglu_convrot_int8_eager(fc1_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Two-pass PyTorch reference: returns `(xq [..., K/2] int8, s [..., 1] fp32)`."""
    g, u = fc1_out.chunk(2, dim=-1)
    y = torch.nn.functional.silu(g.float()) * u.float()
    yrot = convrot256_eager(y)
    amax = yrot.abs().amax(dim=-1, keepdim=True)
    s = (amax / 127.0).clamp_min(1e-8)
    xq = torch.round(yrot / s).clamp_(-127.0, 127.0).to(torch.int8)
    return xq, s


# ---------------------------------------------------------------------------
# Fused entry point
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _kitchen_swiglu_quantizer():
    try:
        from comfy_kitchen.backends import cuda

        quantize = cuda.quantize_int8_rowwise_convrot64
        if getattr(cuda, "_C", None) is not None and "input_act" in inspect.signature(quantize).parameters:
            return quantize
    except (AttributeError, ImportError, TypeError, ValueError):
        pass
    return None


def swiglu_convrot_int8(
    fc1_out: torch.Tensor, *, prefer_cuda: bool = True, allow_eager_fallback: bool = True,
    prefer_kitchen: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fused `SiLU(g)*u -> ConvRot-256 -> row-wise INT8` over the last dim.

    Returns `(xq, s)` with `xq` int8 `[..., K/2]` and `s` fp32 `[..., 1]`, matching
    `swiglu_convrot_int8_eager` to within one quantization level.
    `prefer_kitchen` tries the installed fused CUDA quantizer before the DLL.
    With `allow_eager_fallback=False`, an unavailable CUDA path returns `None`.
    """
    k2 = int(fc1_out.shape[-1])
    if k2 % 512:
        raise ValueError(f"swiglu_convrot_int8: last dim {k2} is not 2 x (256 * n)")
    if prefer_cuda and fc1_out.is_cuda and fc1_out.dtype == torch.bfloat16:
        quantize = _kitchen_swiglu_quantizer() if prefer_kitchen else None
        if quantize is not None:
            xq, scale = quantize(fc1_out.reshape(-1, k2).contiguous(), 256, input_act="swiglu")
            lead_shape = fc1_out.shape[:-1]
            return xq.view(lead_shape + (k2 // 2,)), scale.view(lead_shape + (1,))
        quantized = _swiglu_convrot_int8_cuda(fc1_out, k2 // 2)
        if quantized is not None:
            return quantized
    if allow_eager_fallback:
        return swiglu_convrot_int8_eager(fc1_out)
    return None


def _swiglu_convrot_int8_cuda(fc1_out: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor] | None:
    lib = load_swiglu_lib()
    if lib is None:
        return None
    if k > cuda_max_k():
        logger.info("swiglu_convrot: K=%d exceeds GPU shared memory", k)
        return None

    x = fc1_out if fc1_out.is_contiguous() else fc1_out.contiguous()
    lead = int(x.numel()) // (2 * k)
    xq = torch.empty((lead, k), dtype=torch.int8, device=x.device)
    s = torch.empty((lead, 1), dtype=torch.float32, device=x.device)

    rc = lib.h3_swiglu_convrot256_int8_quant(
        ctypes.c_void_p(x.data_ptr()),
        ctypes.c_void_p(xq.data_ptr()),
        ctypes.c_void_p(s.data_ptr()),
        ctypes.c_int(lead),
        ctypes.c_int(k),
        ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream),
    )
    if rc != 0:
        logger.warning("swiglu_convrot kernel rc=%d", rc)
        return None

    out_shape = tuple(fc1_out.shape[:-1]) + (k,)
    return xq.view(out_shape), s.view(tuple(fc1_out.shape[:-1]) + (1,))
