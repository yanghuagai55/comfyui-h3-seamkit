# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 comfyui-h3-seamkit contributors
"""SM89 Ada Lovelace SageAttention2++ & Block-Sparse FP8-PV ctypes CUDA wrapper.

Compiles `csrc/seamkit_sm89_sage.cu` on first use into
`build/sm89_sage_sm{arch}_{sha12}.dll` (or `.so` on Linux) with zero PyTorch C++ ABI
coupling, zero CUTLASS, and zero Triton JIT.

Exports:
- Dense frontends: `sm89_dense_qk_smooth_quant`, `sm89_dense_v_fp8_notmp`
- Dense attention: `sm89_dense_fp8_pv_p5`, `sm89_dense_sage_attn_nhd`
- Block-sparse Engine 2C (shared with `sm89_sol_ops`): `launch_sm89_sparse_fp8_pv`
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
from pathlib import Path
from typing import Callable

import torch

logger = logging.getLogger("comfyui-h3-seamkit.seamkit_ext.sm89_sage")

__all__ = [
    "find_nvcc",
    "load_sm89_sage_lib",
    "loaded_lib_path",
    "last_build_info",
    "is_available",
    "active_backend",
    "sm89_dense_qk_smooth_quant",
    "sm89_dense_v_fp8_notmp",
    "sm89_dense_fp8_pv_p5",
    "sm89_dense_sage_attn_nhd",
    "launch_sm89_sparse_fp8_pv",
]

_LIB_CACHE: dict[str, object] = {
    "lib": None,
    "tried": False,
    "reason": "",
    "path": "",
    "sm_tag": "",
    "build_stderr": "",
    "build_stdout": "",
}
_DLL_DIRS_ADDED: list[object] = []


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


def _add_cuda_dll_dirs(cuda_root: str) -> None:
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return
    for sub in ("bin", os.path.join("bin", "x64")):
        p = os.path.join(cuda_root, sub)
        if os.path.isdir(p):
            try:
                _DLL_DIRS_ADDED.append(os.add_dll_directory(p))
            except OSError:
                pass


def _build(
    lib_path: Path,
    cu_path: Path,
    nvcc: str,
    sm_tag: str,
    verbose_ptxas: bool = False,
) -> tuple[bool, str, str, str]:
    build_dir = lib_path.parent
    tmp = build_dir / f"{lib_path.stem}_{os.getpid()}{lib_path.suffix}"
    cuda_root = str(Path(nvcc).resolve().parent.parent)
    vcvars = _find_vcvars64() if os.name == "nt" else None
    ptxas_flag = "-Xptxas=-v " if verbose_ptxas else ""

    try:
        if os.name == "nt":
            bat = build_dir / f"build_sm89_sage_{os.getpid()}.bat"
            # Strict CRLF + GBK per Windows cmd.exe discipline.
            lines = "@echo off\r\n"
            if vcvars:
                lines += f'call "{vcvars}" >nul\r\n'
            lines += (
                f'set "CUDA_PATH={cuda_root}"\r\n'
                f'set "PATH={cuda_root}\\bin;{cuda_root}\\bin\\x64;%PATH%"\r\n'
                f'"{nvcc}" -O3 -std=c++17 --use_fast_math -allow-unsupported-compiler '
                f'-Xcompiler "/utf-8 /MD" {ptxas_flag}-shared '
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
            cmd = [
                nvcc,
                "-O3",
                "-std=c++17",
                "--use_fast_math",
                "-Xcompiler",
                "-fPIC",
                "-shared",
                "-gencode",
                f"arch=compute_{sm_tag},code=sm_{sm_tag}",
                str(cu_path),
                "-o",
                str(tmp),
            ]
            if verbose_ptxas:
                cmd.insert(4, "-Xptxas=-v")
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=300,
            )
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}", "", ""

    out_s = proc.stdout or ""
    err_s = proc.stderr or ""
    if proc.returncode != 0 or not tmp.is_file():
        tail = (err_s or out_s)[-1200:]
        tmp.unlink(missing_ok=True)
        for ext in (".exp", ".lib"):
            tmp.with_suffix(ext).unlink(missing_ok=True)
        return False, f"nvcc rc={proc.returncode}: {tail}", out_s, err_s

    for ext in (".exp", ".lib"):
        tmp.with_suffix(ext).unlink(missing_ok=True)

    if err_s.strip():
        logger.debug("sm89_sage nvcc stderr: %s", err_s.strip()[-400:])

    os.replace(tmp, lib_path)
    return True, "", out_s, err_s


def _bind_symbols(lib: ctypes.CDLL) -> None:
    lib.sm89_dense_qk_smooth_quant.argtypes = [
        ctypes.c_void_p,  # q_bf16
        ctypes.c_void_p,  # k_bf16
        ctypes.c_void_p,  # k_mean_buf
        ctypes.c_void_p,  # q_int8
        ctypes.c_void_p,  # q_scale
        ctypes.c_void_p,  # k_int8
        ctypes.c_void_p,  # k_scale
        ctypes.c_int,     # seq_len
        ctypes.c_int,     # tp
        ctypes.c_int,     # num_heads
        ctypes.c_int,     # compute_kmean
        ctypes.c_void_p,  # stream_ptr
    ]
    lib.sm89_dense_qk_smooth_quant.restype = ctypes.c_int

    lib.sm89_dense_v_fp8_notmp.argtypes = [
        ctypes.c_void_p,  # v_bf16
        ctypes.c_void_p,  # v_fp8
        ctypes.c_void_p,  # v_scale
        ctypes.c_int,     # seq_len
        ctypes.c_int,     # tp
        ctypes.c_int,     # num_heads
        ctypes.c_float,   # scale_max
        ctypes.c_void_p,  # stream_ptr
    ]
    lib.sm89_dense_v_fp8_notmp.restype = ctypes.c_int

    lib.sm89_dense_fp8_pv_p5.argtypes = [
        ctypes.c_void_p,  # q_int8
        ctypes.c_void_p,  # q_scale
        ctypes.c_void_p,  # k_int8
        ctypes.c_void_p,  # k_scale
        ctypes.c_void_p,  # v_fp8
        ctypes.c_void_p,  # v_scale
        ctypes.c_void_p,  # out_bf16
        ctypes.c_int,     # seq_len
        ctypes.c_int,     # tp
        ctypes.c_int,     # num_heads
        ctypes.c_float,   # sm_scale
        ctypes.c_void_p,  # stream_ptr
    ]
    lib.sm89_dense_fp8_pv_p5.restype = ctypes.c_int

    sparse_argtypes = [
        ctypes.c_void_p,  # q_int8
        ctypes.c_void_p,  # q_scale
        ctypes.c_void_p,  # k_int8
        ctypes.c_void_p,  # k_scale
        ctypes.c_void_p,  # v_fp8
        ctypes.c_void_p,  # v_scale
        ctypes.c_void_p,  # blk_idx
        ctypes.c_void_p,  # blk_cnt
        ctypes.c_void_p,  # o_part
        ctypes.c_void_p,  # m_part
        ctypes.c_void_p,  # l_part
        ctypes.c_void_p,  # vrow_fp8
        ctypes.c_void_p,  # tok_idx
        ctypes.c_void_p,  # tok_cnt
        ctypes.c_void_p,  # out_bf16
        ctypes.c_int,     # seq_len
        ctypes.c_int,     # tp
        ctypes.c_int,     # num_heads
        ctypes.c_int,     # nq
        ctypes.c_int,     # ntb
        ctypes.c_int,     # n_tok
        ctypes.c_float,   # sm_scale
        ctypes.c_void_p,  # stream_ptr
    ]
    lib.sm89_sparse_fp8_pv_p3.argtypes = sparse_argtypes
    lib.sm89_sparse_fp8_pv_p3.restype = ctypes.c_int

    lib.sm89_sparse_fp8_pv_p5.argtypes = sparse_argtypes
    lib.sm89_sparse_fp8_pv_p5.restype = ctypes.c_int


def load_sm89_sage_lib(force_rebuild: bool = False, verbose_ptxas: bool = False):
    """Compile-on-first-use and return the `ctypes.CDLL`, or `None` when unavailable."""
    if not force_rebuild and _LIB_CACHE["tried"]:
        return _LIB_CACHE["lib"]

    _LIB_CACHE["tried"] = True
    _LIB_CACHE["reason"] = ""
    _LIB_CACHE["lib"] = None
    _LIB_CACHE["path"] = ""
    _LIB_CACHE["sm_tag"] = ""
    _LIB_CACHE["build_stderr"] = ""
    _LIB_CACHE["build_stdout"] = ""

    if not torch.cuda.is_available():
        _LIB_CACHE["reason"] = "cuda unavailable"
        return None
    if getattr(torch.version, "hip", None) is not None:
        _LIB_CACHE["reason"] = "ROCm build"
        return None

    major, minor = torch.cuda.get_device_capability()
    if (major, minor) < (8, 9):
        _LIB_CACHE["reason"] = f"requires SM89+ FP8 TensorCore (got SM{major}{minor})"
        return None

    root = _repo_root()
    cu_path = root / "csrc" / "seamkit_sm89_sage.cu"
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
    lib_path = build_dir / f"sm89_sage_sm{sm_tag}_{sha}{ext}"

    cuda_root = str(Path(nvcc).resolve().parent.parent)
    _add_cuda_dll_dirs(cuda_root)

    if force_rebuild or not lib_path.is_file():
        ok, why, out_s, err_s = _build(lib_path, cu_path, nvcc, sm_tag, verbose_ptxas=verbose_ptxas)
        _LIB_CACHE["build_stdout"] = out_s
        _LIB_CACHE["build_stderr"] = err_s
        if not ok:
            logger.warning("sm89_sage nvcc build failed: %s", why)
            _LIB_CACHE["reason"] = why[:500]
            return None

    try:
        lib = ctypes.CDLL(str(lib_path))
    except Exception as exc:
        _LIB_CACHE["reason"] = f"CDLL: {exc}"
        return None

    _bind_symbols(lib)
    _LIB_CACHE["lib"] = lib
    _LIB_CACHE["path"] = str(lib_path)
    _LIB_CACHE["sm_tag"] = sm_tag
    return lib


def loaded_lib_path() -> str:
    load_sm89_sage_lib()
    return str(_LIB_CACHE.get("path") or "")


def last_build_info() -> dict[str, str]:
    return {
        "path": str(_LIB_CACHE.get("path") or ""),
        "sm_tag": str(_LIB_CACHE.get("sm_tag") or ""),
        "reason": str(_LIB_CACHE.get("reason") or ""),
        "stdout": str(_LIB_CACHE.get("build_stdout") or ""),
        "stderr": str(_LIB_CACHE.get("build_stderr") or ""),
    }


def is_available() -> bool:
    return load_sm89_sage_lib() is not None


def active_backend() -> str:
    return "cuda_sm89" if is_available() else "unavailable"


def _as_ptr(x: torch.Tensor | int | None) -> int:
    if x is None:
        return 0
    if isinstance(x, int):
        return x
    return int(x.data_ptr())


def _resolve_stream(stream_ptr: int | None, ref_tensor: torch.Tensor | None = None) -> int:
    if stream_ptr is not None and int(stream_ptr) != 0:
        return int(stream_ptr)
    if ref_tensor is not None and ref_tensor.is_cuda:
        return int(torch.cuda.current_stream(ref_tensor.device).cuda_stream)
    return int(torch.cuda.current_stream().cuda_stream)


def _normalize_nhd_bf16(t: torch.Tensor, name: str) -> tuple[torch.Tensor, int, int, bool]:
    if not (t.is_cuda and t.dtype == torch.bfloat16):
        raise ValueError(f"{name} must be CUDA bfloat16, got {t.device}/{t.dtype}")
    if t.ndim == 4:
        if t.shape[0] != 1 or t.shape[3] != 128:
            raise ValueError(f"{name} expected [1, S, H, 128], got {tuple(t.shape)}")
        t4 = t if t.is_contiguous() else t.contiguous()
        return t4, int(t4.shape[1]), int(t4.shape[2]), True
    if t.ndim == 3:
        if t.shape[2] != 128:
            raise ValueError(f"{name} expected [S, H, 128], got {tuple(t.shape)}")
        t3 = t if t.is_contiguous() else t.contiguous()
        return t3.unsqueeze(0), int(t3.shape[0]), int(t3.shape[1]), False
    raise ValueError(f"{name} expected 3D or 4D NHD tensor, got ndim={t.ndim}")


def sm89_dense_qk_smooth_quant(
    q: torch.Tensor,
    k: torch.Tensor,
    *,
    smooth_k: bool = True,
    k_mean: torch.Tensor | None = None,
    tp: int | None = None,
    q_int8: torch.Tensor | None = None,
    q_scale: torch.Tensor | None = None,
    k_int8: torch.Tensor | None = None,
    k_scale: torch.Tensor | None = None,
    stream_ptr: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Fused SM89 Dense QK frontend: k_mean + k_sub + per-token Q INT8 + per-thread K INT8."""
    lib = load_sm89_sage_lib()
    if lib is None:
        raise RuntimeError(f"sm89_sage DLL unavailable: {_LIB_CACHE.get('reason')}")

    q4, seq_len, num_heads, _ = _normalize_nhd_bf16(q, "q")
    k4, k_len, k_heads, _ = _normalize_nhd_bf16(k, "k")
    if k_len != seq_len or k_heads != num_heads:
        raise ValueError(f"Q/K shape mismatch: Q=({seq_len}, {num_heads}), K=({k_len}, {k_heads})")

    dev = q4.device
    tp_val = ((seq_len + 127) // 128) * 128 if tp is None else int(tp)
    if tp_val < seq_len or (tp_val & 63) != 0:
        raise ValueError(f"tp must be >= seq_len ({seq_len}) and multiple of 64, got {tp_val}")
    ntb64 = (seq_len + 63) // 64

    compute_kmean = 0
    km_buf: torch.Tensor | None = None
    if smooth_k:
        if k_mean is None:
            km_buf = torch.empty((num_heads, 128), dtype=torch.float32, device=dev)
            compute_kmean = 1
        else:
            km_buf = k_mean if (k_mean.is_contiguous() and k_mean.dtype == torch.float32 and k_mean.device == dev) else k_mean.to(device=dev, dtype=torch.float32).contiguous()
            if km_buf.shape != (num_heads, 128):
                raise ValueError(f"k_mean expected {(num_heads, 128)}, got {tuple(km_buf.shape)}")

    if q_int8 is None:
        q_int8 = torch.empty((1, seq_len, num_heads, 128), dtype=torch.int8, device=dev)
    if q_scale is None:
        q_scale = torch.empty((1, seq_len, num_heads), dtype=torch.float32, device=dev)
    if k_int8 is None:
        k_int8 = torch.empty((num_heads, tp_val, 128), dtype=torch.int8, device=dev)
    if k_scale is None:
        k_scale = torch.empty((num_heads, ntb64, 4), dtype=torch.float32, device=dev)

    rc = lib.sm89_dense_qk_smooth_quant(
        ctypes.c_void_p(q4.data_ptr()),
        ctypes.c_void_p(k4.data_ptr()),
        ctypes.c_void_p(0 if km_buf is None else km_buf.data_ptr()),
        ctypes.c_void_p(q_int8.data_ptr()),
        ctypes.c_void_p(q_scale.data_ptr()),
        ctypes.c_void_p(k_int8.data_ptr()),
        ctypes.c_void_p(k_scale.data_ptr()),
        ctypes.c_int(seq_len),
        ctypes.c_int(tp_val),
        ctypes.c_int(num_heads),
        ctypes.c_int(compute_kmean),
        ctypes.c_void_p(_resolve_stream(stream_ptr, q4)),
    )
    if rc != 0:
        raise RuntimeError(f"sm89_dense_qk_smooth_quant failed with cudaError={rc}")
    return q_int8, q_scale, k_int8, k_scale, km_buf


def sm89_dense_v_fp8_notmp(
    v: torch.Tensor,
    *,
    tp: int | None = None,
    scale_max: float = 2.25,
    v_fp8: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    stream_ptr: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-temp-VRAM 2-pass per-channel FP8 E4M3 V quant + transpose + 16-row permute."""
    lib = load_sm89_sage_lib()
    if lib is None:
        raise RuntimeError(f"sm89_sage DLL unavailable: {_LIB_CACHE.get('reason')}")

    v4, seq_len, num_heads, _ = _normalize_nhd_bf16(v, "v")
    dev = v4.device
    tp_val = ((seq_len + 127) // 128) * 128 if tp is None else int(tp)
    if tp_val < seq_len or (tp_val & 63) != 0:
        raise ValueError(f"tp must be >= seq_len ({seq_len}) and multiple of 64, got {tp_val}")

    if v_fp8 is None:
        v_fp8 = torch.empty((num_heads, 128, tp_val), dtype=torch.float8_e4m3fn, device=dev)
    if v_scale is None:
        v_scale = torch.empty((num_heads, 128), dtype=torch.float32, device=dev)

    rc = lib.sm89_dense_v_fp8_notmp(
        ctypes.c_void_p(v4.data_ptr()),
        ctypes.c_void_p(v_fp8.data_ptr()),
        ctypes.c_void_p(v_scale.data_ptr()),
        ctypes.c_int(seq_len),
        ctypes.c_int(tp_val),
        ctypes.c_int(num_heads),
        ctypes.c_float(float(scale_max)),
        ctypes.c_void_p(_resolve_stream(stream_ptr, v4)),
    )
    if rc != 0:
        raise RuntimeError(f"sm89_dense_v_fp8_notmp failed with cudaError={rc}")
    return v_fp8, v_scale


def sm89_dense_fp8_pv_p5(
    q_int8: torch.Tensor,
    q_scale: torch.Tensor,
    k_int8: torch.Tensor,
    k_scale: torch.Tensor,
    v_fp8: torch.Tensor,
    v_scale: torch.Tensor,
    *,
    seq_len: int | None = None,
    sm_scale: float | None = None,
    out: torch.Tensor | None = None,
    stream_ptr: int = 0,
) -> torch.Tensor:
    """Dense SM89 P5 kernel (BQ=64, BK=128, W16, 4w, 3 CTA/SM, S_FP8_OFFSET=7.807)."""
    lib = load_sm89_sage_lib()
    if lib is None:
        raise RuntimeError(f"sm89_sage DLL unavailable: {_LIB_CACHE.get('reason')}")

    s = int(q_int8.shape[1]) if seq_len is None else int(seq_len)
    num_heads = int(q_int8.shape[2])
    tp = int(k_int8.shape[1])
    if tp < s or (tp & 127) != 0:
        raise ValueError(f"Dense P5 requires tp >= seq_len ({s}) and 128-aligned, got {tp}")

    scale = (1.0 / math.sqrt(128.0)) if sm_scale is None else float(sm_scale)
    if out is None:
        out = torch.empty((1, s, num_heads, 128), dtype=torch.bfloat16, device=q_int8.device)

    rc = lib.sm89_dense_fp8_pv_p5(
        ctypes.c_void_p(q_int8.data_ptr()),
        ctypes.c_void_p(q_scale.data_ptr()),
        ctypes.c_void_p(k_int8.data_ptr()),
        ctypes.c_void_p(k_scale.data_ptr()),
        ctypes.c_void_p(v_fp8.data_ptr()),
        ctypes.c_void_p(v_scale.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        ctypes.c_int(s),
        ctypes.c_int(tp),
        ctypes.c_int(num_heads),
        ctypes.c_float(scale),
        ctypes.c_void_p(_resolve_stream(stream_ptr, q_int8)),
    )
    if rc != 0:
        raise RuntimeError(f"sm89_dense_fp8_pv_p5 failed with cudaError={rc}")
    return out


def sm89_dense_sage_attn_nhd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor | Callable[[], torch.Tensor],
    *,
    sm_scale: float | None = None,
    smooth_k: bool = True,
    scale_max: float = 2.25,
    out: torch.Tensor | None = None,
    stream_ptr: int = 0,
) -> torch.Tensor:
    """End-to-end SM89 Dense SageAttention2++ (NHD BF16, B=1, D=128, non-causal).

    Accepts `q, k, v` as `[1, S, H, 128]` or `[S, H, 128]` CUDA BF16 tensors.
    `v` may also be a zero-arg callable returning the BF16 V tensor so callers can
    materialize V only after Q/K quantization finishes (zero extra peak VRAM).
    """
    q4, seq_len, num_heads, was_4d = _normalize_nhd_bf16(q, "q")
    k4, _, _, _ = _normalize_nhd_bf16(k, "k")
    tp = ((seq_len + 127) // 128) * 128

    q_int8, q_scale, k_int8, k_scale, _ = sm89_dense_qk_smooth_quant(
        q4, k4, smooth_k=smooth_k, tp=tp, stream_ptr=stream_ptr
    )
    v_tensor = v() if callable(v) else v
    v_fp8, v_scale = sm89_dense_v_fp8_notmp(
        v_tensor, tp=tp, scale_max=scale_max, stream_ptr=stream_ptr
    )
    del v_tensor

    out4 = out
    if out4 is not None and out4.ndim == 3:
        out4 = out4.unsqueeze(0)
    res4 = sm89_dense_fp8_pv_p5(
        q_int8, q_scale, k_int8, k_scale, v_fp8, v_scale,
        seq_len=seq_len, sm_scale=sm_scale, out=out4, stream_ptr=stream_ptr,
    )
    return res4 if was_4d else res4.squeeze(0)


def launch_sm89_sparse_fp8_pv(
    qi_ptr: torch.Tensor | int,
    qs_ptr: torch.Tensor | int,
    ki_ptr: torch.Tensor | int,
    ks_ptr: torch.Tensor | int,
    vti_ptr: torch.Tensor | int,
    vsc_ptr: torch.Tensor | int,
    blk_idx_ptr: torch.Tensor | int,
    blk_cnt_ptr: torch.Tensor | int,
    o_part_ptr: torch.Tensor | int | None,
    m_part_ptr: torch.Tensor | int | None,
    l_part_ptr: torch.Tensor | int | None,
    vrow_ptr: torch.Tensor | int | None,
    tok_idx_ptr: torch.Tensor | int | None,
    tok_cnt_ptr: torch.Tensor | int | None,
    out_ptr: torch.Tensor | int,
    seq_len: int,
    tp: int,
    num_heads: int,
    nq: int,
    ntb: int,
    n_tok: int,
    sm_scale: float,
    mode: str = "p5",
    stream_ptr: int = 0,
) -> int:
    """Zero-overhead ctypes launcher for SM89 Block-Sparse FP8-PV Engine 2C (`p3` or `p5`).

    Every buffer argument accepts either a `torch.Tensor`, a raw `int` device pointer,
    or `None` (for optional tail handover / token augmentation slots).
    Returns the `cudaError_t` integer (`0` == `cudaSuccess`).
    """
    lib = load_sm89_sage_lib()
    if lib is None:
        raise RuntimeError(f"sm89_sage DLL unavailable: {_LIB_CACHE.get('reason')}")

    if mode == "p5":
        fn = lib.sm89_sparse_fp8_pv_p5
    elif mode == "p3":
        fn = lib.sm89_sparse_fp8_pv_p3
    else:
        raise ValueError(f"Unsupported sparse mode={mode!r}; expected 'p5' or 'p3'")

    ref_t = qi_ptr if isinstance(qi_ptr, torch.Tensor) else (out_ptr if isinstance(out_ptr, torch.Tensor) else None)
    stream_val = _resolve_stream(stream_ptr, ref_t)

    rc = int(
        fn(
            ctypes.c_void_p(_as_ptr(qi_ptr)),
            ctypes.c_void_p(_as_ptr(qs_ptr)),
            ctypes.c_void_p(_as_ptr(ki_ptr)),
            ctypes.c_void_p(_as_ptr(ks_ptr)),
            ctypes.c_void_p(_as_ptr(vti_ptr)),
            ctypes.c_void_p(_as_ptr(vsc_ptr)),
            ctypes.c_void_p(_as_ptr(blk_idx_ptr)),
            ctypes.c_void_p(_as_ptr(blk_cnt_ptr)),
            ctypes.c_void_p(_as_ptr(o_part_ptr)),
            ctypes.c_void_p(_as_ptr(m_part_ptr)),
            ctypes.c_void_p(_as_ptr(l_part_ptr)),
            ctypes.c_void_p(_as_ptr(vrow_ptr)),
            ctypes.c_void_p(_as_ptr(tok_idx_ptr)),
            ctypes.c_void_p(_as_ptr(tok_cnt_ptr)),
            ctypes.c_void_p(_as_ptr(out_ptr)),
            ctypes.c_int(int(seq_len)),
            ctypes.c_int(int(tp)),
            ctypes.c_int(int(num_heads)),
            ctypes.c_int(int(nq)),
            ctypes.c_int(int(ntb)),
            ctypes.c_int(int(n_tok)),
            ctypes.c_float(float(sm_scale)),
            ctypes.c_void_p(stream_val),
        )
    )
    if rc != 0:
        logger.warning(
            "sm89_sparse_fp8_pv_%s returned cudaError=%d (T=%d, Tp=%d, H=%d, NQ=%d, NTB=%d, n_tok=%d)",
            mode, rc, seq_len, tp, num_heads, nq, ntb, n_tok,
        )
    return rc
