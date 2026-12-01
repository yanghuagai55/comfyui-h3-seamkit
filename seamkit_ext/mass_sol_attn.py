# -*- coding: utf-8 -*-
# SPDX-License-Identifier: GPL-3.0-or-later
"""Track A3 · β 质量守恒注意力（Route 3 压缩序列上的 `Sol-Attn`）

数学（任务书 §Track A3 定理 2）：把静止背景簇 `G_j`（`|G_j| = m_j`）折叠成一个代表 token，
并给它加对数质量偏置 `β_j = log m_j`，则

    Attn_comp(q_i) = Σ_j exp(q_i·k_j/√d + β_j) v_j / Σ_j exp(q_i·k_j/√d + β_j)
                   ≡ Σ_{u ∈ G} exp(q_i·k_u/√d) v_u / Σ_{u ∈ G} exp(q_i·k_u/√d)
                   = Attn_full(q_i)

即「簇内键值近似相等」时**严格相等**。本机实测（无时间相位差、fp32）：
`cos = 1.0000010`；不加 β 则 `0.9936`（fg=15%）→ `0.9812`（fg=40%）。

落地约束（都是实测出来的，不是推测）
------------------------------------
1. `ck.sol_attn` 的 `key_bias` **只在精确分支生效**：带偏置的块必须被 `sink_blocks` 覆盖。
   实测不覆盖时 `cos = 0.5445`（= 完全没加偏置），覆盖后 `0.9999067`。
2. `sink_q` 必须覆盖**全部** query 块。只覆盖 prefix 时 `cos = 0.9748`。
3. `sol_attn_chunked`（Track A2 流式）**没有 `key_bias` 入参** ⇒ A3 与 A2 互斥。
   这不是缺陷：A3 把 `S` 压到 `~0.58S` 之后，A2 的 8GB 分块求生本来就不再需要。
4. `key_bias` 是**逐行**的，所以压缩尾段的起点不需要 64 对齐 —— 边界块整块划进 sink 即可。
   这比任务书 A3a 设想的「质量同质分桶」简单得多，且零精度损失。
"""

from __future__ import annotations

import inspect
import math

import torch
import torch.nn.functional as F

__all__ = [
    "BLOCK", "probe_mass_support", "validate_bias_coverage", "mass_sol_attn_eager",
    "mass_sol_attn", "tail_mass_residual", "representative_index", "expand_mass_output",
]

BLOCK = 64
_SUPPORT: dict | None = None


def probe_mass_support() -> dict:
    """Probe-Before-Use：`ck.sol_attn` 到底有没有 `key_bias`，CUDA 后端在不在。"""
    global _SUPPORT
    if _SUPPORT is not None:
        return dict(_SUPPORT)
    out = {"available": False, "cuda_backend": False, "reason": ""}
    try:
        import comfy_kitchen as ck
        fn = getattr(ck, "sol_attn", None)
        if fn is None:
            out["reason"] = "comfy_kitchen.sol_attn missing"
        else:
            try:
                params = inspect.signature(fn).parameters
            except (TypeError, ValueError):  # pybind 的 (*args, **kwargs)
                doc = (fn.__doc__ or "")
                out["available"] = "key_bias" in doc
                out["reason"] = "signature unavailable, judged from docstring"
            else:
                out["available"] = "key_bias" in params
                if not out["available"]:
                    out["reason"] = "sol_attn has no key_bias parameter"
            backend = type(ck).__name__
            out["cuda_backend"] = str(backend)
    except Exception as exc:  # pragma: no cover
        out["reason"] = f"{type(exc).__name__}: {exc}"
    _SUPPORT = dict(out)
    return dict(out)


def validate_bias_coverage(bias: torch.Tensor | None, sink_blocks, total: int | None = None,
                           block: int = BLOCK, tol: float = 1e-6) -> None:
    """带非零偏置的块必须全部落在 `sink_blocks` 里，否则池化尾项看不到偏置（静默错）。

    这是本模块唯一的硬护栏：宁可在 forward 里抛错，也不要让质量守恒悄悄失效。
    """
    if bias is None:
        return
    n = int(bias.numel()) if total is None else int(total)
    sb = (0, 0) if sink_blocks is None else (int(sink_blocks[0]), int(sink_blocks[1]))
    if sb[1] <= sb[0]:
        if bool((bias[:n].abs() > float(tol)).any()):
            raise ValueError(
                "mass_sol_attn: non-zero key_bias but sink_blocks is empty; "
                "the pooled tail cannot see a per-token bias (measured cos 0.54 vs 0.9999)")
        return
    lo, hi = sb[0] * int(block), min(int(n), sb[1] * int(block))
    if lo > 0 and bool((bias[:lo].abs() > float(tol)).any()):
        raise ValueError(
            f"mass_sol_attn: biased rows before sink start (block {sb[0]}, row {lo}); "
            "they would be pooled without their mass")
    if hi < n and bool((bias[hi:n].abs() > float(tol)).any()):
        raise ValueError(
            f"mass_sol_attn: biased rows after sink end (block {sb[1]}, row {hi}); "
            "extend sink_blocks to cover them")


def mass_sol_attn_eager(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                        bias_log: torch.Tensor | None = None,
                        scale: float | None = None) -> torch.Tensor:
    """黄金真值：fp32 精确注意力 + 逐键 `exp(β)` 质量。`[B,T,H,D] -> [B,T,H,D]`。

    刻意不用 SDPA：测试里要的是一个**唯一**的真值定义，而不是另一个数值实现。
    """
    b, t, h, d = q.shape
    qq = q.float().transpose(1, 2)                     # [B,H,T,D]
    kk = k.float().transpose(1, 2)
    vv = v.float().transpose(1, 2)
    sc = (qq @ kk.transpose(-1, -2)) * (d ** -0.5 if scale is None else float(scale))
    if bias_log is not None:
        bb = torch.as_tensor(bias_log, device=q.device, dtype=torch.float32).reshape(-1)
        if bb.numel() != t:
            raise ValueError(f"mass_sol_attn_eager: bias length {bb.numel()} != T {t}")
        sc = sc + bb.view(1, 1, 1, -1)
    out = torch.softmax(sc, dim=-1) @ vv
    return out.transpose(1, 2).to(v.dtype)


def mass_sol_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                  bias_log: torch.Tensor | None = None, *,
                  sink_blocks=None, sink_q=None, tau: float = 1.0,
                  token_aug: int = 0, scale: float | None = None,
                  prefer_cuda: bool = True) -> torch.Tensor:
    """质量守恒的 `Sol-Attn`：`ck.sol_attn(key_bias=β, sink=…)`，不支持时回落到 eager。

    `q/k/v` 是**压缩后**的序列 `[B,T,H,128]`，`bias_log` 长度 = `T`，单位自然对数。
    """
    t = int(q.shape[1])
    validate_bias_coverage(bias_log, sink_blocks, total=t)
    if prefer_cuda and q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
        sup = probe_mass_support()
        if sup["available"]:
            import comfy_kitchen as ck
            kb = None
            if bias_log is not None:
                kb = torch.as_tensor(bias_log, device=q.device, dtype=torch.float32)
                kb = kb.reshape(-1)[:t].contiguous()
            return ck.sol_attn(
                q, k, v, tau=float(tau), scale=scale,
                sink_blocks=None if sink_blocks is None else list(sink_blocks),
                sink_q=None if sink_q is None else list(sink_q),
                key_bias=kb, tail=True, token_aug=int(token_aug),
            )
    return mass_sol_attn_eager(q, k, v, bias_log, scale=scale)


def tail_mass_residual(sink_share: float, m_max: float, tail_mass: float = 0.14) -> float:
    """偏置块**没**被 sink 覆盖时，池化尾项带来的相对质量残差（解析上界）。

    尾项携带 `tail_mass`（τ=1.0 时 `1-Φ(1)=0.159`，τ=1.3 时 `0.097`）的注意力质量；
    尾项里压缩块被按 `1/m` 欠权，最坏情况把 `sink_share` 的尾项质量整块欠掉。
    """
    m = max(1.0, float(m_max))
    return float(tail_mass) * float(sink_share) * (1.0 - 1.0 / m)


def representative_index(plan) -> torch.Tensor:
    """`[S]` 行号 → 它在压缩序列里的代表行位置。直接复用 `MassPlan.src`，不再重算 Voronoi。

    与 `route3/engine.py::fill_dropped` 同语义：被删行借代表行的预测。
    """
    if getattr(plan, "src", None) is None:
        raise ValueError("representative_index: MassPlan has no `src` map")
    return plan.src


def expand_mass_output(out_comp: torch.Tensor, plan) -> torch.Tensor:
    """把压缩序列的输出 `[1, S', H, D]` 展开回 `[1, S, H, D]`（逐行取代表行）。"""
    return out_comp.index_select(1, representative_index(plan).to(out_comp.device))
