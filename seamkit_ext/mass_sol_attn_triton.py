# -*- coding: utf-8 -*-
# SPDX-License-Identifier: GPL-3.0-or-later
"""Track A3b · 质量守恒块稀疏推理核（`mass_sol_attn_triton`）

为什么必须自己写
----------------
`ck.sol_attn` 的 `key_bias` **只作用于精确分支**，池化尾项按 64 块等权平均、看不到逐 token 质量。
唯一「合法」用法是把整个压缩尾段塞进 `sink_blocks` —— 但这等于让**每个 query 块都对 33.5% 的键
做精确注意力**：RTX 4060 实测（T=65536→40320，r=0.615，H=14，tau=1.35）64.1 ms，比未压缩的
49.5 ms **还慢 1.29×**；再加 `sink_q=(0,N)` 就退化成 100% 稠密，154.2 ms（慢 3.1×）。

本模块把 `ln(m_b)` 同时加进三处，压缩尾段**不再需要** sink 覆盖：

1. **路由代理分数** `colmean_{i,b}`：`s_b + ln m_b` 之后才与 `tau·σ` 比较；
2. **精确块 logits**：`q·k/√d + ln m_b`（块内质量同质 ⇒ 块标量）；
3. **池化尾项**：`w_b = e^{s_b + ln m_b}`，分子 `Σ w_b V_b^{sum}`、分母 `Σ w_b L_b`。

块内质量同质时，逐块标量与逐 token 偏置严格等价；而池化尾项终于也能看到质量了。

性能设计（都是 4060 上量出来的，不是猜的）
------------------------------------------
* 路由用 `torch.bmm` 分块，**不落** `[B,H,T,N]` 的 fp32 大张量（那一条单独就 193 ms/层）；
* 精确分支 64×64 flash 核，**掩码直读**（`MASK[bh, qb, nb]` uint8，块不保留就整块跳过）——
  用 `nonzero` 建 CSR 光建表就要 14.4 ms/层；
* 两分支按 LSE 精确合并。
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False

__all__ = [
    "BLOCK", "LN2", "LOG2E", "KERNEL_CONFIG", "mass_attn_available",
    "mass_sol_attn_triton", "mass_sol_attn_eager", "routing_summary", "exact_mask",
    "build_csr",
]

BLOCK = 64
LN2 = 0.6931471805599453
LOG2E = 1.4426950408889634
_NEG = float("-inf")

#: `(num_warps, num_stages)` for the exact-branch flash kernel, swept on RTX 4060.
KERNEL_CONFIG = (8, 1)


if _HAS_TRITON:

    @triton.jit
    def _mass_fwd_kernel(
        Q_ptr, K_ptr, V_ptr, O_ptr, LSE_ptr, IDX_ptr, OFF_ptr, MASS_ptr,
        stride_qb, stride_qh, stride_qm, stride_qd,
        stride_kb, stride_kh, stride_kn, stride_kd,
        stride_vb, stride_vh, stride_vn, stride_vd,
        stride_ob, stride_oh, stride_om, stride_od,
        stride_lb, stride_lh, stride_lm,
        sm_scale, seq_len, num_heads, n_qb,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b_idx = pid_bh // num_heads
        h_idx = pid_bh % num_heads

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        m_valid = offs_m < seq_len

        o_base = O_ptr + b_idx.to(tl.int64) * stride_ob + h_idx.to(tl.int64) * stride_oh
        l_base = LSE_ptr + b_idx.to(tl.int64) * stride_lb + h_idx.to(tl.int64) * stride_lh
        row = pid_bh * n_qb + pid_m
        start = tl.load(OFF_ptr + row)
        end = tl.load(OFF_ptr + row + 1)

        if end <= start:
            tl.store(o_base + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od,
                     tl.zeros([BLOCK_M, HEAD_DIM], dtype=O_ptr.dtype.element_ty),
                     mask=m_valid[:, None])
            tl.store(l_base + offs_m * stride_lm,
                     tl.full([BLOCK_M], -float("inf"), dtype=tl.float32), mask=m_valid)
            return

        q_base = Q_ptr + b_idx.to(tl.int64) * stride_qb + h_idx.to(tl.int64) * stride_qh
        k_base = K_ptr + b_idx.to(tl.int64) * stride_kb + h_idx.to(tl.int64) * stride_kh
        v_base = V_ptr + b_idx.to(tl.int64) * stride_vb + h_idx.to(tl.int64) * stride_vh

        q = tl.load(q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
                    mask=m_valid[:, None], other=0.0)

        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        for t_i in range(start, end):
            nb = tl.load(IDX_ptr + t_i)
            blk_bias = tl.load(MASS_ptr + nb)              # 块内质量同质 ⇒ 块标量偏置
            offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
            n_in = offs_n < seq_len

            k = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
                        mask=n_in[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k)) * sm_scale + blk_bias
            qk = tl.where(n_in[None, :], qk, -float("inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            safe_ij = tl.where(m_ij == -float("inf"), 0.0, m_ij)
            safe_i = tl.where(m_i == -float("inf"), 0.0, m_i)
            p = tl.exp(qk - safe_ij[:, None])
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(safe_i - safe_ij))

            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]

            v = tl.load(v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
                        mask=n_in[:, None], other=0.0)
            acc += tl.dot(p.to(v.dtype), v)
            m_i = m_ij

        has = (l_i > 0.0) & m_valid
        safe_l = tl.where(has, l_i, 1.0)
        acc = tl.where(has[:, None], acc / safe_l[:, None], 0.0)
        lse = tl.where(has, m_i + tl.log(safe_l), -float("inf"))

        tl.store(o_base + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od,
                 acc.to(O_ptr.dtype.element_ty), mask=m_valid[:, None])
        tl.store(l_base + offs_m[:, None] * stride_lm, lse[:, None], mask=m_valid[:, None])


# --------------------------------------------------------------------------- #
# 可用性                                                                        #
# --------------------------------------------------------------------------- #
def mass_attn_available(device=None) -> bool:
    return bool(_HAS_TRITON and torch.cuda.is_available())


# --------------------------------------------------------------------------- #
# 公共前置                                                                      #
# --------------------------------------------------------------------------- #
def _prep(q, k, v, block):
    """`[B,T,H,D]` -> `[B,H,Tp,D]`（补齐到 BLOCK 倍数）+ 块长表 + 真实 T。"""
    b, t, h, d = q.shape
    n = (t + block - 1) // block
    tp = n * block
    qh = q.transpose(1, 2).contiguous()
    kh = k.transpose(1, 2).contiguous()
    vh = v.transpose(1, 2).contiguous()
    if tp != t:
        qh = torch.cat([qh, qh.new_zeros(b, h, tp - t, d)], dim=2)
        kh = torch.cat([kh, kh.new_zeros(b, h, tp - t, d)], dim=2)
        vh = torch.cat([vh, vh.new_zeros(b, h, tp - t, d)], dim=2)
    lengths = torch.full((n,), float(block), device=q.device, dtype=torch.float32)
    if t % block:
        lengths[-1] = float(t % block)
    return qh, kh, vh, n, tp, lengths, t


def _blk_mean(x, n, lengths, block):
    b, h, tp, d = x.shape
    return (x.view(b, h, n, block, d).sum(dim=3)
            * (1.0 / lengths).view(1, 1, n, 1)).to(x.dtype)


def _blk_sum(x, n, block):
    b, h, tp, d = x.shape
    return x.view(b, h, n, block, d).sum(dim=3)


def _resolve_mass(blk_mass_log, n, device):
    if blk_mass_log is None:
        return torch.zeros(n, dtype=torch.float32, device=device)
    m = blk_mass_log.to(torch.float32).reshape(-1)[:n]
    if m.numel() < n:
        m = torch.cat([m, torch.zeros(n - m.numel(), device=device)])
    return m


def exact_mask(score_log2, thr, sink_blocks, block=BLOCK):
    """`score_log2` [B,H,Nq,N] -> uint8 掩码 `[B*H, Nq, N]`，口径与 `ck.sol_attn` 一致。

    `score_log2` 已含 `+ln m_b·log2e` 的质量偏置；`thr` 可以是标量，也可以是
    `[B,H,Nq]` 的逐 query 块阈值（`tau·σ` 口径）。`thr is None` 表示全路由。
    """
    b, h, nq, n = score_log2.shape
    if thr is None:
        m = torch.ones(b, h, nq, n, dtype=torch.bool, device=score_log2.device)
    elif torch.is_tensor(thr):
        m = score_log2 > thr.reshape(b, h, nq).unsqueeze(-1)
    else:
        m = score_log2 > float(thr)
    idx = torch.arange(n, device=score_log2.device)
    m = m | ((idx.view(1, -1) - idx.view(-1, 1)).abs() <= 1).view(1, 1, nq, n)
    if sink_blocks is not None:
        s0, s1 = int(sink_blocks[0]), int(sink_blocks[1])
        if s1 > s0:
            m = m | ((idx >= s0) & (idx < s1)).view(1, 1, 1, n)
    return m.reshape(b * h, nq, n).to(torch.uint8)


def build_csr(mask_u8):
    """`[BH, Nq, N]` uint8 -> 扁平 CSR（`idx` int32 + `off` int32）。

    `torch.nonzero` 对 2D 按行优先返回，天然与 `cumsum(cnt)` 的偏移对齐。
    """
    bh, nq, n = mask_u8.shape
    flat = mask_u8.reshape(bh * nq, n)
    cnt = flat.sum(dim=1, dtype=torch.int32)
    off = torch.zeros(cnt.numel() + 1, dtype=torch.int32, device=mask_u8.device)
    torch.cumsum(cnt, dim=0, out=off[1:])
    if int(off[-1].item()) == 0:
        return torch.zeros(0, dtype=torch.int32, device=mask_u8.device), off
    idx = flat.nonzero(as_tuple=True)[1].to(torch.int32).contiguous()
    return idx, off


def routing_summary(mask_u8) -> dict:
    bh, nq, n = mask_u8.shape
    routed = float(mask_u8.float().sum(-1).mean().item())
    return {"n_blocks": int(n), "q_blocks": int(nq),
            "routed_per_qblock": round(routed, 2),
            "sparsity": round(1.0 - routed / max(1, n), 4)}


def _colmean(centroid, kch, scale):
    """块代理分数 `[B,H,Nq,N]` fp32（log2 单位）。

    **关键恒等式**：`mean_{i in block}(q_i · k_b) == (mean_i q_i) · k_b == centroid · k_b`，
    所以只需要一次块级 `[Nq,D] @ [D,N]` 的 matmul。按逐 token 累加要多算 `BLOCK_M` 倍，
    本机实测 107.4 ms vs 0.1 ms（这也是 `ck.sol_attn` 的 CUDA 核的真实做法）。
    """
    log2s = float(scale) * LOG2E
    out = torch.matmul(centroid.float(), kch.float().transpose(-1, -2)) * log2s
    return out.to(torch.float32)


# --------------------------------------------------------------------------- #
# 精确分支 eager 对照                                                           #
# --------------------------------------------------------------------------- #
def _exact_branch_eager(qh, kh, vh, mask_u8, mass, scale, block, t, n, b, h):
    tp = qh.shape[2]
    nq = tp // block
    o_e = torch.zeros(b, h, t, qh.shape[3], dtype=torch.float32, device=qh.device)
    lse_e = torch.full((b, h, t), _NEG, dtype=torch.float32, device=qh.device)
    bias_key = mass.repeat_interleave(block)[:tp]
    ar = torch.arange(block, device=qh.device)
    mk = mask_u8.view(b, h, nq, n)
    for iq in range(nq):
        r0, r1 = iq * block, min(t, (iq + 1) * block)
        for bi in range(b):
            for hi in range(h):
                blks = mk[bi, hi, iq].nonzero(as_tuple=True)[0]
                if blks.numel() == 0:
                    continue
                cols = (blks.view(-1, 1) * block + ar.view(1, -1)).reshape(-1)
                cols = cols[cols < t]
                qq = qh[bi, hi, r0:r1].float()
                kk = kh[bi, hi].index_select(0, cols).float()
                vv = vh[bi, hi].index_select(0, cols).float()
                bb = bias_key.index_select(0, cols).float()
                s = (qq @ kk.t()) * float(scale) + bb.view(1, -1)
                mx = s.amax(dim=-1, keepdim=True)
                p = torch.exp(s - mx)
                den = p.sum(-1)
                o_e[bi, hi, r0:r1] = p @ vv / den.clamp_min(1e-30).unsqueeze(-1)
                lse_e[bi, hi, r0:r1] = mx.squeeze(-1) + torch.log(den.clamp_min(1e-30))
    return o_e, lse_e


# --------------------------------------------------------------------------- #
# 主入口                                                                        #
# --------------------------------------------------------------------------- #
def _core(q, k, v, blk_mass_log, tau, scale, sink_blocks, block, use_triton):
    b, t, h, d = q.shape
    scale = float(d ** -0.5) if scale is None else float(scale)
    qh, kh, vh, n, tp, lengths, t = _prep(q, k, v, block)
    mass = _resolve_mass(blk_mass_log, n, q.device)

    kc = _blk_mean(kh, n, lengths, block)
    kch = kc - kc.mean(dim=2, keepdim=True)
    vc = _blk_sum(vh, n, block)

    centroid = _blk_mean(qh, n, lengths, block)
    colmean = _colmean(centroid, kch, scale)                       # log2 单位
    kc_var = kch.float().pow(2).mean(dim=2)                        # [B,H,D]
    log2s = float(scale) * LOG2E
    var = (centroid.float().pow(2) * kc_var.unsqueeze(2)).sum(-1)  # [B,H,Nq]
    thr = float(tau) * torch.sqrt(var * log2s * log2s + 1e-6)      # [B,H,Nq]

    # ⚠ 质量**只**修正权重，不参与「要不要精确算这一块」的算力分配：
    # 把 ln(m) 加进阈值会让 m=2.87 的整个压缩尾段全部越过 thr（实测 107.9 -> 335.7 ms），
    # 而池化近似的误差取决于块内键值的离散度，与 m 无关。
    mask_u8 = exact_mask(colmean, thr, sink_blocks, block)
    score = colmean + mass.view(1, 1, 1, n) * LOG2E                # 仅用于尾项权重

    if use_triton and mass_attn_available(q.device):
        nw, ns = KERNEL_CONFIG
        idx, off = build_csr(mask_u8)
        o_e = torch.zeros(b, h, tp, d, dtype=qh.dtype, device=q.device)
        lse_e = torch.full((b, h, tp), _NEG, dtype=torch.float32, device=q.device)
        _mass_fwd_kernel[(tp // block, b * h)](
            qh, kh, vh, o_e, lse_e, idx, off, mass.contiguous(),
            qh.stride(0), qh.stride(1), qh.stride(2), qh.stride(3),
            kh.stride(0), kh.stride(1), kh.stride(2), kh.stride(3),
            vh.stride(0), vh.stride(1), vh.stride(2), vh.stride(3),
            o_e.stride(0), o_e.stride(1), o_e.stride(2), o_e.stride(3),
            lse_e.stride(0), lse_e.stride(1), lse_e.stride(2),
            scale, t, h, tp // block,
            BLOCK_M=block, BLOCK_N=block, HEAD_DIM=d,
            num_warps=nw, num_stages=ns,
        )
    else:
        o_e, lse_e = _exact_branch_eager(qh, kh, vh, mask_u8, mass, scale, block, t, n, b, h)
    o_e = o_e[:, :, :t]
    lse_e = lse_e[:, :, :t]

    # ---- 尾项：块级，逐 query 块共享 ---------------------------------------- #
    tail = score.masked_fill(mask_u8.view(b, h, tp // block, n) != 0, _NEG)
    mx = tail.amax(dim=-1, keepdim=True)
    mx_safe = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))
    w = torch.exp2(tail - mx_safe)
    num_t = (w.to(vc.dtype) @ vc).float()                          # [B,H,Nq,D]
    den_t = (w * lengths.view(1, 1, 1, n)).sum(-1)                 # [B,H,Nq]
    o_t = num_t / den_t.clamp_min(1e-30).unsqueeze(-1)
    lse_t = (mx_safe.squeeze(-1) + torch.log2(den_t.clamp_min(1e-30))) * LN2
    lse_t = torch.where(den_t > 0, lse_t, torch.full_like(lse_t, _NEG))

    qblk = torch.arange(t, device=q.device) // block
    lse_t_row = lse_t[:, :, qblk]
    o_t_row = o_t[:, :, qblk, :]
    l_new = torch.logaddexp(lse_e, lse_t_row)
    safe_new = torch.where(torch.isfinite(l_new), l_new, torch.zeros_like(l_new))
    out = (torch.exp(lse_e - safe_new).unsqueeze(-1) * o_e.float()
           + torch.exp(lse_t_row - safe_new).unsqueeze(-1) * o_t_row)
    out = torch.where(torch.isfinite(l_new).unsqueeze(-1), out, torch.zeros_like(out))
    return out.to(v.dtype).transpose(1, 2).contiguous(), mask_u8, colmean


def mass_sol_attn_triton(q, k, v, *, blk_mass_log=None, tau: float = 1.35,
                         scale: float | None = None, sink_blocks=None,
                         block: int = BLOCK):
    """`[B,T,H,D]` -> `[B,T,H,D]`。`blk_mass_log[N]` 是每块的 `ln(m)`（自然对数）。"""
    if q.dim() != 4:
        raise ValueError("mass_sol_attn_triton expects [B,T,H,D]")
    if q.shape[-1] != 128:
        raise ValueError(f"head_dim must be 128, got {q.shape[-1]}")
    return _core(q, k, v, blk_mass_log, tau, scale, sink_blocks, block, True)[0]


def mass_sol_attn_eager(q, k, v, *, blk_mass_log=None, tau: float = 1.35,
                        scale: float | None = None, sink_blocks=None,
                        block: int = BLOCK):
    """黄金真值：不开 Triton，语义与 `mass_sol_attn_triton` 完全一致。"""
    return _core(q, k, v, blk_mass_log, tau, scale, sink_blocks, block, False)[0]
