# -*- coding: utf-8 -*-
# SPDX-License-Identifier: GPL-3.0-or-later
"""Track A3 · Route 3 背景 token 压缩 ↔ `Sol-Attn` 的桥

任务书见 `docs/V3_EXTREME_8GB_EXPLORATION_ROADMAP.md` §Track A3。

本模块只做三件事，全部纯 torch、不依赖 ComfyUI：

1. **质量分配**（`assign_mass`）—— 对被删掉的行，算清楚它由哪个保留行代表，于是每个保留行
   拿到一个整数质量 `m_j`，且严格满足 `Σ m_j = S`（`S = latent_t · gh · gw`）。
2. **质量守恒偏置**（`MassPlan.bias`）—— `β_j = log m_j`，喂给 `ck.sol_attn(key_bias=...)`。
3. **sink 布局**（`MassPlan.sink_pair`）—— 把「带偏置的压缩尾段」整段塞进 `sink_blocks`，
   并让 `sink_q` 覆盖全部 query 块。

为什么必须这样做（三条实测结论，见 `tests/test_track_a3_route3_sol.py`）：

* **β 不能省。** 静止背景恒等定理在无时间相位差时是**严格精确**的：
  加 β 后 `cos(O_comp, O_full) = 1.0000010`（fp32 噪声），不加 β 掉到 `0.9936`（fg=15%）
  ~ `0.9812`（fg=40%）。
* **`key_bias` 只作用于精确分支。** 实测：不加 sink 覆盖时 `cos = 0.5445`（等于完全没加偏置）；
  `sink_blocks` 覆盖压缩尾段后 `cos = 0.9999067`（bf16 + INT8 QK 的数值天花板）。
* **`sink_q` 必须覆盖全部 query 块。** 只覆盖 prefix 时 `cos = 0.9748` —— 因为其余 query 从
  无偏置的池化尾项里看压缩块，质量照样是错的。

因此 A3 与 Track A2（`sol_attn_chunked` 流式）**互斥**：`sol_attn_chunked` 没有 `key_bias` 入参。
反过来也正好——A3 把 `S` 打到 `~0.58S` 之后，本来就不需要 A2 的 8GB 求生分块了。
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import torch

__all__ = [
    "PHASES", "BLOCK", "ENV_STRIDE", "DEFAULT_MAX_SIGMA", "DEFAULT_MIN_TOKENS",
    "A3Config", "MassPlan", "read_config", "a3_step_allowed", "assign_mass",
    "build_mass_plan", "route3_layout_view", "predict_step_speedup", "describe_mass_plan",
]

PHASES = 5          # H3 每 5 个 latent token = 17 像素帧，t % 5 == 0 是独立 I-token
BLOCK = 64          # sol_attn 的块长（INT8 QK + 块池化都按 64）

ENV_STRIDE = "H3_SEAMKIT_ROUTE3_BG_STRIDE"
ENV_MAX_SIGMA = "H3_SEAMKIT_ROUTE3_MAX_SIGMA"
ENV_MIN_TOKENS = "H3_SEAMKIT_ROUTE3_MIN_TOKENS"

DEFAULT_MAX_SIGMA = 0.65   # 只在二采精修 / 一采中后段启用，高噪声首步的运动掩码会误判
DEFAULT_MIN_TOKENS = 24576  # Route 3 + Sol-Attn 压缩后保留的最短序列


# --------------------------------------------------------------------------- #
# 配置                                                                         #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class A3Config:
    stride: int = 1            # 1 = 关闭；2/3 = 背景抽帧步长（= s_bg）
    max_sigma: float = DEFAULT_MAX_SIGMA
    min_tokens: int = DEFAULT_MIN_TOKENS
    require_mass_sum: bool = True

    @property
    def enabled(self) -> bool:
        return int(self.stride) > 1


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return int(default)


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return float(default)


def read_config(profile: str | None = None, *, stride: int | None = None,
                max_sigma: float | None = None,
                min_tokens: int | None = None) -> A3Config:
    """解析 A3 开关。显式入参 > 环境变量 > profile 默认。

    `safe/fast/extreme` 三个 profile 都**不**自动打开 A3 —— 它改的是「跑哪些 token」，
    不是「怎么算」，必须由 `route3_bg_stride` 显式开启（默认 1 = 关闭）。
    """
    s = _env_int(ENV_STRIDE, 1) if stride is None else int(stride)
    s = max(1, min(int(s), 8))
    ms = _env_float(ENV_MAX_SIGMA, DEFAULT_MAX_SIGMA) if max_sigma is None else float(max_sigma)
    mt = _env_int(ENV_MIN_TOKENS, DEFAULT_MIN_TOKENS) if min_tokens is None else int(min_tokens)
    return A3Config(stride=s, max_sigma=float(ms), min_tokens=int(mt))


def a3_step_allowed(cfg: A3Config, *, sigma: float | None, seq_len: int) -> tuple[bool, str]:
    """这一步到底能不能开 A3。返回 `(allowed, reason)`，reason 只用于日志。"""
    if not cfg.enabled:
        return False, "route3_bg_stride=1 (off)"
    if seq_len < int(cfg.min_tokens):
        return False, f"seq_len {seq_len} < min_tokens {cfg.min_tokens}"
    if sigma is None:
        return False, "sigma unknown (no sigmas in transformer_options)"
    if float(sigma) > float(cfg.max_sigma) + 1e-6:
        return False, f"sigma {float(sigma):.3f} > max_sigma {cfg.max_sigma:.3f}"
    return True, f"sigma {float(sigma):.3f} <= {cfg.max_sigma:.3f}"


# --------------------------------------------------------------------------- #
# 质量分配                                                                     #
# --------------------------------------------------------------------------- #
@dataclass
class MassPlan:
    """一次压缩 forward 的质量守恒计划。

    `keep` 是**视频段内**的行号，顺序必须与 `route3.engine.splitstream_forward` 的
    `keep_video` 完全一致（`[fg..., bg_full..., bg_comp...]`）；`mass[i]` 是第 i 个保留行
    代表的原始行数；`bias[i] = log(mass[i])` 就是喂给 `sol_attn` 的 `key_bias`。
    """
    prefix_end: int
    keep: torch.Tensor                  # [n] int64，视频段内行号
    mass: torch.Tensor                  # [n] float32
    n_full: int                         # 压缩序列里的全局下标：带偏置尾段的起点
    total: int                          # 压缩序列总长 = prefix_end + n
    sink_blocks: tuple[int, int] = (0, 0)
    sink_q: tuple[int, int] = (0, 0)
    cuts: tuple[int, ...] = ()
    pin_frames: tuple[int, ...] = ()
    stats: dict = field(default_factory=dict)
    #: `[S]` int64：每个原始视频行 → 它在 `keep` 里的代表行位置（保留行指向自己）。
    #: 与 `assign_mass` 完全同源，展开输出时直接用它，避免两套 Voronoi 口径漂移。
    src: torch.Tensor | None = None

    # ---- 派生量 ---------------------------------------------------------- #
    @property
    def n_kept(self) -> int:
        return int(self.keep.numel())

    @property
    def video_rows(self) -> int:
        return int(round(float(self.mass.sum())))

    @property
    def ratio(self) -> float:
        """`r = S' / S`（含 prefix 的端到端口径，和引擎一致）。"""
        v = self.video_rows
        return float(self.total) / float(self.prefix_end + v) if v > 0 else 1.0

    @property
    def n_biased(self) -> int:
        return max(0, int(self.total) - int(self.n_full))

    @property
    def has_bias(self) -> bool:
        return self.n_biased > 0

    def bias(self, device=None, dtype=torch.float32) -> torch.Tensor | None:
        """整条压缩序列的 `key_bias`（自然对数单位），长度 = `total`。"""
        if not self.has_bias:
            return None
        head = torch.zeros(int(self.prefix_end), dtype=dtype)
        tail = torch.log(self.mass.to(torch.float32).clamp(min=1.0)).to(dtype)
        out = torch.cat([head, tail])
        return out.to(device) if device is not None else out

    def to_dict(self) -> dict:
        return {"prefix_end": int(self.prefix_end), "kept": self.n_kept,
                "total": int(self.total), "n_full": int(self.n_full),
                "r": round(self.ratio, 4), "mass_sum": int(round(float(self.mass.sum()))),
                "sink_blocks": list(self.sink_blocks), "sink_q": list(self.sink_q),
                "cuts": list(self.cuts), "pins": list(self.pin_frames),
                **{k: v for k, v in self.stats.items() if not isinstance(v, torch.Tensor)}}


def _shot_bounds(cuts, latent_t: int) -> list[tuple[int, int]]:
    """硬切 → 镜头区间 `[lo, hi)`（帧号）。"""
    cl = sorted({int(c) for c in (cuts or ()) if 0 < int(c) < int(latent_t)})
    bounds = [0] + cl + [int(latent_t)]
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]


def _nearest_src(frames: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """在 `frames` 里为每个 target 找最近元素**在 `frames` 中的下标**（平局取更早的）。

    `frames` 允许无序（`keep` 的顺序是 `[fg | bg_full | bg_comp]`，帧号并不单调），
    内部先 `argsort` 再 `searchsorted`，返回的是原顺序下标。
    """
    if frames.numel() == 0 or targets.numel() == 0:
        return torch.zeros(targets.numel(), dtype=torch.long)
    order = torch.argsort(frames)
    fs = frames[order]
    pos = torch.searchsorted(fs, targets, right=False).clamp(0, fs.numel() - 1)
    left = (pos - 1).clamp(min=0)
    d_r = (fs[pos] - targets).abs()
    d_l = (targets - fs[left]).abs()
    take_left = d_l <= d_r                      # 平局取更早
    hit_sorted = torch.where(take_left, left, pos)
    return order[hit_sorted]


def assign_mass(keep_video, latent_t: int, gh: int, gw: int, *, cuts=None,
                pin_tokens=None, n_head: int | None = None) -> dict:
    """按列 + 同相位池 + 同镜头的 Voronoi 分配，算出每个保留行的质量。

    参数
    ----
    keep_video : 视频段内行号（`[fg | bg_full | bg_comp]` 的顺序，与引擎一致）
    n_head     : `keep_video` 里前多少个属于「不参与代表」的头段（fg + bg_full）。
                 默认 `None` 表示只让**最后一个镜头之后**的后半段当接收者 —— 这里必须显式给，
                 否则会把质量压到 fg 行上，把 `n_full` 边界弄脏。

    返回 dict：`mass` `[n]` float32、`unassigned`、`fallback_phase`、`absorbed_by_pin`。
    """
    keep = torch.as_tensor(keep_video, dtype=torch.long).reshape(-1)
    n = int(keep.numel())
    P = int(gh) * int(gw)
    T = int(latent_t)
    S = T * P
    mass = torch.ones(n, dtype=torch.float32)
    src = torch.zeros(S, dtype=torch.long)
    if n == 0 or P <= 0 or T <= 0:
        return {"mass": mass, "src": src, "unassigned": 0, "fallback_phase": 0,
                "absorbed_by_pin": 0}

    pin_frames = {int(f) for f in (pin_tokens or ()) if 0 <= int(f) < T}
    head = n if n_head is None else max(0, min(int(n_head), n))

    keep_set = torch.zeros(S, dtype=torch.bool)
    keep_set[keep.clamp(0, S - 1)] = True
    src[keep.clamp(0, S - 1)] = torch.arange(n)
    dropped = (~keep_set).nonzero(as_tuple=True)[0]
    if dropped.numel() == 0:
        return {"mass": mass, "src": src, "unassigned": 0, "fallback_phase": 0,
                "absorbed_by_pin": 0}

    k_frame = keep // P
    k_col = keep % P
    k_phase = k_frame % PHASES
    receiver = torch.zeros(n, dtype=torch.bool)
    receiver[head:] = True
    if pin_frames:
        pin_mask = torch.zeros(n, dtype=torch.bool)
        for f in pin_frames:
            pin_mask |= (k_frame == int(f))
        absorbed_by_pin = int((receiver & pin_mask).sum())
        receiver &= ~pin_mask
    else:
        absorbed_by_pin = 0

    d_frame = dropped // P
    d_col = dropped % P
    d_phase = d_frame % PHASES

    segs = _shot_bounds(cuts, T)
    seg_of_frame = torch.zeros(T, dtype=torch.long)
    for si, (lo, hi) in enumerate(segs):
        seg_of_frame[lo:hi] = si
    d_seg = seg_of_frame[d_frame]
    k_seg = seg_of_frame[k_frame]

    unassigned = 0
    fallback_phase = 0
    unassigned_rows: list[int] = []
    for c in torch.unique(d_col).tolist():
        r_sel = (k_col == int(c)) & receiver
        if not bool(r_sel.any()):
            bad = (d_col == int(c)).nonzero(as_tuple=True)[0]
            unassigned += int(bad.numel())
            unassigned_rows.extend(dropped[bad].tolist())
            continue
        r_pos = r_sel.nonzero(as_tuple=True)[0]
        r_f = k_frame[r_pos]
        r_p = k_phase[r_pos]
        r_s = k_seg[r_pos]
        d_sel = (d_col == int(c)).nonzero(as_tuple=True)[0]
        d_f = d_frame[d_sel]
        d_p = d_phase[d_sel]
        d_s = d_seg[d_sel]
        for si in torch.unique(d_s).tolist():
            in_seg_r = r_s == int(si)
            if not bool(in_seg_r.any()):
                bad = (d_s == int(si)).nonzero(as_tuple=True)[0]
                unassigned += int(bad.numel())
                unassigned_rows.extend(dropped[d_sel[bad]].tolist())
                continue
            sr_pos = r_pos[in_seg_r]
            sr_f = r_f[in_seg_r]
            sr_p = r_p[in_seg_r]
            sel = (d_s == int(si)).nonzero(as_tuple=True)[0]
            tgt_f = d_f[sel]
            tgt_p = d_p[sel]
            tgt_row = dropped[d_sel[sel]]
            for ph in torch.unique(tgt_p).tolist():
                same_ph = sr_p == int(ph)
                if bool(same_ph.any()):
                    cand_f, cand_pos = sr_f[same_ph], sr_pos[same_ph]
                else:
                    cand_f, cand_pos = sr_f, sr_pos          # 相位池空 → 放宽到整列
                    fallback_phase += int((tgt_p == int(ph)).sum())
                sub = (tgt_p == int(ph)).nonzero(as_tuple=True)[0]
                pick = _nearest_src(cand_f, tgt_f[sub])
                hit = cand_pos[pick]
                mass.index_add_(0, hit, torch.ones(sub.numel(), dtype=mass.dtype))
                src[tgt_row[sub]] = hit
    return {"mass": mass, "src": src, "unassigned": int(unassigned),
            "fallback_phase": int(fallback_phase), "absorbed_by_pin": int(absorbed_by_pin),
            "unassigned_rows": sorted(set(unassigned_rows))}


def build_mass_plan(plan, latent_t: int, gh: int, gw: int, *, cuts=None,
                    pin_tokens=None, require_mass_sum: bool = True) -> MassPlan:
    """把 `route3.splitstream_attn.Route3Plan` 升级成带质量信息的 `MassPlan`。"""
    prefix_end = int(getattr(plan, "prefix_end", 0))
    fg = torch.as_tensor(plan.fg_local, dtype=torch.long).reshape(-1)
    bg = torch.as_tensor(plan.bg_local, dtype=torch.long).reshape(-1)
    keep = torch.cat([fg, bg])
    n_head = int(fg.numel()) + max(0, int(getattr(plan, "n_full", 0)) - prefix_end - int(fg.numel()))

    got = assign_mass(keep, latent_t, gh, gw, cuts=cuts, pin_tokens=pin_tokens, n_head=n_head)
    mass = got["mass"]
    P = int(gh) * int(gw)
    S = int(latent_t) * P
    total = prefix_end + int(keep.numel())
    n_full = prefix_end + n_head

    stats = {"unassigned": got["unassigned"], "fallback_phase": got["fallback_phase"],
             "absorbed_by_pin": got["absorbed_by_pin"], "S": S,
             "mass_sum": int(round(float(mass.sum())))}
    if require_mass_sum and int(round(float(mass.sum()))) != S:
        raise AssertionError(
            "assign_mass: mass sum %d != S %d (unassigned=%d, fallback_phase=%d)"
            % (int(round(float(mass.sum()))), S, got["unassigned"], got["fallback_phase"]))

    # 带偏置的尾段必须整段落进 sink：块对齐与否都无所谓，因为 key_bias 是**逐行**的，
    # 精确分支能逐行看到它；边界恰好在块中间时把那一块也划进 sink 即可（多算 64 行，可忽略）。
    n_blocks = (total + BLOCK - 1) // BLOCK
    if n_full < total:
        sink_blocks = (int(n_full) // BLOCK, n_blocks)
        sink_q = (0, n_blocks)
    else:
        sink_blocks = (0, 0)
        sink_q = (0, 0)

    return MassPlan(prefix_end=prefix_end, keep=keep, mass=mass,
                    n_full=int(n_full), total=int(total),
                    sink_blocks=sink_blocks, sink_q=sink_q,
                    cuts=tuple(sorted({int(c) for c in (cuts or ())})),
                    pin_frames=tuple(sorted({int(f) for f in (pin_tokens or ())})),
                    stats=stats, src=got["src"])


# --------------------------------------------------------------------------- #
# 给 `_build_sol_context` 用的 layout 视图                                      #
# --------------------------------------------------------------------------- #
class Route3LayoutView:
    """`LayoutShim` 的替身：额外暴露一个 `("video", va, s_kept)` 段。

    为什么需要：`chunked_sage._build_sol_context` 靠 `layout.segments` 里 `kind == "video"`
    找视频段来摆 sink；Route3 原生的 `LayoutShim` 只有一段 `(0, s_kept, "kept")`，
    于是 `vid_span is None`，prefix/audio 行的精确注意力 sink 直接丢失。

    `signature = None` 是**刻意**的：Morton 置换会把压缩尾段打散，而 `key_bias` + sink 都要求
    带偏置的块保持连续，所以 A3 步骤关掉 Morton。
    """

    def __init__(self, position_ids, va: int, s_kept: int, audio_span=None):
        self.position_ids = position_ids
        self.audio_span = audio_span
        self.segments = [(0, int(va), "prefix"), (int(va), int(s_kept), "video")]
        self.seq_len = int(s_kept)
        self.signature = None

    def __getattr__(self, name):
        raise AttributeError(name)


def route3_layout_view(position_ids, va: int, s_kept: int, audio_span=None) -> Route3LayoutView:
    return Route3LayoutView(position_ids, va, s_kept, audio_span=audio_span)


# --------------------------------------------------------------------------- #
# 收益模型（用于测试断言 ≥1.6×，不参与运行时决策）                                  #
# --------------------------------------------------------------------------- #
#: 二采 155k 单步实测构成（`docs/` 里记录的 profiler 口径，合计 ~0.938，余量是 Norm/RoPE/PCIe）
DEFAULT_STEP_SHARES = {"linear": 0.543, "attn": 0.395}
#: Sol-Attn 相对稠密注意力的耗时比（A1 实测 2.11–2.22×）
DEFAULT_SOL_RATIO = 0.46


def predict_step_speedup(r: float, shares: dict | None = None,
                         sol_ratio: float = DEFAULT_SOL_RATIO,
                         sink_share: float = 0.45) -> float:
    """按实测构成估算端到端单步提速。

    `linear` 项（MLP + QKV/out）∝ S → 乘 `r`；`attn` 项 ∝ S² → 乘 `r²`。
    A3 步骤里压缩尾段占 `sink_share` 的键必须精确（β 只能走精确分支），
    所以注意力实际落地是 `[sink_share + (1 - sink_share) · sol_ratio] · r²`。
    """
    sh = dict(DEFAULT_STEP_SHARES if shares is None else shares)
    r = float(r)
    lin = sh["linear"] * r
    att = sh["attn"] * (float(sink_share) + (1.0 - float(sink_share)) * float(sol_ratio)) * r * r
    total = lin + att
    return float(1.0 / total) if total > 0 else 1.0


def describe_mass_plan(mp: MassPlan) -> str:
    d = mp.to_dict()
    return ("A3 mass: kept %d/%d r=%.3f mass_sum=%d sink_blocks=%s sink_q=%s "
            "cuts=%s pins=%s unassigned=%d"
            % (d["kept"], d["mass_sum"], d["r"], d["mass_sum"],
               tuple(d["sink_blocks"]), tuple(d["sink_q"]),
               tuple(d["cuts"]), tuple(d["pins"]), d.get("unassigned", 0)))
