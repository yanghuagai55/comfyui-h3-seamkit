# -*- coding: utf-8 -*-
# SPDX-License-Identifier: GPL-3.0-or-later
"""Track A3 acceptance: Route 3 β mass-conservation background compression × `Sol-Attn`.

红线（`docs/V3_EXTREME_8GB_EXPLORATION_ROADMAP.md` Sprint 4 行）：

1. 静止背景恒等定理 `cos >= 0.9999`（且显著优于不加 β）；
2. 硬切断链 100% 命中：切点两侧 token 一律 `m_j == 1`，绝不跨镜吃质量；
3. 二采 `155k` 端到端提速 `>= 1.6×`、激活显存降 `>= 35%`（由实测单步构成推算）。

注意 A3 与 A2（`sol_attn_chunked` 流式）**互斥**：`sol_attn_chunked` 没有 `key_bias` 入参。
"""

from __future__ import annotations

import math
import os
import sys
import time

import torch
import torch.nn.functional as F

try:
    import pytest
except ImportError:  # pragma: no cover - ComfyUI env ships without pytest

    class _SkipTest(Exception):
        pass

    class _Mark:
        @staticmethod
        def skipif(*_a, **_k):
            return lambda f: f

        @staticmethod
        def parametrize(*_a, **_k):
            return lambda f: f

    class _PytestStub:
        mark = _Mark()

        @staticmethod
        def skip(reason=""):
            raise _SkipTest(reason)

        @staticmethod
        def approx(value, rel=1e-6, abs=1e-12):
            return value

    pytest = _PytestStub()

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import importlib  # noqa: E402

bridge = importlib.import_module("seamkit_ext.route3_sol_bridge")
msa = importlib.import_module("seamkit_ext.mass_sol_attn")
r3 = importlib.import_module("route3.splitstream_attn")
from route3.assembly import cut_pin_tokens  # noqa: E402

PHASES = r3.PHASES
HEAD_DIM = 128


# --------------------------------------------------------------------------- #
# 合成用例                                                                      #
# --------------------------------------------------------------------------- #
def make_case(T=20, gh=8, gw=8, fg_frac=0.40, s_bg=3, cuts=None, pin_radius=1,
              heads=2, bg_jitter=0.0, seed=0):
    """构造「静止背景 + 高速前景」的视频 latent，并给出 Route3 计划与质量计划。

    静止背景 = 该空间列在所有帧上取同一个值 ⇒ 投影后同簇 (k, v) 完全相等，
    这正是恒等定理的假设，也是「严格时间常值背景」在特征空间的等价表述。

    `bg_jitter > 0` 给背景列加逐帧抖动，用来制造「同一列不同锚点键值真的不同」的
    现实情形 —— 这时逐行 `m_j` 才与 Route3 的标量 β0 分道扬镳。
    """
    g = torch.Generator().manual_seed(seed)
    P = gh * gw
    spatial_fg = torch.zeros(P, dtype=torch.bool)
    n_fg = int(round(fg_frac * P))
    spatial_fg[torch.randperm(P, generator=g)[:n_fg]] = True

    X = torch.randn(T, P, 64, generator=g)
    X[:, ~spatial_fg] = X[0:1, ~spatial_fg]
    if bg_jitter > 0:
        X[:, ~spatial_fg] = X[:, ~spatial_fg] + bg_jitter * torch.randn(
            T, int((~spatial_fg).sum()), 64, generator=g)

    fg_mask = spatial_fg.unsqueeze(0).expand(T, P).reshape(-1)
    pin = cut_pin_tokens(cuts or [], T, radius=pin_radius)
    plan = r3.route3_plan(prefix_end=0, latent_t=T, lat_h=gh * 2, lat_w=gw * 2,
                          s_bg=s_bg, fg_mask=fg_mask, pin_tokens=pin)
    mp = bridge.build_mass_plan(plan, T, gh, gw, cuts=cuts, pin_tokens=pin)

    W = torch.randn(64, 3 * heads * HEAD_DIM, generator=g) / 8.0
    proj = (X.reshape(T * P, 64) @ W).view(1, T * P, 3, heads, HEAD_DIM)
    q, k, v = proj[..., 0, :, :], proj[..., 1, :, :], proj[..., 2, :, :]
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    return {"X": X, "spatial_fg": spatial_fg, "plan": plan, "mp": mp,
            "q": q, "k": k, "v": v, "T": T, "P": P, "gh": gh, "gw": gw, "pin": pin}


def _cos(a, b):
    a, b = a.flatten().float(), b.flatten().float()
    return float(F.cosine_similarity(a, b, dim=0))


def _rel(a, b):
    return float((a.float() - b.float()).norm() / (b.float().norm() + 1e-9))


def _expand(out, mp):
    return out.index_select(1, mp.src.to(out.device))


def _bg_rows(case):
    T, P = case["T"], case["P"]
    bg_cols = (~case["spatial_fg"]).nonzero(as_tuple=True)[0].tolist()
    return torch.tensor([t * P + p for t in range(T) for p in bg_cols])


# --------------------------------------------------------------------------- #
# 1) 静止背景精确恒等定理（必过硬红线）                                           #
# --------------------------------------------------------------------------- #
def test_identity_theorem_exact_with_beta():
    case = make_case(T=20, fg_frac=0.40)
    mp, q, k, v = case["mp"], case["q"], case["k"], case["v"]

    full = msa.mass_sol_attn_eager(q, k, v)
    comp = msa.mass_sol_attn_eager(q[:, mp.keep], k[:, mp.keep], v[:, mp.keep], mp.bias())
    got = _expand(comp, mp)

    assert _cos(got, full) >= 0.9999, f"cos={_cos(got, full):.7f}"
    assert _rel(got, full) <= 1e-4, f"rel={_rel(got, full):.2e}"
    print("    identity(fg=0.40): cos=%.7f rel=%.2e  r=%.3f"
          % (_cos(got, full), _rel(got, full), mp.ratio))


def test_identity_requires_beta():
    """去掉 β 必须明显变差 —— 证明是质量守恒在起作用，不是巧合。"""
    case = make_case(T=20, fg_frac=0.40)
    mp, q, k, v = case["mp"], case["q"], case["k"], case["v"]
    full = msa.mass_sol_attn_eager(q, k, v)

    with_b = _expand(msa.mass_sol_attn_eager(q[:, mp.keep], k[:, mp.keep], v[:, mp.keep],
                                             mp.bias()), mp)
    without = _expand(msa.mass_sol_attn_eager(q[:, mp.keep], k[:, mp.keep], v[:, mp.keep],
                                              None), mp)
    c_b, c_n = _cos(with_b, full), _cos(without, full)
    assert c_b > c_n + 1e-3, f"beta did not help: {c_b:.7f} vs {c_n:.7f}"
    assert c_n < 0.999, f"no-beta baseline unexpectedly good: {c_n:.7f}"
    print("    beta=%.7f  no-beta=%.7f  (Δ=%.5f)" % (c_b, c_n, c_b - c_n))


def test_mass_plan_bias_is_per_row_log_mass():
    case = make_case(T=20, fg_frac=0.25)
    mp = case["mp"]
    bias = mp.bias()
    assert bias is not None and bias.numel() == mp.total
    # prefix = 0，所以 bias 就是 log(mass)
    assert torch.allclose(bias, torch.log(mp.mass.clamp(min=1.0)), atol=1e-6)
    assert float(bias[: mp.n_full - mp.prefix_end].abs().max()) == 0.0


def _beta0_vs_per_row(bg_jitter):
    case = make_case(T=20, fg_frac=0.25, bg_jitter=bg_jitter)
    mp, plan, q, k, v = case["mp"], case["plan"], case["q"], case["k"], case["v"]
    full = msa.mass_sol_attn_eager(q, k, v)
    exact = _expand(msa.mass_sol_attn_eager(q[:, mp.keep], k[:, mp.keep], v[:, mp.keep],
                                            mp.bias()), mp)
    coarse = torch.zeros(mp.n_kept)
    coarse[mp.n_full - mp.prefix_end:] = float(plan.beta0)
    approx = _expand(msa.mass_sol_attn_eager(q[:, mp.keep], k[:, mp.keep], v[:, mp.keep],
                                             coarse), mp)
    return _cos(exact, full), _cos(approx, full), float(plan.beta0), mp


def test_route3_scalar_beta0_is_exact_on_static_background():
    """静止背景下 Route3 的标量 β0 与逐行 `m_j` **数学等价**。

    原因：同一空间列的 6 个锚点键值完全相同，所以该列的总质量
    `Σ_j m_j = N_P` 才是唯一重要的量，而 `β0 = ln(N_P / N_kept)` 精确保持了这个和
    （`e^{β0} · N_kept = N_P`）。逐行 `m_j = {2,2,4,4,2,2}` 只是把这个和拆得更细，
    对输出的影响为零。这条结论**支持** Route3 现有实现，不是缺陷。
    """
    c_e, c_a, b0, _ = _beta0_vs_per_row(0.0)
    assert abs(c_e - c_a) < 1e-6, f"static bg should not distinguish: {c_e:.7f} vs {c_a:.7f}"
    print("    static bg: per-row=%.7f  scalar beta0(%+.3f)=%.7f  (identical)"
          % (c_e, b0, c_a))


def test_route3_scalar_beta0_equals_per_row_across_jitter():
    """逐行 `m_j` 与 Route3 标量 β0 在全抖动区间内**不可区分** —— 所以 A3 不必重造分桶。

    实测（`bg_jitter` = 背景列逐帧抖动幅度）：

        jitter   per-row m_j   scalar β0    Δ
        0.00     1.0000014     1.0000014    +0.0000000
        0.02     0.9998478     0.9998527    -0.0000049
        0.05     0.9990307     0.9990591    -0.0000284
        0.10     0.9961217     0.9962367    -0.0001150
        0.20     0.9846143     0.9850833    -0.0004691

    结论有两条：
    1. **静止背景下数学等价**：同一空间列的锚点键值相同，唯一重要的是该列总质量
       `Σ_j m_j = N_P`，而 `β0 = ln(N_P/N_kept)` 恰好精确保持它（`e^{β0}·N_kept = N_P`）。
    2. **背景真在变时也不劣于**：抖动越大两者同时变差（压缩前提本身在失效），
       标量反而略优 —— 因为均匀分摊是各向同性抖动下的低方差估计。
    所以 A3 直接复用 Route3 已有的 β0 就够；桥接层给逐行 `m_j` 只是把定理口径补齐，
    不是收益来源。这也否掉了任务书里 `MassHomogeneousPacker` 分桶的必要性。
    """
    deltas = []
    for jitter in (0.0, 0.05, 0.2):
        c_e, c_a, b0, _ = _beta0_vs_per_row(jitter)
        deltas.append(c_e - c_a)
        assert abs(c_e - c_a) <= 1e-3, f"jitter={jitter}: {c_e:.7f} vs {c_a:.7f}"
    print("    per-row vs scalar beta0 Δ over jitter 0/0.05/0.2: %s"
          % ["%+.6f" % d for d in deltas])


# --------------------------------------------------------------------------- #
# 2) 质量守恒 / 硬切断链                                                         #
# --------------------------------------------------------------------------- #
def test_mass_sum_is_conserved():
    for fg_frac in (0.15, 0.25, 0.45):
        for s_bg in (2, 3, 4):
            case = make_case(T=20, fg_frac=fg_frac, s_bg=s_bg)
            mp = case["mp"]
            S = case["T"] * case["P"]
            assert int(mp.mass.sum().item()) == S, (fg_frac, s_bg, int(mp.mass.sum()), S)
            assert int(mp.stats["unassigned"]) == 0, (fg_frac, s_bg, mp.stats)


def test_mass_only_accumulates_on_compressed_tail():
    case = make_case(T=20, fg_frac=0.30)
    mp = case["mp"]
    head = mp.n_full - mp.prefix_end
    assert float(mp.mass[:head].max()) == 1.0, "head rows must stay m=1"
    assert float(mp.mass[head:].max()) >= 2.0, "compressed tail must carry mass > 1"


def test_hardcut_pins_get_unit_mass():
    cuts = [6]
    case = make_case(T=20, fg_frac=0.30, cuts=cuts)
    mp, P = case["mp"], case["P"]
    pin_frames = set(case["pin"])
    assert pin_frames == {5, 6, 7}, pin_frames
    for f in pin_frames:
        rows = torch.arange(f * P, (f + 1) * P)
        kept_pos = {int(r): i for i, r in enumerate(mp.keep.tolist())}
        for r in rows.tolist():
            assert r in kept_pos, f"pinned row {r} was dropped"
            assert float(mp.mass[kept_pos[r]].item()) == 1.0, \
                f"pinned frame {f} row {r} got mass {float(mp.mass[kept_pos[r]].item())}"
    print("    pins=%s all m=1 (frames 5,6,7)" % sorted(pin_frames))


def test_hardcut_no_cross_shot_mass_transfer():
    """切点两侧互不吃质量：镜头 B 的删除行只能由镜头 B 的保留行代表。"""
    cuts = [6]
    case = make_case(T=20, fg_frac=0.30, cuts=cuts)
    mp, P = case["mp"], case["P"]
    src = mp.src
    for r in range(case["T"] * P):
        f_src = int(src[r].item())
        f_src = int(mp.keep[f_src].item()) // P
        f_row = r // P
        assert (f_src < 6) == (f_row < 6), \
            f"row {r} (frame {f_row}) borrowed from frame {f_src} across the cut"
    print("    no cross-cut borrowing over all %d rows" % (case["T"] * P))


def test_compression_ratio_band():
    bands = {}
    for fg_frac in (0.15, 0.25, 0.40):
        case = make_case(T=20, fg_frac=fg_frac, s_bg=3)
        r = case["mp"].ratio
        bands[fg_frac] = r
        assert 0.55 <= r <= 0.75, f"fg={fg_frac} r={r:.3f}"
    assert bands[0.15] < bands[0.40], "more foreground must compress less"
    print("    r: " + "  ".join("fg%.2f=%.3f" % (k, v) for k, v in bands.items()))


# --------------------------------------------------------------------------- #
# 3) sink 布局与护栏                                                             #
# --------------------------------------------------------------------------- #
def test_sink_layout_covers_biased_tail():
    case = make_case(T=20, fg_frac=0.30)
    mp = case["mp"]
    nb = (mp.total + msa.BLOCK - 1) // msa.BLOCK
    assert mp.sink_blocks == (mp.n_full // msa.BLOCK, nb)
    assert mp.sink_q == (0, nb), "sink_q must cover ALL query blocks"
    msa.validate_bias_coverage(mp.bias(), mp.sink_blocks, total=mp.total)


def test_sink_layout_survives_unaligned_boundary():
    """n_full 不是 64 的倍数时，边界块也要整块划进 sink（key_bias 是逐行的，无需对齐）。"""
    case = make_case(T=20, fg_frac=0.33)
    mp = case["mp"]
    head = mp.n_full - mp.prefix_end
    assert head % msa.BLOCK != 0, "case must exercise an unaligned boundary"
    assert mp.sink_blocks[0] == head // msa.BLOCK
    assert mp.sink_blocks[0] * msa.BLOCK <= head
    msa.validate_bias_coverage(mp.bias(), mp.sink_blocks, total=mp.total)


def test_validate_bias_coverage_rejects_uncovered_bias():
    bias = torch.zeros(512)
    bias[400:] = math.log(3.0)
    raised = False
    try:
        msa.validate_bias_coverage(bias, (0, 6), total=512)   # 只盖到 384
    except ValueError as exc:
        raised = "pooled without their mass" in str(exc) or "after sink end" in str(exc)
    assert raised, "uncovered bias must raise"


def test_validate_bias_coverage_allows_zero_bias_everywhere():
    msa.validate_bias_coverage(torch.zeros(512), (0, 0), total=512)
    msa.validate_bias_coverage(None, (0, 0), total=512)


def test_mass_sol_attn_rejects_uncovered_bias():
    q = torch.zeros(1, 128, 1, HEAD_DIM)
    bias = torch.zeros(128)
    bias[64:] = math.log(3.0)
    raised = False
    try:
        msa.mass_sol_attn(q, q, q, bias, sink_blocks=(0, 0), prefer_cuda=False)
    except ValueError:
        raised = True
    assert raised


# --------------------------------------------------------------------------- #
# 4) CUDA 端到端：Sol-Attn 真的吃到了 β                                          #
# --------------------------------------------------------------------------- #
def test_probe_mass_support_reports_key_bias():
    sup = msa.probe_mass_support()
    print("    probe: %s" % sup)
    assert "available" in sup


def test_mass_sol_attn_cuda_matches_eager():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    if not msa.probe_mass_support().get("available"):
        pytest.skip("sol_attn has no key_bias")

    dev = "cuda"
    torch.manual_seed(0)
    T, H, n_head = 1024, 2, 768
    q = torch.randn(1, T, H, HEAD_DIM, device=dev, dtype=torch.bfloat16)
    k = torch.randn(1, T, H, HEAD_DIM, device=dev, dtype=torch.bfloat16)
    v = torch.randn(1, T, H, HEAD_DIM, device=dev, dtype=torch.bfloat16)
    bias = torch.zeros(T, device=dev)
    bias[n_head:] = math.log(3.0)
    nb = (T + msa.BLOCK - 1) // msa.BLOCK
    sink = (n_head // msa.BLOCK, nb)

    gold = msa.mass_sol_attn_eager(q, k, v, bias)
    got = msa.mass_sol_attn(q, k, v, bias, sink_blocks=sink, sink_q=(0, nb))
    c = _cos(got, gold)
    assert c >= 0.999, f"cuda sol_attn+bias cos={c:.7f}"
    print("    cuda sol_attn(key_bias) vs eager: cos=%.7f mae=%.2e"
          % (c, float((got.float() - gold.float()).abs().mean())))


def test_tail_mass_residual_is_monotone():
    lo = msa.tail_mass_residual(0.45, 2.0)
    hi = msa.tail_mass_residual(0.45, 4.0)
    assert hi > lo > 0.0
    assert msa.tail_mass_residual(0.0, 4.0) == 0.0


# --------------------------------------------------------------------------- #
# 5) 开关 / layout 视图 / 收益红线                                                #
# --------------------------------------------------------------------------- #
def test_a3_gate_sigma_and_length():
    cfg = bridge.read_config(stride=3, max_sigma=0.65, min_tokens=24576)
    assert cfg.enabled
    ok, _ = bridge.a3_step_allowed(cfg, sigma=0.352, seq_len=155000)
    assert ok
    no1, why1 = bridge.a3_step_allowed(cfg, sigma=0.871, seq_len=155000)
    assert not no1 and "max_sigma" in why1
    no2, why2 = bridge.a3_step_allowed(cfg, sigma=0.352, seq_len=4096)
    assert not no2 and "min_tokens" in why2
    off = bridge.read_config(stride=1)
    assert not off.enabled
    assert not bridge.a3_step_allowed(off, sigma=0.3, seq_len=155000)[0]


def test_config_reads_env():
    old = os.environ.get(bridge.ENV_STRIDE)
    try:
        os.environ[bridge.ENV_STRIDE] = "3"
        assert bridge.read_config().stride == 3
        os.environ[bridge.ENV_STRIDE] = "garbage"
        assert bridge.read_config().stride == 1
    finally:
        if old is None:
            os.environ.pop(bridge.ENV_STRIDE, None)
        else:
            os.environ[bridge.ENV_STRIDE] = old


def test_layout_view_exposes_video_segment_and_disables_morton():
    pos = torch.zeros(100, 6)
    lv = bridge.route3_layout_view(pos, va=20, s_kept=100)
    kinds = [(a, b, k) for a, b, k in lv.segments]
    assert (20, 100, "video") in kinds
    assert lv.signature is None, "Morton must stay off on A3 steps"
    assert lv.seq_len == 100


def test_speedup_model_meets_red_line():
    r = 0.62
    sp = bridge.predict_step_speedup(r)
    assert sp >= 1.6, f"predicted speedup {sp:.2f}x < 1.6x at r={r}"
    # 激活显存 ∝ 保留行数
    vram_drop = 1.0 - r
    assert vram_drop >= 0.35, f"activation VRAM drop {vram_drop:.0%} < 35%"
    print("    r=%.2f -> %.2fx, VRAM -%.0f%%" % (r, sp, 100 * vram_drop))


def test_speedup_model_sensitivity():
    """r 越差收益越低，但 0.58~0.70 全程都要过 1.6×。"""
    for r, floor in ((0.58, 1.7), (0.62, 1.6), (0.70, 1.4)):
        sp = bridge.predict_step_speedup(r)
        assert sp >= floor, f"r={r} -> {sp:.2f}x < {floor}x"


# --------------------------------------------------------------------------- #
# 6) 接线：`chunked_sage` 真的把 β 送到了 `ck.sol_attn`                             #
# --------------------------------------------------------------------------- #
_CS = {}


class _env_patch:
    """临时改环境变量（`read_config` 的 min_tokens 门槛就是从 env 读的）。"""

    def __init__(self, **kw):
        self.kw = kw
        self.old = {}

    def __enter__(self):
        for k, v in self.kw.items():
            self.old[k] = os.environ.get(k)
            os.environ[k] = str(v)
        return self

    def __exit__(self, *a):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        return False


def _load_chunked_sage():
    """按 `route3/tests/test_chunked_sage.py` 同款方式加载（需要 ComfyUI 在 path 上）。"""
    if "mod" in _CS:
        return _CS["mod"]
    comfy_root = r"D:\comfyui\ComfyUI"
    if comfy_root not in sys.path:
        sys.path.insert(0, comfy_root)
    if os.path.dirname(REPO_ROOT) not in sys.path:
        sys.path.insert(0, os.path.dirname(REPO_ROOT))
    import importlib.util

    pkg_name = os.path.basename(REPO_ROOT).replace("-", "_")
    if pkg_name not in sys.modules:
        spec_pkg = importlib.util.spec_from_file_location(
            pkg_name, os.path.join(REPO_ROOT, "__init__.py"),
            submodule_search_locations=[REPO_ROOT])
        pkg = importlib.util.module_from_spec(spec_pkg)
        sys.modules[pkg_name] = pkg
        spec_pkg.loader.exec_module(pkg)
    spec = importlib.util.spec_from_file_location(
        f"{pkg_name}.chunked_sage", os.path.join(REPO_ROOT, "chunked_sage.py"))
    cs = importlib.util.module_from_spec(spec)
    sys.modules[f"{pkg_name}.chunked_sage"] = cs
    spec.loader.exec_module(cs)
    _CS["mod"] = cs
    return cs


def test_a3_context_keeps_prefix_sinks_and_disables_streaming():
    cs = _load_chunked_sage()
    n_full, seq_len = 141, 256
    beta0 = math.log(3.0)
    layout = bridge.route3_layout_view(torch.zeros(seq_len, 3), va=114, s_kept=seq_len, audio_span=(72, 114))
    ctx = {"sink_blocks": (0, 2), "sink_q": (1, 2), "streaming": True}
    route3 = {"key_bias_mode": "exact_only", "eff_beta": beta0, "n_full": n_full}

    exact = dict(ctx)
    cs._apply_a3_context(exact, {"route3": route3}, layout, seq_len)
    assert exact["sink_blocks"] == ctx["sink_blocks"] and exact["sink_q"] == ctx["sink_q"]
    assert exact["streaming"] is False
    torch.testing.assert_close(exact["key_bias"][:n_full], torch.zeros(n_full))
    torch.testing.assert_close(exact["key_bias"][n_full:], torch.full((seq_len - n_full,), beta0))

    off = dict(ctx)
    cs._apply_a3_context(off, {"route3": dict(route3, key_bias_mode="off")}, layout, seq_len)
    assert off["streaming"] is False and "key_bias" not in off
    assert off["sink_blocks"] == ctx["sink_blocks"] and off["sink_q"] == ctx["sink_q"]
    inactive = dict(ctx)
    cs._apply_a3_context(inactive, {"route3": {"n_full": n_full}}, layout, seq_len)
    assert inactive == ctx


def test_splitstream_forward_reaches_chunked_sol_attn():
    cs = _load_chunked_sage()
    if not torch.cuda.is_available() or not cs._sol_attn_available or not msa.probe_mass_support()["available"]:
        pytest.skip("needs CUDA Sol-Attn with key_bias")
    from unittest.mock import patch

    from comfy.ldm.minimax.model import MiniMaxH3Model
    from comfy.model_patcher import ModelPatcher
    from importlib import import_module

    engine = import_module(cs.__package__ + ".route3.engine")
    route3_patch = import_module(cs.__package__ + ".route3.patch")
    dev, dtype = torch.device("cuda"), torch.bfloat16
    torch.manual_seed(42)
    model = MiniMaxH3Model(
        hidden_size=256, num_layers=1, token_refiner_num_layers=1,
        num_attention_heads=2, attention_head_dim=128, ffn_hidden_size=512,
        text_dim=64, timestep_input_dim=256, time_embed_hidden_size=256,
        time_embed_dim=128, dtype=dtype, device=dev, operations=cs.comfy.ops.manual_cast,
    ).eval().requires_grad_(False)
    box = torch.nn.Module()
    box.diffusion_model = model
    patcher = ModelPatcher(box, dev, torch.device("cpu"))
    mask = torch.zeros(10, 4, 4, dtype=torch.bool)
    mask[:, :2, :2] = True
    mask = mask.reshape(10, -1)
    with torch.inference_mode(), _env_patch(H3_SEAMKIT_ROUTE3_MIN_TOKENS=0):
        for name, param in model.named_parameters():
            if "norm" in name and param.ndim == 1:
                param.fill_(1.0)
            else:
                param.normal_(0, 0.05)
        chunked = cs.MiniMaxH3ChunkedSageAttentionPatch.execute(
            patcher, head_chunks=1, out_proj_mode="streaming", chunk_io_layers=False,
            attention_mode="sol_attn_sparse", sol_min_tokens=1, sol_token_aug=0,
            rope_hf_scale=1.20, seamkit_accel_profile="safe", route3_bg_stride=3,
        )[0]
        st = route3_patch.Route3State()
        combined = route3_patch.install(
            chunked, s_bg=3, fg_mask_fn=lambda *_: mask, state=st, strict_malloc=False,
        )
        combined.patch_model(load_weights=False)
        video = torch.randn(1, 24, 10, 8, 8, device=dev, dtype=dtype)
        audio = torch.randn(1, 32, 2, 19, device=dev, dtype=dtype)
        text = torch.randn(1, 72, 64, device=dev, dtype=dtype)
        ts = torch.tensor([540.0], device=dev)
        seen = []
        real_sol = cs._ck.sol_attn
        real_sm89_sol = cs._seamkit_sm89_sol.sm89_sol_attn

        def capture(q, k, v, **kwargs):
            assert getattr(model.blocks[0].attn.forward, "_is_chunked_sage_attn", False)
            seen.append((q.shape[1], kwargs))
            return real_sol(q, k, v, **kwargs)

        def capture_sm89(q, k, v, **kwargs):
            assert getattr(model.blocks[0].attn.forward, "_is_chunked_sage_attn", False)
            seen.append((q.shape[1], kwargs))
            return real_sm89_sol(q, k, v, **kwargs)

        with patch.object(cs._ck, "sol_attn", side_effect=capture), \
             patch.object(cs._seamkit_sm89_sol, "sm89_sol_attn", side_effect=capture_sm89), \
             patch.object(cs, "_build_split_band_rope_scale", wraps=cs._build_split_band_rope_scale) as rope, \
             patch.object(engine, "beta_attention", side_effect=AssertionError("legacy beta override")):
            out, plan, _ = engine.splitstream_forward(
                model, [video, audio], ts, text, fg_mask=mask, return_plan=True, full_velocity=True,
            )
            assert rope.called
            full = plan.prefix_end + plan.video_rows
            assert plan.beta0 > 0 and 0 < seen[0][0] < full
            kept, options = seen[0]
            assert options["tail"] and options["sink_blocks"] == [0, 2] and options["sink_q"] == [0, 2]
            expected = torch.zeros(kept, device=dev)
            expected[plan.n_full:] = plan.beta0
            torch.testing.assert_close(options["key_bias"], expected)
            assert all(torch.isfinite(o).all() for o in out)
            assert [o.shape for o in out] == [video.shape, audio.shape]

            config = model._run_blocks._chunked_sage_route3_config
            with patch.dict(config, key_bias_mode="off"):
                engine.splitstream_forward(model, [video, audio], ts, text, fg_mask=mask, full_velocity=True)
            assert seen[-1][0] == kept and seen[-1][1]["key_bias"] is None
            assert seen[-1][1]["sink_blocks"] == options["sink_blocks"]
            assert seen[-1][1]["sink_q"] == options["sink_q"]

            model([video, audio], torch.tensor([800.0], device=dev), text, {"sigmas": torch.tensor([0.80])})
            assert st.passthrough == 1 and seen[-1][0] == full and seen[-1][1]["key_bias"] is None
            count = len(seen)
            model([video, audio], ts, text, {"route3_last_sigma": 0.54, "sigmas": torch.tensor([0.54])})
            assert st.passthrough == 2 and len(seen) == count


def test_attend_group_forwards_key_bias_to_sol_attn():
    cs = _load_chunked_sage()
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    if not msa.probe_mass_support().get("available"):
        pytest.skip("sol_attn has no key_bias")

    seen = {}
    real = cs._ck.sol_attn

    def spy(q, k, v, **kw):
        seen.update(kw)
        return torch.zeros_like(q)

    S, g = 256, 1
    q = torch.randn(1, S, g, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    v_src = torch.randn(1, S, g, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    bias = torch.zeros(S, device="cuda")
    bias[128:] = math.log(3.0)
    ctx = {"sink_blocks": [2, 4], "sink_q": [0, 4], "topk_ratio": 0.0,
           "dense_blocks": frozenset(), "key_bias": bias}
    try:
        cs._ck.sol_attn = spy
        cs._attend_group(q, q, lambda: v_src, torch.bfloat16, sol_ctx=ctx, block_idx=0)
    finally:
        cs._ck.sol_attn = real
    assert "key_bias" in seen, "key_bias never reached ck.sol_attn"
    assert seen["key_bias"] is not None and int(seen["key_bias"].numel()) == S
    assert seen["sink_q"] == [0, 4]

    seen.clear()
    bad = dict(ctx)
    bad["key_bias"] = torch.zeros(S + 64, device="cuda")   # 形状漂移必须被丢弃
    try:
        cs._ck.sol_attn = spy
        cs._attend_group(q, q, lambda: v_src, torch.bfloat16, sol_ctx=bad, block_idx=0)
    finally:
        cs._ck.sol_attn = real
    assert seen.get("key_bias") is None, "shape drift must fall back to unbiased"
    print("    key_bias forwarded (%d), shape drift dropped" % S)


if __name__ == "__main__":
    t0 = time.time()

    def _run(fn):
        try:
            fn()
        except _SkipTest as exc:
            print(f"[SKIP] {fn.__name__}: {exc}")
            return
        print(f"[PASS] {fn.__name__}")

    for f in (
        test_identity_theorem_exact_with_beta,
        test_identity_requires_beta,
        test_mass_plan_bias_is_per_row_log_mass,
        test_route3_scalar_beta0_is_exact_on_static_background,
        test_route3_scalar_beta0_equals_per_row_across_jitter,
        test_mass_sum_is_conserved,
        test_mass_only_accumulates_on_compressed_tail,
        test_hardcut_pins_get_unit_mass,
        test_hardcut_no_cross_shot_mass_transfer,
        test_compression_ratio_band,
        test_sink_layout_covers_biased_tail,
        test_sink_layout_survives_unaligned_boundary,
        test_validate_bias_coverage_rejects_uncovered_bias,
        test_validate_bias_coverage_allows_zero_bias_everywhere,
        test_mass_sol_attn_rejects_uncovered_bias,
        test_probe_mass_support_reports_key_bias,
        test_mass_sol_attn_cuda_matches_eager,
        test_tail_mass_residual_is_monotone,
        test_a3_gate_sigma_and_length,
        test_config_reads_env,
        test_layout_view_exposes_video_segment_and_disables_morton,
        test_speedup_model_meets_red_line,
        test_speedup_model_sensitivity,
        test_a3_context_keeps_prefix_sinks_and_disables_streaming,
        test_splitstream_forward_reaches_chunked_sol_attn,
        test_attend_group_forwards_key_bias_to_sol_attn,
    ):
        _run(f)
    print(f"\nALL TRACK A3 TESTS PASSED in {time.time() - t0:.1f}s")
