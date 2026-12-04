# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 comfyui-h3-seamkit contributors
"""Unit & numerical accuracy tests for SM89 SageAttention2++ & Block-Sparse FP8-PV (`sm89_sage_ops`).

Works with stdlib `unittest` (`python -m unittest -v tests/test_sm89_sage_ops.py`),
direct execution (`python tests/test_sm89_sage_ops.py`), and `pytest`.

Covers:
1. CUDA 13.2 DLL compilation (0 warnings, <200 KB) & `cuobjdump -res-usage` (<=168 regs, 0 stack spill).
2. Dense frontends (`sm89_dense_qk_smooth_quant`, `sm89_dense_v_fp8_notmp`) incl. zero-padding & all-zero rows.
3. Dense P5 (`sm89_dense_sage_attn_nhd`) vs FP32 SDPA across S=192..4123 (aligned & unaligned).
4. Block-Sparse Engine 2C (`p3` and `p5`) across:
   - `blk_cnt == 0`, odd/even block counts, partial tail block `T % 64 != 0`
   - `sol_route` tail handover (`oPart`, `mPart`, `lPart`) in both exact- & tail-dominated regimes
   - `token_aug` (`vRow_fp8`, `tok_idx`, `tok_cnt` = 0 / 17 / 64 / 95)
   - Raw `int` pointer invocation path (shared with `sm89_sol_ops.py`)
"""

from __future__ import annotations

import math
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from seamkit_ext import sm89_sage_ops as ops

_HAS_SM89 = torch.cuda.is_available() and (torch.cuda.get_device_capability() >= (8, 9))


def _cos_and_rell2(actual: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    a = actual.float().reshape(-1)
    r = ref.float().reshape(-1)
    cos = float(F.cosine_similarity(a.unsqueeze(0), r.unsqueeze(0)).item())
    denom = float(r.norm().item())
    rel_l2 = float((a - r).norm().item()) / max(denom, 1e-12)
    return cos, rel_l2


def _make_h3_qkv(
    seq_len: int,
    num_heads: int = 4,
    seed: int = 1234,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Synthetic H3-like Q/K/V with K DC channel bias & V 4x channel outliers."""
    g = torch.Generator(device=device).manual_seed(seed)
    q = torch.randn((1, seq_len, num_heads, 128), generator=g, device=device, dtype=torch.bfloat16)
    k_bias = torch.randn((1, 1, num_heads, 128), generator=g, device=device, dtype=torch.bfloat16) * 1.5
    k = torch.randn((1, seq_len, num_heads, 128), generator=g, device=device, dtype=torch.bfloat16) * 0.7 + k_bias
    v_ch = torch.ones((1, 1, num_heads, 128), device=device, dtype=torch.bfloat16)
    v_ch[:, :, :, :8] = 4.0
    v = torch.randn((1, seq_len, num_heads, 128), generator=g, device=device, dtype=torch.bfloat16) * v_ch
    return q, k, v


def _sdpa_fp32_ref(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    qf = q.float().permute(0, 2, 1, 3)
    kf = k.float().permute(0, 2, 1, 3)
    vf = v.float().permute(0, 2, 1, 3)
    of = F.scaled_dot_product_attention(qf, kf, vf)
    return of.permute(0, 2, 1, 3).contiguous()


def _build_vrow_fp8(v_nhd: torch.Tensor, v_scale: torch.Tensor, tp: int) -> torch.Tensor:
    """Build unpermuted row-major `vRow_fp8 [H, Tp, 128]` quantized with `v_scale [H, 128]`."""
    _, seq_len, num_heads, _ = v_nhd.shape
    v_hnd = v_nhd[0].permute(1, 0, 2).float()
    q_fp8 = (v_hnd / v_scale.unsqueeze(1)).to(torch.float8_e4m3fn)
    out = torch.zeros((num_heads, tp, 128), dtype=torch.float8_e4m3fn, device=v_nhd.device)
    out[:, :seq_len, :] = q_fp8
    return out


def _perm_v16_indices(n: int = 64, device: str = "cuda") -> torch.Tensor:
    idx = []
    for t in range(n):
        m = t & 15
        dst = (t & ~15) + ((m >> 3) * 2) + (((m >> 1) & 3) * 4) + (m & 1)
        idx.append(dst)
    return torch.tensor(idx, dtype=torch.long, device=device)


def _exact_sparse_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    blk_idx: torch.Tensor,
    blk_cnt: torch.Tensor,
    o_part: torch.Tensor | None = None,
    m_part: torch.Tensor | None = None,
    l_part: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    tok_idx: torch.Tensor | None = None,
    tok_cnt: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact FP32 reference for arbitrary block-sparse + sol_route tail + token_aug."""
    _, seq_len, num_heads, d = q.shape
    nq = (seq_len + 63) // 64
    scale = 1.0 / math.sqrt(d)
    log2e = math.log2(math.e)

    qf = q[0].float()
    kf = k[0].float()
    vf = v[0].float()
    out = torch.zeros((1, seq_len, num_heads, d), dtype=torch.float32, device=q.device)

    blk_idx_cpu = blk_idx.cpu().tolist()
    blk_cnt_cpu = blk_cnt.cpu().tolist()
    tok_idx_cpu = tok_idx.cpu().tolist() if tok_idx is not None else None
    tok_cnt_cpu = tok_cnt.cpu().tolist() if tok_cnt is not None else None

    for h in range(num_heads):
        kh = kf[:, h, :]
        vh = vf[:, h, :]
        vsc_h = v_scale[h].float() if v_scale is not None else None
        for qb in range(nq):
            q0 = qb * 64
            q1 = min(q0 + 64, seq_len)
            qh = qf[q0:q1, h, :]

            keys: list[int] = []
            nb = blk_cnt_cpu[h][qb]
            for j in range(nb):
                kb = blk_idx_cpu[h][qb][j]
                t0 = kb * 64
                t1 = min(t0 + 64, seq_len)
                keys.extend(range(t0, t1))
            if tok_idx_cpu is not None and tok_cnt_cpu is not None:
                g = qb >> 1
                nt = tok_cnt_cpu[h][g]
                keys.extend(tok_idx_cpu[h][g][:nt])

            has_tail = False
            mp = -1e35
            lp = 0.0
            if o_part is not None and m_part is not None and l_part is not None:
                mp = float(m_part[h, qb].item())
                lp = float(l_part[h, qb].item())
                has_tail = (mp > -1e30 and lp > 0.0)

            if not keys and not has_tail:
                out[0, q0:q1, h, :] = 0.0
                continue

            if keys:
                k_sel = torch.tensor(keys, dtype=torch.long, device=q.device)
                logits_log2 = (qh @ kh[k_sel].T) * (scale * log2e)
                v_sel = vh[k_sel]
            else:
                logits_log2 = None
                v_sel = None

            if not has_tail:
                m_row = logits_log2.amax(dim=-1, keepdim=True)
                w = torch.exp2(logits_log2 - m_row)
                out[0, q0:q1, h, :] = (w @ v_sel) / w.sum(dim=-1, keepdim=True)
            else:
                o_acc_tail = (o_part[h, qb].float() * vsc_h) / 255.0
                l_tail = lp / 255.0
                if logits_log2 is None:
                    out[0, q0:q1, h, :] = (o_acc_tail / l_tail).unsqueeze(0).expand(q1 - q0, d)
                else:
                    m_ex = logits_log2.amax(dim=-1, keepdim=True)
                    m_all = torch.maximum(m_ex, torch.full_like(m_ex, mp))
                    w_ex = torch.exp2(logits_log2 - m_all)
                    scale_tail = torch.exp2(mp - m_all)
                    num = (w_ex @ v_sel) + scale_tail * o_acc_tail.unsqueeze(0)
                    den = w_ex.sum(dim=-1, keepdim=True) + scale_tail * l_tail
                    out[0, q0:q1, h, :] = num / den
    return out


@unittest.skipUnless(_HAS_SM89, "Requires SM89+ CUDA GPU")
class TestSM89SageOps(unittest.TestCase):
    def test_01_dll_build_and_cuobjdump_zero_spill(self):
        lib = ops.load_sm89_sage_lib(force_rebuild=False)
        self.assertIsNotNone(lib, f"Failed to load sm89_sage DLL: {ops.last_build_info()['reason']}")
        self.assertTrue(ops.is_available())

        dll_path = Path(ops.loaded_lib_path())
        self.assertTrue(dll_path.is_file())
        dll_bytes = dll_path.stat().st_size
        self.assertLess(dll_bytes, 200 * 1024, f"DLL too large: {dll_bytes / 1024:.1f} KB (expected < 200 KB)")

        info = ops.last_build_info()
        self.assertNotIn("warning", info["stderr"].lower(), f"Compiler warnings:\n{info['stderr']}")

        nvcc = ops.find_nvcc()
        self.assertIsNotNone(nvcc)
        cuobjdump = Path(nvcc).parent / ("cuobjdump.exe" if os.name == "nt" else "cuobjdump")
        if cuobjdump.is_file():
            proc = subprocess.run(
                [str(cuobjdump), "-arch", "sm_89", "-res-usage", str(dll_path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=True,
            )
            matches = re.findall(r"Function\s+(\S+):\s+REG:(\d+)\s+STACK:(\d+)", proc.stdout)
            self.assertGreaterEqual(len(matches), 9, f"Expected >= 9 kernels, found {len(matches)}")
            for fn_name, reg_s, stack_s in matches:
                reg, stack = int(reg_s), int(stack_s)
                self.assertLessEqual(reg, 168, f"{fn_name} uses {reg} regs (> 168)")
                self.assertEqual(stack, 0, f"{fn_name} has {stack} bytes stack spill (expected 0)")

    def test_02_dense_qk_smooth_quant_exactness(self):
        num_heads = 4
        for seq_len in (192, 317, 1024, 4123):
            for smooth_k in (True, False):
                with self.subTest(seq_len=seq_len, smooth_k=smooth_k):
                    q, k, _ = _make_h3_qkv(seq_len, num_heads=num_heads, seed=100 + seq_len)
                    q[:, 0, :, :] = 0  # all-zero Q row clamp check

                    tp = ((seq_len + 127) // 128) * 128
                    qi, qs, ki, ks, km = ops.sm89_dense_qk_smooth_quant(q, k, smooth_k=smooth_k, tp=tp)
                    torch.cuda.synchronize()

                    self.assertEqual(qi.shape, (1, seq_len, num_heads, 128))
                    self.assertEqual(qs.shape, (1, seq_len, num_heads))
                    self.assertEqual(ki.shape, (num_heads, tp, 128))
                    self.assertEqual(ks.shape, (num_heads, (seq_len + 63) // 64, 4))
                    self.assertTrue(torch.isfinite(qs).all() and torch.isfinite(ks).all())

                    self.assertTrue((qs[:, 0, :] >= 1e-8 - 1e-12).all())
                    self.assertTrue((qi[:, 0, :, :] == 0).all())

                    q_deq = qi.float() * qs.unsqueeze(-1)
                    cos_q, rel_q = _cos_and_rell2(q_deq[:, 1:], q[:, 1:])
                    self.assertGreater(cos_q, 0.9999)
                    self.assertLess(rel_q, 0.01)

                    k_ref = k[0].float().permute(1, 0, 2)
                    if smooth_k:
                        self.assertIsNotNone(km)
                        km_ref = k_ref.mean(dim=1)
                        self.assertLess(float((km - km_ref).abs().max().item()), 5e-3)
                        k_sub_ref = k_ref - km.unsqueeze(1)
                    else:
                        self.assertIsNone(km)
                        k_sub_ref = k_ref

                    t_idx = torch.arange(seq_len, device="cuda")
                    k_sc_tok = ks[:, t_idx // 64, (t_idx & 7) >> 1]
                    k_deq = ki[:, :seq_len, :].float() * k_sc_tok.unsqueeze(-1)
                    cos_k, rel_k = _cos_and_rell2(k_deq, k_sub_ref)
                    self.assertGreater(cos_k, 0.9995)
                    self.assertLess(rel_k, 0.02)

                    if tp > seq_len:
                        self.assertTrue((ki[:, seq_len:, :] == 0).all())

    def test_03_dense_v_fp8_notmp_exactness(self):
        num_heads = 4
        perm = _perm_v16_indices(64, device="cuda")
        for seq_len in (192, 317, 1024, 4123):
            with self.subTest(seq_len=seq_len):
                _, _, v = _make_h3_qkv(seq_len, num_heads=num_heads, seed=200 + seq_len)
                v[:, :, 0, 0] = 0  # all-zero channel floor check

                tp = ((seq_len + 127) // 128) * 128
                v_fp8, v_scale = ops.sm89_dense_v_fp8_notmp(v, tp=tp, scale_max=2.25)
                torch.cuda.synchronize()

                self.assertEqual(v_fp8.shape, (num_heads, 128, tp))
                self.assertEqual(v_fp8.dtype, torch.float8_e4m3fn)
                self.assertEqual(v_scale.shape, (num_heads, 128))
                self.assertTrue(torch.isfinite(v_scale).all())

                v_ref = v[0].float().permute(1, 2, 0)
                v_scale_ref = v_ref.abs().amax(dim=-1).clamp(min=1e-8) / 2.25
                self.assertTrue(torch.allclose(v_scale, v_scale_ref, rtol=1e-4, atol=1e-6))
                self.assertTrue(math.isclose(float(v_scale[0, 0].item()), 1e-8 / 2.25, rel_tol=1e-4))

                v_f32 = v_fp8.float()
                v_unperm = torch.empty((num_heads, 128, tp), dtype=torch.float32, device="cuda")
                for b in range(tp // 64):
                    v_unperm[:, :, b * 64 : (b + 1) * 64] = v_f32[:, :, b * 64 + perm]

                v_deq = v_unperm[:, :, :seq_len] * v_scale.unsqueeze(-1)
                cos_v, rel_v = _cos_and_rell2(v_deq, v_ref)
                self.assertGreater(cos_v, 0.999)
                self.assertLess(rel_v, 0.04)
                if tp > seq_len:
                    self.assertTrue((v_unperm[:, :, seq_len:] == 0.0).all())

    def test_04_dense_sage_attn_nhd_accuracy(self):
        num_heads = 4
        try:
            import sageattention as _sa
        except Exception:
            _sa = None

        for seq_len in (192, 1024, 2048, 4096, 4123):
            with self.subTest(kind="h3_gauss", seq_len=seq_len):
                q, k, v = _make_h3_qkv(seq_len, num_heads=num_heads, seed=300 + seq_len)
                out = ops.sm89_dense_sage_attn_nhd(q, k, v)
                torch.cuda.synchronize()

                self.assertEqual(out.shape, q.shape)
                self.assertEqual(out.dtype, torch.bfloat16)
                self.assertTrue(torch.isfinite(out).all())

                ref = _sdpa_fp32_ref(q, k, v)
                cos, rel_l2 = _cos_and_rell2(out, ref)
                self.assertGreater(cos, 0.999, f"Dense P5 S={seq_len}: cos={cos:.6f}")
                self.assertLess(rel_l2, 0.045, f"Dense P5 S={seq_len}: rel_l2={rel_l2:.6f}")

                if _sa is not None and seq_len in (192, 1024):
                    o_stock = _sa.sageattn_qk_int8_pv_fp8_cuda(
                        q, k, v, tensor_layout="NHD", pv_accum_dtype="fp32+fp16", smooth_k=True
                    )
                    cos_s, rel_s = _cos_and_rell2(o_stock, ref)
                    self.assertLessEqual(
                        rel_l2, rel_s + 0.003,
                        f"Dense P5 S={seq_len} worse than stock Sage2++: {rel_l2:.5f} vs {rel_s:.5f}",
                    )
                    self.assertGreaterEqual(cos, cos_s - 0.0005)

        # Realistic peaky/structured DiT attention (low-rank clusters + non-zero V signal)
        with self.subTest(kind="peaky_dit", seq_len=1024):
            g = torch.Generator(device="cuda").manual_seed(333)
            base = torch.randn((1, 1024, num_heads, 128), generator=g, device="cuda", dtype=torch.bfloat16)
            q = base + 0.25 * torch.randn_like(base)
            k = base + 0.25 * torch.randn_like(base) + 1.5
            v = base * 0.5 + 1.0
            out = ops.sm89_dense_sage_attn_nhd(q, k, v)
            ref = _sdpa_fp32_ref(q, k, v)
            cos, rel_l2 = _cos_and_rell2(out, ref)
            self.assertGreater(cos, 0.9995, f"Peaky DiT Dense P5: cos={cos:.6f}")
            self.assertLess(rel_l2, 0.03, f"Peaky DiT Dense P5: rel_l2={rel_l2:.6f}")
            if _sa is not None:
                o_stock = _sa.sageattn_qk_int8_pv_fp8_cuda(
                    q, k, v, tensor_layout="NHD", pv_accum_dtype="fp32+fp16", smooth_k=True
                )
                _, rel_s = _cos_and_rell2(o_stock, ref)
                self.assertLessEqual(rel_l2, rel_s + 0.003)

    def test_05_dense_sage_attn_3d_callable_and_zero_q(self):
        seq_len, num_heads = 317, 4
        q, k, v = _make_h3_qkv(seq_len, num_heads=num_heads, seed=399)
        q[:, 5, :, :] = 0  # all-zero Q row -> exact uniform average over 317 valid V tokens

        called = {"v": 0}

        def _get_v():
            called["v"] += 1
            return v[0]

        out_3d = ops.sm89_dense_sage_attn_nhd(q[0], k[0], _get_v)
        torch.cuda.synchronize()
        self.assertEqual(called["v"], 1)
        self.assertEqual(out_3d.shape, (seq_len, num_heads, 128))
        self.assertTrue(torch.isfinite(out_3d).all())

        ref = _sdpa_fp32_ref(q, k, v)[0]
        cos, rel_l2 = _cos_and_rell2(out_3d, ref)
        self.assertGreater(cos, 0.999)
        self.assertLess(rel_l2, 0.045)

        cos_z, rel_z = _cos_and_rell2(out_3d[5], v[0].float().mean(dim=0))
        self.assertGreater(cos_z, 0.998)
        self.assertLess(rel_z, 0.06)

    def test_06_sparse_fp8_pv_blocks_only(self):
        num_heads = 4
        for seq_len in (192, 1024, 4123):
            nq = (seq_len + 63) // 64
            ntb = (seq_len + 63) // 64
            tp = ntb * 64  # Only 64-aligned; exercises non-128-multiple Tp on P5 too

            q, k, v = _make_h3_qkv(seq_len, num_heads=num_heads, seed=400 + seq_len)
            qi, qs, ki, ks, _ = ops.sm89_dense_qk_smooth_quant(q, k, smooth_k=True, tp=tp)
            v_fp8, v_scale = ops.sm89_dense_v_fp8_notmp(v, tp=tp, scale_max=2.25)

            blk_idx = torch.zeros((num_heads, nq, ntb), dtype=torch.uint16, device="cuda")
            blk_cnt = torch.zeros((num_heads, nq), dtype=torch.int32, device="cuda")
            rng = torch.Generator().manual_seed(42 + seq_len)
            pattern = [0, 1, 2, 3, min(7, ntb), min(14, ntb)]
            for h in range(num_heads):
                for qb in range(nq):
                    cnt = pattern[(h * 7 + qb) % len(pattern)]
                    blk_cnt[h, qb] = cnt
                    if cnt > 0:
                        perm = torch.randperm(ntb, generator=rng)[:cnt]
                        if (qb % 2 == 1) and ((ntb - 1) not in perm.tolist()):
                            perm[-1] = ntb - 1
                        blk_idx[h, qb, :cnt] = perm.to(torch.int32).to(torch.uint16).cuda()

            ref = _exact_sparse_ref(q, k, v, blk_idx, blk_cnt)
            for mode in ("p3", "p5"):
                with self.subTest(mode=mode, seq_len=seq_len):
                    out = torch.empty((1, seq_len, num_heads, 128), dtype=torch.bfloat16, device="cuda")
                    rc = ops.launch_sm89_sparse_fp8_pv(
                        qi, qs, ki, ks, v_fp8, v_scale,
                        blk_idx, blk_cnt,
                        None, None, None,
                        None, None, None,
                        out,
                        seq_len, tp, num_heads, nq, ntb, 0, 1.0 / math.sqrt(128.0),
                        mode=mode,
                    )
                    torch.cuda.synchronize()
                    self.assertEqual(rc, 0)
                    self.assertTrue(torch.isfinite(out).all())

                    for h in range(num_heads):
                        for qb in range(nq):
                            if int(blk_cnt[h, qb].item()) == 0:
                                q0, q1 = qb * 64, min((qb + 1) * 64, seq_len)
                                self.assertTrue((out[0, q0:q1, h, :] == 0).all())

                    cos, rel_l2 = _cos_and_rell2(out, ref)
                    self.assertGreater(cos, 0.999, f"Sparse {mode} S={seq_len}: cos={cos:.6f}")
                    self.assertLess(rel_l2, 0.045, f"Sparse {mode} S={seq_len}: rel_l2={rel_l2:.6f}")

    def test_07_sparse_fp8_pv_tail_handover(self):
        num_heads = 2
        scale = 1.0 / math.sqrt(128.0)
        log2e = math.log2(math.e)
        for seq_len in (192, 1024, 4123):
            nq = (seq_len + 63) // 64
            ntb = (seq_len + 63) // 64
            tp = ntb * 64

            q, k, v = _make_h3_qkv(seq_len, num_heads=num_heads, seed=500 + seq_len)
            # Both sol_route (mPart) and exact blocks MUST share the same K logit domain (k_eff = k - k_mean).
            qi, qs, ki, ks, km = ops.sm89_dense_qk_smooth_quant(q, k, smooth_k=True, tp=tp)
            v_fp8, v_scale = ops.sm89_dense_v_fp8_notmp(v, tp=tp, scale_max=2.25)

            k_eff = k.float() - km.unsqueeze(0).unsqueeze(0)  # [1, S, H, 128]
            blk_idx = torch.zeros((num_heads, nq, ntb), dtype=torch.uint16, device="cuda")
            blk_cnt = torch.zeros((num_heads, nq), dtype=torch.int32, device="cuda")
            o_part = torch.zeros((num_heads, nq, 128), dtype=torch.bfloat16, device="cuda")
            m_part = torch.full((num_heads, nq), -1e35, dtype=torch.float32, device="cuda")
            l_part = torch.zeros((num_heads, nq), dtype=torch.float32, device="cuda")

            qf, kf, vf = q[0].float(), k_eff[0].float(), v[0].float()
            for h in range(num_heads):
                vsc_h = v_scale[h].float()
                for qb in range(nq):
                    case = (h + qb) % 4
                    if case == 0:
                        ex = []
                    elif case == 1:
                        ex = [0, ntb - 1] if ntb >= 2 else [0]
                        if ntb >= 3:
                            ex.append(1)
                    elif case == 2:
                        ex = [0, 1] if ntb >= 2 else [0]
                    else:
                        ex = [0, 1, ntb - 1] if ntb >= 3 else [0]

                    blk_cnt[h, qb] = len(ex)
                    if ex:
                        blk_idx[h, qb, : len(ex)] = torch.tensor(ex, dtype=torch.int32, device="cuda").to(torch.uint16)
                    if case == 3:
                        continue

                    tail_blks = [b for b in range(ntb) if b not in ex] or [0]
                    q0, q1 = qb * 64, min((qb + 1) * 64, seq_len)
                    q_mean = qf[q0:q1, h, :].mean(dim=0)
                    scores, v_means, counts = [], [], []
                    for kb in tail_blks[:8]:
                        t0, t1 = kb * 64, min((kb + 1) * 64, seq_len)
                        k_mean_blk = kf[t0:t1, h, :].mean(dim=0)
                        s_log2 = float(torch.dot(q_mean, k_mean_blk).item()) * (scale * log2e)
                        if case == 2:
                            s_log2 += 8.0  # Tail-dominated regime (mPart > exact max)
                        scores.append(s_log2)
                        v_means.append(vf[t0:t1, h, :].mean(dim=0))
                        counts.append(float(t1 - t0))

                    mp = max(scores)
                    l_r = 0.0
                    o_acc = torch.zeros(128, dtype=torch.float32, device="cuda")
                    for s_b, vm, c in zip(scores, v_means, counts):
                        w = c * (2.0 ** (s_b - mp))
                        l_r += w
                        o_acc += w * vm
                    m_part[h, qb] = mp
                    l_part[h, qb] = l_r * 255.0
                    o_part[h, qb] = ((o_acc * 255.0) / vsc_h).to(torch.bfloat16)

            ref = _exact_sparse_ref(
                q, k_eff, v, blk_idx, blk_cnt,
                o_part=o_part, m_part=m_part, l_part=l_part, v_scale=v_scale,
            )
            for mode in ("p3", "p5"):
                with self.subTest(mode=mode, seq_len=seq_len):
                    out = torch.empty((1, seq_len, num_heads, 128), dtype=torch.bfloat16, device="cuda")
                    rc = ops.launch_sm89_sparse_fp8_pv(
                        qi, qs, ki, ks, v_fp8, v_scale,
                        blk_idx, blk_cnt,
                        o_part, m_part, l_part,
                        None, None, None,
                        out,
                        seq_len, tp, num_heads, nq, ntb, 0, scale,
                        mode=mode,
                    )
                    torch.cuda.synchronize()
                    self.assertEqual(rc, 0)
                    self.assertTrue(torch.isfinite(out).all())

                    cos, rel_l2 = _cos_and_rell2(out, ref)
                    self.assertGreater(cos, 0.999, f"Sparse+Tail {mode} S={seq_len}: cos={cos:.6f}")
                    self.assertLess(rel_l2, 0.045, f"Sparse+Tail {mode} S={seq_len}: rel_l2={rel_l2:.6f}")

    def test_08_sparse_fp8_pv_token_aug(self):
        num_heads = 2
        scale = 1.0 / math.sqrt(128.0)
        for seq_len, n_tok in ((192, 64), (1024, 128), (4123, 128)):
            nq = (seq_len + 63) // 64
            ntb = (seq_len + 63) // 64
            ng = (nq + 1) // 2
            tp = ntb * 64

            q, k, v = _make_h3_qkv(seq_len, num_heads=num_heads, seed=600 + seq_len)
            qi, qs, ki, ks, _ = ops.sm89_dense_qk_smooth_quant(q, k, smooth_k=True, tp=tp)
            v_fp8, v_scale = ops.sm89_dense_v_fp8_notmp(v, tp=tp, scale_max=2.25)
            vrow_fp8 = _build_vrow_fp8(v, v_scale, tp)

            blk_idx = torch.zeros((num_heads, nq, ntb), dtype=torch.uint16, device="cuda")
            blk_cnt = torch.zeros((num_heads, nq), dtype=torch.int32, device="cuda")
            tok_idx = torch.zeros((num_heads, ng, n_tok), dtype=torch.uint32, device="cuda")
            tok_cnt = torch.zeros((num_heads, ng), dtype=torch.int32, device="cuda")

            rng = torch.Generator().manual_seed(77 + seq_len)
            tok_counts = [0, 17, 64, min(95, n_tok)]
            for h in range(num_heads):
                for qb in range(nq):
                    nb = min([0, 1, 2, 3][(h + qb) % 4], ntb)
                    blk_cnt[h, qb] = nb
                    if nb > 0:
                        blk_idx[h, qb, :nb] = torch.arange(nb, dtype=torch.int32, device="cuda").to(torch.uint16)
                for g in range(ng):
                    tc = min(tok_counts[(h + g) % len(tok_counts)], seq_len, n_tok)
                    tok_cnt[h, g] = tc
                    if tc > 0:
                        chosen = torch.randperm(seq_len, generator=rng)[:tc].to(torch.int64).to(torch.uint32).cuda()
                        tok_idx[h, g, :tc] = chosen

            ref = _exact_sparse_ref(q, k, v, blk_idx, blk_cnt, tok_idx=tok_idx, tok_cnt=tok_cnt)
            for mode in ("p3", "p5"):
                with self.subTest(mode=mode, seq_len=seq_len, n_tok=n_tok):
                    out = torch.empty((1, seq_len, num_heads, 128), dtype=torch.bfloat16, device="cuda")
                    rc = ops.launch_sm89_sparse_fp8_pv(
                        qi, qs, ki, ks, v_fp8, v_scale,
                        blk_idx, blk_cnt,
                        None, None, None,
                        vrow_fp8, tok_idx, tok_cnt,
                        out,
                        seq_len, tp, num_heads, nq, ntb, n_tok, scale,
                        mode=mode,
                    )
                    torch.cuda.synchronize()
                    self.assertEqual(rc, 0)
                    self.assertTrue(torch.isfinite(out).all())

                    cos, rel_l2 = _cos_and_rell2(out, ref)
                    self.assertGreater(cos, 0.999, f"Sparse+TokAug {mode} S={seq_len}: cos={cos:.6f}")
                    self.assertLess(rel_l2, 0.045, f"Sparse+TokAug {mode} S={seq_len}: rel_l2={rel_l2:.6f}")

        # Combined 3-way test: blocks + sol_route tail handover + token_aug all active simultaneously
        seq_len, n_tok = 317, 64
        nq = (seq_len + 63) // 64
        ntb = (seq_len + 63) // 64
        ng = (nq + 1) // 2
        tp = ntb * 64
        log2e = math.log2(math.e)

        q, k, v = _make_h3_qkv(seq_len, num_heads=num_heads, seed=777)
        qi, qs, ki, ks, km = ops.sm89_dense_qk_smooth_quant(q, k, smooth_k=True, tp=tp)
        v_fp8, v_scale = ops.sm89_dense_v_fp8_notmp(v, tp=tp, scale_max=2.25)
        vrow_fp8 = _build_vrow_fp8(v, v_scale, tp)
        k_eff = k.float() - km.unsqueeze(0).unsqueeze(0)

        blk_idx = torch.zeros((num_heads, nq, ntb), dtype=torch.uint16, device="cuda")
        blk_cnt = torch.full((num_heads, nq), 2, dtype=torch.int32, device="cuda")
        blk_idx[:, :, 0] = 0
        blk_idx[:, :, 1] = ntb - 1
        blk_cnt[0, 0] = 0  # Test blk_cnt=0 + tail + tok_aug simultaneously!

        tok_idx = torch.zeros((num_heads, ng, n_tok), dtype=torch.uint32, device="cuda")
        tok_cnt = torch.full((num_heads, ng), 19, dtype=torch.int32, device="cuda")
        for h in range(num_heads):
            for g in range(ng):
                tok_idx[h, g, :19] = torch.arange(64, 83, dtype=torch.int64, device="cuda").to(torch.uint32)

        o_part = torch.zeros((num_heads, nq, 128), dtype=torch.bfloat16, device="cuda")
        m_part = torch.full((num_heads, nq), -1e35, dtype=torch.float32, device="cuda")
        l_part = torch.zeros((num_heads, nq), dtype=torch.float32, device="cuda")
        qf, kf, vf = q[0].float(), k_eff[0].float(), v[0].float()
        for h in range(num_heads):
            vsc_h = v_scale[h].float()
            for qb in range(nq):
                q0, q1 = qb * 64, min((qb + 1) * 64, seq_len)
                q_mean = qf[q0:q1, h, :].mean(dim=0)
                k_mean_blk = kf[128:192, h, :].mean(dim=0)
                v_mean_blk = vf[128:192, h, :].mean(dim=0)
                mp = float(torch.dot(q_mean, k_mean_blk).item()) * (scale * log2e)
                m_part[h, qb] = mp
                l_part[h, qb] = 64.0 * 255.0
                o_part[h, qb] = ((64.0 * v_mean_blk * 255.0) / vsc_h).to(torch.bfloat16)

        ref3 = _exact_sparse_ref(
            q, k_eff, v, blk_idx, blk_cnt,
            o_part=o_part, m_part=m_part, l_part=l_part, v_scale=v_scale,
            tok_idx=tok_idx, tok_cnt=tok_cnt,
        )
        for mode in ("p3", "p5"):
            with self.subTest(mode=mode, kind="3way_combined"):
                out = torch.empty((1, seq_len, num_heads, 128), dtype=torch.bfloat16, device="cuda")
                rc = ops.launch_sm89_sparse_fp8_pv(
                    qi, qs, ki, ks, v_fp8, v_scale,
                    blk_idx, blk_cnt,
                    o_part, m_part, l_part,
                    vrow_fp8, tok_idx, tok_cnt,
                    out,
                    seq_len, tp, num_heads, nq, ntb, n_tok, scale,
                    mode=mode,
                )
                torch.cuda.synchronize()
                self.assertEqual(rc, 0)
                self.assertTrue(torch.isfinite(out).all())
                cos, rel_l2 = _cos_and_rell2(out, ref3)
                self.assertGreater(cos, 0.999, f"3way {mode}: cos={cos:.6f}")
                self.assertLess(rel_l2, 0.045, f"3way {mode}: rel_l2={rel_l2:.6f}")

    def test_09_sparse_raw_int_ptr_interface_and_p3_p5_agreement(self):
        seq_len, num_heads = 515, 2
        nq = (seq_len + 63) // 64
        ntb = (seq_len + 63) // 64
        tp = ntb * 64
        scale = 1.0 / math.sqrt(128.0)

        q, k, v = _make_h3_qkv(seq_len, num_heads=num_heads, seed=909)
        qi, qs, ki, ks, _ = ops.sm89_dense_qk_smooth_quant(q, k, smooth_k=True, tp=tp)
        v_fp8, v_scale = ops.sm89_dense_v_fp8_notmp(v, tp=tp, scale_max=2.25)

        blk_idx = torch.zeros((num_heads, nq, ntb), dtype=torch.uint16, device="cuda")
        blk_cnt = torch.full((num_heads, nq), 5, dtype=torch.int32, device="cuda")
        for h in range(num_heads):
            for qb in range(nq):
                blk_idx[h, qb, :5] = torch.tensor([0, 2, 4, 6, ntb - 1], dtype=torch.int32, device="cuda").to(torch.uint16)

        out_tensor = torch.empty((1, seq_len, num_heads, 128), dtype=torch.bfloat16, device="cuda")
        out_raw = torch.empty_like(out_tensor)
        out_p3 = torch.empty_like(out_tensor)
        stream_ptr = int(torch.cuda.current_stream().cuda_stream)

        self.assertEqual(
            ops.launch_sm89_sparse_fp8_pv(
                qi, qs, ki, ks, v_fp8, v_scale, blk_idx, blk_cnt,
                None, None, None, None, None, None, out_tensor,
                seq_len, tp, num_heads, nq, ntb, 0, scale, mode="p5", stream_ptr=stream_ptr,
            ),
            0,
        )
        self.assertEqual(
            ops.launch_sm89_sparse_fp8_pv(
                qi.data_ptr(), qs.data_ptr(), ki.data_ptr(), ks.data_ptr(),
                v_fp8.data_ptr(), v_scale.data_ptr(), blk_idx.data_ptr(), blk_cnt.data_ptr(),
                0, 0, 0, 0, 0, 0, out_raw.data_ptr(),
                seq_len, tp, num_heads, nq, ntb, 0, scale, mode="p5", stream_ptr=stream_ptr,
            ),
            0,
        )
        self.assertEqual(
            ops.launch_sm89_sparse_fp8_pv(
                qi.data_ptr(), qs.data_ptr(), ki.data_ptr(), ks.data_ptr(),
                v_fp8.data_ptr(), v_scale.data_ptr(), blk_idx.data_ptr(), blk_cnt.data_ptr(),
                0, 0, 0, 0, 0, 0, out_p3.data_ptr(),
                seq_len, tp, num_heads, nq, ntb, 0, scale, mode="p3", stream_ptr=stream_ptr,
            ),
            0,
        )
        torch.cuda.synchronize()

        self.assertTrue(torch.equal(out_tensor, out_raw), "Raw int ptr call must match Tensor call bit-for-bit")
        cos_35, rel_35 = _cos_and_rell2(out_p3, out_tensor)
        self.assertGreater(cos_35, 0.9995)
        self.assertLess(rel_35, 0.02)

    @unittest.skip("Opt-in throughput benchmark skipped by default (battery-saver safe)")
    def test_10_opt_in_perf_smoke(self):
        seq_len, num_heads = 4096, 8
        q, k, v = _make_h3_qkv(seq_len, num_heads=num_heads, seed=7)
        out = ops.sm89_dense_sage_attn_nhd(q, k, v)
        torch.cuda.synchronize()
        self.assertTrue(torch.isfinite(out).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
