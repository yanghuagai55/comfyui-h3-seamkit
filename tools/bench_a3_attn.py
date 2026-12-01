# -*- coding: utf-8 -*-
"""A3 注意力层实机对比：未压缩 ck.sol_attn vs 压缩后的 mass_sol_attn_triton。

复现 Gemini 在 4060 上的口径：T=65536, H=14, D=128, tau=1.35, tail=33.5%, r=0.616。
"""
import argparse
import math
import sys
import os

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import comfy_kitchen as ck  # noqa: E402

from seamkit_ext import mass_sol_attn_triton as mt  # noqa: E402


def cossim(a, b):
    import torch.nn.functional as F
    return float(F.cosine_similarity(a.flatten().float(), b.flatten().float(), dim=0))


def bench(fn, warmup=2, iters=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=65536)
    ap.add_argument("--heads", type=int, default=14)
    ap.add_argument("--tau", type=float, default=1.35)
    ap.add_argument("--r", type=float, default=0.616)
    ap.add_argument("--tail", type=float, default=0.335)
    ap.add_argument("--iters", type=int, default=5)
    args = ap.parse_args()

    dev = "cuda"
    T, H, D = args.T, args.heads, 128
    Tp = int(round(T * args.r))
    Tp = (Tp // 64) * 64
    n_tail = int(round(Tp * args.tail / 64)) * 64
    n_head = Tp - n_tail
    mass_val = (T - n_head) / max(1, n_tail)

    print(f"T={T} -> T'={Tp} (r={Tp/T:.3f})  head={n_head} tail={n_tail} "
          f"m={mass_val:.3f}  H={H} tau={args.tau}")

    torch.manual_seed(0)
    q = torch.randn(1, T, H, D, device=dev, dtype=torch.bfloat16)
    k = torch.randn(1, T, H, D, device=dev, dtype=torch.bfloat16)
    v = torch.randn(1, T, H, D, device=dev, dtype=torch.bfloat16)

    qc_ = q[:, :Tp].contiguous()
    kc_ = k[:, :Tp].contiguous()
    vc_ = v[:, :Tp].contiguous()
    mass = torch.zeros(Tp // 64, device=dev)
    mass[n_head // 64:] = math.log(mass_val)

    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated() / 2**20

    # 1) 未压缩基线
    t_base = bench(lambda: ck.sol_attn(q, k, v, tau=args.tau), iters=args.iters)
    peak_base = torch.cuda.max_memory_allocated() / 2**20

    # 2) 旧的致命路线：sink_q=(0,N) 全稠密
    nb = Tp // 64
    torch.cuda.reset_peak_memory_stats()
    try:
        t_sinkq = bench(lambda: ck.sol_attn(qc_, kc_, vc_, tau=args.tau,
                                            sink_blocks=(n_head // 64, nb),
                                            sink_q=(0, nb),
                                            key_bias=torch.cat([
                                                torch.zeros(n_head, device=dev),
                                                torch.full((n_tail,), math.log(mass_val), device=dev)]),
                                            ), iters=2)
    except Exception as exc:
        t_sinkq = float("nan")
        print("  sink_q variant failed:", repr(exc)[:120])
    peak_sinkq = torch.cuda.max_memory_allocated() / 2**20

    # 3) 只盖尾段 sink（仍无尾项 β）
    torch.cuda.reset_peak_memory_stats()
    t_sinkonly = bench(lambda: ck.sol_attn(qc_, kc_, vc_, tau=args.tau,
                                          sink_blocks=(n_head // 64, nb)),
                       iters=args.iters)
    peak_sink = torch.cuda.max_memory_allocated() / 2**20

    # 4) 新核：尾项原生吃 β
    torch.cuda.reset_peak_memory_stats()
    o_new = mt.mass_sol_attn_triton(qc_, kc_, vc_, blk_mass_log=mass, tau=args.tau)
    t_new = bench(lambda: mt.mass_sol_attn_triton(qc_, kc_, vc_, blk_mass_log=mass,
                                                  tau=args.tau), iters=args.iters)
    peak_new = torch.cuda.max_memory_allocated() / 2**20

    # 5) 同长度下不带 mass（对照组，证明 β 几乎不额外花钱）
    t_nomass = bench(lambda: mt.mass_sol_attn_triton(qc_, kc_, vc_, blk_mass_log=None,
                                                     tau=args.tau), iters=args.iters)

    print()
    print("  未压缩 65k  Sol-Attn 基线 : %7.2f ms   1.00x   峰值 %6.0f MiB" % (t_base, peak_base - base_mem))
    print("  A3 sink_q=(0,N) 全稠密   : %7.2f ms   %.2fx   峰值 %6.0f MiB" % (t_sinkq, t_base / t_sinkq, peak_sinkq - base_mem))
    print("  A3 仅盖尾段 sink         : %7.2f ms   %.2fx   峰值 %6.0f MiB" % (t_sinkonly, t_base / t_sinkonly, peak_sink - base_mem))
    print("  新核 mass_sol_attn_triton: %7.2f ms   %.2fx   峰值 %6.0f MiB   (无 β 对照 %.2f ms)"
          % (t_new, t_base / t_new, peak_new - base_mem, t_nomass))
    print()
    print("  实测提速 %.2fx（红线 1.6x），峰值显存降 %.0f%%（红线 35%%）"
          % (t_base / t_new, 100.0 * (1 - (peak_new - base_mem) / max(1.0, peak_base - base_mem))))


if __name__ == "__main__":
    main()
