# -*- coding: utf-8 -*-
"""30 秒 ROCm SDPA 内核探针：判断 contiguous / default-scale 是否能命中 Flash。"""
import time

import torch
import torch.nn.functional as F

dev = "cuda"
S, H, D = 16384, 56, 128
x = torch.randn(S, H, D, device=dev, dtype=torch.bfloat16)


def bench(tag, fn):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(4):
        fn()
    torch.cuda.synchronize()
    ms = (time.time() - t0) / 4 * 1000
    print(f"{tag:26s}: {ms:7.1f} ms/call  (~{ms * 0.1:.1f}s / teacher_step)", flush=True)


q0 = x.transpose(0, 1).unsqueeze(0)
k0 = q0.clone()
v0 = q0.clone()
bench("1_cur_strided_customscale", lambda: F.scaled_dot_product_attention(q0, k0, v0, scale=(D ** -0.5) * 1.08))
q1 = (x.transpose(0, 1).unsqueeze(0) * 1.08).contiguous()
k1 = x.transpose(0, 1).unsqueeze(0).contiguous()
v1 = x.transpose(0, 1).unsqueeze(0).contiguous()
bench("2_contig_default_scale", lambda: F.scaled_dot_product_attention(q1, k1, v1))
bench("3_contig_custom_scale", lambda: F.scaled_dot_product_attention(k1, k1, v1, scale=(D ** -0.5) * 1.08))
m = torch.ones(1, 1, S, S, device=dev, dtype=torch.bool)
bench("4_masked_full_39f", lambda: F.scaled_dot_product_attention(k1, k1, v1, attn_mask=m, scale=(D ** -0.5) * 1.08))
bench("5_masked_qchunk2048", lambda: torch.cat([
    F.scaled_dot_product_attention(k1[:, :, i:i + 2048], k1, v1,
                                   attn_mask=m[:, :, i:i + 2048, :], scale=(D ** -0.5) * 1.08)
    for i in range(0, S, 2048)], dim=2))
print("[probe] done", flush=True)
