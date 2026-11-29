# -*- coding: utf-8 -*-
"""ROCm 无损加速补丁（Gemini 方案，数值等价）：
1) dense_rope_patch.py：q/k/v 转 contiguous、scale 用默认值（等价于 scale_base*temp），促使命中 Flash。
2) train_h3_lora.py：sdpa_mask 分支 Q 分块 2048（等价 attention，防 39f/73f 爆显存、改善缓存局部性）。
3) train_h3_lora.py：192G 显存下减少 checkpoint 重算（22f/39f 只重算 1/3 层；长序列仍全量重算）。
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def patch_dense_rope() -> None:
    p = ROOT / "dense_rope_patch.py"
    s = p.read_text(encoding="utf-8")
    old = """        q = q.transpose(0, 1).unsqueeze(0)
        k = k.transpose(0, 1).unsqueeze(0)
        v = v.transpose(0, 1).unsqueeze(0)
        temp = float(transformer_options.get("_dense_rope_attn_temp", 1.0))
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False,
                                             scale=scale_base * temp)"""
    new = """        temp = float(transformer_options.get("_dense_rope_attn_temp", 1.0))
        q = (q.transpose(0, 1).unsqueeze(0) * temp).to(q.dtype).contiguous()
        k = k.transpose(0, 1).unsqueeze(0).contiguous()
        v = v.transpose(0, 1).unsqueeze(0).contiguous()
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)"""
    if old in s:
        p.write_text(s.replace(old, new, 1), encoding="utf-8")
        print("[OK] dense_rope_patch.py contiguous + default scale")
    else:
        print("[SKIP] dense_rope_patch.py 锚点未命中（可能已打补丁）")


def patch_train() -> None:
    p = ROOT / "train_h3_lora.py"
    s = p.read_text(encoding="utf-8")
    old2 = """        elif sdpa_mask is not None:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=sdpa_mask, dropout_p=0.0, is_causal=False, scale=scale
            )"""
    new2 = """        elif sdpa_mask is not None:
            q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
            qc = 2048
            out = torch.cat([
                F.scaled_dot_product_attention(
                    q[:, :, i:i + qc], k, v, attn_mask=sdpa_mask[:, :, i:i + qc, :],
                    dropout_p=0.0, is_causal=False, scale=scale,
                )
                for i in range(0, q.shape[2], qc)
            ], dim=2)"""
    if old2 in s:
        s = s.replace(old2, new2, 1)
        print("[OK] train_h3_lora.py sdpa_mask Q_CHUNK=2048")
    else:
        print("[SKIP] train_h3_lora.py sdpa_mask 锚点未命中")

    # 安全版自适应 checkpoint：序列长度 >18000 仍全量重算，短序列只重算 1/3 层
    old3 = "            if use_ckpt:"
    new3 = ("            if use_ckpt and (i % 3 == 0 or "
            "(h.dim() >= 2 and h.shape[-2] > 18000)):")
    if old3 in s:
        s = s.replace(old3, new3, 1)
        print("[OK] train_h3_lora.py selective checkpoint (22f/39f 1/3, 长序列全量)")
    else:
        print("[SKIP] train_h3_lora.py checkpoint 锚点未命中")
    p.write_text(s, encoding="utf-8")


if __name__ == "__main__":
    patch_dense_rope()
    patch_train()
