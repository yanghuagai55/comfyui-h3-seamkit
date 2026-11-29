# -*- coding: utf-8 -*-
"""ROCm 安全加速补丁（基于 30s 探针实测筛选）：
1) dense_rope_patch.py：q/k/v contiguous + 默认 scale —— 探针 119.5ms -> 100ms，小幅提速。
2) train_h3_lora.py：192G 显存下减少 checkpoint 重算（短序列只重算 1/3 层）。
注意：探针显示 Q_CHUNK=2048 会从 225ms 恶化到 554ms，已明确放弃，勿再加。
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
        print("[SKIP] dense_rope_patch.py 锚点未命中（可能已打过）")


def patch_train_checkpoint() -> None:
    p = ROOT / "train_h3_lora.py"
    s = p.read_text(encoding="utf-8")
    old = "            if use_ckpt:"
    new = ("            if use_ckpt and (i % 3 == 0 or "
           "(h.dim() >= 2 and h.shape[-2] > 18000)):")
    if old in s:
        s = s.replace(old, new, 1)
        p.write_text(s, encoding="utf-8")
        print("[OK] train_h3_lora.py selective checkpoint（短序列 1/3 层重算）")
    else:
        print("[SKIP] train_h3_lora.py checkpoint 锚点未命中（可能已打过）")


if __name__ == "__main__":
    patch_dense_rope()
    patch_train_checkpoint()
