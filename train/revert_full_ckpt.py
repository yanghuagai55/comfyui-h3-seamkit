# -*- coding: utf-8 -*-
"""热修：把选择性 checkpoint 还原为全 50 层 checkpoint（防 39f 激活峰值 OOM）。"""
from pathlib import Path

p = Path(__file__).resolve().parent / "train_h3_lora.py"
s = p.read_text(encoding="utf-8")
old = "            if use_ckpt and (i % 3 == 0 or (h.dim() >= 2 and h.shape[-2] > 18000)):"
new = "            if use_ckpt:"
if old in s:
    p.write_text(s.replace(old, new, 1), encoding="utf-8")
    print("[OK] train_h3_lora.py 已还原为全 50 层 checkpoint")
elif "            if use_ckpt:" in s:
    print("[SKIP] 已是全量 checkpoint")
else:
    print("[WARN] 锚点未命中，请人工检查")
