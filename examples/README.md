# 示例工作流总览（v3.35 · 2 双采 + 2 单采精简版）

本目录精简保留 **4 套经 RTX 4060 Laptop 8GB / 32GB RAM 实机验证的主力工作流**（2 套双采 + 2 套单采），全部对齐 35 槽位 `MiniMaxH3ChunkedSageAttentionPatch`（SM89 双引擎 FP8-PV + `q_outlier_guard` 峰度护栏 + `2d_frame` Morton + `dna_ref_auto` 参考源 KV 缓存 + `Sol-VAE SafeAVDecode`）。

---

## 一、双采主力工作流（2 套 · 7合1 通用单卡 `H3_T8_Universal_208L_s275.safetensors`）

| 文件 | 画布与输出 | 核心底模与 LoRA | 推荐用途 |
|---|---|---|---|
| **[`workflow_singlewin_universal7in1_1080p.json`](workflow_singlewin_universal7in1_1080p.json)** | **`1920×1088`**（纯原生） | `DaSiWa v5xs INT8` + **`H3_T8_Universal_208L_s275.safetensors @ 1.0`** | **★ 双采原生 1080p 主力**：唯一 1 张 7合1 通用单卡（200 层 DiT `r=64` + 8 层 `token_refiner r=32`, `0 adaln`），文戏/武戏/多图全通吃，全程命中 `bf16_lora=200/200` 旋转域旁路；冗余旧卡默认 `mode=4` 旁路防叠卡 |
| **[`workflow_singlewin_universal7in1_13mp_vsr3k.json`](workflow_singlewin_universal7in1_13mp_vsr3k.json)** | `1.33 MP` → **`3136×1728` (真 3K)** | `DaSiWa v5xs INT8` + **`H3_T8_Universal_208L_s275.safetensors @ 1.0`** | **★ 双采真 3K 极速主力**：7合1 单卡 + 流式一步 `RelayVSR x2 (detail=0.30)` 直出 MP4（额外内存 `< 0.2 GiB`，32GB 零 OOM） |

---

## 二、单采主力工作流（2 套 · 6 步极速 3K + 12 步 CONST-2M 原生 1080p）

| 文件 | 画布与输出 | 核心底模与采样 | 推荐用途 |
|---|---|---|---|
| **[`workflow_pika_6step_ref2va_13mp_vsr3k_8gb.json`](workflow_pika_6step_ref2va_13mp_vsr3k_8gb.json)** | `1.33 MP` → **`3072×1728` (真 3K)** | `DaSiWa v5xs INT8`（或官方 Ref2VA）+ **`pika_h3_flex_ref2va_v1_bf16.safetensors`** · 6 步 `lcm` | **★ 单采 6 步极速主力**：`singlepass_6_pika_safe` + `dna_ref_auto` + `RelayVSR x2 (detail=0.30)`；4060 实测 5s 真 3K 端到端 **`7m 21s`**（DiT `5m 01s`），切 `2.07 MP` 可直跑 15s 原生 1080p (`S=224k`) 零 OOM。搭配 DaSiWa 强度用 `0.65`，换官方非蒸馏底模调至 `1.0` |
| **[`workflow_sulphur3_singlepass_1080p_8gb.json`](workflow_sulphur3_singlepass_1080p_8gb.json)** | **`1920×1088`**（可改 `1.33 MP`） | `Sulphur-3_ref2va_w6a8.safetensors` · 12 步 `CONST-2M` ODE | **★ 单采零缓存稳健版**：真 `CONST-2M` 二阶多步 ODE + `beta` 12 步 + `singlepass_12_const_safe` + `q_outlier_guard` + `dna_ref_auto`，零 TeaCache 架构原生提速 |

---

## 三、通用上手要点
1. **7合1 单卡说明**：`H3_T8_Universal_208L_s275.safetensors` 放入 `ComfyUI/models/loras/`，双采工作流 `#14` 强度固定 **`1.0`**，其余旧卡（`#15/#19/#48`）保持 `mode=4` 旁路避免重复叠卡；控制台应看到两次 `bf16_lora=200/200`。
2. **10s / 15s 自动显存分块**：所有工作流默认 `head_chunks = 0`（WDDM `5.20 GiB` 自动均匀分块，15s 1080p 自动选 `hc=14, tc=2048` 零 spill）+ `MiniMaxH3SafeAVDecode([420000, 40, 3])` 自动多段交叉融合解码。
3. **DnA Source-KV (`dna_ref_auto`)**：默认 0 显存占用；单参考图（参考占比 `<12%`）自动透明跳过，多图参考或 `<Video 1>` 动捕参考（`≥12%`）自动跳过参考行提速；若单图也想强制启用，可将 `step_cache_mode` 切为 `dna_ref`。
