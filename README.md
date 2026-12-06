# comfyui-h3-seamkit (v3.35)

## **4060笔记本也要玩转MiniMax H3！**

面向 **8GB 消费级显卡（RTX 4060 Laptop 8GB / 32GB RAM 实机验证）** 的 MiniMax H3 / DaSiWa / Sulphur-3 低显存加速、SM89 双引擎注意力内核与高锐度推理套件：单卡稳跑 **Pika 6 步 Ref2VA + DnA 5s 真 3K（端到端 `7m 21s`，DiT `5m 01s`）**、**原生 `1920×1088` 15 秒极限压测（`S=224,095` tokens，SM `98.6%`、`103.4W` 满血、0 OOM / 0 WDDM spill）**、**DaSiWa 7合1 单卡双采原生 1080p / 真 3K** 及 **Sulphur-3 12 步 CONST-2M 零缓存单采原生 1080p**；同一套 `head_chunks=0` 显存求解器覆盖 6–24GB，大显存卡（A100 / H100 / 4090 / 5090）自动走 `exact` 逐位一致路径。

> **零侵入设计**：全部推理内核、流式解码、零 Commit 内存 `SafeCorrector` 与自蒸馏训练均在本仓库内完成，**不修改 `ComfyUI`、`comfy_kitchen`、`ComfyUI-KJNodes`、`comfyui-minimax-h3-audio-T8` 任何源码**。许可协议：**GPL-3.0-or-later**（运行时依赖上游 [comfyui-minimax-h3-audio-T8](https://github.com/T8mars/comfyui-minimax-h3-audio-T8)）。

---

### v3.35 核心亮点

1. **SM89 独立双引擎注意力 DLL（零 CUTLASS / 零 Triton / 0 stack spill）**：[`csrc/seamkit_sm89_sage.cu`](csrc/seamkit_sm89_sage.cu) + [`csrc/seamkit_sm89_sol.cu`](csrc/seamkit_sm89_sol.cu)（全 28 核 `REG<=168 / 0 spill`, ~180 KB DLL）同时提供 `fp8_pv`（P5 稠密 + 块稀疏 `90.5–95.6 TOPS` + 零 `v_tp` 峰值）与 `native_int8`（纯 INT8 3-CTA 流水线），并内置 **零显存块内 Query 峰度小主体自适应护栏 (`q_outlier_guard`)**，将 6% 远景小脸相对误差从 `42.6%` 压至 `0.18%–0.32%`。
2. **DnA Source-KV 参考源跨步缓存（`arXiv:2612.06310` · 0 显存 · 0 新增槽位）**：[`seamkit_ext/dna_ref_cache.py`](seamkit_ext/dna_ref_cache.py) 复用 `step_cache_mode="dna_ref_auto" | "dna_ref"`，保持随 $\sigma$ 变化的 `text` 前缀 100% 全活（零提示词漂移），仅将固定时间步参考源 `(K_raw, V_raw)` 按对称 INT8 缓存在主机侧（内存紧时自动 NVMe `mmap` 落盘，0 VRAM），HIT 步配合 `h3_sm89_sol_mask_q_prefix` 零 MMA 跳过参考 Q-blocks（全 7 条 `DiTBlock` 路径 `cos=1.000000`，RTX 4060 全宽 Block 实测参考占比 `20%–45%` 提速 **`1.16×–1.41×`**）。
3. **Pika H3 Flex 6 步 Ref2VA + `singlepass_6_pika_safe` & 真 `CONST-2M` ODE 采样器**：
   - 新增 **`singlepass_6_pika_safe`** 对齐官方 6 步 LCM 契约（Step 0 全稠密 + 边界层稠密 + `q_outlier_guard`）；
   - 新增 **`MiniMaxH3Const2MSampler`**（在真 `CONST` half-log-SNR 空间推进二阶多步确定性 ODE，严格 1 NFE/步，原生兼容 `ModelSamplingAV` 音画 `NestedTensor`）搭配 `singlepass_12_const_safe` 实现零 TeaCache 12 步原生高质量单采。
4. **7合1 通用单卡双采工作流适配（`H3_T8_Universal_208L_s275.safetensors`）**：一卡整合 200 层 DiT (`r=64`, `0 adaln`) + 8 层 `token_refiner` (`r=32`)，全程命中 `bf16_lora=200/200` 旋转域旁路零反量化，彻底替代旧版多 LoRA 复杂叠卡。
5. **SM89 融合 ConvRot DLL + WDDM 8GB/32GB 防溢出护栏 + 流式真 3K VSR**：[`csrc/fused_convrot_cuda.cu`](csrc/fused_convrot_cuda.cu)（`201–325 GB/s`）、对齐上游 PR #117 的 `2d_frame` 默认 Morton 曲线、WDDM `5.20 GiB` 自动均匀分块（15s 1080p 自动选 `hc=14, tc=2048` 零 spill）、`Sol-H3-VAE` 安全分段解码与 `MiniMaxH3StreamingVSRSave`（`detail=0.30` 甜蜜点，额外内存 `< 0.2 GiB`）。

---

### RTX 4060 Laptop 8GB / 32GB RAM 实机验证成绩单

| 实机验证场景（RTX 4060 Laptop 8GB · 零 OOM / 零 WDDM spill） | DiT 耗时 | 端到端 E2E | 峰值显存 / 功耗 / SM% | 说明 |
|---|---:|---:|---|---|
| **Pika 6 步 + DnA · 5s `1.33MP → 3K`** (`DaSiWa v5xs + pika_ref2va @ 0.65`) | **`5m 01s`** | **`7m 21s`** | `7021 MB` / `101.4W` / `90.5%` | 6 步单采 + `RelayVSR x2 (detail=0.30)` 真 `3072×1728`，1× CAPTURE + 5× HIT |
| **原生 1080p 15s 极限压测** (`1920×1088, 362f, S=224,095`) | **`55m 11s`** | **`64m 46s`** | `7919 MB` / **`104.6W` / `98.6%`** | `hc=auto→14, tc=2048` 全程满血贴墙 + 4 段 `Sol-VAE` 181.5s 无缝解码 |
| **DaSiWa v5xs · 5s 原生 1080p 双采** (`v3.35 满血` vs `v2.9 基线`) | `6m 53s` | **`9m 44s`** | `7343 MB` / `103.1W` / `91.3%` | 比 v2.9 提速 `1.063×`（-37s），锐度 `LapVar +5.0%` |
| **Sulphur-3 W6A8 · 5s `1.33MP → 3K`** (12 步 `CONST-2M` 零 TeaCache) | `9m 35s` | **`11m 28s`** | `7049 MB` / `104.8W` / `94.7%` | 零缓存纯架构二阶 ODE + `q_outlier_guard` + `detail=0.30` |

> 更多历史对照与调参细节，请见 **[`docs/BENCHMARKS_AND_TUNING.md`](docs/BENCHMARKS_AND_TUNING.md)**。

---

### 开箱即用工作流（[`examples/`](examples/) 精简 2 双采 + 2 单采）

| 类别 | 工作流文件 | 底模与核心 LoRA | 成片规格 | 定位 |
|---|---|---|---|---|
| **双采 · 1** | **[`workflow_singlewin_universal7in1_1080p.json`](examples/workflow_singlewin_universal7in1_1080p.json)** | `DaSiWa v5xs INT8` + **`H3_T8_Universal_208L_s275.safetensors @ 1.0`** | **`1920×1088`**（原生） | **★ 双采原生 1080p 主力**：7合1 单卡文戏/武戏/多图全通吃，`bf16_lora=200/200` + `dna_ref_auto` + `SafeAVDecode` |
| **双采 · 2** | **[`workflow_singlewin_universal7in1_13mp_vsr3k.json`](examples/workflow_singlewin_universal7in1_13mp_vsr3k.json)** | `DaSiWa v5xs INT8` + **`H3_T8_Universal_208L_s275.safetensors @ 1.0`** | **`3136×1728` (真 3K)** | **★ 双采极速真 3K 主力**：7合1 单卡 + 流式一步 `RelayVSR x2 (detail=0.30)`，32GB 零 OOM |
| **单采 · 1** | **[`workflow_pika_6step_ref2va_13mp_vsr3k_8gb.json`](examples/workflow_pika_6step_ref2va_13mp_vsr3k_8gb.json)** | `DaSiWa v5xs INT8`（或官方 Ref2VA）+ **`pika_h3_flex_ref2va_v1_bf16.safetensors`** | **`3072×1728` (真 3K)** | **★ 单采 6 步极速版**：`singlepass_6_pika_safe` + `dna_ref_auto` + `VSR 3K`（5s 仅 `7m21s`；改 `2.07MP` 可跑 15s 原生 1080p） |
| **单采 · 2** | **[`workflow_sulphur3_singlepass_1080p_8gb.json`](examples/workflow_sulphur3_singlepass_1080p_8gb.json)** | `Sulphur-3_ref2va_w6a8.safetensors` | **`1920×1088`**（可改 `1.33MP`） | **★ 单采零缓存稳健版**：12 步真 `CONST-2M` ODE + `singlepass_12_const_safe` + `q_outlier_guard` + `dna_ref_auto` |

---

### 3 步快速上手

1. **安装依赖与本插件**：先装好 `comfyui-minimax-h3-audio-T8`、`sageattention` 与最新版 `comfy_kitchen`，再克隆到 `ComfyUI/custom_nodes/`：
   ```bash
   git clone https://github.com/yanghuagai55/comfyui-h3-seamkit.git
   ```
2. **拖入工作流并核对模型**：
   - 双采推荐拖入 [`workflow_singlewin_universal7in1_1080p.json`](examples/workflow_singlewin_universal7in1_1080p.json) 或 [`workflow_singlewin_universal7in1_13mp_vsr3k.json`](examples/workflow_singlewin_universal7in1_13mp_vsr3k.json)（`#14` 使用 7合1 单卡 `H3_T8_Universal_208L_s275.safetensors @ 1.0`）；
   - 单采极速拖入 [`workflow_pika_6step_ref2va_13mp_vsr3k_8gb.json`](examples/workflow_pika_6step_ref2va_13mp_vsr3k_8gb.json)（搭配 DaSiWa 强度 `0.65`，搭配官方非蒸馏 Ref2VA 底模调至 `1.0`）；
   - 文本编码器选 `qwen3vl_32b_minimax_h3_nvfp4_awq`（`type=minimax`），视频 VAE 选 `minimax_h3_sol_vae_fp16`。
3. **8GB / 32GB 满血建议**：
   - **原生 CUDA 核免折腾**：本机有 `nvcc` + MSVC/`g++` 时首次运行自动编译缓存 `.dll/.so` 到 `build/`；**不装编译器也会静默自动降级**，照常零报错运行。
   - 跑 **W6A8 (`14.89 GiB`)** 时建议去掉 `--disable-async-offload` 释放 `~110W` 满功耗；若跑 **20GB INT8** 在 32GB 内存遇 `hostbuf_grow`，可运行 `tools/pinned_memory_patch.py` 选 `stable`。

---

### 拓展文档导航（[`docs/`](docs/)）

| 文档 | 内容简介 |
|---|---|
| **[`docs/KERNEL_AND_NODES.md`](docs/KERNEL_AND_NODES.md)** | v3.35 SM89 双引擎注意力、DnA Source-KV 缓存、5 个可选 `csrc/*.cu` 编译与降级说明、全量 V3 节点一览与测试命令 |
| **[`docs/BENCHMARKS_AND_TUNING.md`](docs/BENCHMARKS_AND_TUNING.md)** | 实机基准成绩单、量化选型与调参指南 |
| **[`docs/PRINCIPLES_AND_FORMULAS.md`](docs/PRINCIPLES_AND_FORMULAS.md)** | 核心原理与数学推导（显存求解、WDDM 预算、无混叠流式、`shift=12` 消缝、BF16 旁路、Split-Band RoPE 等） |
| **[`docs/H3_ANIME_ENGINE_V3_ARCHITECTURE.md`](docs/H3_ANIME_ENGINE_V3_ARCHITECTURE.md)** | v3.0 架构与谱正交自蒸馏白皮书（配套训练代码 [`train/`](train/)） |
| **[`examples/README.md`](examples/README.md)** | 全部 2 双采 + 2 单采工作流参数说明与切换指南 |

---

### 致谢与许可

- **[ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes)**（Kijai）：int64-safe per-thread INT8 Triton 量化与 SageAttention2++ 分发约定。
- **ComfyUI / `comfy_kitchen`、Sol-Attn (arXiv:2607.24027)、DnA (arXiv:2612.06310)、Sol-H3-VAE**：CUTLASS INT8 ConvRot、`w6a8_int8`、`rms_adaln`、`sol_attn` 与 `sage_sdpa`。
- **[comfyui-minimax-h3-audio-T8](https://github.com/T8mars/comfyui-minimax-h3-audio-T8)**（T8mars）：H3 音视频双时钟与 3D 潜空间放大器。

**License**: GPL-3.0-or-later（见 [`LICENSE`](LICENSE)）。

---

> minimax h3.1啥时候来啊，12月期末考试月结束了能来吗
