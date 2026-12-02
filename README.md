# comfyui-h3-seamkit (v3.1)

## **4060笔记本也要玩转MiniMax H3！**

面向 **8GB 消费级显卡（RTX 4060 Laptop 8GB / 32GB RAM 实机验证）** 的 MiniMax H3 / Sulphur-3 低显存加速、SM89 融合内核与高锐度推理套件：单卡稳跑 **Sulphur-3 单采 15 步原生 1080p（DiT `13m 53s`、`6.70 GB` 峰值显存、0 OOM、`~110W` 满血）** 及 **v2.9 双采原生 1080p / 真 3K**；同一套 `head_chunks=0` 显存求解器覆盖 6–24GB，大显存卡（A100 / H100 / 4090 / 5090）自动走 `exact` 逐位一致路径。

> **零侵入设计**：全部推理内核、流式解码、零 Commit 内存 `SafeCorrector` 与自蒸馏训练均在本仓库内完成，**不修改 `ComfyUI`、`comfy_kitchen`、`ComfyUI-KJNodes`、`comfyui-minimax-h3-audio-T8` 任何源码**。许可协议：**GPL-3.0-or-later**（运行时依赖上游 [comfyui-minimax-h3-audio-T8](https://github.com/T8mars/comfyui-minimax-h3-audio-T8)）。

---

### v3.1 核心亮点

1. **SM89 自编译融合 CUDA 内核（免编译自动降级）**：[`csrc/fused_convrot_cuda.cu`](csrc/fused_convrot_cuda.cu) 单核全寄存器 warp-shuffle 融合 `RMS-AdaLN + Phase-Morton-Gather + ConvRot-256 + INT8` 与 `InvPerm + ConvRot-256 + INT8`（实测 **`201–325 GB/s`**，0 warnings / 0 stack spill），彻底消灭 BF16 中间态往返与长片 `14×` 散射抓行；无 `nvcc`/MSVC 时静默降级零报错。
2. **W6A8 一次性 GPU INT8 + `1-GEMM` 融合头组 QKV**：保持主机内存与 PCIe 为 `14.89 GiB` 6-bit（32GB 内存零换页），GPU 侧一次性解包（`0.15s/步`）并将 Track A2 切片 QKV 合并为单次 CUTLASS `c00` 融合 GEMM（绕开 `c13` `77.7T` 悬崖直冲 **`122 TOPS`**，零拷贝、逐位无损）。
3. **4 相位移位 `3D Morton (4×4×4)` + 高召回 3D Sol-Attn**：对齐官方 3D 立方体结构并叠加三轴四相移位消除 128px 块缝与 4 帧缝；`singlepass_15_kernel_fast` 仅 Step 0 保持全稠密，Step 1 与 Step 14 改用高召回 3D Sol-Attn，**静态锐度与发丝/抬手动态锐度反超旧 3 稠密步基准**。
4. **中段 `TeaCache` 二阶外推 + 可选纯 INT8 稠密后端**：默认开启 `teacache_budget=0.15` 隔步跳过 4 个中段冗余步（总提速 **`1.50×`**，设为 `0.0` 即切零跳步画质天花板）；另可选 `dense_attn_backend="ck_pure_int8"` 令稠密步误差再降 `2.4×`。
5. **WDDM 防溢出求解器 + 零 Commit 内存 `SafeCorrector` + 流式 3K VSR**：采样前自动卸载闲置 TE/VAE 释放内存，支持只读 `mmap_bf16_stream` Corrector（`0.00 GiB` Private Commit）与 32GB 零 OOM 流式 MP4 落盘；保留 v2.9 Packed-Rank BF16 LoRA 旁路、Split-Band RoPE 与 Sol-H3-VAE 分段安全解码。

---

### RTX 4060 Laptop 8GB 实机速览（W6A8 · 15 步单采）

| 场景与模式（`Sulphur-3_ref2va_w6a8.safetensors` · 15 步） | DiT 耗时 | 端到端 | 峰值显存 | 提速 / 画质评价 |
|---|---:|---:|---:|---|
| **5s 原生 1080p**（旧版 Exp 1 基准，2D Morton + 3 稠密步） | `20m 52s` | `22m 29s` | `6981 MB` | `1.00×`（原基准） |
| **5s 原生 1080p · v3.1 内核大刀零跳步**（`teacache_budget=0.0`） | **`17m 15s`** | **`19m 26s`** | **`6949 MB`** | **`1.21×` · 零损天花板**（`grad95`、发丝 `101.3%`、抬手 `100.4%` 均反超基准，块缝 `1.514×`） |
| **5s 原生 1080p · v3.1 默认甜点档**（`teacache_budget=0.15`） | **`13m 53s`** | **`15m 29s`** | **`6695 MB`** | **`1.50×` · 主力推荐**（省 7 分钟，发丝/五指清晰无 544p 拖影，块缝 `1.525×`） |
| **5s `1.3 MP` (`1536×864`)** · v3.1 默认档（实机标定估算） | **`~7m 35s`** | **`~9m 00s`** | `< 6.5 GB` | 比 5s 1080p 原基准快 **`2.75×`** |
| **10s `1.3 MP` (`1536×864`)** · v3.1 默认档（实机标定估算） | **`~18m 40s`** | **`~20m 40s`** | `< 6.8 GB` | 10 秒高清大片比旧版 5 秒 1080p 还快 2 分钟 |

> 完整 5 组对照表（含 Exp 2 / Exp 3v2 对比、15s 标定）、量化选型指南（`INT8` > **`W6A8 主力`** > `earlyCorr` ≫ 不推荐 `W4A8`）与 v2.9 历史实测数据，请见 **[`docs/BENCHMARKS_AND_TUNING.md`](docs/BENCHMARKS_AND_TUNING.md)**。

---

### 开箱即用工作流（直接拖入 ComfyUI）

| 工作流（位于 [`examples/`](examples/)） | 模式与底模 | 成片规格 | 说明 |
|---|---|---|---|
| **[`workflow_sulphur3_singlepass_1080p_8gb.json`](examples/workflow_sulphur3_singlepass_1080p_8gb.json)** | **v3.1 单采 15 步** · `Sulphur-3_ref2va_w6a8` | **`1920×1088`**（日常可改 `1.3 MP`） | **★ 8GB/32GB 首推主力**（预配 `singlepass_15_kernel_fast` + `teacache_budget=0.15` + 3D Morton；改 `0.0` 得零跳步天花板；`SafeCorrector` 默认 Bypass 关闭） |
| **[`workflow_singlewin_selflora_13mp_vsr3k.json`](examples/workflow_singlewin_selflora_13mp_vsr3k.json)** | v2.9 双采 · `dasiwa` / H3 INT8 | **`3136×1728` (3K)** | 10s 全程 `~10–11m`，流式一步 `RelayVSR x2`（32GB 零 OOM） |
| **[`workflow_singlewin_selflora_1080p.json`](examples/workflow_singlewin_selflora_1080p.json)** | v2.9 双采 · `dasiwa` / H3 INT8 | **`1920×1088`** | 文戏 / 通用原生 1080p（10s 全程 `~15–16m`） |
| **[`workflow_singlewin_combat_1080p.json`](examples/workflow_singlewin_combat_1080p.json)** | v2.9 双采武戏专用 | **`1920×1088`** | 配套自训高动态保锐 LoRA `v2_9_action_stylekeep`（高速帧 `LapVar +30.9%`） |

> - **v2.9 自训高动态保锐 / 去油 LoRA**：统一托管在 **[GitHub Releases · v2.9](https://github.com/yanghuagai55/comfyui-h3-seamkit/releases/tag/v2.9)**（下载后放入 `ComfyUI/models/loras/`，明细见 [`docs/BENCHMARKS_AND_TUNING.md`](docs/BENCHMARKS_AND_TUNING.md)）。
> - **实测状态说明**：Sulphur-3 单采已完成 5 组 5s 1080p 完整 A/B 验证；Sulphur-3 双采工作流尚未实机端到端验收，暂未上传。

---

### 3 步快速上手

1. **安装依赖与本插件**：先装好 `comfyui-minimax-h3-audio-T8`、`sageattention` 与最新版 `comfy_kitchen`，再克隆到 `ComfyUI/custom_nodes/`：
   ```bash
   git clone https://github.com/yanghuagai55/comfyui-h3-seamkit.git
   ```
2. **拖入工作流并选好模型**：拖入 [`workflow_sulphur3_singlepass_1080p_8gb.json`](examples/workflow_sulphur3_singlepass_1080p_8gb.json)，底模选 `Sulphur-3_ref2va_w6a8.safetensors`，文本编码器选 `qwen3vl_32b_minimax_h3_nvfp4_awq`（`type=minimax`），视频 VAE 选 `minimax_h3_sol_vae_fp16`。
3. **8GB / 32GB 满血建议**：
   - 跑 **W6A8 (`14.89 GiB`)** 时，**去掉启动参数里的 `--disable-async-offload`** 以开启原生 2-stream 异步卸载，释放 4060 `~110W` 满功耗；若跑 **20GB INT8** 在 32GB 内存遇 `hostbuf_grow`，可运行 `tools/pinned_memory_patch.py` 选 `stable`。
   - **原生 CUDA 核免折腾**：本机有 `nvcc` + MSVC/`g++` 时首次运行自动编译缓存 `.dll/.so` 到 `build/`；**不装编译器也会静默自动降级**，照常零报错运行。

---

### 拓展文档导航（[`docs/`](docs/)）

| 文档 | 内容简介 |
|---|---|
| **[`docs/BENCHMARKS_AND_TUNING.md`](docs/BENCHMARKS_AND_TUNING.md)** | v3.1 五组 5s 1080p 完整成绩单、1.3 MP / 10s / 15s 耗时标定、量化选型、v2.9 LoRA 下载与历史实测 |
| **[`docs/KERNEL_AND_NODES.md`](docs/KERNEL_AND_NODES.md)** | v3.1 SM89 融合内核原理、3 个可选 `csrc/*.cu` 编译与降级说明、全量 21 节点一览、仓库结构与测试命令 |
| **[`docs/PRINCIPLES_AND_FORMULAS.md`](docs/PRINCIPLES_AND_FORMULAS.md)** | 全部核心原理与数学推导（显存求解、WDDM 预算、无混叠流式、`shift=12` 消缝、BF16 旁路、Split-Band RoPE 等） |
| **[`docs/H3_ANIME_ENGINE_V3_ARCHITECTURE.md`](docs/H3_ANIME_ENGINE_V3_ARCHITECTURE.md)** | v3.0 架构与谱正交自蒸馏白皮书（配套训练代码 [`train/`](train/)） |
| **[`examples/README.md`](examples/README.md)** | 全部单采 / 双采 / 归档工作流参数说明与切换指南 |
| **[`docs/README_LEGACY_HARDCUT.md`](docs/README_LEGACY_HARDCUT.md)** / **[`docs/GUIDE.md`](docs/GUIDE.md)** | 早期 v1.4 多窗硬切方案归档文档 |

---

### 致谢与许可

- **[ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes)**（Kijai）：int64-safe per-thread INT8 Triton 量化与 SageAttention2++ 分发约定。
- **ComfyUI / `comfy_kitchen`、Sol-Attn (arXiv:2607.24027)、Sol-H3-VAE**：CUTLASS INT8 ConvRot、`w6a8_int8`、`rms_adaln`、`sol_attn` 与 `sage_sdpa`。
- **[comfyui-minimax-h3-audio-T8](https://github.com/T8mars/comfyui-minimax-h3-audio-T8)**（T8mars）：H3 音视频双时钟与 3D 潜空间放大器。

**License**: GPL-3.0-or-later（见 [`LICENSE`](LICENSE)）。

---

> minimax h3.1啥时候来啊，12月期末考试月结束了能来吗
