# comfyui-h3-seamkit (v3.0)

**面向 8GB 消费级显卡（RTX 4060 Laptop 实测：v2.9 H3 / `dasiwa` 双采原生 1080p 与真 2.7K/3K，以及 v3.0 Sulphur-3 单采原生 1080p 稳跑 `~113W` 满功耗、全程 0 OOM；v3.0 Sulphur-3 双采尚未实机测试、暂未上传）的 MiniMax H3 / Sulphur-3 低显存单窗加速、高锐度推理与自蒸馏 LoRA 套件。** 同一套 `head_chunks=0` 显存求解器按 6/8/10/12/16/24GB 自动选档，A100 / H100 / 4090 / 5090 / RTX PRO 6000 走 `exact` 逐位一致路径。

> 推理节点、安全解码、零 Commit 内存流式 `SafeCorrector` 与 [`train/`](train/) 都在本仓库内完成，不改 `ComfyUI`、`ComfyUI-KJNodes`、`comfyui-minimax-h3-audio-T8` 源码。
>
> - **原理与数学公式（含 v3.0 全部原创推导）**：[`docs/PRINCIPLES_AND_FORMULAS.md`](docs/PRINCIPLES_AND_FORMULAS.md)（显存削峰、WDDM 激活预算、BF16/W6A8 无混叠流式、W6A8 列切片对齐、`shift=12` 单采四段消缝标定、零提交内存 `SafeCorrector`、32GB 内存工作集与 110W 满功耗条件、Packed-Rank BF16 旁路、Split-Band RoPE、四相 Shifted-Morton、`Sol-H3-VAE` 分块解码、Scheme 2A 去油）。
> - **v3.0 架构与谱正交白皮书**：[`docs/H3_ANIME_ENGINE_V3_ARCHITECTURE.md`](docs/H3_ANIME_ENGINE_V3_ARCHITECTURE.md) 与训练代码 [`train/`](train/)。
> - **工作流参数**：[`examples/README.md`](examples/README.md)。旧版多窗硬切：[`docs/README_LEGACY_HARDCUT.md`](docs/README_LEGACY_HARDCUT.md)、[`docs/GUIDE.md`](docs/GUIDE.md)。
> - 运行时依赖上游 [comfyui-minimax-h3-audio-T8](https://github.com/T8mars/comfyui-minimax-h3-audio-T8)（GPL-3.0-or-later）。本仓库许可 **GPL-3.0-or-later**。

---

## v3.0 核心新增：Sulphur-3 单采原生 1080p 8GB 适配与 110W 满功耗释放

1. **BF16 / W6A8 / W4A8 无混叠流式注意力 + 零拷贝 Track B/A2**：
   - 修复非预量化层（如混合精度 `keepB0-1-49` 的 BF16 边层 `blocks.{0,1,49}` 及分组量化 `W6A8/W4A8`）在 `streaming + hc>=2` 下的残差原地覆写混叠问题（独立残差累加缓冲 `resid_target`，实测 `hc=2/4` 与 `exact` 余弦 **`cos = 1.000000`**）。
   - [`seamkit_ext/quant_fast_ops.py`](seamkit_ext/quant_fast_ops.py) 原生支持 `w6a8_int8`（`group_size=32, convrot=256`）与 `asym_w4a8_int8` 零拷贝头分组切片与 Track A2 `sol_attn_chunked` 流式注意。
2. **`shift_video = 12` 单采四段稀疏标定（彻底抹平 128px 块缝）**：
   - 修正 `singlepass_15_fast` 步表以匹配 `shift=12` 实际噪声轨迹（15 步末步 $\sigma_{14} = 0.4615$）：前 2 步（$\sigma > 0.99$）100% dense 定构图 → 中段温和 `u_shape_balanced + aug=64` → 低噪段（$0.55 \le \sigma < 0.76$）收紧 $\tau$ 并稠密化首尾块 `0-1,48-49` → **末步（$\sigma < 0.55$）强制 100% dense** 彻底消除 $4\times 4$ DiT token（`128×128 px`）块缝。`W6A8` 原生 1080p 实测 128px 块缝降至 **`1.164×`**，1:1 边缘宽度达 **`2.70 / 3.21 px`**。
   - **单采原生 1080p 必须保持 `rope_hf_scale = 1.0`**（`1.2` 仅适用于 544p→1080p 二采超分）。
3. **8GB 零提交内存流式 `SafeCorrector`（`mmap_bf16_stream` + CUDA 双流异步预取）**：
   - 新增 [`safe_corrector.py`](safe_corrector.py)（`MiniMaxH3SafeCorrectorLoader` / `MiniMaxH3SafeCorrectorApply`）：支持从只读 `safetensors` 映射逐块流式执行（**`0.00 GiB` Private Commit 内存**、单块显存 `~68 MiB`）、独立 CUDA `copy_stream` 异步预取下一块、`SageAttention2++ (D=64)` 自注意力加速，LayerNorm/调制/残差严格留 FP32，与官方 FP32+autocast 余弦 **`cos = 0.99957`**。
4. **32GB 内存工作集保护与 RTX 4060 110W 满功耗释放**：
   - [`seamkit_ext/wddm_guard.py`](seamkit_ext/wddm_guard.py) 在 `OUTER_SAMPLE` 采样前自动卸载闲置 15GB `Qwen3-VL TE` 与 3.4GB `VideoVAE`（可用内存瞬时回升 `+12~16 GiB`），并在 H3 前向期间自动挂起不兼容异构层的 `aimdo` 编译器护栏（零侵入，免改 ComfyUI 源码）。
   - 配合 **W6A8 (`14.89 GiB`) + 去掉启动参数里的 `--disable-async-offload`（开启原生 2-stream 异步权重卸载）**，RTX 4060 Laptop 90 秒实测均值功耗 **`113.4W`（最低 `109.5W`，`>=95W` 占比 `100.0%`，`<50W` 空泡 `0.0%`）、SM 利用率恒定 `100.0%`、硬盘硬换页暴降 `99.8%`**。

---

## 量化档位与出片画质实测排序（单采原生 1080p 选型指南）

以下排序基于 **RTX 4060 Laptop 8GB / 32GB RAM** 在 `1920×1088` 原生画布上的真实 1:1 像素裁切、2D 径向频谱（PSD）、边缘宽度与 128px 块缝实测得出：

| 推荐度 | 组合方案（底模 + 注意力 + Corrector） | 实测画质与观感评价 | 硬件与速度表现（8GB / 32GB） |
|---|---|---|---|
| **🥇 最高画质（参数基准最佳）** | **INT8 ConvRot (`~20.6 GiB`) + `V1` 纯全注意力参数**（`attention_mode="dense_sage"`, `out_proj_mode="auto/streaming"`, `rope_hf_scale=1.0`, `step_cache_mode="off"`, **`noCorr` 关 Corrector**） | **出片效果最好、与原版无补丁 1080p 像素级一致**：暖光影对比饱满、眼神清澈、零块缝（`1.30×`）、真实 `900p–1000p+` 有效细节（768–1088p 频谱比 768p 放大高 `+6.6~7.4 dB`） | 全稠密较慢；32GB 内存塞 20.6GB 模型较紧（48–64GB RAM 或追求极致短片画质首选） |
| **🥈 8GB/32GB 综合主力首推** | **W6A8 (`14.89 GiB`, `Sulphur-3_ref2va_w6a8.safetensors`) + 新版 `shift=12` `singlepass_15_fast`（前 2 步 + 末步 100% dense）+ `noCorr` + `rope_hf_scale=1.0`** | **近乎无损追平 `V1` 锐度**：高清动漫 1:1 实测边缘宽度 **`2.70 / 3.21 px`**、128px 块缝 **`1.164×`（完全消失）**，6-bit 精度 `cos≈0.9997` 远胜 4-bit，发丝/五官/饰品利落干净 | **32GB 内存零换页、4060 稳锁 `113.4W / 100% SM`**，体积省 ~6 GiB，中段稀疏大幅提速；**已设为单采工作流默认配方** |
| **🥉 按需备选** | **叠加 `s3_corrector`（`earlyCorr` 前段 `end_step=4` > 全程 Corrector）** | `s3_corrector` 在 384p/736p 低分数据上训练，全程开启会洗淡对比度（边缘梯度 `grad95` 降 `-32%`）并带来轻微磨皮感；**二次元动漫建议直接关掉（`strength=0`）**，真人长片若遇动作漂移再把 `strength` 改为 `1.0` 开 `earlyCorr` | 走 `mmap_bf16_stream`（`0.00 GiB` Private Commit 内存）+ CUDA 双流预取 |
| **❌ 不推荐** | **`W4A8` (`10.65 GiB`, 4-bit)** | **质量太差，不想用** —— 4-bit 量化噪点与边缘发糙明显，叠加稀疏注意力后二次元线稿和纹理涂抹严重；虽然功耗和内存好看，但画质不达标，**直接换 W6A8** | — |

> **如何一键切到最顶级的 `V1` 同款画质参数？**
> 直接拖入 [`examples/workflow_sulphur3_singlepass_1080p_8gb.json`](examples/workflow_sulphur3_singlepass_1080p_8gb.json)——工作流里 `rope_hf_scale=1.0`、`attn_temp_scale=1.0`、`step_cache_mode="off"`、`SafeCorrector` 默认 Bypass 关闭（`noCorr`，无需下载 `s3_corrector.safetensors`）已全部对齐 `V1` 最佳参数；想要极限无损画质只需把 `#201 MiniMaxH3ChunkedSageAttentionPatch` 的 `attention_mode` 从 `sol_attn_sparse` 切为 **`dense_sage`** 即可。

---

## 核心特性（v2.9 延续）

1. **分块 QKV + WDDM 防溢出显存求解器（`MiniMaxH3ChunkedSageAttentionPatch`）**
   - Token 分块 ConvRot 预量化、头分组零拷贝、首尾 FP32 I/O 分块。`streaming` 去掉整段 `[S, 7168]` 输出缓冲：10s `864p` 激活从 `6.70 GiB` 降到 **`1.98 GiB`**，15s 原生 1080p（负载 `756.2`）单窗 0 OOM。
   - `head_chunks=0` 时在均匀 ConvRot 档 `{1, 2, 4, 7, 14, 28}` 里选最快且放进激活预算的档。预算 $B_{\text{act}}=\max(2.0\text{ GiB},\;0.88\,V-0.90\text{ GiB})$。8GB 上预算是 **`6.14 GiB`**：10s 1080p 取 `hc=4, token_chunk=16384`（`6.00 GiB`），15s 1080p 取 `hc=14`（`5.20 GiB`）。同卡上 `15s hc=7`（`6.64 GiB`）会把专用显存顶到 `7.6/8.0 GB`，WDDM 静默溢到系统内存（不报 OOM，功耗掉到约 `29W`）。
   - `out_proj_mode=auto`：序列 $\le 64\text{k}$ 或显存 $\ge 16\text{GB}$ 走 `exact`（与 KJ SageAttention2++ 逐位一致）；8–12GB 长序列走 `streaming`。
   - v2.7 三刀仍在：一采也走 ChunkedSage（去掉 200 层 INT8 反量化，约 `-60s`）；自训 LoRA 下全步稀疏 `sol_min_sigma=0`（约 `-85s`）；`token_chunk_size=16384` 把 `streaming` 残差读写降到约 `1/3.5`（约 `-40s`）。8GB 10s 上求解器选出的就是 `hc=4`。

2. **四相 Shifted-Morton + 末两层稠密收口**
   - Sol-Attn 在 RoPE 之后按 `block_idx & 3` 在 `(0,0), (4,4), (2,6), (6,2)` 之间轮换 `2d_frame` Morton，注意力后再逆置换。固定原点时，`1920×1088` 上 `y=512` / `y=1024` 始终压在 `8×8` 块边界，50 层尾项偏置叠成贯通割裂（实测跳变 `+2.69` / `+2.80`）。四相错位让这些 `256/512/1024 px` 网格线在 4 层里有 3 层落在块中心，峰值显存不增加，每步约 `+2–4s`。
   - 当前三套 v2.8 工作流再设 `sol_dense_blocks="48-49"`。文本、参考图、音频走 `exact_kv_and_rows` sink。`S≈147k` 时稀疏注意力相对稠密约 **`8×`**（`285s → 36s/步`）。

3. **Packed-Rank BF16 LoRA 旁路**
   - 拦截标准 2D LoRA（`LoraLoaderModelOnly` / `LoraLoaderBypassModelOnly`，可双槽），200 层线性增量走一次 cuBLAS `addmm`，不再每步 INT8 反量化再量化。
   - 弱 LoRA（如 `LMS @ 0.18`）相对 FP32：INT8 重定量化 `cos=0.016`（相对 L2 `422%`），BF16 旁路 **`cos=0.999996`**（`0.27%`）。多挂一张 `r=32/64` 全程增加不到 `1.9s`。
   - 社区去油胶片 LoRA 保留 `adaln_proj`，与自训 200 层、`0 adaln` 的保锐 LoRA 并挂。`train/slice_lora_stylekeep.py` 按层切 MLP：`action_stylekeep` 专为二次元武戏/高速运动设计（MLP 早/中/晚层 `0.30 / 0.70 / 0.25`，释放中层动作结构重建力同时锁住首尾笔触），`stylekeep` 留给二次元日常文戏细线（`0.25 / 0.45 / 0.15`），`clean` 给真人抗油（`0–35` 层 `0.80`，`36–49` 层 `0.30`），`attn_only` 去掉全部 MLP。

4. **Split-Band RoPE、Sol-H3-VAE 安全解码与流式 3K 超分落盘**
   - `rope_hf_scale` 只放大视频空间高频：$(\sqrt{WH}/1024)^{0.80}$。工作流里 `1.30MP → 1.10`，原生 1080p `→ 1.28`，武戏 1080p `→ 1.20`。自训 LoRA 下 `attn_temp_scale` 收到 `1.02`（武戏工作流为 `1.0`）。
   - `MiniMaxH3SafeAVDecode`：10s 1080p 及以下单遍解码；潜空间 token 超过 `630000`（15s/20s 1080p）时按 5-latent 网格分段，重叠块上交叉融合。
   - `MiniMaxH3StreamingVSRSave`（[`vsr_stream_save.py`](vsr_stream_save.py)）：逐帧执行与原版 `RelayFlash` 逐位一致的超分解码并直通 `ffmpeg` 封装 H.264/AAC MP4，彻底省去原版 `VSRDecode` 一次性分配 `14.7–21.9 GiB` 连续 FP32 内存导致的 32GB 宿主机崩溃，峰值额外内存 `< 0.2 GiB`。

5. **v2.9 异构扩秩高动态自蒸馏（AMD MI300X ROCm 7.2 & NVIDIA CUDA 双栈，[`train/`](train/)）**
   - **无损异构扩秩热启动（`--rank-attn 64 --rank-mlp 32`）**：从 v2 母版（`r=32`）逐位等价热启，将 100 层 Attention 跨帧 `<Picture 1/2>` 五官与墨线检索容量翻倍至 `r=64`。
   - **运动门控高低频解耦（`--motion-gate-tau 0.75`）+ 潜空间一阶梯度损失（`--grad-xy-weight 0.15`）**：静止区 100% 锁死冻结基座 `5×5` 低频包络（零塑料油光）；高速挥砍/转身区域自动放开中低频向 28 步零快门模糊 `39f` R2VA 教师对齐，根治大动作色块涂抹。
   - **推理同构 `64`-token `2d_frame` Morton 稀疏路由**：支持 NVIDIA `flex_attention` 与 AMD Instinct MI300X `sdpa_mask` 双后端及跨日 `--auto-resume` 无损接力。

---

## 工作流

日常拖 [`examples/`](examples/) 里的 JSON。

### v3.0 Sulphur-3 / MiniMax H3 单采工作流（开箱即用）

| 工作流 | 实测状态 | 模式与推荐底模 | 成片 | 特点与用途 |
|---|---|---|---|---|
| **[`workflow_sulphur3_singlepass_1080p_8gb.json`](examples/workflow_sulphur3_singlepass_1080p_8gb.json)** | **✅ 已实机测试** | 单采 15 步 · `Sulphur-3_ref2va_w6a8.safetensors` | **`1920×1088`**（10s 可改 `0.98 MP` 跑 `1344×768`） | **★ v3.0 单采原生 1080p 主力可用版**（已精简去掉提示词增强器与冗余节点）：默认 `singlepass_15_fast`（`shift=12` 标定，前 2 步+末步 100% dense 去 128px 缝）+ `rope_hf_scale=1.0` + `SafeCorrector` 默认 Bypass 关闭（`noCorr`，无需下载 Corrector 权重；选中 `#202/#203` 按 `Ctrl+B` 一键开 `earlyCorr` 零 Commit 内存 `mmap_bf16_stream`）；把 `#201` `attention_mode` 切 `dense_sage` 即得 `V1` 最高画质同款参数 |

> **实测进度如实说明**：
> - **Sulphur-3 单采（已测）**：RTX 4060 Laptop 8GB / 32GB RAM 上已实机验证 INT8 5s 1080p（124f）端到端跑通；W6A8（`14.89 GiB`）15 步 1080p 22f 1:1 锐度 `ew=2.70/3.21 px` 与 128px 块缝 `1.164×`（完全消除）通过；90 秒持续监控稳跑 `113.4W` 满功耗、`100.0% SM`、硬换页下降 `99.8%`（注：W6A8 5s/10s/15s 长时长完整出片计时待后续补测）。
> - **Sulphur-3 双采（未测，暂未上传）**：基于 Sulphur-3 的双采工作流目前**尚未完成实机端到端测试**，为避免误导已暂不上传至 `examples/`，待后续实机验证通过后再发布；下表的 **v2.9 H3 / `dasiwa` 双采工作流**均已完整实机验证。

### v2.9 DaSiWa / H3 双采保锐工作流

双路 ChunkedSage：`head_chunks=0`、`token_chunk_size=16384`、`sol_dense_blocks=48-49`、一采 `sol_tau=1.20` / `sol_max_sigma=0.90`，二采 `sol_tau=1.35`。耗时是 RTX 4060 Laptop 8GB、10s 的全程估计。

| 工作流 | 二采画布 | 成片 | 10s 全程 | 用途 |
|---|---|---|---:|---|
| **[`workflow_singlewin_selflora_13mp_vsr3k.json`](examples/workflow_singlewin_selflora_13mp_vsr3k.json)** | `1.30 MP`（`1568×864`） | **`3136×1728`** | **`~10–11 分钟`**（2 步 `~8.5 分钟`） | 日常主力。二采 `rope_hf_scale=1.10`，一步 `RelayVSR x2 (detail=0.50)` |
| **[`workflow_singlewin_selflora_1080p.json`](examples/workflow_singlewin_selflora_1080p.json)** | `1.98 MP`（`1920×1088`） | **`1920×1088`** | **`~15–16 分钟`**（2 步 `~12 分钟`，5s `~9 分钟`） | 文戏 / 通用原生 1080p。二采 `rope=1.28`，`attn_temp=1.02`，无 VSR |
| **[`workflow_singlewin_combat_1080p.json`](examples/workflow_singlewin_combat_1080p.json)** | `1.98 MP`（`1920×1088`） | **`1920×1088`** | **`~15–16 分钟`** | 武戏。一采挂 Combat / Motion Repair / speed，二采挂 **`v2_9_action_stylekeep`（`0.80–0.90`）** 或 `clean`。二采 `rope=1.20`。高速帧不要再叠 LMS |
| [`workflow_singlewin_sharp_vsr2k.json`](examples/workflow_singlewin_sharp_vsr2k.json) | `1.00 MP`（`1376×768`） | `2752×1536` | `~8.5–9.5 分钟` | 较早的最速 2.7K：单路 `hc=7`、`token_chunk=8192`、末步 Tight-Sol `0.90`，没有 `48-49` 稠密层 |

二次元高动态 / `dasiwa` 首选 `minimax_h3_sol_sharp_v2_9_action_stylekeep.safetensors`（日常慢节奏文戏可选 `..._v2_9_stylekeep.safetensors`），电影质感 LoRA 关掉。真人换成 `..._v2_9_clean.safetensors` 并打开电影质感。底模文件名是作者本机的，拖进去后重选；`CLIPLoader` 类型用 `minimax`，视频 VAE 用 `minimax_h3_sol_vae_fp16`。

### 自训高动态保锐 / 去油 LoRA 下载（GitHub Releases `v2.9`）

全部 5 个权重托管在 **[Releases · v2.9](https://github.com/yanghuagai55/comfyui-h3-seamkit/releases/tag/v2.9)**，下载后直接放入 `ComfyUI/models/loras/`（均为 `0-adaln` 200 层纯线性 BF16 异构秩 `attn=64 / mlp=32` 权重，走本仓库 BF16 旁路，与 `dasiwa` / 官方底模及其他风格 LoRA 无损并挂）：

| 文件 | 体积 | 推荐强度 | 用途（普通用户按题材选前 3 个之一） |
|---|---:|---:|---|
| [`minimax_h3_sol_sharp_v2_9_action_stylekeep.safetensors`](https://github.com/yanghuagai55/comfyui-h3-seamkit/releases/download/v2.9/minimax_h3_sol_sharp_v2_9_action_stylekeep.safetensors) | `404.8 MiB` | `0.80–0.90` | **★ 二次元武戏 / 高速运动主力（v2.9 新增首推）**：`MLP 0.30/0.70/0.25`，峰值运动帧清晰度较 v2 提升 **`+30.9%`**，锁墨线不抢画风 |
| [`minimax_h3_sol_sharp_v2_9_stylekeep.safetensors`](https://github.com/yanghuagai55/comfyui-h3-seamkit/releases/download/v2.9/minimax_h3_sol_sharp_v2_9_stylekeep.safetensors) | `404.8 MiB` | `0.65–0.75` | **★ 二次元日常 / 文戏保细线**：`MLP 0.25/0.45/0.15`，更温和地保留原底模极细赛璐璐笔触 |
| [`minimax_h3_sol_sharp_v2_9_clean.safetensors`](https://github.com/yanghuagai55/comfyui-h3-seamkit/releases/download/v2.9/minimax_h3_sol_sharp_v2_9_clean.safetensors) | `404.8 MiB` | `0.60–0.75` | **★ 真人 / 写实高动态抗油**：`0–35` 层 `0.80` + `36–49` 层 `0.30`（建议配合电影质感 LoRA `@ 0.35–0.42`） |
| [`minimax_h3_sol_sharp_v2_9_attn_only.safetensors`](https://github.com/yanghuagai55/comfyui-h3-seamkit/releases/download/v2.9/minimax_h3_sol_sharp_v2_9_attn_only.safetensors) | `240.7 MiB` | `0.75–0.90` | 纯 Attention `r=64` 轻量化版（零 MLP，少跑 100 层 BF16 GEMM，100% 零笔触干涉） |
| [`minimax_h3_sol_sharp_v2_9_final.safetensors`](https://github.com/yanghuagai55/comfyui-h3-seamkit/releases/download/v2.9/minimax_h3_sol_sharp_v2_9_final.safetensors) | `404.8 MiB` | `0.55–0.75` | 完整母版（`step 140`，供 [`train/slice_lora_stylekeep.py`](train/slice_lora_stylekeep.py) 自定义各层 MLP 比例） |

*(完整校验哈希见 Release 附件 [`SHA256SUMS.txt`](https://github.com/yanghuagai55/comfyui-h3-seamkit/releases/download/v2.9/SHA256SUMS.txt)；上一代 `r=32` 轻量权重仍保留在 [Releases · v2.8](https://github.com/yanghuagai55/comfyui-h3-seamkit/releases/tag/v2.8)。)*

归档仍在仓库里：[`workflow_singlewin_chunkedsage.json`](examples/workflow_singlewin_chunkedsage.json)（v2.0 最小单窗）、[`workflow.json`](examples/workflow.json)（v1.4 四窗硬切，附 `exp_4v10a_00095.mp4` / `exp_4v10a_00090.mp4`）。

---

## 实测成绩单（RTX 4060 Laptop 8GB / 32GB RAM，`dasiwa` INT8）

### 0. v2.9 高动态双人剑戟同源 A/B 实测（`1536×864`，90 帧，`dasiwa v5xs INT8`）

固定同一冻结一采潜空间缓存（`seed=20261128`，双角色 `<Picture 1/2>` 参考图、未见过的竹林双人刀剑交锋与 360° 旋身劈砍提示词），仅在二采切换 `v2_final` 与 **`v2.9 action_stylekeep`**（同强度 `0.90`，`sol_dense_blocks="48-49"`）：

| 对照组 | Attention / MLP 秩 | 二采激活峰值 | 全片均值 `LapVar` | 全片均值 `Tenengrad` | **最快 25% 动作帧 `LapVar`** | **最快 25% 动作帧 `Tenengrad`** | 极限旋身帧 `f084` `LapVar` |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline (`v2_final @ 0.90`) | `32 / 32` | `0.80 GiB` | `176.08` | `4960.3` | `113.54` | `3536.0` | `91.4` |
| **v2.9 (`v2_9_action_stylekeep @ 0.90`)** | **`64 / 32`** | **`0.80 GiB`** | **`224.75` (`+27.6%`)** | **`5992.8` (`+20.8%`)** | **`148.58` (`+30.9%`)** | **`4337.3` (`+22.7%`)** | **`120.7` (`+32.1%`)** |

下面两张表为 v2.6–v2.8 引擎的 10s 长片同底基准记录，全程 0 OOM。

### 1. 10s `1568×864`（243 帧）

| 组别 | 核心配置 | 二采 3 步 (`s/it`) | 二采耗时 | 显存峰值 | `LapVar` | 高频 `>0.25%` | `Halo` | `Jitter` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Dense 旧基线 | 全稠密 + 旧 `fp16` 放大器 + `0.57` 断崖 | `219 / 219 / 219` | `11m10s` | `7.3 GiB` | `125.3` | `0.231%` | `1.01×` | `3.51` |
| P1-A | BF16 旁路 + 融合残差 + `hc=7` + 末步稠密 | `119.1 / 113.0 / 231.0` | `7m48s` | `7653 MiB` | `200.4` | `0.458%` | `1.00×` | `3.33` |
| P1-C | P1-A + `LMS 0.18` + `shift=6.5` + `0.80/0.48/0.18` | `121.6 / 113.9 / 231.9` | `7m52s` | `7471 MiB` | **`216.6`** | **`0.493%`** | **`1.02×`** | **`3.28`** |

### 2. 同缩到 `1920×1088` 的路线对比（10s / 243 帧）

| 路线 | 原生画布 | 二采 + 解码 (+VSR) | `@1080p LapVar` | `@1080p HF>0.25%` | `Face120` | `Halo` | `Jitter` |
|---|---|---:|---:|---:|---:|---:|---:|
| 旧版原生 1080p (All-Sol) | `1920×1088` | `~13m` | `57.0` | `0.096%` | `161.3` | `20.3` | `3.85` |
| Exp 1 原生 1080p+（Split-RoPE `1.32` + `LMS 0.50` + Sol-VAE） | `1984×1120` | `20m 22s`（v2.7 全步稀疏后约 `~11m` 二采量级，全程见上表 `~15–16m`） | **`122.1`** | `0.265%` | `226.9` | **`20.2`** | **`3.14`** |
| `1.30MP` + `RelayVSR x2 (d=0.50)` | `3136×1728` | `~10m 50s`（v2.7 后全程 **`~10–11m`**） | **`146.4`** | `0.249%` | **`331.2`** | **`21.7`** | `3.56` |
| `1.00MP` + `RelayVSR x2 (d=0.60)` | `2752×1536` | **`9m 10s`**（无背景参考 `8m10s`） | **`179.2`** | **`0.299%`** | **`328.3`** | `23.3` | `3.30` |

- **15s 原生 `1920×1088`（362 帧）记录跑**：`hc=28` + Tight-Sol `0.90` + 两段 `SafeAVDecode`，峰值 `7909 / 7535 MiB`，二采+解码 `25m 38s`，`@1080p LapVar = 111.6`。现在的 v2.8 工作流把片长改成 15s 时，8GB 求解器会改取 `hc=14`（激活约 `5.20 GiB`），`SafeAVDecode` 仍按 token 阈值自动分段。这组 25 分钟是 Tight-Sol 记录，不是 `hc=14` 全步稀疏的新计时。
- **去油**：本地 `真实电影质感V0.1 @ 0.42` + 自训 `v2_step200 @ 0.55` + `temp=1.02`，高光峰 `hi95/hi99` 从 `0.884/0.971` 降到 `0.857/0.952`。云端 Scheme 2A 的 `loss_lf` 见上一节。

---

## 快速上手

1. 装好 `comfyui-minimax-h3-audio-T8`、`sageattention`、当前所用的 `comfy_kitchen` 后，克隆到 `ComfyUI/custom_nodes/`：
   ```bash
   git clone https://github.com/yanghuagai55/comfyui-h3-seamkit.git
   ```
2. 把上表里的 JSON 拖进 ComfyUI。日常用 **`workflow_singlewin_selflora_13mp_vsr3k.json`**，要原生 1080p 用文戏版或武戏版。
3. 二次元高速动作首选 `action_stylekeep`（日常文戏用 `stylekeep`）。真人把保锐 LoRA 换成 `clean`，并打开电影质感 LoRA。离线切片：
   ```bash
   python train/slice_lora_stylekeep.py --input <step.safetensors> --output <out.safetensors> --preset action_stylekeep
   ```
   `--preset` 还可以是 `stylekeep`、`clean` 或 `attn_only`。
4. 大显存卡保持 `out_proj_mode=auto`、`head_chunks=0`，求解器会落到 `exact` 和小 `hc`。
5. 8GB + 32GB 内存与异步卸载建议：
   - 跑 **W6A8 (`14.89 GiB`)**（v3.0 Sulphur-3 单采默认）时内存余量充足，**建议去掉 `--disable-async-offload`** 以启用 ComfyUI 原生 2-stream 异步权重卸载、释放 4060 `~113W` 满功耗；
   - 跑 **20GB INT8 底模** 若在 32GB 内存上遇到 `hostbuf_grow`，再运行 `tools/pinned_memory_patch.py` 选预设 **`stable`**（pinned 比例 `0.45`，写入 `--disable-async-offload`）后重启 ComfyUI。
6. 拍 15s：三套 v2.9 主力工作流只改上游 Plan 的 `total_seconds=15`。8GB 会自动用 `hc=14`，解码节点按 5-latent 分段。

---

## 可选原生 CUDA 加速组件（无需手动编译，不编译自动降级）

本仓库在 [`csrc/`](csrc/) 下附带 **2 个可选的独立 CUDA C++17 源码文件**（零 PyTorch C++ ABI 耦合，仅通过 `ctypes` C ABI 调用）：

| 可选 CUDA 源文件 | 加载模块 | 作用 | 不编译时的自动降级路径（零报错） |
|---|---|---|---|
| **[`csrc/rot_lora_cuda.cu`](csrc/rot_lora_cuda.cu)** | [`rot_lora_ops.py`](rot_lora_ops.py) | ConvRot-256 旋转域 `INT8 × BF16` 融合 LoRA 下投影与 Radix-4 Hadamard 核（WMMA BF16 Tensor Core），挂 LoRA 跑 INT8 底模时省去重复读取未旋转 BF16 激活 | **`cuda`（编译产物 `.dll/.so`）→ `triton`（`@triton.jit` 融合内核，Windows 无 MSVC 或 AMD ROCm 自动走此路）→ `eager`（分块 PyTorch 纯张量回退）** |
| **[`csrc/swiglu_convrot_cuda.cu`](csrc/swiglu_convrot_cuda.cu)** | [`seamkit_ext/swiglu_convrot_ops.py`](seamkit_ext/swiglu_convrot_ops.py) | 单遍共享内存融合 `SwiGLU + ConvRot-256 + 行级 INT8 量化`（Track E5a），避免 `[M, 14336]` BF16 中间态落盘显存 | **优先用已安装 `comfy_kitchen` 原生 `input_act="swiglu"` → `cuda`（本文件 `.dll/.so`）→ 自动降级至 `chunked_sage.py` 标准 Triton/PyTorch 分块 `_swiglu_chunk` + 常规 INT8 线性层（独立调用回退 `swiglu_convrot_int8_eager`）** |

- **完全可选、免折腾**：
  - **什么都不装 / 不编译**：即使本机没有 CUDA Toolkit（`nvcc`）或 Windows MSVC `cl.exe`（或使用 AMD ROCm），SeamKit 会静默自动降级到上述 `comfy_kitchen` / `Triton` / `PyTorch` 路径，**所有节点与工作流照常运行、数值完全等价、不崩溃不报错**。
  - **自动按需编译缓存**：若本机配置了 `CUDA_HOME` / `CUDA_PATH`（或 `PATH` 中有 `nvcc`）以及宿主机编译器（Windows Visual Studio `vcvars64.bat` / `cl.exe`，或 Linux `g++`），首次触发对应算子时会自动按当前 GPU 架构（`sm_XX`）编译并缓存到 `build/` 目录（`rot_lora_cuda_sm<arch>_<sha>.dll/.so`、`swiglu_convrot_sm<arch>_<sha>.dll/.so`），后续启动直接复用。
- **可选：一键检测当前后端 / 手动触发预编译**：
  ```bash
  PYTHONPATH=. python -c "import rot_lora_ops as r; from seamkit_ext import swiglu_convrot_ops as s; print('rot_lora:', r.get_rot_lora_active_backend(), '| swiglu_convrot:', s.active_backend())"
  ```
  如需排查或手动编译（Linux 示例，将 `89` 换为你的显卡算力如 3090=`86`、4060/4090=`89`、5090=`120`；Windows 需在 x64 Native Tools 命令行下加 `-Xcompiler "/utf-8 /MD" -allow-unsupported-compiler` 并输出 `.dll`）：
  ```bash
  nvcc -O3 -std=c++17 -Xcompiler -fPIC -shared -gencode arch=compute_89,code=sm_89 csrc/rot_lora_cuda.cu -o build/rot_lora_cuda.so
  nvcc -O3 -std=c++17 -Xcompiler -fPIC -shared -gencode arch=compute_89,code=sm_89 csrc/swiglu_convrot_cuda.cu -o build/swiglu_convrot.so
  ```

---

## 节点一览（20 个）

| 类别 | 节点 | 职责 |
|---|---|---|
| **MiniMax H3 Hard Cut** | `MiniMaxH3ChunkedSageAttentionPatch` | 分块 QKV、BF16 LoRA 旁路、W6A8/W4A8 Track B/A2、Sol-Attn、`shift=12` 分段步表、四相 Morton、Split-Band RoPE、采样前闲置 TE/VAE 释放 |
| | `MiniMaxH3SafeCorrectorLoader` / `Apply` | 8GB 零提交内存流式 Sulphur-3 Corrector（`mmap_bf16_stream` + CUDA 双流异步预取 + `SageAttention2++ D=64`，与 T8 `H3_CORRECTOR` 互通） |
| | `MiniMaxH3SafeAVDecode` | Sol-H3-VAE / INT8 VAE 音视频解码；长片按 5-latent 分段 |
| | `MiniMaxH3StreamingVSRSave` | 流式 RelayVSR Flash 解码并直通 `ffmpeg` 封装 H.264/AAC MP4（32GB 内存零 OOM，额外内存 `< 0.2 GiB`） |
| | `MiniMaxH3HardCutFirstPassPlan` / `Pass2Plan` | 片长、`17n+5` 帧网格、一采/二采分辨率（0.02 MP 步进） |
| | `MiniMaxH3FirstPassSampler` | 可缓存的一采 |
| | `MiniMaxH3HardCutUpscale` | 二采执行（单窗或多窗） |
| | `MiniMaxH3AVLatentSave` / `Load` | 冻结联合 AV latent |
| **MiniMax H3 Distill** | `MiniMaxH3TeacherProbe` / `ConditioningDump` / `TeacherLatentDump` / `LatentDownsample2x` | 教师条件与潜空间导出、`z_up` 下采样 |
| | `MiniMaxH3DenseRopePatch` | 教师机上的稠密 SDPA + 同一套 Split-Band RoPE（不依赖新版 `sageattention` API） |
| **MiniMaxH3/route3** | `Route3AutoMask` / `Apply` / `Assemble` / `Probe` | 早期前/背景双流实验。常规出片用 ChunkedSage |

---

## 仓库目录与测试

```text
comfyui-h3-seamkit/
├── chunked_sage.py                 # 分块 QKV、BF16/W6A8/W4A8 流式、BF16 LoRA、Sol-Attn、显存求解器
├── safe_corrector.py               # 8GB 零提交内存 mmap 流式 SafeCorrector + 双流异步预取
├── rot_lora_ops.py                 # 旋转域 INT8×BF16 LoRA 加载器（CUDA → Triton → PyTorch 自动降级）
├── sol_vae_decode.py               # Sol-H3-VAE 安全分块解码
├── vsr_stream_save.py              # 流式 RelayVSR Flash 解码直出 MP4（32GB 防内存 OOM）
├── h3_upscale.py                   # 二采执行与 [SeamKit] 日志
├── csrc/                           # 可选原生 CUDA 源码（rot_lora_cuda.cu / swiglu_convrot_cuda.cu，不编译自动降级）
├── seamkit_ext/                    # Track A2 流式、Track B W6A8/W4A8、shift=12 步表、StepCache、WDDM/RAM 护栏、E5a SwiGLU
├── nodes.py / nodes_firstpass.py   # 上下游规划、一采采样
├── nodes_latent_cache.py           # AV latent 存读
├── hardcut_math.py / bridge.py     # 帧网格与 T8 运行时桥
├── train/                          # 教师、train_h3_lora.py、评测、slice_lora_stylekeep.py
├── examples/                       # v3.0 Sulphur-3 单采 1080p 工作流 + v2.9 工作流 + 归档
├── tests/ & route3/tests/          # 单元测试与回归测试
├── docs/                           # 核心原理、数学公式、架构白皮书与使用指南
└── tools/                          # convert_h3_quant、pinned_memory_patch、切镜/缓存/接缝分析
```

```bash
for f in route3/tests/test_*.py; do PYTHONPATH=. python "$f" || exit 1; done
for f in tests/test_singlepass_accel.py tests/test_safe_corrector.py tests/test_track_e6_wddm_guard.py; do PYTHONPATH=. python "$f" || exit 1; done
python -m py_compile train/*.py
```

---

## 致谢与许可

- **[ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes)**（**Kijai**）：int64-safe per-thread INT8 Triton 量化，以及 SM75–SM120 的 SageAttention2++ 分发约定。
- **ComfyUI / `comfy_kitchen`、Sol-Attn (arXiv:2607.24027)、Sol-H3-VAE**：INT8 ConvRot CUTLASS（含原地残差 epilogue）、`w6a8_int8` / `asym_w4a8_int8`、`rms_adaln`、`sol_attn`，以及 24 层非因果 FP16 视频解码器。
- **[comfyui-minimax-h3-audio-T8](https://github.com/T8mars/comfyui-minimax-h3-audio-T8)**（**T8mars**）：H3 音视频双时钟与 3D 潜空间放大器。

**License**: GPL-3.0-or-later（见 [`LICENSE`](LICENSE)）。

---

> minimax h3.1啥时候来啊，12月期末考试月结束了能来吗
