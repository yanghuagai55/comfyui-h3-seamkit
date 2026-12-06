# v3.1 内核架构、可选 CUDA 编译、节点参考与仓库索引

> 本文档收纳 `comfyui-h3-seamkit` 的全部底层技术细节：**v3.1 SM89 内核大刀原理、可选 `csrc/*.cu` 自动编译与降级说明、21 个 ComfyUI V3 节点一览、仓库目录结构与完整自测命令**。

---

## 一、v3.1 SM89 底层内核手术与注意力架构（零修改 ComfyUI / `comfy_kitchen`）

在 RTX 4060 Laptop 8GB (SM89, 24 SMs, 32 MB L2, 113W TDP) 上经逐算子 CUDA Event 剖析后发现：**98.5% 的 110W 算力已打在 Tensor Core 上**（ComfyUI 框架开销仅 `~1.4%`），`fc1/fc2` 均已触顶 122–124 TOPS 物理功耗墙，真正可切肉的瓶颈集中在 **注意力（占 61%–75%）** 与 **高 token 下的 QKV / 散射抓行 / 逆置换冗余显存往返**。据此落地了以下两档七项改造：

### 第一档 · 100% 数学逐位无损纯 CUDA 内核大刀
1. **W6A8 一次性 GPU INT8 解包 + Track A2 `1-GEMM` 融合头组 QKV（1A）**：
   - `seamkit_ext/quant_fast_ops.py` 在每层首次载入 GPU 时一次性将 6-bit `w6a8_int8` 解包为临时 `TensorWiseINT8Layout`（单步总计仅 `0.15s`，主机内存与 PCIe 仍保持 14.89 GiB 6-bit 省带宽）。
   - Track A2 流式注意力中，原先每 4096-token 切片调 3 次 `[4096, 3584, 5376]` GEMM 会踩中 `comfy_kitchen` CUTLASS 启发式 `sel=c13` 悬崖（算力暴跌至 `77.7 TOPS`）并反复拷贝 `fused`。改为头组内一次性拼出 `[3*width, 5376]` 权重并执行 **单次 `cutlass_int8_dequant`**（`[4096, 10752, 5376]` 命中 `sel=c00` **`122.2 TOPS`**, `1.22×`，`max_abs_diff = 0.0`），彻底消灭 `fused` 拷贝。
2. **自编译 SM89 全寄存器融合内核 DLL（1B & 1C · [`csrc/fused_convrot_cuda.cu`](../csrc/fused_convrot_cuda.cu)）**：
   - 经 `nvcc -arch=sm_89` 编译实现 **0 warnings / 0 bytes stack spill**（40–50 regs/thread），单 CTA 处理一行，`uint4` 128-bit 向量化读 BF16、`uint2` 64-bit 写 INT8，**4 级 Radix-4 Hadamard (`H_256 = H_4^{⊗4}/16`) 全程在寄存器 + `__shfl_xor_sync` 完成（`K <= 8192` 零动态 SMEM，支持 `K <= 25088`）**。
   - **Kernel 1 (`h3_rms_adaln_gather_convrot256_int8`)**：单核完成 `Gather(phase_perm) → RMSNorm → AdaLN → ConvRot-256 → INT8`。`norm1` 直接按 phase-φ Morton 序写出 `x_qdata`（15s `hc=14` 下直接消灭 14 遍 `1.21 GB` 散射抓行！），`norm2` 彻底省掉 BF16 `h_c` 往返；实测 `2048×5376` 达 **`227.7 GB/s`**（`2.42×` vs 2-pass），`8192×512` 达 **`283.9 GB/s`**（`4.38×`）。
   - **Kernel 2 (`h3_gather_convrot256_int8`)**：`sol_attn_chunked` 通过 `defer_inv_perm=True` 让输出 `o_g` 保持 phase-φ 序不还原，由本核在 `out_proj` 量化前边按 `inv_perm` 逆置换读出边完成 ConvRot-256 量化，彻底消灭 phase 1–3 上的 `_permute_nhd_span_inplace`；实测 **`243.9–325.1 GB/s`**（`2.64×`）。
3. **稠密步纯 INT8 `comfy_kitchen.sage_attention` 可选后端（1D · `dense_attn_backend="ck_pure_int8"`）**：
   - 采用 `prequantize_int8_attention` 提前释放 BF16 Q/K/V 控峰值显存；实测相对 FP32 SDPA 精度达 **`cos=0.99987 / RMSE 0.0141`**（比外部 SM89 FP8-PV 精确 `2.4×`），速度基本持平。

### 第二档 · 对接上游作者原理的注意力与步级大刀
4. **对齐作者 PR #117 的 `2d_frame` 默认曲线与可选 `3D Morton`（2A · `sol_morton_curve="auto"|"2d_frame"|"3d"`）**：
   - `auto` 默认对齐上游作者 PR #117 启用 **`2d_frame` (`8×8` 单帧 2D Morton)**，避免 H3 非均匀 `FRAME_PER_TOKEN=(1,4,4,4,4)` 时间网格下 `4×4×4` 3D 立方块横跨 `0.54–0.67s` 导致推镜细竖杆涂抹变形；同时保留 `3d` 选项供静态镜头按需启用。
5. **真 `CONST-2M` 二阶多步 ODE 采样器 + 零 TeaCache 原生减步步表（[`seamkit_ext/const_ode_sampler.py`](../seamkit_ext/const_ode_sampler.py) · [`seamkit_ext/step_schedule.py`](../seamkit_ext/step_schedule.py)）**：
   - **`MiniMaxH3Const2MSampler`**（第 22 个 V3 节点，`const_2m_midpoint | const_2m_heun | ipndm_v2`，严格 1 NFE/步）：在真 `CONST` half-log-SNR $\lambda(\sigma)=\ln\frac{1-\sigma}{\sigma}$ 空间推进二阶多步确定性 ODE（修复 ComfyUI 原生 `dpmpp_2m`/`res_multistep` 硬编码 EDM $-\ln\sigma$ 造成的低 $\sigma$ 尾段过冲），原生兼容 `ModelSamplingAV` 音画 `NestedTensor`，配合 `BasicScheduler(beta, 12 步)` 消除 `simple(shift=12)` 末步 `0.4615→0` 悬崖，零缓存无损减步 20%–27%。
   - **Top-1 默认主档 `singlepass_12_const_safe`**：Step 0 100% 全稠密锁构图，Step 1 / Steps 9–10 / 末步采用**边界稠密（`0-3,46-49`）+ 紧高召回 Sol（`tau=0.90–1.00, aug=64–128`）**，全稀疏步（Steps 1–11）均为全 50 层 `uniform`（彻底取消中段 `u_shape_balanced` `aug=0` 盲区）+ 完整 `sink_q_mode="full"` + **`q_outlier_guard=0.10–0.12` 块内 Query 峰度小目标护栏**（保护远景人脸与灯笼细字）；默认 **`teacache_budget=0.0`（零 TeaCache）**。
   - **Pika H3 Flex 6 步专属档 `singlepass_6_pika_safe`** *(v3.35 新增)*：精准校准官方 6 步 LCM 契约（`ManualSigmas: 1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0`，`video_shift=12 / audio_shift=3`）：Step 0 全稠密锚定构图，Step 1/4/5 边界层 `0-3,46-49` 稠密 + `q_outlier_guard=0.10–0.12`，Step 2–3 中段 `uniform(tau=1.15, aug=64)` 全速推进；配套即用工作流 [`examples/workflow_pika_6step_ref2va_13mp_vsr3k_8gb.json`](../examples/workflow_pika_6step_ref2va_13mp_vsr3k_8gb.json)（4060 实测 5s 真 3K `7m21s`，原生 1080p 15s `S=224,095` 压测 `98.6% SM / 0 spill`）。双采主力工作流已同步适配 7合1 通用单卡 **`H3_T8_Universal_208L_s275.safetensors`**（200 层 DiT `r=64` + 8 层 `token_refiner r=32`, `0 adaln`，全程 `bf16_lora=200/200` 旋转域旁路）。
   - 另保留 15 步金标准 **`singlepass_15_kernel_safe`**（Step 0/1/14 全稠密、全稀疏步 `uniform` + `q_outlier_guard=0.08–0.10` + `sink_q_mode="full"`）与激进极速档 **`singlepass_15_kernel_fast`**。
6. **DnA Source-KV 参考源跨步缓存（[`seamkit_ext/dna_ref_cache.py`](../seamkit_ext/dna_ref_cache.py) · arXiv:2612.06310，v3.35 新增，零新增槽位）**：
   - 通过 `step_cache_mode="dna_ref_auto" | "dna_ref"` 暴露（35 槽位零漂移）：利用 MiniMax-H3 单流序列 `[text | cond/ref_img/ref_audio | audio | video]` 的时间步不对称性，**保持时间步随 $\sigma$ 变化的 `text` 前缀 100% 全活**（零提示词漂移），仅将固定时间步（$t=0.999/1.0$）的参考源段 pre-QKNorm/pre-RoPE `(K_raw, V_raw)` 按 per-token-head 对称 INT8 缓存在主机侧（`1.015 B/elem`, `cos=0.999944`, **0 VRAM**；32GB 内存余量不足时通过 `wddm_guard.system_ram_status()` 自动落盘临时 NVMe `mmap` 并在 `clear()`/退出时清理，含全行内容指纹防脏缓存）。
   - HIT 步完整跳过参考源行的 `norm1 + ConvRot256`、`qkv_proj + LoRA`、`out_proj + LoRA`、`SwiGLU MLP` 以及 **SM89 Sol-Attn 内部参考 Q-blocks（`h3_sm89_sol_mask_q_prefix` 零 MMA 跳过）** / 稠密非对称注意力（`L_q = S_act < L_kv = S`）；`<=8` 步刷新 `{0}`、`>8` 步刷新 `{0, N//2}`。
   - 在 RTX 4060 实测全宽 H3 Block（`H=5376, heads=56, FFN=14336, S=16,384, INT8 ConvRot + A2 FP8-PV`）下：7 条端到端路径全部 **`cos=1.000000`（`rel_L2 <= 0.00081`）**，单块 HIT 实测提速 **`1.11×`（ref 20%）/ `1.30×`（ref 35%）/ `1.41×`（ref 45%）**；`dna_ref_auto` 在参考源占比 `<12%` 时自动零开销透明跳过，多图参考或 `<Video 1>` V2V 自动触发。
7. **可选中段 `TeaCache`（`teacache_budget`，默认已置 `0.0` 关闭）**：
   - 在 Sulphur-3 `shift=12` 15 步单采上，跳过 4–5 步易引起高频细密铁丝断连，已不再作为默认加速方案；仅作为高级可选开关保留给用户按需测试。
8. **WDDM 防溢出求解器 + 32GB 工作集保护 + 零 Commit 内存 `SafeCorrector`**：
   - 预算公式 $B_{\text{act}}=\max(2.0\text{ GiB},\;0.88\,V-1.84\text{ GiB})$（8GB 上 `5.20 GiB`，计入 `async-offload` + `W6A8→INT8` 1-shot 权重缓冲与分配池），自动在均匀头分块 `{2,4,7,14,28}` 选档（5s/10s 1.33MP 保持 `hc=2`，15s 1.33MP / 10s 1080p 自动选均匀 `hc=4`，15s 1080p 自动选均匀 `hc=14`，且同一步内混合稠密+稀疏层强制统一 `hc` 防分配池分裂）。
   - [`seamkit_ext/wddm_guard.py`](../seamkit_ext/wddm_guard.py) 在 `OUTER_SAMPLE` 前自动卸载闲置 15GB TE 与 3.4GB VAE 并挂起不兼容异构层的 `aimdo` 编译器护栏。
   - [`safe_corrector.py`](../safe_corrector.py) 支持只读 `mmap_bf16_stream`（`0.00 GiB` Private Commit 内存）+ CUDA 双流异步预取 + `SageAttention2++ (D=64)`（与官方 FP32 余弦 `cos=0.99957`）。

---

## 二、可选原生 CUDA 加速组件（免手动编译，缺编译器自动无损降级）

本仓库 [`csrc/`](../csrc/) 下共含 **5 个独立 CUDA C++17 源码文件**（零 PyTorch C++ ABI 耦合、零 CUTLASS、零 Triton，仅用 `ctypes` C ABI）：

| 可选 CUDA 源文件 | Python 加载器 | 核心作用 | 缺 `nvcc`/MSVC 或非 SM89 时的自动降级路径（零报错） |
|---|---|---|---|
| **[`csrc/seamkit_sm89_sage.cu`](../csrc/seamkit_sm89_sage.cu)** *(v3.2 SM89 超级大刀)* | [`seamkit_ext/sm89_sage_ops.py`](../seamkit_ext/sm89_sage_ops.py) | 独立 SM89 Dense `P5` (`BQ=64, BK=128, 3 CTA/SM`, 实测 `95.6 TOPS`) + 零 `v_tp` 临时显存融合前端 + 块稀疏引擎 2C (`P3/P5`, 实测 `90.5–95.6 TOPS`, 全 9 核 `REG<=168 / 0 spill`, ~185 KB DLL) | 自动降级回标准 `sageattention` / `ck_pure_int8` 或原生 INT8 引擎 2A |
| **[`csrc/seamkit_sm89_sol.cu`](../csrc/seamkit_sm89_sol.cu)** *(v3.2–v3.35 SM89 超级大刀)* | [`seamkit_ext/sm89_sol_ops.py`](../seamkit_ext/sm89_sol_ops.py) | 独立 SM89 Sol-Attn 全链路 DLL（全 28 核 `REG<=168 / 0 spill`, ~185 KB DLL）：`0 B` 额外显存双模 `sol_producer` (`int8 / fp8_e4m3`) + **零显存块内 Query 峰度小目标自适应护栏 (`prep_apply_q_outlier_guard`，复用 `mPart` 缓冲，6% 远景人脸相对误差 `45% → 0.18–0.32%`)** + **DnA 参考源 Q-block 区间跳过 (`h3_sm89_sol_mask_q_prefix` 零 MMA)** + `sol_route` 零重复计权 + `sol_token_v2` 双模精确逐 token Pass-2 尾部（`tok_delta=0.0`, 相对原版 `cos=0.999995 / rel_L2=0.25%–0.35%`）+ 100% 原生纯 INT8 3-CTA 流水线引擎 2A (`ldmatrix.x4 + d[2][8]` 乒乓 PV) | 自动降级回标准 `comfy_kitchen.sol_attn` / `sol_attn_chunked` |
| **[`csrc/fused_convrot_cuda.cu`](../csrc/fused_convrot_cuda.cu)** *(v3.1 新增)* | [`seamkit_ext/fused_convrot_ops.py`](../seamkit_ext/fused_convrot_ops.py) | 全寄存器 warp-shuffle `RMS-AdaLN+PhaseGather+ConvRot-256` & `InvPerm+ConvRot-256`（`201–325 GB/s`） | 自动降级回标准 `comfy_kitchen.rms_adaln` + `quantize_int8_rowwise_convrot64` + `_permute_nhd_span_inplace` |
| **[`csrc/rot_lora_cuda.cu`](../csrc/rot_lora_cuda.cu)** | [`rot_lora_ops.py`](../rot_lora_ops.py) | ConvRot-256 旋转域 `INT8 × BF16` 融合 LoRA 下投影（WMMA BF16 Tensor Core） | `cuda` (`.dll/.so`) → `triton` (`@triton.jit`) → `eager` (分块 PyTorch) |
| **[`csrc/swiglu_convrot_cuda.cu`](../csrc/swiglu_convrot_cuda.cu)** | [`seamkit_ext/swiglu_convrot_ops.py`](../seamkit_ext/swiglu_convrot_ops.py) | 单遍共享内存融合 `SwiGLU + ConvRot-256 + INT8` | 优先用已安装 `comfy_kitchen` 原生 `input_act="swiglu"` → `cuda` DLL → 标准 Triton/PyTorch 分块 |

- **节点开关 (`sm89_attn_engine`)**：`MiniMaxH3ChunkedSageAttentionPatch` 底部新增可选高级参数 `sm89_attn_engine`（`auto | fp8_pv | native_int8 | off`，默认 `auto`）：
  - `auto`：`seamkit_accel_profile` 为 `safe/fast/extreme` 时在 SM89 上自动开启 `fp8_pv`（Sol 稀疏 P5 + 稠密 P5 + `token_aug` 重构），若 `fp8_pv` 不可用则自动回落 `native_int8`；`profile=off` 或 `H3_SEAMKIT_PATCH=0` 时保持原版链路；
  - `fp8_pv`：强制启用跨动脉 SM89 FP8-PV 双 DLL（100% 兼容原生 W8A8 INT8 与 W6A8 权重）；
  - `native_int8`：强制启用 100% 原生纯 INT8 3-CTA 流水线引擎 2A（零 FP8 路径）；
  - `off`：关闭定制 SM89 注意力 DLL，回退原版 `comfy_kitchen` + `sageattention`。
- **自动编译缓存**：若本机装有 `nvcc`（`CUDA_HOME`/`CUDA_PATH` 或 Windows `E:/cuda/bin/nvcc.exe`）及宿主编译器（MSVC `vcvars64.bat` 或 Linux `g++`），首次触发会自动按本机 `sm_XX` 编译缓存至 `build/*_sm<arch>_<sha>.dll/.so`；不装则静默降级，所有节点正常工作。
- **一键自检当前激活后端**：
  ```bash
  PYTHONPATH=. python -c "import rot_lora_ops as r; from seamkit_ext import fused_convrot_ops as f, swiglu_convrot_ops as s, sm89_sage_ops as sg, sm89_sol_ops as sl; print('sm89_sage:', sg.active_backend(), '| sm89_sol:', sl.active_backend(), '| fused_convrot:', f.active_backend(), '| rot_lora:', r.get_rot_lora_active_backend(), '| swiglu:', s.active_backend())"
  ```
- **手动编译参考（Linux 示例，将 `89` 换为本卡算力如 3090=`86`、4060/4090=`89`、5090=`120`；Windows 需在 x64 Native Tools 命令行加 `-Xcompiler "/utf-8 /MD" -allow-unsupported-compiler` 并输出 `.dll`）**：
  ```bash
  nvcc -O3 -std=c++17 -Xcompiler -fPIC -shared -gencode arch=compute_89,code=sm_89 csrc/fused_convrot_cuda.cu -o build/fused_convrot.so
  nvcc -O3 -std=c++17 -Xcompiler -fPIC -shared -gencode arch=compute_89,code=sm_89 csrc/rot_lora_cuda.cu -o build/rot_lora_cuda.so
  nvcc -O3 -std=c++17 -Xcompiler -fPIC -shared -gencode arch=compute_89,code=sm_89 csrc/swiglu_convrot_cuda.cu -o build/swiglu_convrot.so
  ```

---

## 三、全量节点一览（21 个 V3 节点）

| 类别 | 节点名称 | 核心职责 |
|---|---|---|
| **MiniMax H3 Hard Cut** | `MiniMaxH3ChunkedSageAttentionPatch` | 核心加速补丁：分块 QKV、W6A8 1-shot + `1-GEMM` QKV、SM89 融合 ConvRot DLL、4 相位 3D/2D Morton、Sol-Attn 步表、`TeaCache`、渐进分辨率预览、BF16 LoRA 旁路、Split-Band RoPE、32GB RAM 护栏 |
| | `MiniMaxH3SafeCorrectorLoader` / `Apply` | 8GB 零提交内存流式 Sulphur-3 Corrector（`mmap_bf16_stream` + CUDA 双流预取 + `SageAttention2++ D=64`，与 T8 `H3_CORRECTOR` 互通） |
| | `MiniMaxH3SafeAVDecode` | Sol-H3-VAE / INT8 VAE 安全音视频解码；长片（>630k token）按 5-latent 网格自动分段交叉融合 |
| | `MiniMaxH3StreamingVSRSave` | 流式 `RelayVSR Flash` 逐帧超分并直通 `ffmpeg` 封装 H.264/AAC MP4（额外内存 `< 0.2 GiB`，根治 32GB 宿主机 OOM） |
| | `MiniMaxH3HardCutFirstPassPlan` / `Pass2Plan` | 片长、`17n+5` 帧网格、一采/二采分辨率规划（0.02 MP 步进） |
| | `MiniMaxH3FirstPassSampler` | 可缓存一采采样器 |
| | `MiniMaxH3HardCutUpscale` | 二采执行（单窗或多窗硬切） |
| | `MiniMaxH3AVLatentSave` / `Load` | 冻结联合音视频 Latent 存读 |
| **MiniMax H3 Distill** | `MiniMaxH3TeacherProbe` / `ConditioningDump` / `TeacherLatentDump` / `LatentDownsample2x` | 自蒸馏教师条件与潜空间导出、`z_up` 下采样 |
| | `MiniMaxH3DenseRopePatch` | 教师机稠密 SDPA + 同款 Split-Band RoPE（免新版 `sageattention` API 依赖） |
| **MiniMaxH3/route3** | `Route3AutoMask` / `Apply` / `Assemble` / `Probe` | 前/背景双流稀疏质量守恒实验节点（常规出片用 `ChunkedSage`） |

---

## 四、仓库结构与回归测试

```text
comfyui-h3-seamkit/
├── chunked_sage.py                 # 核心引擎：分块 QKV、1-GEMM、W6A8/BF16 流式、3D/2D Morton、Sol-Attn、显存求解器
├── safe_corrector.py               # 8GB 零提交内存 mmap 流式 SafeCorrector + CUDA 双流异步预取
├── rot_lora_ops.py                 # 旋转域 INT8×BF16 LoRA 加载器（CUDA → Triton → PyTorch 自动降级）
├── sol_vae_decode.py               # Sol-H3-VAE 安全分块解码
├── vsr_stream_save.py              # 流式 RelayVSR Flash 解码直出 MP4（32GB 防内存 OOM）
├── h3_upscale.py                   # 二采执行与 [SeamKit] 遥测日志
├── csrc/                           # 5 个可选原生 CUDA 源码（seamkit_sm89_sage / seamkit_sm89_sol / fused_convrot / rot_lora / swiglu_convrot）
├── seamkit_ext/                    # SM89 双引擎注意力、DnA Source-KV 缓存、融合 ConvRot、Track A2 流式、W6A8 1-shot、CONST-2M、步表、TeaCache、渐进分辨率、WDDM 护栏
├── nodes.py / nodes_firstpass.py   # 上下游规划、一采采样
├── nodes_latent_cache.py           # AV latent 存读
├── hardcut_math.py / bridge.py     # 帧网格与 T8 运行时桥
├── train/                          # 自蒸馏教师、train_h3_lora.py（CUDA/ROCm 双栈）、slice_lora_stylekeep.py
├── examples/                       # v3.35 精简 4 套主力工作流（2 双采 7合1 单卡 + 2 单采 Pika 6步 / Sulphur-3 12步）
├── tests/ & route3/tests/          # GPU 内核单测与全链路回归测试
├── docs/                           # 实测成绩单、内核文档、数学原理公式、架构白皮书与旧版指南
└── tools/                          # convert_h3_quant、pinned_memory_patch、画质/块缝分析工具
```

### 运行测试
```bash
PYTHONPATH=. python tests/test_dna_ref_cache.py
PYTHONPATH=. python tests/test_const_ode_sampler.py
PYTHONPATH=. python tests/test_sm89_integration.py
PYTHONPATH=. python tests/test_sm89_sage_ops.py
PYTHONPATH=. python tests/test_sm89_sol_ops.py
PYTHONPATH=. python tests/test_kernel_surgery_v3.py
PYTHONPATH=. python tests/test_singlepass_accel.py
PYTHONPATH=. python tests/test_track_a3_route3_sol.py
for f in tests/test_track_*.py tests/test_safe_corrector.py tests/test_sol_vae_decode.py; do PYTHONPATH=. python "$f" || exit 1; done
python -m py_compile train/*.py
```
