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
4. **4 相位移位 `3D Morton (4×4×4)`（2A · `sol_morton_curve="auto"|"3d"|"2d_frame"`）**：
   - 对齐官方 `nodes_sparse_attention.py` 的 `4×4×4` VSA 立方体与原作者 `_morton_h3.py` 的 `3d` 曲线。相比原 `2d_frame (1×8×8)`（单块 `256×256 px` 易将发丝/手指均值稀释进背景），`4×4×4` 空间粒度缩小 4 倍至 `128×128 px × 4 帧`，静态背景误差降 **`4.3×`**、快速运动前景同步反超且稀疏度更高。
   - 叠加 4 相位 3D 移位 `(0,0,0), (2,2,2), (1,2,0), (3,0,2)`，每 4 层把空间 128px 缝和时间 4 帧缝全部移入块内部。
5. **官方对齐 `exact_kv_and_audio_q` 与高召回 3D 步表（2B & 2C · [`seamkit_ext/step_schedule.py`](../seamkit_ext/step_schedule.py)）**：
   - 严格对齐官方 `nodes_sparse_attention.py` L94-100：`sink_blocks` 覆盖完整前缀（所有视频 query 100% 精确看文本/参考图/音频），`sink_q` 仅对目标音频行跑全稠密。
   - 新增 **`singlepass_15_kernel_fast`**（推荐主档）：Step 0 保持 100% 全稠密锁构图，Step 1 与 Step 14 末步改用高召回 3D Sol-Attn（`tau=0.75, aug=128, dense_blocks="0-1,48-49"`），单步耗时由 `138s` 降至 `86–90s` 且 128px 块缝更干净；另提供保守档 **`singlepass_15_kernel_safe`**（Step 0+1 保持全稠密，仅替末步）。
6. **中段 `TeaCache` 累计漂移 + 二阶 Chebyshev 外推（`teacache_budget=0.15`）**：
   - 保护前 4 步构图与后 3 步 1080p 精修，仅在步 4–11 按 block-0 累计 L1 漂移隔步跳过 4 步（单步 `~2.3s`），配合内核大刀实现 5s 1080p **`1.503×`** 综合提速与 **`6695 MB`** 低显存。
7. **WDDM 防溢出求解器 + 32GB 工作集保护 + 零 Commit 内存 `SafeCorrector`**：
   - 预算公式 $B_{\text{act}}=\max(2.0\text{ GiB},\;0.88\,V-0.90\text{ GiB})$（8GB 上 `6.14 GiB`），自动在 `{1,2,4,7,14,28}` 选档。
   - [`seamkit_ext/wddm_guard.py`](../seamkit_ext/wddm_guard.py) 在 `OUTER_SAMPLE` 前自动卸载闲置 15GB TE 与 3.4GB VAE 并挂起不兼容异构层的 `aimdo` 编译器护栏。
   - [`safe_corrector.py`](../safe_corrector.py) 支持只读 `mmap_bf16_stream`（`0.00 GiB` Private Commit 内存）+ CUDA 双流异步预取 + `SageAttention2++ (D=64)`（与官方 FP32 余弦 `cos=0.99957`）。

---

## 二、可选原生 CUDA 加速组件（免手动编译，缺编译器自动无损降级）

本仓库 [`csrc/`](../csrc/) 下共含 **3 个独立 CUDA C++17 源码文件**（零 PyTorch C++ ABI 耦合，仅用 `ctypes` C ABI）：

| 可选 CUDA 源文件 | Python 加载器 | 核心作用 | 缺 `nvcc`/MSVC 时的自动降级路径（零报错） |
|---|---|---|---|
| **[`csrc/fused_convrot_cuda.cu`](../csrc/fused_convrot_cuda.cu)** *(v3.1 新增)* | [`seamkit_ext/fused_convrot_ops.py`](../seamkit_ext/fused_convrot_ops.py) | 全寄存器 warp-shuffle `RMS-AdaLN+PhaseGather+ConvRot-256` & `InvPerm+ConvRot-256`（`201–325 GB/s`） | 自动降级回标准 `comfy_kitchen.rms_adaln` + `quantize_int8_rowwise_convrot64` + `_permute_nhd_span_inplace` |
| **[`csrc/rot_lora_cuda.cu`](../csrc/rot_lora_cuda.cu)** | [`rot_lora_ops.py`](../rot_lora_ops.py) | ConvRot-256 旋转域 `INT8 × BF16` 融合 LoRA 下投影（WMMA BF16 Tensor Core） | `cuda` (`.dll/.so`) → `triton` (`@triton.jit`) → `eager` (分块 PyTorch) |
| **[`csrc/swiglu_convrot_cuda.cu`](../csrc/swiglu_convrot_cuda.cu)** | [`seamkit_ext/swiglu_convrot_ops.py`](../seamkit_ext/swiglu_convrot_ops.py) | 单遍共享内存融合 `SwiGLU + ConvRot-256 + INT8` | 优先用已安装 `comfy_kitchen` 原生 `input_act="swiglu"` → `cuda` DLL → 标准 Triton/PyTorch 分块 |

- **自动编译缓存**：若本机装有 `nvcc`（`CUDA_HOME`/`CUDA_PATH` 或 Windows `E:/cuda/bin/nvcc.exe`）及宿主编译器（MSVC `vcvars64.bat` 或 Linux `g++`），首次触发会自动按本机 `sm_XX` 编译缓存至 `build/*_sm<arch>_<sha>.dll/.so`；不装则静默降级，所有节点正常工作。
- **一键自检当前激活后端**：
  ```bash
  PYTHONPATH=. python -c "import rot_lora_ops as r; from seamkit_ext import fused_convrot_ops as f, swiglu_convrot_ops as s; print('fused_convrot:', f.active_backend(), '| rot_lora:', r.get_rot_lora_active_backend(), '| swiglu:', s.active_backend())"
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
├── csrc/                           # 3 个可选原生 CUDA 源码（fused_convrot / rot_lora / swiglu_convrot）
├── seamkit_ext/                    # 融合 ConvRot 封装、Track A2 流式、W6A8 1-shot、步表、TeaCache、渐进分辨率、WDDM 护栏
├── nodes.py / nodes_firstpass.py   # 上下游规划、一采采样
├── nodes_latent_cache.py           # AV latent 存读
├── hardcut_math.py / bridge.py     # 帧网格与 T8 运行时桥
├── train/                          # 自蒸馏教师、train_h3_lora.py（CUDA/ROCm 双栈）、slice_lora_stylekeep.py
├── examples/                       # v3.1 Sulphur-3 单采 1080p 工作流 + v2.9 双采主力工作流 + 归档
├── tests/ & route3/tests/          # GPU 内核单测与全链路回归测试
├── docs/                           # 实测成绩单、内核文档、数学原理公式、架构白皮书与旧版指南
└── tools/                          # convert_h3_quant、pinned_memory_patch、画质/块缝分析工具
```

### 运行测试
```bash
PYTHONPATH=. python tests/test_kernel_surgery_v3.py
PYTHONPATH=. python tests/test_singlepass_accel.py
PYTHONPATH=. python tests/test_track_a3_route3_sol.py
for f in tests/test_track_*.py tests/test_safe_corrector.py tests/test_sol_vae_decode.py; do PYTHONPATH=. python "$f" || exit 1; done
python -m py_compile train/*.py
```
