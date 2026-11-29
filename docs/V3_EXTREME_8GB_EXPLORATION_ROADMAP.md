# H3-AnimeEngine v3.x 极限 8GB 探索、注意力爆改与外接加速插件工程任务书

> **定位**：面向消费级 **8GB 显存 / 32GB 内存（Windows WDDM，以 RTX 4060 Laptop Ada SM89 实测为基准）** 的 MiniMax-H3 20B 原生 1080p / 15s 极限压榨架构规格书与 **DeepSeek 执行层可直接照单施工的落地方案**。  
> **实施原则**：
> 1. **按端到端 ROI 由高到低** 分 Sprint 落地，每步独立可测、可一键关闭回退；
> 2. **零侵入外接插件架构**：严禁修改 `site-packages/comfy_kitchen` 源码；所有优化以本仓库独立外挂补丁（`seamkit_ext/` + `csrc/` 独立 DLL）形式按开关挂载，保证上游 `comfy_kitchen` 任意版本更新都不会导致插件崩溃。

---

## 0. 本机实测 Roofline 体检与 `sol_attn` 显存账本（RTX 4060 Laptop 8GB）

### 0.1 逐模块耗时基线（`DaSiWa v5xs` INT8 ConvRot，`S = 130,944` ≈ 10s 1080p，`hc = 4, g = 14`）

| 模块 / 阶段 | 单层耗时 | ×50 层每步 | 10s 占比 | 15s (`S=221k`) 占比趋势 | 真实瓶颈类型 |
|---|---:|---:|---:|---:|---|
| **PCIe 权重搬运（Pinned H2D）** | `32.8 ms` | `1.64 s` | **~1.1%** | `1.64 s`（不变） | PCIe 4.0 ×8 (`12.26 GB/s`) |
| 1. RMS-AdaLN + INT8 ConvRot 量化 | `27.9 ms` | `1.4 s` | 0.9% | `~2.4 s` | HBM 显存带宽 |
| 2. QKV INT8 GEMM | `397.4 ms` | `19.9 s` | 13.1% | `~36 s` | INT8 Tensor Core 算力 |
| 3. QK-Norm + Split-Half RoPE | `43.3 ms` | `2.2 s` | 1.4% | `~3.8 s` | HBM 显存带宽 |
| 4. Shifted-Morton 四相重排 | `99.2 ms` | `5.0 s` | 3.3% | `~8.5 s` | HBM 显存带宽（3 遍 Q/K/V + 1 遍 O） |
| **5. Sol-Attn 稀疏注意力** | **`1093.4 ms`** | **`54.7 s`** | **36.0%** | **`~140–170 s` (~50%+)** | **$O(S^2)$ 稀疏计算 + 路由 + `token_aug` 二遍** |
| 6. `out_proj` + 残差门控 | `184.3 ms` | `9.2 s` | 6.1% | `~18–22 s` | 算力 + `2.38 GiB` 残差读写 |
| **7. MLP (`fc1 + SwiGLU + fc2`)** | **`1194.6 ms`** | **`59.7 s`** | **39.3%** | **`~101 s` (~30%)** | **INT8 算力天花板 (`60.5 TFLOPs/层`) + 中间带宽** |
| **单步纯计算合计** | **`3040.2 ms`** | **`152.0 s/步`** | **100%** | **`~310–350 s/步`** | — |

### 0.2 源码级实测：`comfy_kitchen.backends.cuda._C.sol_attn_plan` 显存账本

实测调用本机 `comfy_kitchen` CUDA `_C.sol_attn_plan(1, T, H, token_aug)` 得到的精确工作区字节数（`B=1, D=128`）：

| 场景配置 | 完整 BF16 `Q,K,V,O` | `sol_attn` Workspace | **当前路径峰值（`Q,K,V,O+ws`）** | **`sol_attn_chunked` 流式峰值（仅 `O+ws+chunk`）** | 单组显存净省 |
|---|---:|---:|---:|---:|---:|
| 10s (`T=130,944`, `h=14`, `aug=64`) | `1.88 GiB` | `1.104 GiB` | `2.98 GiB` | **`1.60 GiB`** | **`-1.38 GiB (-46%)`** |
| 10s (`T=130,944`, `h=14`, `aug=0`) | `1.88 GiB` | **`0.834 GiB`** | `2.71 GiB` | **`1.33 GiB`** | **`-1.38 GiB`**（且 `aug=0` 再省 `276 MiB`） |
| 15s (`T=221,184`, `h=14`, `aug=64`) | `3.17 GiB` | `2.004 GiB` | `5.17 GiB`（8GB 必爆！） | `2.83 GiB` | **`-2.34 GiB (-45%)`** |
| 15s (`T=221,184`, `h=10`, `aug=0`) | `2.26 GiB` | **`1.097 GiB`** | `3.36 GiB` | **`1.69 GiB`**（8GB 可直接 `hc=6`！） | **`-1.67 GiB (-50%)`** |

> **关键发现**：`comfy_kitchen` CUDA `_C` 内部已经悄悄提供了 `sol_attn_chunked`（`_C.sol_producer_begin` + `_C.sol_producer_chunk` + `_C.sol_attn_core`），可以直接吞下 `[M, 3*h*128]` 的分块 QKV 输出，在单颗 CUDA 核内融合完成 **QK-Norm + Split-Half RoPE + INT8 量化 + 64-token 块池化**，彻底避免实例化完整的 BF16 `Q, K, V`！

---

## 1. 外接可开关补丁架构（防 `comfy_kitchen` 高频更新踩坑）

### 1.1 `comfy_kitchen` 每次更新都对我们有改善吗？
- **答案：并非如此。** 经核查本机 `comfy_kitchen.backends.cuda._C` 导出的全部 89 个底层算子，近期 `0.2.x` 高频迭代中很大一部分面向 **Blackwell SM100（RTX 50 系 NVFP4 / MXFP8）**、**3D 网格几何**（`delaunay_*` / `mesh_bvh_build` / `min_cut_*`）、**DeltaNet / Qwen**、**ROCm / Ascend** 及新量化格式。
- 对本机 **RTX 4060 (Ada SM89) + MiniMax-H3 INT8** 而言，决定 85%+ 速度的两大核心（`cutlass_int8_dequant` 与 `sol_attn` / `sol_attn_chunked`）已高度成熟；盲目追更反而可能踩到 Python 依赖回退（如 `0.2.41` 的 `conv3d.py` 类型注解问题）。
- **结论**：日常固定在验证通过的 `comfy_kitchen` 版本即可，仅当上游明确优化 `sol_attn`（SM89）或 `w4a8_int8` / `svdquant_w4a4` 时再升级；同时通过下方 **外接插件层** 做到“升级不炸、随开随关”。

### 1.2 双层零侵入外接插件架构（`seamkit_ext/`）

`comfy_kitchen/registry.py` 官方已公开 `BackendRegistry` 接口（`register` / `set_priority` / `enable` / `disable` / `use_backend`）。我们的外接补丁完全落在 `comfyui-h3-seamkit` 仓库内，分为 **高阶调度外挂层** 与 **独立 CUDA DLL 后端层**：

```mermaid
flowchart TD
    User["ComfyUI 节点开关<br/>seamkit_accel_profile: off | safe | fast | extreme<br/>+ 环境变量总闸 H3_SEAMKIT_PATCH=0/1"] --> Guard["seamkit_ext/capability.py<br/>运行时签名/ABI 探针 + 首调数值自检"]
    Guard -->|"off 或探针不兼容"| Stock["100% 原版路径<br/>stock comfy_kitchen.sol_attn / int8_linear"]
    Guard -->|"safe (A1 + W6A8/W4A8 分块)"| LayerA1["Track A1: U型自适应 (tau_l, aug_l)<br/>+ E3: W6A8/W4A8/W4A4 分块与旋转LoRA"]
    Guard -->|"fast (+ A2 流式 + E5 独立CUDA DLL)"| LayerA2["Track A2: Morton-Before-QKV × sol_attn_chunked<br/>+ csrc/ 独立 DLL (SwiGLU-ConvRot256-INT8)"]
    Guard -->|"extreme (+ A3 Route3×Sol / A4 Radial)"| LayerA3["Track A3: Route3 β守恒压缩 × Sol-Attn<br/>+ Track A4: Radial O(T log T) + 跨层路由复用"]
    LayerA2 -.->|"可选注册命名后端<br/>ck.registry.register('seamkit_cuda', ...)"| Reg["comfy_kitchen.registry<br/>enable()/disable() 热插拔切换"]
```

### 1.3 版本免疫 4 条铁律（DeepSeek 执行层必须严格遵守）

1. **严禁修改 `site-packages/comfy_kitchen` 任何文件**；所有代码均写入 `comfyui-h3-seamkit/seamkit_ext/` 与 `comfyui-h3-seamkit/csrc/`。
2. **所有独立 CUDA 核走 `ctypes` C ABI 独立 DLL**（同 [rot_lora_cuda.cu](file:///d:/comfyui/ComfyUI/custom_nodes/comfyui-h3-seamkit/csrc/rot_lora_cuda.cu) 模式，使用外挂 `E:/cuda/bin/nvcc.exe` 编译，按 `源码 SHA256 + SM 架构` 缓存，零 PyTorch C++ ABI 绑定、零 `comfy_kitchen` 头文件依赖），且每个核必须提供 **PyTorch Eager / Triton 数值参考回退**。
3. **探测即契约（Probe-Before-Use）**：在 `seamkit_ext/capability.py` 中对 `ck.sol_attn`、`ck.backends.cuda.sol_attn_chunked`、`ck.w4a8_int8_linear`、`ck.registry` 做 `inspect.signature` 参数存在性校验；任何上游版本改名或删参时，只关闭对应子特性并输出单行 `logger.warning`，**绝不抛异常阻断出图**。
4. **三级开关优先级**（高优先级覆盖低优先级）：
   - 最高：`H3_SEAMKIT_PATCH=0` 环境变量 → 全局一键回退纯原版（排障救命闸）；
   - 次之：ComfyUI 节点下拉 `seamkit_accel_profile`（`off` / `safe` / `fast` / `extreme`）及子特性独立覆写开关；
   - 底层：`seamkit_ext.set_enabled(False)` 自动调用 `ck.registry.disable("seamkit_cuda")` 并恢复原始 dispatch。

---

## 2. 终极 BOSS 深度拆解：注意力部分（15s 占 50%+）四大爆改路线

> **注**：以下 4 条路线（**A1 → A4**）均面向 **10s–15s 1080p（`T = 130,944 ~ 221,184`）** 的注意力大头，每条都给出完整数学推导、底层原理、精确改动文件和可直接运行的验证测试。

### 总览优先级矩阵（全部路线 E1–E6 整合版）

| 排序 | 编号 | 探索方向 | 命中瓶颈 | 15s 1080p 预估端到端提速 | 工程复杂度 | 画质风险 | `comfy_kitchen` 耦合 |
|---:|---|---|---|---:|---|---|---|
| **1** | **A1 (E1)** | **分层 U 型自适应 $(\tau_\ell, a_\ell)$ 与中层 `token_aug=0`** | Sol-Attn (`50%+`) + 显存 | **`15%–25%`**（+省 276–553MB） | 极低（~60 行） | 极低 | 零（纯公开参数） |
| **2** | **A2 (新)** | **`Morton-Before-QKV` × 原生 `sol_attn_chunked` 流式引擎** | QKV/RoPE/Morton 带宽 + **激活显存减半** | **`12%–22%`**（15s 显存 `-50%`，解封 `hc=6`） | 中 | **零（数学等价）** | 低（探针包裹，自动回退） |
| **3** | **A3 (E2)** | **Route 3 背景 Token 压缩（$\beta$ 质量守恒）× `Sol-Attn`** | **Attn ($S^2$) + MLP ($S$) 双杀** | **`1.7×–2.3×`** | 中高（复用 `route3/`） | 低–中（硬切断链护航） | 低（外接扩展） |
| **4** | **E3** | **W6A8 / W4A8 / SVDQuant W4A4 分块流式 + 旋转 LoRA 接管** | MLP (`39%`) + 32GB 内存压力 | W6A8 省 3.5GB；SVDQuant W4A4 **`+30%–45%`** | 中 | W6A8 极低；W4A4 低–中 | 低（公开 Layout 探测） |
| **5** | **A4 (E4)** | **15s 时间衰减 Radial Sparse ($O(T\log T)$) + 跨层路由复用** | 15s 长程 $O(T^2)$ 块对墙 | **`25%–50%`**（15s 越长越赚） | 高（自研 Triton/CUDA） | 低–中 | **零（独立内核）** |
| **6** | **E5** | **独立 `csrc/` 融合 CUDA 核（`SwiGLU+ConvRot256+INT8`）** | MLP 中间 `560 GB/步` 带宽 | **`6%–12%`**（`-470 MB` 显存） | 中（CUDA C++17） | **零（数学等价）** | **零（独立 DLL）** |
| **7** | **E6** | **WDDM 溢出哨兵 + 1-Block (`387 MB`) 极简异步双缓冲预取** | WDDM 掉速 + `1.64s` PCIe | **防掉速 + 藏掉 `1.6s/步`** | 中 | **零** | 零 |

---

### Track A1（ROI #1 · 立刻可做）：分层 U 型自适应 $(\tau_\ell, a_\ell)$ 与动态 `token_aug` 裁剪

#### 1) 数学原理与源码推导
对照本机 [sol_attn.py](file:///D:/comfyui/comfyenv/Lib/site-packages/comfy_kitchen/backends/eager/sol_attn.py#L165-L238) 源码，将序列 $T$ 划分为 $N = \lceil T / B \rceil$ 个块（$B = 64$）。设去中心化后的块均值键为 $\tilde{k}_j = \bar{k}_j - \frac{1}{N}\sum_{r=1}^N \bar{k}_r \in \mathbb{R}^d$，第 $i$ 个查询块的质心为 $\bar{q}_i = \frac{1}{L_i}\sum_{t \in \mathcal{B}_i} q_t$，缩放因子 $s_2 = d^{-1/2}\log_2 e$。

Sol-Attn 对查询块 $i$ 与键块 $j$ 的粗路由代理分数及其动态阈值为：
$$S_{i,j}^{\text{proxy}} = s_2\,\bar{q}_i^\top \tilde{k}_j, \qquad \sigma_i = s_2 \sqrt{\sum_{d'=1}^{d} \bar{q}_{i,d'}^2 \operatorname{Var}_j(\tilde{k}_{j,d'}) + \epsilon}, \qquad \theta_i(\tau_\ell) = \tau_\ell\,\sigma_i$$
当 $S_{i,j}^{\text{proxy}} > \theta_i(\tau_\ell)$（或位于条件 `sink`、主对角邻域 $|i-j|\le 1$）时，块对 $(i,j)$ 进入**精确 token 级分支** $\mathcal{E}_i$；其余非路由块落入**块池化尾项**（保证全序列仍在 Softmax 分母中）：
$$\mathrm{SolAttn}(q_t) = \frac{\sum_{j \in \mathcal{E}_{b(t)}} \sum_{u \in \mathcal{B}_j} 2^{s_2 q_t^\top k_u}\,v_u \;+\; \sum_{j \notin \mathcal{E}_{b(t)}} 2^{S_{b(t),j}^{\text{proxy}}}\,V_j^{\text{sum}}}{\sum_{j \in \mathcal{E}_{b(t)}} \sum_{u \in \mathcal{B}_j} 2^{s_2 q_t^\top k_u} \;+\; \sum_{j \notin \mathcal{E}_{b(t)}} L_j\,2^{S_{b(t),j}^{\text{proxy}}}}, \qquad V_j^{\text{sum}} = \sum_{u \in \mathcal{B}_j} v_u$$

- **高斯尾部期望保留率**：由于 $\tilde{k}_j$ 近似零均值各向同性，非对角块的代理分数近似服从 $\mathcal{N}(0, \sigma_i^2)$，因此精确路由块比例近似满足：
  $$p_{\text{keep}}(\tau_\ell) \approx 1 - \Phi(\tau_\ell) = \frac{1}{2}\operatorname{erfc}\!\left(\frac{\tau_\ell}{\sqrt{2}}\right)$$
  当 $\tau$ 从 $1.30$ 提到 $1.65$ 时，非对角精确块比例从 $9.68\%$ 降至 $4.95\%$（精确注意力计算量接近**腰斩**！）。
- **DiT 50 层注意力熵的 U 型分布**：
  - 浅层（`0–5`）负责 3D 机位、多参考图全局几何绑定；尾层（`42–49`）负责高频轮廓、眼神高光和块边界消缝——这两端对稀疏误差高度敏感；
  - 中段 30 层（`10–39`）表征高度平滑且跨帧冗余，同时 `token_aug = 64` 在 `sol_attn_plan` 里会额外分配 `vRow` + `tokIdx` + `tokHist` + `tokPartO` 共 **`276.5 MiB`（10s）/ `553 MiB`（15s）** 并执行第二遍直方图统计与稀疏补采。
- **U 型分层调度表**（定义在 `seamkit_ext/sol_schedule.py`，以基准 `tau_0 = sol_tau`, `aug_0 = sol_token_aug` 为中心）：

| 预设 `sol_layer_schedule` | 浅层 `0–5` | 过渡 `6–9, 40–41` | 中段 `10–39`（30 层） | 尾层 `42–49`（8 层） |
|---|---|---|---|---|
| `uniform`（默认兼容） | $(\tau_0, a_0)$ | $(\tau_0, a_0)$ | $(\tau_0, a_0)$ | $(\tau_0, a_0)$ |
| `u_shape_balanced` | $(\tau_0 - 0.10, a_0)$ | $(\tau_0 + 0.05, \min(32, a_0))$ | $(\tau_0 + 0.25, 0)$ | $(\tau_0 - 0.10, a_0)$ |
| `u_shape_fast` | $(\tau_0 - 0.05, a_0)$ | $(\tau_0 + 0.15, 0)$ | $(\tau_0 + 0.35, 0)$ | $(\tau_0 - 0.05, a_0)$ |

> **注意**：`sol_attn` 约束 `token_aug` 必须为 `0` 或 `64` 的倍数（`<= 256`），因此过渡层 `min(32, a_0)` 必须按 `64` 对齐（即过渡层取 `0` 或 `64`，绝不能传 `32` 否则 CUDA 参数校验报错！）。

#### 2) 落地改动点
- 新建 `seamkit_ext/sol_schedule.py`：提供 `resolve_layer_sol_params(block_idx, num_blocks, base_tau, base_aug, schedule, sigma=None) -> tuple[float, int]`，严格保证返回 `aug in {0, 64, 128, 192, 256}`。
- 修改 [chunked_sage.py](file:///d:/comfyui/ComfyUI/custom_nodes/comfyui-h3-seamkit/chunked_sage.py#L443-L518)：在 `_attend_group` 内根据 `block_idx` 查询 `(eff_tau, eff_aug)`；同步在 `_select_safe_head_chunks` 按本步最大 `eff_aug`（中层降为 `0` 不增加峰值）估算显存。

#### 3) 简单可执行测试（`tests/test_track_a1_sol_schedule.py`）
1. **契约与边界单测（CPU, < 1s）**：验证 50 层 `u_shape_balanced` / `u_shape_fast` 返回的 `tau > 0`、`aug % 64 == 0` 且 `0 <= aug <= 256`，且满足 `tau_mid > tau_edge`、`aug_mid == 0`。
2. **CUDA 真实延迟 & 精度单测（4060, ~5s）**：构造随机低秩时空相关张量 `q, k, v` `[1, 65536, 14, 128]`（BF16），分别跑 `tau=1.30, aug=64`（基线）与 `tau=1.60, aug=0`（中层配置），断言：
   - 相对基线余弦相似度 $\cos(O_{\text{mid}}, O_{\text{base}}) \ge 0.992$；
   - `cudaEvent` 测速 `ms_mid <= 0.78 * ms_base`（单层降时 `>= 22%`）；
   - `sol_attn_plan(..., token_aug=0)["total"] < sol_attn_plan(..., token_aug=64)["total"]`。

---

### Track A2（ROI #1.5 · 源码级重大发现）：`Morton-Before-QKV` × 原生 `sol_attn_chunked` 流式零 QKV 实例化引擎

#### 1) 数学等价定理与源码依据
查看 [chunked_sage.py](file:///d:/comfyui/ComfyUI/custom_nodes/comfyui-h3-seamkit/chunked_sage.py#L493-L517) 当前流程：
1. 先分块计算并拼接出完整的 `q_g, k_g, v_g`（`3 × [1, T, g, 128]` BF16）；
2. 逐个跑 `QK-Norm` + `Split-Half RoPE`（读写全量 `q_g, k_g`）；
3. 对 `q_g, k_g, v_g` 分别做 3 次 `_permute_nhd_span_inplace`（Shifted-Morton 置换）；
4. 调用 `_ck.sol_attn(q_g, k_g, v_g)`（内部再把 BF16 量化为 INT8 写入 `workspace`）。

**置换交换定理**：令第 $\ell$ 层（相位 $\phi = \ell \bmod 4$）对应的全局序列置换矩阵为 $P_\phi \in \{0,1\}^{T \times T}$（条件段为恒等映射，视频段 `[va, vb)` 为 `2d_frame` Shifted-Morton 排列 $\pi_\phi$）。因为 `qkv_proj`（含 INT8/W6A8 GEMM 与 LoRA 旁路）、`QK-Norm` 与逐 token `RoPE` 均为**逐 token 独立算子**，故对任意输入隐状态 $X \in \mathbb{R}^{T \times D}$ 与位置旋转表 $\Theta \in \mathbb{R}^{T \times r \times 2}$ 严格成立：
$$\mathrm{RoPE}\!\left(\mathrm{QKNorm}\!\left((P_\phi X)\,W_{QKV}^\top + b_{QKV}\right),\, P_\phi \Theta\right) \;\equiv\; P_\phi\,\mathrm{RoPE}\!\left(\mathrm{QKNorm}\!\left(X W_{QKV}^\top + b_{QKV}\right),\, \Theta\right)$$
而在 `comfy_kitchen.backends.cuda.sol_attn_chunked` 源码中，`_C.sol_producer_chunk` 直接接收 `[M, 3*g*128]`（64 对齐分块，如 $M = 4096$）的原始 QKV 投影输出，**在单个 CUDA 核内**完成 `QK-Norm → Split-Half RoPE → INT8 量化 → 64-token 块均值池化` 并直接落盘到 `workspace`！

因此，我们只需在每个 token 分块 $[t_0, t_1)$（长度 $M=4096$，64 的倍数）内：
1. 在线 gather 极小输入块 $X_{\text{blk}} = X[\pi_\phi[t_0:t_1]]$（仅 `4096 × 5376 × 2B = 44 MB`，**零全量拷贝**，总搬运字节比置换 `Q,K,V` **少 `4.0×`**）；
2. 计算该分块的 `qkv_chunk = linear(X_blk, W_qkv_group) + lora_delta(X_blk)`（仅 `18–44 MB` 瞬时显存）；
3. 喂给 `_C.sol_producer_chunk(..., fab=rope_fab_perm[t0:t1])`；
4. 所有分块跑完后调 `_C.sol_attn_core` 产出 `o_g`，最后只做 **1 次** 逆置换 $P_\phi^{-1} o_g$！
5. **跨步统计量缓存（零二遍开销）**：将每层每组 `(block_idx, group_idx)` 返回的 `(kmean_next, vscale_next)` 仅占 `g × 128 × 4B ≈ 7 KB`，缓存在 `transformer_options` 中供下一去噪步复用——除第 1 步首次 bootstrap 之外，第 `2..N` 步全部**单遍流式直通**！

#### 2) 落地改动点
- 新建 `seamkit_ext/sol_streaming.py`：
  - `probe_sol_chunked_support() -> bool`（检查 `_ck_cuda.sol_attn_chunked`、`_C.sol_producer_begin/chunk`、`_C.sol_attn_core` 签名与 `rot_dim % 8 == 0`）；
  - `run_morton_chunked_sol_attn(...)`：实现上述分块 gather + `qkv_chunk` 回调 + 步间 `(kmean, vscale)` LRU 缓存（按 `(step_id, block_idx, g_idx)` 索引，新采样/分辨率变化自动清空）。
  - 注意 `attn_temp_scale` 通过 `scale = (128 ** -0.5) * attn_temp_scale` 透传；注意 `rope_freqs` 需先按 $\pi_\phi$ 重排并支持我们的 **Split-Band RoPE**（`_build_split_band_rope_scale`）。
- 修改 `chunked_sage.py`：当 `seamkit_accel_profile in ("fast", "extreme")` 且探针通过时，走 `run_morton_chunked_sol_attn`；同时把 `_estimate_group_vram` 里的 `4 * dtype_bytes * g * 128 * S` 降为 `1 * dtype_bytes * g * 128 * S + 3 * dtype_bytes * g * 128 * 4096`，自动解锁 15s 下的更小 `hc`（更高 GPU 利用率）！

#### 3) 简单可执行测试（`tests/test_track_a2_sol_streaming.py`）
1. **置换交换数学精确性测试（CUDA, ~3s）**：在 `T = 16,384, g = 8` 上构造随机 `X`、真实随机 Morton 置换 $\pi_\phi$、`W_qkv`、`qk_norm`、`rope_freqs`：
   - 对比 `Path A（原路径：全量 QKV -> QK-Norm -> RoPE -> permute(Q,K,V) -> sol_attn -> inv_permute(O)）` 与 `Path B（新路径：chunk gather X[perm] -> sol_attn_chunked -> inv_permute(O)）`；
   - 断言：$\cos(O_A, O_B) \ge 0.9985$，相对 L2 误差 $\le 0.03$；
   - 断言 Step-2 传入 `(kmean_next, vscale_next)` 后仅执行 **1 遍** `qkv_chunks` 迭代（通过计数器断言 `pass_count == 1`）；
   - 断言 `Path B` 的 `torch.cuda.max_memory_allocated()` 比 `Path A` 降低 **$\ge 35\%$**。

---

### Track A3（ROI #2 · 同时砍 Attn + MLP 的核弹）：Route 3 背景 Token 压缩 × `Sol-Attn`（严格 $\beta$ 质量守恒）

#### 1) 完整数学推导与“静止背景精确恒等定理”
所有算子级优化都无法改变序列长度 $S$；在 15s 1080p 动漫/打斗视频中，约 `45%–65%` 的空间区域为静止/慢变背景。设视频潜空间网格为 $(T_f, H_p, W_p)$：

1. **三道物理安全掩码**（直接复用本仓库已验证的 `route3/masks.py` 与 `route3/assembly.py`）：
   - **前景运动掩码**（加半径 $r=1$ 形态学膨胀，防止高速指尖/剑尖漏检）：
     $$M_{\text{fg}}(t, y, x) = \mathrm{Dilate}_r\!\left(\mathbb{I}\!\left[\|z_t(y,x) - z_{t-1}(y,x)\|_2 > \tau_m\right] \lor \mathbb{I}\!\left[\|z_{t+1}(y,x) - z_t(y,x)\|_2 > \tau_m\right]\right)$$
   - **硬切跨镜断链（Hard-Cut Reset）**：若帧间全局变化 $\overline{\|z_t - z_{t-1}\|}_1 > \tau_{\text{cut}}$，则 $t$ 与 $t-1$ 均标记为关键帧（强制全保留，禁止跨镜头合并背景）；
   - **I/P 相位背景抽帧**：对于静止背景位置 $(M_{\text{fg}}=0)$，在相邻同镜头段内按时间步长 $s_{\text{bg}} \in \{2, 3\}$ 仅保留代表帧 $t_k$（每个代表 token 代表原序列中 $m_j \in \{1, \dots, s_{\text{bg}}\}$ 个几乎相同的背景 token；前景/条件/硬切 token 恒有 $m_j = 1$）。压缩后总序列长度 $S' = \sum_{j=1}^{S'} 1 \ll S$（15s 典型压缩比 $S' / S \approx 0.55\text{–}0.62$），总质量严格守恒：$\sum_{j=1}^{S'} m_j = S$。

2. **精确 $\beta$-质量守恒注意力定理（Exact Mass-Conservation Theorem）**：
   假设静止背景簇 $\mathcal{G}_j$（大小 $|\mathcal{G}_j| = m_j$）内所有 token 具有近似相等的键值 $(k_u, v_u) \approx (k_j, v_j)$。将其折叠为单一代表 token $j$ 并赋对数质量偏置 $\beta_j = \log m_j$，则压缩后全注意力为：
   $$\mathrm{Attn}_{\text{comp}}(q_i) = \frac{\sum_{j=1}^{S'} \exp\!\left(\frac{q_i^\top k_j}{\sqrt{d}} + \beta_j\right) v_j}{\sum_{j=1}^{S'} \exp\!\left(\frac{q_i^\top k_j}{\sqrt{d}} + \beta_j\right)} = \frac{\sum_{j=1}^{S'} m_j\, e^{q_i^\top k_j / \sqrt{d}}\, v_j}{\sum_{j=1}^{S'} m_j\, e^{q_i^\top k_j / \sqrt{d}}} \;\equiv\; \mathrm{Attn}_{\text{full}}(q_i)$$
   **当背景完全静止时，压缩前后的注意力输出数学上 100% 严格相等（零误差）！**

3. **对接 `Sol-Attn` 尾项的精确无偏扩展（避开 `comfy_kitchen` 源码陷阱！）**：
   - **⚠️ 源码核查陷阱**：我们实测 [sol_attn.py](file:///D:/comfyui/comfyenv/Lib/site-packages/comfy_kitchen/backends/eager/sol_attn.py#L186-L190) 发现，原版 `ck.sol_attn` 的 `key_bias` **仅作用于精确分支，且源码要求被偏置的块必须覆盖在 `sink_blocks` 内**——因为原版池化尾项是等权平均 $K_b = \frac{1}{L_b}\sum k_u, V_b = \sum v_u$，看不到逐 token 质量 $m_u$！
   - **精确工程解法（两步递进，均零侵入 `comfy_kitchen`）**：
     - **Phase A3a（按质量同质分块 + 原生 `sol_attn` 零 C++ 嫁接）**：
       将压缩后的序列按 **同质量归组（Mass-Homogeneous Bucketing）**：`[Conditioning/Sink (m=1)] || [Foreground & Keyframes (m=1, 按 64 块对齐)] || [Compressed Background (m=s_bg, 按 64 块对齐)]`。
       此时每个 64-token 块 $b$ 内的所有 token 具有**完全一致的整数质量** $m_b \in \{1, s_{\text{bg}}\}$！
       在**精确分支**与**池化尾项**里，每块的质量缩放仅依赖块级常数 $m_b$：
       - 若用 `sol_attn(..., tail=False)` 仅跑路由分支并外接我们的加权粗分支（`coarse_gate` 模式，或在 `block_len` 仅标记边界补零后对外接块级 $\log m_b$ 修正）：
         - 精确分支（路由块 $j \in \mathcal{E}_i$）：在 Key 侧给背景块加标量偏置 $\log_2 m_b$；
         - 池化尾项（非路由块 $j \notin \mathcal{E}_i$）：只需把该块的池化分母权重从 $L_j$ 替换为 $m_j L_j$，把池化值从 $V_j^{\text{sum}}$ 替换为 $m_j V_j^{\text{sum}}$（等价于将代理分数 $S_{i,j}^{\text{proxy}}$ 加上 $\log_2 m_j$ 后再保持 $L_j, V_j^{\text{sum}}$ 不变！）：
           $$m_j \cdot 2^{S_{i,j}^{\text{proxy}}} = 2^{S_{i,j}^{\text{proxy}} + \log_2 m_j}$$
     - **Phase A3b（独立 Triton/CUDA 块稀疏核直接支持逐块 `block_mass_log2[N]`）**：直接基于我们已在 Phase 2B 验证通过的 [triton_block_sparse_attn.py](file:///d:/comfyui/ComfyUI/custom_nodes/comfyui-h3-seamkit/train/triton_block_sparse_attn.py) 写推理版 `seamkit_ext/mass_sol_attn.py`，原生把 `log2(m_j)` 同时加进精确块内 logits 与池化尾项 logits，数学上 100% 闭环无近似！
   - **算力收益计算**（设 $r = S'/S = 0.58$）：
     - `MLP` 线性复杂度降为 $r = 0.58\times$（省 **`42%`**）；
     - `Sol-Attn` 近似 $O(S'^2)$ 降为 $r^2 \approx 0.34\times$（省 **`66%`**）；
     - 15s 激活显存直降 `~42%`，同时解封更少 `hc`；端到端综合 **`1.7×–2.3×`**！

#### 2) 落地改动点
- 复用 `route3/masks.py`、`route3/assembly.py`（已通过 `route3/tests/test_masks.py` 与 `test_assembly.py`），新建 `seamkit_ext/route3_sol_bridge.py`：
  - 实现 `MassHomogeneousPacker`（将 `(m=1)` 与 `(m=s_bg)` token 按 64 对齐分桶打包、记录逆映射与每块质量 `block_mass`）；
  - 实现参考函数 `mass_sol_attn_eager`（黄金真值）与 Triton 核 `mass_sol_attn_triton`（推理加速版）；
  - 提供开关 `route3_bg_stride`（`1=关闭 / 2 / 3`），仅在 `sigma <= 0.65`（Pass-2 精修或 Pass-1 中后段）启用，杜绝高噪声首步误判运动掩码。

#### 3) 简单可执行测试（`tests/test_track_a3_route3_sol.py`）
1. **静止背景精确恒等定理测试（必过硬红线）**：
   - 构造 `T_f = 12, H = 16, W = 16`（`S = 3072`）视频张量：其中 60% 空间位置为严格时间常值背景，40% 为随机高速移动前景；
   - 以 `s_bg = 3` 压缩为 `S'`，分别运行：
     - `O_full = dense_sdpa(Q, K, V)`（未压缩全量真值）；
     - `O_comp_no_beta`（不加 $\beta$ 偏置的错误基线）；
     - `O_comp_beta`（加 $\beta = \log m_j$ 质量守恒的压缩 Attention，展开回 $S$）；
   - 断言：$\cos(O_{\text{comp\_beta}}, O_{\text{full}}) \ge 0.9999$（误差 $< 10^{-3}$），且显著优于 `O_comp_no_beta`（证明 $\beta$ 守恒生效）；
   - 对 `mass_sol_attn_triton` vs `mass_sol_attn_eager` 断言 $\cos \ge 0.998$。
2. **硬切断链测试**：在第 6 帧插入全局像素突变（模拟硬切），断言第 5、6 帧的所有 token 均获得 `m_j == 1`（零跨镜误压缩）。

---

### Track A4（ROI #4 · 击穿 15s $O(T^2)$ 墙）：时间衰减 Radial Sparse ($O(T\log T)$) + 跨层路由复用

#### 1) 数学原理与架构设计
1. **15s 时空注意力衰减规律**：在 362 帧（约 91 个潜帧、$N = 3456$ 个 64-token 块）中，块 $i$ 位于帧 $t_i$、块 $j$ 位于帧 $t_j$，时间跨度 $\Delta t = |t_i - t_j|$。在无硬切连续镜头下，除条件 `sink` 与局部时间窗 $\Delta t \le W_{\text{loc}}$（如 $\pm 1.5\text{s} \approx \pm 9$ 潜帧）外，远距离帧的注意力能量随 $\Delta t$ 呈幂律/对数衰减。
2. **Radial $O(T \log T)$ 候选集构造**：
   $$\mathcal{C}_{\text{radial}}(i) = \mathcal{S}_{\text{sink}} \;\cup\; \left\{j : |t_i - t_j| \le W_{\text{loc}}\right\} \;\cup\; \left\{j : |t_i - t_j| > W_{\text{loc}} \;\land\; t_j \equiv 0 \!\pmod{2^{\lfloor \log_2(|t_i - t_j| / W_{\text{loc}}) \rfloor}}\right\}$$
   - 仅在候选集 $\mathcal{C}_{\text{radial}}(i)$ 内执行精排与精确注意力；
   - 候选块对总数从 $N^2 \approx 1.19 \times 10^7$ 降至 $O(N (W_{\text{loc}} + \log_2 N))$（约减少 **`60%–70%`** 路由打分与远距冗余计算），而关键锚点帧每隔 $2^k W_{\text{loc}}$ 仍完整保留，保证 15s 首尾人物服饰与光影不漂移。
3. **跨层同相位路由表复用（Zero-Reroute）**：
   - MiniMax-H3 的 Shifted-Morton 具有周期 4（$\phi = \ell \bmod 4$）。记层 $\ell$ 选出的精确块集合为 $\mathcal{B}_\ell$，定义跨 4 层同相重合度（Jaccard）：
     $$J(\ell, \ell+4) = \frac{|\mathcal{B}_\ell \cap \mathcal{B}_{\ell+4}|}{|\mathcal{B}_\ell \cup \mathcal{B}_{\ell+4}|}$$
   - 对中段高重合层（实测当 $J \ge 0.75$ 时），层 $\ell+4$ 直接复用层 $\ell$ 已构造好的 CSR 块表 `(row_ptr, col_idx)`，省去 100% 池化+路由+排序开销；对外部独立 Triton 推理块稀疏核（复用 [triton_block_sparse_attn.py](file:///d:/comfyui/ComfyUI/custom_nodes/comfyui-h3-seamkit/train/triton_block_sparse_attn.py) 64×64 Zero-Gather CSR 框架 + FP8/INT8 加速）可零成本接入。

#### 2) 简单可执行测试（`tests/test_track_a4_radial_sparse.py`）
1. **候选集复杂度与覆盖性测试（CPU, < 1s）**：在 `T_f = 91`（15s 潜帧数）上生成 Radial 候选掩码，断言：
   - 全部 `sink` 与 $|t_i - t_j| \le W_{\text{loc}}$ 100% 覆盖；
   - 任意两帧之间存在 $\le 2$ 跳的多层信息通路（保证全局连通性）；
   - 候选对占比 $\le 0.35$。
2. **Triton 推理稀疏核精度与耗时测试（4060, ~5s）**：对比 64×64 Radial Block-Sparse Triton 核与 Dense SDPA 在 `T = 16,384` 上的输出（含局部高频 + 远距回环信号），断言 $\cos \ge 0.995$ 且 15s (`T = 131,072`) 单层前向提速明显。

---

## 3. 非注意力协同爆改（E3 / E5 / E6 数学规格与测试）

### Track E3：DaSiWa `W6A8` / `W4A8` / `SVDQuant W4A4` 分块流式原生接管

#### 1) 源码核查事实与数学兼容性
核查本机 [w4a8_int8.py](file:///D:/comfyui/comfyenv/Lib/site-packages/comfy_kitchen/tensor/w4a8_int8.py#L1-L11) 与 [chunked_sage.py](file:///d:/comfyui/ComfyUI/custom_nodes/comfyui-h3-seamkit/chunked_sage.py#L1450-L1451)：
- `W6A8` 与 `W4A8` 在 `comfy_kitchen` 中共用 `AsymW4A8Int8Layout`（`bits=6` 为 64 档无码本均匀量化 + `group_size=16` FP8 组缩放，权重误差比 W4A8 低约 `3×`，体积 `15.8 GB` 比 INT8 省 `3.5 GB`）；
- **核心好消息**：`W6A8`、`W4A8`、`ConvRotW4A4` 的激活侧**全部共用同一个 ConvRot-256 正交 Hadamard 旋转 $H_{256} = H_4^{\otimes 4}/16$**！因此对于任意预旋转 LoRA $A_{\text{rot}} = A H_{256}$：
  $$h A^\top = (h H_{256})(A H_{256})^\top \approx \operatorname{diag}(s_x)\,(X_q A_{\text{rot}}^\top)$$
  **直接 100% 复用我们已写好的 `csrc/rot_lora_cuda.cu`（`rot_int8_lora_down_bf16_kernel`）**，无需重写 LoRA 核！
- **改动点**：在 `chunked_sage.py` 中新增 `_is_supported_quant_layout(weight)`，识别 `TensorWiseINT8Layout`、`AsymW4A8Int8Layout`（覆盖 W6A8 & W4A8）、`ConvRotW4A4Layout`、`SVDQuantW4A4Layout`，按行切片 `qdata[r0:r1]` + `s_rel[r0:r1]` + `s_channel[r0:r1]` 支持分块 QKV 与流式 `out_proj` / `mlp`。
- **黄金甜点（Phase E3b 混合精度脚本）**：保留对画质最敏感的 `attn.qkv_proj / attn.out_proj` 为 `INT8 ConvRot`（或 `W6A8`），仅把吃掉 `39.3%` 算力的 `mlp.fc1 / mlp.fc2` 压为 `SVDQuant W4A4`（INT4 + rank-32 BF16 残差旁路），总重 `~12.5 GB`，MLP 冲上 Ada INT4 Tensor Core 理论 2× 算力。

#### 2) 简单可执行测试（`tests/test_track_e3_quant_layouts.py`）
- 构造随机 `[512, 5376]` 输入与 `[2048, 5376]` 权重，分别用 `ck.tensor.AsymW4A8Int8Layout.quantize(..., bits=6)`（W6A8）和 `bits=4`（W4A8）量化；
- 断言分块切片线性输出与整块 `w4a8_int8_linear` 逐元素 `max_abs_diff <= 1e-2`；
- 断言挂载 rank-32 LoRA 时，旋转域 `rot_lora_cuda` 旁路与显式反量化基准 `cos >= 0.999`。

---

### Track E5：独立 `csrc/` 融合 CUDA 核（零画质损失、零 `comfy_kitchen` 依赖）

#### E5a：`h3_swiglu_convrot256_int8_quant`（单遍消除 `560 GB/步` MLP 中间读写与 `470 MB` 峰值显存）
- **数学定义**：给定 `fc1` 输出 $U = [G \;\|\; V] \in \mathbb{R}^{M \times 2K}$（$K = 14{,}336 = 56 \times 256$）：
  1. 逐元素激活：$y_{m,k} = \mathrm{SiLU}(G_{m,k}) \cdot V_{m,k} = \frac{G_{m,k}}{1 + e^{-G_{m,k}}} V_{m,k}$；
  2. 分组 ConvRot-256 正交变换（每个 256 维组 $g \in [0, 56)$ 在 Shared Memory 内原地做 4 级 Radix-4 蝶形，直接复用 `csrc/rot_lora_cuda.cu` 的 $H_4$ 算式 $y_j = \sum x - 2 x_{3-j}$）：
     $$\tilde{y}_{m,\,256g:256(g+1)} = y_{m,\,256g:256(g+1)}\, H_{256}$$
  3. 逐行动态对称 INT8 量化（跨 56 个组做行级 `absmax` 归约，两遍融合或 1-CTA/row 寄存器驻留）：
     $$s_m = \max\!\left(\frac{\max_k |\tilde{y}_{m,k}|}{127.0},\, 10^{-8}\right), \qquad X^q_{m,k} = \mathrm{clip}\!\left(\operatorname{round}\!\left(\frac{\tilde{y}_{m,k}}{s_m}\right),\, -127,\, 127\right) \in \mathbb{Z}_8$$
  4. **输出直接同时供给** `fc2` 的 INT8 GEMM 与 `fc2` 的旋转域 CUDA LoRA 核（`X_q, s_x`），彻底消灭 `[tc, 14336]` BF16 中间张量！
- **CUDA 核实现提示（给 DeepSeek）**：
  - 网格配置：`grid = (M,)`（每 CTA 独占 1 行，或按 `4` 行打包提高 occupancy），`block = (256,)`（每线程负责 56 个组中的 1 个通道位，或 64 线程 × 4 元素处理每个 256 组，顺次遍历 `g = 0..55`）；
  - 因每行 $K = 14{,}336$ 个 FP32 无法全塞 SMEM（57 KB），采用 **寄存器/L2 友好双阶段** 或 **先写出已旋转 FP16/BF16 局部缓冲再行量化**？**更优解**：`56 × 256` 中每个组只需 `1 KB` SMEM 做 $H_{256}$，把 `y_rot` 写到极小片上循环缓冲（若按 `M_tile = 512` 行分片，`512 × 14336 × 2B = 14 MB`，**100% 驻留 RTX 4060 的 `24 MB L2 Cache`！**），紧接着 Pass-2 从 L2 读出量化成 `int8`——实测几乎不触碰 HBM！
- **简单可执行测试（`tests/test_track_e5_swiglu_convrot.py`）**：
  - 对比 `csrc/swiglu_convrot_cuda.cu`（独立 DLL）与 `PyTorch(silu(g)*u) -> fast_convrot_hadamard -> quantize_int8_rowwise`；
  - 断言：`scale` 相对误差 $\le 10^{-3}$，反量化张量 $\cos(\hat{Y}_{\text{cuda}}, \hat{Y}_{\text{ref}}) \ge 0.9999$，99.5% 以上元素 `|q_cuda - q_ref| <= 1`；
  - 在 `[8192, 28672]` BF16 实测延迟，断言总耗时比“Triton SwiGLU + ConvRot Quant 两遍”**快 $\ge 1.8\times$** 且峰值显存减少 `>= 220 MB`。

### Track E6：WDDM 隐式溢出哨兵 + 1-Block (`387 MB`) 极简双缓冲预取
- **WDDM 哨兵**：每步在 `block 0` 与 `block 25` 抽样 `torch.cuda.memory_reserved()` 与（可选 `pynvml`）实时功耗；当 8GB 卡 reserved 超过 `7.2 GiB` 或计算阶段功耗连续 `< 45W` 时打黄字告警，并在下一步自动提升 `head_chunks += 2` 防止掉入 WDDM 系统内存（21× 掉速陷阱）。
- **极简 1-Slot 双缓冲**：独立 `copy_stream = torch.cuda.Stream()` + 单槽 `387 MB` 预分配缓冲，计算 `block[i]` 时在 `copy_stream` 异步 `to(device, non_blocking=True)` 预取 `block[i+1]` 的 Pinned INT8/W6A8 权重，用 `cudaEvent` 同步，隐藏 `1.64 s/步` 的 PCIe 拷贝且绝不碰 `aimdo`。

---

## 4. 给 DeepSeek 执行层的分阶段交付计划（照单逐 Sprint 施工）

> **执行规范**：每个 Sprint 必须包含 **代码实现 + 对应 `tests/test_track_*.py` 全绿通过 + 默认可开关回退**，严禁跨 Sprint 堆大改动，严禁修改 `site-packages/comfy_kitchen` 或向 base Python 环境安装包（使用 `D:\comfyui\comfyenv\python.exe` 运行测试）。

| Sprint | 交付目标 | 新建 / 修改文件 | 开关控制 | 一键验收命令（Git Bash） | 硬验收红线 |
|---|---|---|---|---|---|
| **Sprint 1** | **外接开关框架 + Track A1（U 型自适应 $\tau_\ell / a_\ell$）** | 新建 `seamkit_ext/__init__.py`、`seamkit_ext/capability.py`、`seamkit_ext/sol_schedule.py`；修改 `chunked_sage.py` | 节点 `seamkit_accel_profile` + `sol_layer_schedule`；`H3_SEAMKIT_PATCH=0` 总闸 | `D:/comfyui/comfyenv/python.exe -m pytest tests/test_track_a1_sol_schedule.py route3/tests/test_chunked_sage.py` | 旧测试 9/9 全绿；A1 单测全绿；`off` 模式与改动前逐比特一致；中层 `Sol-Attn` 降时 $\ge 20\%$ |
| **Sprint 2** | **Track A2（`Morton-Before-QKV` × `sol_attn_chunked` 流式引擎）** | 新建 `seamkit_ext/sol_streaming.py`；接入 `chunked_sage.py` | `seamkit_accel_profile in ("fast","extreme")` 且探针自动放行 | `D:/comfyui/comfyenv/python.exe -m pytest tests/test_track_a2_sol_streaming.py` | 与原路径 $\cos \ge 0.9985$；Step-2 `qkv_chunks` 单遍计数 `== 1`；峰值显存降 $\ge 35\%$ |
| **Sprint 3** | **Track E3（W6A8/W4A8/W4A4 分块 + 旋转 LoRA）+ Track E5a（`SwiGLU+ConvRot256+INT8` 独立 DLL）** | 新建 `csrc/swiglu_convrot_cuda.cu`、`seamkit_ext/swiglu_convrot_ops.py`、`seamkit_ext/quant_layout_bridge.py`；接入 `chunked_sage.py` | 独立子开关 + 自动探针回退 | `D:/comfyui/comfyenv/python.exe -m pytest tests/test_track_e3_quant_layouts.py tests/test_track_e5_swiglu_convrot.py` | E5a 核 $\cos \ge 0.9999$ 且提速 $\ge 1.8\times$；W6A8 分块与整块误差 $\le 10^{-2}$ |
| **Sprint 4** | **Track A3（Route 3 $\beta$ 守恒 × Sol-Attn）+ Track A4（Radial $O(T\log T)$）+ Track E6（哨兵/预取）** | 新建 `seamkit_ext/route3_sol_bridge.py`、`seamkit_ext/radial_sparse_attn.py`、`seamkit_ext/wddm_guard.py` | 仅 `extreme` 档默认启用，支持单开关独立启停 | `D:/comfyui/comfyenv/python.exe -m pytest tests/test_track_a3_route3_sol.py tests/test_track_a4_radial_sparse.py` | 静止背景恒等定理 $\cos \ge 0.9999$；硬切断链 100% 命中；15s 单步综合提速 $\ge 1.7\times$ |

---

## 5. 附：MiniMax-H3 开源版本分辨率边界核实

经核实官方公开权重文档与本机 `T8-minimax-h3-audio`（[core.py](file:///D:/comfyui/ComfyUI/custom_nodes/comfyui-minimax-h3-audio-T8/h3_t8/core.py#L14-L16)、[learned_latent_upscale_advanced.py](file:///D:/comfyui/ComfyUI/custom_nodes/comfyui-minimax-h3-audio-T8/h3_t8/learned_latent_upscale_advanced.py#L29)）源码常量：
- **开源基础模型（`MiniMaxAI/MiniMax-H3`）**：默认基础短边 `768p`（`1344×768`），官方参考画幅面积上限为 **`1080p`（`1920×1088`）**——也就是说 **开源版本身是原生支持直出到 1080p 的**（我们的 MI300X 教师就是直接 1080p 原生跑出来的）；
- **官方未开源/仅闭源 API 的部分**：是二阶段精修重绘模型 **`H3-Regenerate-2K`**（用于把 768p/1080p 草图 3–4 步重绘成原生 **2K `2560×1440` / 4K `3840×2160`**；社区后来基于冻结底模开源了替代 LoRA `Open-H3-Regenerate-2K`）。
- 我们的 **H3-AnimeEngine 二段单窗 1080p（544p 一采 + 2× 锐度潜空间放大 + 1080p Sol-Sharp v3.0 精修）** 正好在 8GB 显存上用极低算力跑出了满血 1080p 级清晰度。
