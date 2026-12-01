# H3-AnimeEngine v3.2 双阶段 / 双专家 LoRA 训练与真实作画采集工程任务书

> **最后修订**：2026-12-01（基于本地 RTX 4060 8GB 15s 原生 1080p 稳态验收基线 `ba0bd72` 与实片诊断修订，供接手 AI 直接执行）  
> **执行对象**：接手 AI / 训练执行层  
> **架构背景与核心痛点更新**：
> 1. **本地 8GB 推理底座已收官**：截至 commit `ba0bd72`，本地 4060 8GB 运行 15s 原生 1080p（`1920×1088 × 362f`）已实现 **0 OOM、三步二采零降速（`372.2s → 370.7s → 370.2s`）+ Sol-H3-VAE 5 段安全解码 `204.6s`**，多 LoRA 推理已自动走 `QR-Core + Rotated-INT8` 快路径（开销 `< 4%`），后续精力**全面转向 LoRA 数据与训练本身**。
> 2. **最新实片诊断（为什么动画仍僵硬、镜头不动、单视角）**：实测 15s 成片仍存在动作偏僵、机位几乎不运动/不切镜的问题。需注意社区多 LoRA 混合使用（含 FL2VA/Ref2VA 混用）本就是常态，**真正的核心短板在于训练侧**：
>    - 此前自研 LoRA（`v2.9` / `v3`）仅训练了**二采低噪锐化区间**（且仅截取 1~3 秒单连续镜头），从未针对**一采高噪区间**训练过“大角度运镜、多镜切换节奏、强肢体动力学”；
>    - 17 条早期自产合成教师（`v3veo_0001..0017`）存在烧色、糊脸及“开头立正 → 结尾罚站”问题，已明确废弃；
>    - **文戏与武戏训练目标天然互斥**，且随着 LoRA 数量与 Rank 增长，必须从架构上做好专家解耦与秩控治理。
> 3. **v3.2 总体训练战略**：
>    - **一采 / 二采分开训练**（`Pass-1` 导演动力学 LoRA vs `Pass-2` 1080p 清稿锐化 LoRA）；
>    - **文戏 / 武戏分开训练**（独立 `r=32~64` 专家，搭配推理端**场景级粗粒度 MoE 路由**，严禁做 DiT 内部 Token-level MoE）；
>    - **严控 LoRA 体积与加速契约**（单专家 `r=32~64`、严守 208 层纯线性层 `0 adaln_proj`、支持训后 SVD 剪枝与定版离线合模重定量化）。

---

## 0.5 v3.2 双阶段 × 双专家 × 场景级 MoE 训练总架构（新增硬规范）

### A. 一采与二采 LoRA 严格解耦（Dual-Stage Specialization）

| 轨道 | 目标 LoRA | 核心职责 | 训练分辨率 & 时长 | 时间步采样区间 | 镜头/切镜数据策略 |
|---|---|---|---|---|---|
| **Track P1-Combat** | **一采·武戏/强运镜专家** | 打破单视角站桩！学习大透视推拉摇移、跟拍/环绕、硬切节奏、大幅度起手/发力/缓冲与 smear 残影 | **544p~720p 长片段（`3s~8s`, `73f~192f`）**（比 1080p 快 `4×~6×`） | 偏**高中噪声** `t ∈ [0.45, 1.0]`（决定构图与运镜的关键区） | **主动保留高质量强运镜 & 干净多镜硬切片段**；Caption 明确标注机位运动（whip pan / orbit / crash zoom / low-angle tracking）与切镜点 |
| **Track P1-Drama** | **一采·文戏/表演专家** | 细腻微表情、眼神切换、口型同步、自然肢体微移、克制正反打推轨与高角色一致性 | **544p~720p 中长片段（`3s~6s`）** | 偏**高中噪声** `t ∈ [0.45, 1.0]` | 精选角色特写/中景对话、正反打镜头，低运动模糊、面部清晰、杜绝过度甩镜 |
| **Track P2-Detail** | **二采·1080p 清稿锐化专家**（本文 §1–§5 规范） | 1080p 赛璐璐/半厚涂线条锐度、五官精修、高速帧去糊、适配 Sol-Attn 稀疏分布 | **原生 `1920×1088` 短片段（`22f / 39f / 73f`）** | 偏**中低噪声** `t ∈ [0.0, 0.85]`（输入退化底图 `z_up`） | **严格单连续镜头（Unbroken Shot）**，专注高频细节，不干涉运镜 |

> **关键原则**：
> - `Pass-1`（一采）数据采集与编码走独立的 544p/720p 管线（无需 `z_up` 上采样退化对，直接用标准 Flow Matching 速度预测训练），彻底解决“单视角僵硬”问题；
> - `Pass-2`（二采）继续沿用下方 §1–§5 已落地的 **Real Sakuga 120（`1920×1088`）** 真实作画精修规范，与 `Pass-1` 专家在工作流左右两路天然分轨挂载，互不干扰。

### B. 文戏 / 武戏专家与「场景级粗粒度 MoE」（严禁内部 Token-MoE）

1. **为什么文戏与武戏必须分专家**：武戏追求极端光流、残影形变与激进运镜；文戏追求极低形变、面部锁定与克制机位。混在同一张 LoRA 里会导致梯度互相抵消。
2. **明确路线选择**：
   - **❌ 禁止做 DiT 内部 Token-level MoE**：千级以下 LoRA 样本极易路由坍缩；且在 8GB 本地显卡上同时驻留多专家与碎片化路由计算必然降速、爆显存。
   - **✅ 采用「场景级粗粒度 MoE（Scene-Level Coarse Routing）」**：
     - 训练端：分别独立训练 `Pass1-Combat`、`Pass1-Drama`（以及 `Pass2-Detail`），各自独立迭代与验收；
     - 推理端：在 ComfyUI 前端新增轻量 **Scene Router 节点**（读取提示词关键词 / 轻量分类器，耗时 `< 5 ms`），自动输出专家权重：
       - 纯武戏 → `[Combat=1.0, Drama=0.0]`；
       - 纯文戏 → `[Combat=0.0, Drama=1.0]`；
       - 文武混合场景 → 按权重混合（直接走 SeamKit 现有 `QR-Core` 正交坍缩为单张执行，**0 推理减速**），或按多镜切分时逐镜切换激活专家。

### C. LoRA 体积、Rank 与推理速度硬约束（防越训越慢）

1. **单专家 Rank 封顶 `r = 32 ~ 64`**（建议 Attention `r=64` 或全层 `r=32~48`，禁止盲目拉到 `r=128/256` 拖垮 32 GB 内存与显存缓冲）。
2. **严守 208 层纯线性层契约（`0 adaln_proj`）**：仅训练 50 个 `DiTBlock` 的 `attn.{qkv_proj,out_proj}`、`mlp.{fc1,fc2}` + `token_refiner.blocks.{0,1}`（8 个纯 BF16 线性层，确保运镜/文武语义词穿透主干）。遵守此契约即可 100% 命中 `chunked_sage.py` 的 `BF16 旁路 + QR-Core (R≤64) + Rotated-INT8` 快路径。
3. **训后瘦身与终极零开销合模**：
   - **发布前 SVD 谱截断**：保留 `98%` 奇异值能量将 `r=64` 无损压回 `r=32~40`，体积减半且减轻过拟合；
   - **定版终极加速（0 秒 / 0 MB 旁路开销）**：任一核心专家彻底定版后，可离线将 `W + B@A` 合入 BF16 底模并重做 `ConvRot INT8` 量化（可参考 `tools/convert_h3_quant.py` 扩展），彻底消除推理期旁路计算。

---

## 0. 严守环境与安全红线（执行前必读）

1. **严禁污染 base Python 环境**：拉取/筛选脚本统一使用 `D:\dev\miniconda3\envs\common_env\python.exe`（本地）或云端 ROCm Python；本机访问 HuggingFace / GitHub 统一走代理 `http://127.0.0.1:10808`。
2. **先看图、再编码、后开训（强制视觉门禁）**：拉取并切完 120 条候选 `.mp4` 后，**必须先生成拼图预览表（`contact_sheet_*.jpg`）并汇报统计指标，等待架构层/用户抽检通过后**，才允许上传魔搭或启动 MI300X 训练。
3. **保留昨晚纯净基线**：严禁覆盖魔搭 `candidates_v3/minimax_h3_sol_sharp_v3_overnight_s000100_ema_action_stylekeep.safetensors`；**不得**将刚才 17 条劣质 `v3veo_0001..0017` 混入新训练池。
4. **脚本格式**：`.sh` 严守 Unix LF；如写 `.bat` 且含中文严守 CRLF + GBK。

---

## 1. 已验证可用的真实数据源（2026-11-29 实测连通）

经本机代理 `http://127.0.0.1:10808` 实测验证以下仓库状态：

| 优先级 | 数据源 | 许可 / 权限 | 实测结构 | 说明 |
|---|---|---|---|---|
| **主源（必做）** | **`datasets/trojblue/sakugabooru2025`** | **MIT, `gated=False`, `private=False`** | 根目录含 **`sakuga-meta-all.jsonl`** + `train/0.tar .. train/26x.tar`（共 155,238 条原画视频） | Sakugabooru 站规天生**禁字幕、禁台标水印、禁 AMV 混剪**，全球纯度最高的日本顶级作画原画库！ |
| **可选补源（2.5D 厚涂风）** | 用户提供的本地干净 1080p/4K 官方无字幕 PV 目录（`--extra-dir`） | 本地自有文件 | 任意 `.mp4/.mkv` 文件夹 | 预留 `--extra-dir` 入口，后续可随时混入 20~40 条 2.5D 角色战斗 PV 切片，与纯 2D 赛璐璐均衡配比。 |
| **禁用 / 跳过** | `DSULT-Core/i-love-anime-sakuga`、`aidenpan/s_clips-v1.0` | 前者为恶搞非合规许可，后者 `gated=manual` | — | **严禁使用**。 |

### `sakuga-meta-all.jsonl` 实测字段结构（已通过 HTTP Range 实测确认）

每行是一个单键 JSON 对象 `{"sakuga_<id>.json": { ... }}`，内层关键字段如下：
```json
{
  "post_id": 1333,
  "image_url": "https://www.sakugabooru.com/data/<md5>.mp4",
  "tags": {
    "tag-type-artist": ["..."],
    "tag-type-copyright": ["..."],
    "tag-type-general": ["fighting", "effects", "camera_movement", "..."]
  },
  "width": 1920,
  "height": 1080,
  "rating": "Safe",
  "score": "42",
  "favorite_count": 15
}
```

> **高效零浪费拉取策略（严禁整库 260 个 `.tar` 盲下！）**：
> 1. 先只下载 **`sakuga-meta-all.jsonl`**（单文件）和 **`postproc_data.ipynb`**（确认 `post_id` 与 `train/<k>.tar` 的分片映射规则）；
> 2. 在内存中对全部 24 万条元数据做硬筛 + 打分，筛出 **Top 300 候选 `post_id`**；
> 3. **按需拉取**：优先尝试按 `image_url`（或通过 `train/<k>.tar` 精准拉取对应几个分片 / HTTP Range 流式解压，仅取出命中的 `.mp4`），目标在 **10~20 分钟内落盘 150~200 条原始 1080p 视频**，总下载量控制在 **< 2~5 GB**。

---

## 2. 严格筛选与自动切镜质检标准（`train/fetch_real_sakuga.py`）

### 2.1 元数据硬门禁（先过滤掉 99% 不合格/静态/草稿稿件）
必须**同时满足**以下所有条件：
1. **真视频格式**：`image_url` 以 `.mp4` 或 `.webm` 结尾（排除 `8,680` 张静态图）。
2. **原生高清横屏**：
   - 第一梯队（优先）：`width >= 1920 and height >= 1080`，宽高比 `1.70 <= width / height <= 1.85`（标准 16:9，严禁竖屏/4:3 拉伸）；
   - 保底梯队（仅当第一梯队不足 120 条时补充，占比不超过 20%）：`width >= 1280 and height >= 720` 且极高锐度高分作品。
3. **成品作画（严禁草稿/铅笔线稿/分镜！）**：`tag-type-general` 中 **不得包含**以下任意排除标签：
   `production_materials`, `production materials`, `genga`, `genga_comparison`, `storyboard`, `layout`, `sketch`, `rough`, `unfinished`, `key_animation`, `lineart`, `black_and_white`, `monochrome`, `credits`, `opening`, `ending`, `commercial`, `3dcg_raw`。
4. **安全与人气下限**：`rating == "Safe"`，`int(score) >= 15`（或 `favorite_count >= 10`）。
5. **高动态作画优先打分**：命中以下任一加分标签越多排名越靠前：
   - **打斗/肢体（主池 60%）**：`fighting`, `action`, `weapons`, `sword`, `martial_arts`, `running`, `jumping`, `acrobatics`, `rotation`, `character_acting`
   - **镜头/空间透视（25%）**：`background_animation`, `camera_movement`, `3d_background`, `perspective`, `hair`, `fabric`, `wind`
   - **清晰特效（15%，严控过曝）**：`smears`, `impact_frames`, `liquid`, `water`, `smoke`, `sparks`, `debris`
   - **多样性防扎堆**：同一部作品（`tag-type-copyright`）最多选 **3 条**，避免 LoRA 过拟合单一画师或单部番剧画风！

### 2.2 视频解码与像素级硬门禁（剔除硬切、黑边、字幕、爆白、模糊、站桩）
使用 `av`（PyAV）+ `numpy` / `PIL` 对每条候选视频做自动化质检与裁切：
1. **帧率与帧数**：`fps >= 23.0`（统一重采样/采样到 `24 fps`）；总帧数 `>= 26` 帧。
2. **自动去黑边（Letterbox/Pillarbox 检测）**：检查首中尾帧上下/左右边缘均值亮度 `< 12` 的黑边像素；若黑边占比 `> 4%` 且裁切后宽高比偏离 `16:9` 超过 `8%` 则丢弃，否则裁切并 Lanczos 精确缩放到 **`1920×1088`**（MiniMax-H3 原生 1080p 网格 `lat_h=68, lat_w=120`）。
3. **硬切拆分（零跨镜跳切）**：计算相邻帧平均像素 L1 差 `d[t] = mean(|I[t] - I[t-1]|)` 与直方图相关性；当 `d[t] > 38.0` 且为局部峰值（`d[t] > 2.2 * median(d)`）时判定为硬切点，**严格只从单一连续镜头（Unbroken Shot）内部截取窗口**！
4. **目标帧桶配比（总计 `120` 条，严格匹配 `train_h3_lora.py` 帧桶）**：
   - **`39f`（1.625s）**：**72 条（60%）** — 主力中速/高速连贯动作
   - **`22f`（0.917s）**：**30 条（25%）** — 爆发瞬间/近景特写高速动作
   - **`73f`（3.042s）**：**18 条（15%）** — 长镜头连贯运镜/连续打斗（选最流畅连续镜头）
   - 截取窗口策略：**优先选取镜头中运动最连贯的区间（跳过开头/结尾可能静止的 3 帧）**，保证 **从第 1 帧就在动、结尾不罚站**！
5. **5 项硬质检红线（任意一项不达标直接淘汰）**：
   - **防静止/站桩**：全窗平均帧差 `mean(diff) >= 4.5`，且前后半段各自 `mean(diff) >= 3.0`（彻底杜绝“动一下停顿”或“后半段定格”！）；
   - **防全屏爆白/闪烁核爆**：任意单帧平均亮度 `18 <= mean_lum <= 230`，任意单帧过曝像素（`> 250`）占比 `<= 35%`，最大瞬时帧差 `max(diff) <= 55.0`；
   - **防整体模糊**：灰度拉普拉斯方差中位数 `median(lap_var) >= 45.0`（按 1080p 计，且需排除纯高频噪点：`lap_var <= 650.0`）；
   - **防硬字幕残留**：底部 12% 区域若存在连续静态高亮纯白/纯黑描边文字带（高水平梯度 + 时间静止），自动打低分或剔除；
   - **输出视觉验收包**：将通过筛选的 120 条切片保存为 `work/real_sakuga_120/clips/sakugareal_0001.mp4 .. 0120.mp4` + `metadata.jsonl`，并生成 **4 帧拼图总览 `previews/sheet_00.jpg .. sheet_19.jpg`（每图 6 条 × 4 帧，含分辨率/帧数/diff/lap/tags 水印）**，交付审核！

---

## 3. MI300X 极速编码与三元组打包规范（`train/encode_real_sakuga_teachers.py`）

> 审核通过 120 条 `.mp4` 后，将打包好的 `real_sakuga_120_clips.tar` 上传魔搭 `assets/real_sakuga_120_clips.tar`，在 MI300X 上 **无需任何 24 步扩散生成**，直接 5 分钟内完成全量编码！

### 3.1 严格对齐 `train_h3_lora.py` 的 `.pt` 样本格式

每条样本保存为 **`sakugareal_0001.pt` .. `sakugareal_0120.pt`**（前缀 `sakuga` 自动命中 [train_h3_lora.py](file:///d:/comfyui/ComfyUI/custom_nodes/comfyui-h3-seamkit/train/train_h3_lora.py#L995-L997) 的 `_is_action_sample()`，无需改训练器代码！），字典结构严格与 [pack_teachers.py](file:///d:/comfyui/ComfyUI/custom_nodes/comfyui-h3-seamkit/train/pack_teachers.py#L105-L124) 一致：

```python
{
    "id": "sakugareal_0001",
    "video": z_native_video,   # [1, C_v, lat_t, 68, 120] fp16 CPU — 真实 1920x1088 视频直编真值
    "audio": z_native_audio,   # [1, C_a, audio_t]        fp16 CPU — 真实 32kHz 立体声(或静音)直编
    "z_up":  z_up_video,       # [1, C_v, lat_t, 68, 120] fp16 CPU — 与 video 同 shape 的退化糊底
    "cond":  [[text_bf16, meta_dict]],  # [1, L, 5120] bf16 + minimax_token_tags + minimax_refs
    "meta": {
        "frames": frames,               # 22 / 39 / 73
        "task": "ref2va" | "t2va",      # 75% ref2va + 25% t2va
        "seed": 20264000 + idx,
        "latent_t": int(video.shape[2]),
        "lat_h": int(video.shape[3]),   # 68
        "lat_w": int(video.shape[4]),   # 120
        "audio_t": int(audio.shape[-1]),
        "n_cond": 1,
        "refs": 1 if task == "ref2va" else 0,
        "text_len": int(text_bf16.shape[1]),
        "source": "sakugabooru2025",
        "post_id": post_id,
    },
}
```

### 3.2 四个核心编码细节（决定成败的关键！）

1. **`z_native`（100% 真实 1080p 真值）**：
   - 将 `1920×1088` RGB `[F, H, W, 3]` 经官方 `minimax_h3_sol_vae_fp16.safetensors` 直接 `encode` 得到 `z_native`（`22f -> lat_t=7`, `39f -> lat_t=12`, `73f -> lat_t=20`，以 VAE 实际输出为准并校验 `lat_h == 68, lat_w == 120`）。
2. **`z_up`（高度逼真地复现 4060 二采糊底退化，且绝不污染 `z_native`！）**：
   - 沿用经验证的 **混合退化策略**（确定性按样本 ID 分配）：
     - **65% `upscaler_blur`（核心去糊/锐化退化）**：将真实 `1920×1088` 帧按双三次缩放到 `960×544`（随机 50% 概率施加轻微定向运动模糊/高斯模糊 `sigma ∈ [0.4, 1.0]` 模拟一采高速软糊）→ 经 Video VAE 编码为 544p 潜空间 → 经 `h3_upscaler_sharpness_2000steps_v0.1_fp32.safetensors`（`2.0×`, `enable_temporal_chunking=True`）上采样回 `[1, C_v, lat_t, 68, 120]`。
     - **35% `real_pass1_light`（温和一采结构退化）**：将 `z_native` 空间 2× 下采样到 544p 后加噪到 **`σ = 0.45`**（注意：比之前 `0.68` 更温和，确保不毁掉姿态对齐！）跑 2 步 `CFG=3.0` Euler → 480p/544p VAE 往返 → `h3_upscaler 2.0×`。
   - **硬校验**：必须满足 `tuple(z_up.shape) == tuple(z_native.shape)`、全量 `isfinite`、且 `cos(z_up, z_native) >= 0.70`（防止退化过头导致监督错位）。
3. **参考图 `<Picture 1>` 与 `cond`（防抄首帧泄漏 + 真实描述）**：
   - 75% 样本构造 `Ref2VA`（90 条），25% 样本构造 `T2VA`（30 条）。
   - **防抄首帧泄漏规则**：对每条 `Ref2VA` 样本，从该切片 **后半段或中段（`[0.35*F, 0.85*F]`）** 选出拉普拉斯锐度最高的一帧作为 `<Picture 1>`（而非永远取第 0 帧！），让模型真正学会跨姿态/跨时间的细线与角色特征搬运。
   - **真实简洁打标（严禁八股文模板！）**：
     - 优先在 MI300X 上直接复用已有的 **Qwen3-VL 32B**（或本地轻 VLM）看该片段均匀抽出的 4 帧，生成 **80~150 词的客观英文动作+构图+画风描述**；若离线快跑，也可用 Sakugabooru 的 `tag-type-general`（去掉 copyright/artist 名，只保留动作/镜头/特效/风格词）拼成自然客观短句。
     - **严禁出现**：`gathers preparatory weight`、`settle into poised two-foot guard`、凭空编造的台词或不存在的爆炸特效。
   - 文本编码走 ComfyUI `MiniMaxH3AudioConditioningT8`（`task_type="Ref2VA"/"T2VA"`, `ref_image_size="max"`, `allow_above_reference_area=True`, `width=1920, height=1088, length=frames`），确保 `minimax_token_tags`、`minimax_refs` 与推理端 100% 同构！
4. **`z_audio`（严格匹配帧数时长与音频桶）**：
   - 若原 `.mp4` 含音轨，用 `av` 重采样为 **`32000 Hz` 立体声**并裁切/补零至精确时长 `frames / 24.0` 秒；无音轨则生成同长度微弱底噪/零静音张量；经 `minimax_h3_audio_vae_fp32.safetensors` 编码得到 `z_audio`。
   - 校验同一帧桶（22f / 39f / 73f）内所有样本的 `audio_t` 完全一致，避免产生零碎单样本桶。

---

## 4. 魔搭上传与新一轮 MI300X 训练配置

1. **魔搭独立目录隔离**：
   - 编码完成后按每片 10 条打包为 `.tar.zst`，上传到魔搭私有仓 **`teacher_cache_v3_real_sakuga/shards/shard_real_000.tar.zst .. 011.tar.zst`** + **`teacher_cache_v3_real_sakuga/manifest.json`**（与旧 `teacher_cache_v3_veo/` 完全隔离，绝不混入那 17 条废片！）。
2. **训练池构成（总计 `~207` 条全干净样本）**：
   - **120 条真实 1080p Sakuga 教师（`sakugareal_*`）**（`--action-boost 3.0`，占核心权重）
   - + **87 条历史稳定教师**（`teacher_cache_v1` + `sakuga_v3_all`，稳住常规构图/室内场景/T2VA 泛化）
   - **明确排除**：`teacher_cache_v3_veo/` 的 17 条劣质合成样本。
3. **训练超参（借鉴 `H3_Combat_V2` / `Motion_Repair_V2` 实测经验并适配我们的 Sol-Sharp）**：
   - 从昨晚纯净的 **`v3_overnight_s000100`**（或 `v2_final` 无损扩秩热启）起跑，208 层全开（`--train-refiner`），`--attn-backend triton_bs`；
   - **重点**：这次 **跳过 Stage 2 合成生成（`V3_SKIP_TEACHER=1`）**，MI300X 整机 6 小时 100% 火力全开用于训练，按实测稳态 `~88 s/step` 可一口气推进 **240+ 步**（单夜直接冲到 `step 350+`），两轮即可冲上 `step 600~800`！

---

## 5. 给 DeepSeek 的分阶段交付与硬验收标准

| 阶段 | 交付物 | 验证命令 / 验收红线 |
|---|---|---|
| **Step 1（本地拉取与严选，先不编码）** | `train/fetch_real_sakuga.py` + `tests/test_real_sakuga_filter.py` + 120 条 `.mp4` 与 `previews/sheet_*.jpg` | 1. 单测验证：黑边裁切、硬切拆分、站桩/爆白/草稿标签过滤 100% 命中；<br>2. 实拉产出 120 条（`72×39f + 30×22f + 18×73f`），全部 `1920×1088`、`mean(diff) >= 4.5`、`lap_var ∈ [45, 650]`、无作品超 3 条；<br>3. **暂停汇报拼图路径，等人工/架构层抽检通过再进 Step 2！** |
| **Step 2（MI300X 编码 + 验证）** | `train/encode_real_sakuga_teachers.py` + 魔搭 `teacher_cache_v3_real_sakuga/` | 1. 首 3 条样本通过 `train_h3_lora.py` `scan_cache` + `build_batch` + `sanity_symbol` 全绿；<br>2. 120 条全量编码完成（预计 `< 15 分钟`），`cos(z_up, z_native) >= 0.70` 且零 NaN/Inf；<br>3. 全量分片 + `manifest.json` 落盘魔搭。 |
| **Step 3（MI300X 纯训练 · Pass-2 清稿）** | 接入 `run_v3_overnight.sh`（增加 `V3_TEACHER_PREFIX=teacher_cache_v3_real_sakuga` 支持，隔离旧 `v3veo`）并跑 `V3_SKIP_TEACHER=1` | 1. 确认训练池 `pool >= 200`（`120 real + 87 legacy`，`0 v3veo`）；<br>2. `triton_bs` 稳态 `~88 s/step`、显存 `~71 GB`、每 25 步回传 `*_ema_action_stylekeep.safetensors` 到 `candidates_v3/`。 |
| **Step 4（Pass-1 一采武戏/强运镜专家）** | 544p~720p 长片段采集/筛选脚本（保留强运镜与干净硬切，`73f~192f`）+ 高噪声加权训练（`t ∈ [0.45, 1.0]`，`r=32~64`，208 层含 `token_refiner`） | 1. 样本池覆盖显式运镜/多镜切换（禁止只喂固定机位站桩）；<br>2. 本地 4060 544p 一采验收：明显打破单视角锁定、出现流畅推拉环绕与多镜切换，且与二采 `v2.9/v3` 叠加不冲突。 |
| **Step 5（Pass-1 文戏专家 + 场景级 MoE 路由）** | 独立 `Pass1-Drama`（`r=32~48`，微表情/对话/正反打）+ ComfyUI 轻量 `Scene Router` 节点（`<5 ms` 按 prompt 自动分配武戏/文戏权重，交由 `QR-Core` 坍缩） | 1. 文戏微表情与口型自然稳定、不抖动；<br>2. 路由节点根据提示词自动激活对应专家，8GB 显存增量 `0 MB`、推理步时波动 `< 2%`。 |

---

## 6. 给接手 AI 的当前状态与交接清单（2026-12-01）

1. **已验收提交基线**：分支 `feat/v3-extreme-8gb-accel`，commit `ba0bd72`（全套单测与 CUDA 回归测试全部通过：`test_track_a1/a2/a3/b/e5/e6`、`test_sol_vae_decode`、`route3/tests/test_chunked_sage`、`test_real_sakuga_filter`）。
2. **本地推理端已就绪（无需再折腾推理提速）**：
   - 8GB 4060 15s 原生 1080p 稳态 `370s/步`（`hc=14, tc=2048, out_merge=2`），Sol-H3-VAE 5 段 `204.6s`，0 OOM；
   - `MiniMaxH3HardCutFirstPassPlan` 已支持按秒数/模式自动换算 `pass1_sigmas` / `pass2_sigmas`；
   - `chunked_sage.py` 已保留 `quant_fast_path="auto"`（支持 W4A8/W6A8/W4A4 模型接入）及 `QR-Core + Rotated-INT8` LoRA 加速，实验性推理选项默认关闭。
3. **训练侧现有代码资产**：
   - `train/fetch_real_sakuga.py` 与 `tests/test_real_sakuga_filter.py`（10/10 通过）已提交入库，可直接作为 Pass-2 Real Sakuga 120 拉取起点，也可按 §0.5 扩展出 Pass-1 544p~720p 强运镜/多切镜筛选分支；
   - 本地 `tools/convert_h3_quant.py` 可作为后续“定版专家离线合模 + 重定量化”的脚本基础；
   - 硬件/环境红线：本地 Python 使用 `D:\dev\miniconda3\envs\common_env`（或 ComfyUI 的 `D:\comfyui\comfyenv`），**严禁污染 `D:\dev\miniconda3` base**；外网代理 `http://127.0.0.1:10808`；外挂 CUDA 13.2 在 `E:\cuda`。
4. **建议接手后的第一步动作**：
   - 先与用户确认优先打哪一张专家：**先打 `Pass-1 武戏/强运镜专家`（直接根治“僵硬+单视角”）**，还是先跑完 `Step 1` 的 120 条 Real Sakuga 抽检升级 `Pass-2`；
   - 如涉及本地 4060 BF16 LoRA 试训或小规模实验，可参考用户之前提到的 `nv-uefi-unlocker`（仅对 BF16/FP16 训练有 ~65% 算力解锁，对 INT8 推理无增益），大规模正式训练仍优先使用魔搭 MI300X。
