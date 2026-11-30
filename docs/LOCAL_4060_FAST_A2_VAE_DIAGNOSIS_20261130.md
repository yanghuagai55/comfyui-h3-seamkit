# 本机 RTX 4060 FAST+A2 实机记录与 VAE 显存排查

> 记录日期：2026-11-30（Asia/Shanghai）
> 范围：ComfyUI 本机 8GB RTX 4060 Laptop；本次记录只写运行证据与排查结论，不代表推荐参数已经通过新一轮实机验证。

## 结论摘要

1. FAST+A2 已在 1080p 二采中实际启用并完成；3 步耗时 **676.1 秒**。提速体感有限，最明显的运行证据是系统 RAM / pinned memory 紧张，以及 GPU 端报告正在等待 PCIe/WDDM 数据搬运。A2 的主要收益是降低 attention 中间张量与显存占用，不保证在数据搬运成为瓶颈时缩短总用时。
2. VAE OOM 的高风险路径已经定位：二采完成时显存空闲为 **0.00 GiB**；工作流的安全解码节点对当前 243 帧 1080p latent 仍选择整段单次解码。ComfyUI 对该 Sol 非因果解码的 FP16 预算估算约 **7.26 GiB**，在没有剩余显存时容易失败。
3. 本机当前可读取的 `comfyui.log` 记录在 `2026-11-30 13:45:27` 以 `Prompt executed in 00:17:09` 正常结束，未包含所报告 OOM 的 traceback。以下是通过日志、工作流参数与本机源码交叉定位出的故障路径，不把成功日志误写成 OOM 现场记录。

## 1. FAST+A2 结果与提速有限的线索

本机最新日志 `D:\comfyui\ComfyUI\user\comfyui.log` 显示：

| 项目 | 记录值 | 说明 |
|---|---:|---|
| 二采分辨率 / 时长 | `1920×1088` / `243f` | 原生高分辨率二采 |
| SeamKit 模式 | `accel=fast +A2 streaming` | FAST 与 A2 路径已启用 |
| 采样步数 / 耗时 | `3/3` / `676.1s` | 本次 FAST+A2 实测，不是 SAFE 对照 |
| 二采显存峰值 | alloc `6.50 GiB` / reserved `7.50 GiB` | 二采结束记录显存空闲 `0.00 GiB` |
| pinned memory | `12.4/14.2 GiB` | 系统与显存间的数据搬运压力较高 |
| RAM 预检 | 最低约 `0.9 GiB` 可用 | 运行中另有 `1.2–1.3 GiB` 预检警告 |
| GPU 功耗提示 | block 0 为 `24 W < 45 W` | 日志判断 GPU 正等待 PCIe/WDDM，而非持续满载计算 |

当前 ComfyUI 启动包含 `--disable-comfy-compiler`，这是此前规避 `aimdo memory compile error` 的措施，会关闭一部分编译/图优化收益；它与 RAM、pinned memory、PCIe/WDDM 等待一起，是 FAST+A2 净提速不明显的主要线索。以上是瓶颈判断，不是逐项隔离后的速度贡献测量。

目前没有在**相同启动参数、同一工作流、相同缓存状态**下完成 SAFE 与 FAST+A2 的严格 A/B，因此不应根据历史上不同设置的 SAFE 用时推算 FAST 的净提速百分比。模型存储日志还显示 `fast_disk=False`；是否值得调整存储策略尚未做受控测试。

## 2. VAE OOM 故障路径

当前工作流：

`D:\comfyui\ComfyUI\user\default\workflows\workflow_singlewin_combat_1080p_4step.json`

解码节点 `#36 MiniMaxH3SafeAVDecode` 的工作流参数为：

| 参数 | 当前值 | 含义 |
|---|---:|---|
| `max_sol_tokens` | `630000` | 自动分段的整段 token 阈值 |
| `max_chunk_latents` | `0` | 由阈值自动决定是否分段 |
| `overlap_blocks` | `3` | 分段重叠量，单位为 5-latent block |

### 为什么安全节点没有切段

- 输出为 `243f @ 1920×1088`。按本机 Sol VAE 时间映射，对应 `T_lat=72`；空间 latent 为 `1088/16=68`、`1920/16=120`。
- 总 VAE token 数：`72 × 68 × 120 = 587,520`，低于节点阈值 `630,000`。
- 因此 `max_chunk_latents=0` 时，`plan_sol_vae_chunks()` 选择一个覆盖全片的 chunk；安全节点没有按时间切分，仍把整段 latent 交给 `video_vae.decode()`。
- 本机 `comfy/sd.py` 中的 `estimate_decode_memory_noncausal()` 按整段 residual stream 与 Q/K/V/FFN 临时区估算解码预算。以当前 latent shape、decoder dim 与 FP16 dtype 代入，约为 **7.26 GiB**。这是核心代码的预算估算，不是显卡计数器观测到的实际峰值。
- 日志在 `13:41:33` 记录二采结束时显存空闲 `0.00 GiB`；`13:41:35` 开始请求 Video VAE，记录 `3429MB Staged`。此状态下，即使 FAST+A2 采样已完成，完整片段的 VAE 解码仍可能因峰值预算无法满足而 OOM。

### 为什么普通 tiled fallback 不一定救得回来

本机 `comfy/ldm/minimax/vae.py` 的 Sol `decode_tiled()` 会直接调用 `decode()`，即 tiled fallback 对 Sol 非因果 decoder 仍会回到整段解码。`sol_vae_decode.py` 自定义节点的时间分段才是此工作流当前可用的分段入口。关键源码位置：

- `sol_vae_decode.py`：`plan_sol_vae_chunks()` 的自动阈值和强制分段逻辑，以及每段逐次 `video_vae.decode()`。
- `comfy/sd.py:1116-1129`：Sol 非因果 decoder 的整段显存估算。
- `comfy/ldm/minimax/vae.py:988-990`：Sol `decode_tiled()` 忽略 tiled fallback 并回调 `decode()`。

## 3. 建议的最小下一步（尚未实机验证）

保持 FAST+A2 与采样参数不变，只在解码节点 `#36` 将：

```text
max_chunk_latents: 0 → 40
overlap_blocks:     3（保持）
```

对当前 `T_lat=72`，分段规划为 `[0:40]`、`[25:65]`、`[50:72]`。按相同核心公式，40-latent 段预算约 `6.16 GiB`，低于整段约 `7.26 GiB`；预计可降低单段峰值，但会因重叠而增加解码工作量。**该改动目前只是基于本机实现的建议，尚未写入用户工作流，也尚未经过显卡实测，不应写成已经验证的修复。**

如果重跑，应优先复用已缓存的二采 latent（若缓存仍可用），只重新执行/验证 VAE 解码节点，避免为验证 VAE 而再次耗时运行 676 秒的二采。一次仅改变 `max_chunk_latents`，记录 VAE 阶段显存、耗时及异常全文。

## 4. 本轮完成项与未完成项

- 已完成：读取本机最新 ComfyUI 日志；核对 4-step 工作流的 FAST/SAFE 节点与 VAE 解码节点参数；检查 `sol_vae_decode.py`、`comfy/sd.py`、`comfy/ldm/minimax/vae.py` 的分段、显存估算与 fallback 路径；形成以上排查记录。
- 未完成：尚未修改或另存工作流；尚未实测 `max_chunk_latents=40`；尚未在同条件下测 SAFE 与 FAST+A2 的速度差；尚未恢复 Comfy 编译器并验证 `aimdo memory compile error` 是否能在其他安全开关下解决。
- Git 提交范围：本记录文件。工作区其他已有的代码、测试、素材忽略规则及 `.workbuddy/` 均不属于本次文档提交。
