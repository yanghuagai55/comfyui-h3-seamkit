# H3-AnimeEngine (`SeamKit v3.0`) 工程交接与全链路验证总指南

> **更新时间**：2026-11-28 17:45 CST
> **当前阶段判断**：**核心编码已 100% 收官，全面进入「本地真机出片验收 + 云端 MI300X 千步开练」验证阶段！**
> - `v2.9` 正式版代码、Tag 与 5 个异构扩秩 LoRA 附件（`1.86 GiB`）已上线 GitHub Releases：`https://github.com/yanghuagai55/comfyui-h3-seamkit/releases/tag/v2.9`
> - `v3.0` **Phase 1**（全兼容桥 `MiniMaxH3UniversalLoRALoader` + `QR-Core` 多 LoRA 坍缩 + 正则 Hadamard `INT8×BF16` CUDA/Triton 算子，Commit `a1be117`）与 **Phase 2B**（`Zero-Gather` 原地 `40KB LDS` Triton 64×64 块稀疏训练核 + `208` 层千步防错位训练器，Commit `1d302f70`）**均已合入本地主工作区并通过全部单元测试！**

---

## 一、已交付资产总表（可直接查验）

| 模块 | 文件路径 | 状态与实测指标 |
|---|---|---|
| **Phase 1A：全兼容 LoRA 桥 & QR-Core 节点** | `lora_compat_bridge.py` + `assets/h3_adaln_curve_basis.safetensors` | 已合入（第 19 个节点 `MiniMaxH3UniversalLoRALoader`）；51 层 AdaLN 曲线桥接 **`112 ms`**、**`0 B` 显存**、误差 `4.27e-4`；`QR-Core` (`544→64`) `cos=0.99999999999998`，快于稠密 SVD **`94.9×`** |
| **Phase 1B：旋转域 `INT8×BF16` 融合旁路** | `rot_lora_ops.py` + `csrc/rot_lora_cuda.cu` + `chunked_sage.py` | 已合入；`E:\cuda\bin\nvcc.exe` (`CUDA 13.2`) 自动编译 WMMA C++17 核 + `@triton.jit` 双高速后端，`cos=0.99995`，提速 **`2.98× ~ 3.18×`** |
| **Phase 2B：`Zero-Gather` 原地 Triton 稀疏训练核** | `train/triton_block_sparse_attn.py` | 已合入；`BLOCK_M=64, BLOCK_N=64, stages=1`，片上共享内存 **`40.0 KB ≤ 64 KB` LDS**（专治 MI300X `gfx942`）；`S=8192` 下单层 **`7.21×` 提速**，峰值显存比 `sdpa_mask` **反省 `363.7 MiB`**（彻底消灭 `+69 GB` HBM Gather 膨胀！） |
| **v3.0 千步防肢体错位训练器 & 筛片器** | `train/train_h3_lora.py`, `train/slice_lora_stylekeep.py`, `train/run_teacher.py`, `train/gen_teacher_native.py`, `train/boot.py` | 已合入；支持 `--attn-backend triton_bs`、`--train-refiner` (`208` 层 `416/416` 活梯度)、`--vel-t-weight 0.20` ($\Delta_t v$ 帧间防错位)、`--orth-weight 0.02`、`--grad-accum`、`--ema-decay 0.995` 与 `--best-of-k 3` 教师解剖学筛片 |
| **Veo 七角色单人裁切立绘库（24 张）** | `D:/comfyui/ComfyUI/input/veo_cast/` + `train/split_turnaround_sheet.py` | 已落盘并逐张视觉核验（正/侧/背独立成图，严格单人 2 手 2 腿，消除三联图 6 腿自干扰） |
| **Veo 240 条官方六段式 R2V 提示词库** | `train/prompts_v3_veo_240.jsonl` + `train/build_v3_veo_240.py` | `@prompt-architect` (`Neon`) 正在执行最终落盘校验，完成后自动合入 `train/` |
| **ComfyUI 真机验证片 Run 1（已跑完）** | `D:/comfyui/ComfyUI/output/MiniMaxH3/v3_verify_run1_duel_00001-audio.mp4` | **已出片成功！** `DaSiWa v5xs` 三槽混挂 (`turbo_4STEPS + pika r=384 + v2.9`) -> `QR R=512→64` -> `rotated_int8`，二采仅 **`125.0s`**（峰值 `0.77 GiB`），龙娘与 Grok 战斧刚体及四肢完全正常！ |

---

## 二、交给 DeepSeek 的本地验证任务清单（3 步闭环）

> 配套可执行脚本已就绪：`D:/dev/colab/deepseek_comfy_task/run_v3_comfy_verify.py` 与任务书 `D:/dev/colab/deepseek_comfy_task/TASK_FOR_DEEPSEEK.md`。

### 验证 1：一键复核 Phase 1 + Phase 2B 自动化测试门禁（约 1 分钟，零人工）
在 Git Bash (`D:/software/Git/bin/bash.exe`) 下执行（确保此时无 ComfyUI 占显存）：
```bash
cd /d/comfyui/ComfyUI/custom_nodes/comfyui-h3-seamkit
/d/comfyui/comfyenv/python.exe tests/test_phase1_anime_engine.py
/d/comfyui/comfyenv/python.exe tests/test_phase2b_triton_and_trainer.py
/d/comfyui/comfyenv/python.exe train/bench_phase2_mi300x.py --self-test --seq-len 8192
```
**通过标准**：
- `test_phase1_anime_engine.py`：`6/6 OK`（`AdaLN` 误差 `< 5e-4`、`QR-Core` `cos > 0.999999`、`nvcc 13.2` / `Triton` `cos > 0.9999`）；
- `test_phase2b_triton_and_trainer.py`：全部通过（`triton_bs` `LDS = 40.0 KB < 64 KB`、8 层 Checkpoint 显存比 `sdpa_mask` 更低、`416/416` 活梯度）。

### 验证 2：跑完 ComfyUI 真机视频验证 Run 2（双子座猫娘「正+背双卡」360° 旋身防错位测试）
> **重要排障提示**：此前 `@comfy-verifier` 跑完 Run 1（已成功出片 `v3_verify_run1_duel_00001-audio.mp4`）后连续跑 Run 2 触发 `aimdo` 报错，根因是启动 ComfyUI 时**漏加了 `--disable-async-offload`** 且宿主机可用物理内存仅剩 `2.1 GiB`。现已在 `run_v3_comfy_verify.py` 中将 `head_chunks` 锁稳为 `2` 并在提交前自动调用 `/free` 卸载缓存！

执行步骤（Git Bash）：
```bash
# 1) 带 --disable-async-offload 启动无头 ComfyUI（8GB + 32GB Windows 必加！）
cd /d/comfyui/ComfyUI
/d/comfyui/comfyenv/python.exe -u main.py --listen 127.0.0.1 --port 8188 --disable-async-offload > /d/dev/colab/deepseek_comfy_task/comfyui_server.log 2>&1 &

# 等 127.0.0.1:8188 就绪后，运行已写好的 Run 2（双子座星辉猫娘 正+背双单人卡 360° 空中旋身踢）：
/d/comfyui/comfyenv/python.exe /d/dev/colab/deepseek_comfy_task/run_v3_comfy_verify.py --run 2
```
**验收动作**：
1. 检查生成的 `D:/comfyui/ComfyUI/output/MiniMaxH3/v3_verify_run2_spin360_00001-audio.mp4`；
2. 抽取 Run 1（`v3_verify_run1_duel_00001-audio.mp4`）与 Run 2（`v3_verify_run2_spin360_00001-audio.mp4`）的 0°/90°/180°/270° 关键帧拼成同屏检验图，重点确认：
   - 切分三视图为「`<Picture 1>` 正面单人 + `<Picture 2>` 背面单人」后，180° 转身背面是否正确衔接背面蝴蝶结与单条猫尾，是否消除了旧版整张 3 视图直喂的「6 手 6 腿反折错位」；
   - 测试完成后关闭后台 ComfyUI 释放显存。

---

## 三、云端 AMD MI300X 下一步验证与千步开练步骤

下次开启魔搭 / AMD MI300X 192GB 实例时，按顺序执行以下 3 步：

1. **先清 NAS 用户配额（解决 `Errno 122 Disk quota exceeded`）**：
   ```bash
   rm -f /mnt/data/h3_v3/work/lora_run_v3/steps/step_0000{25,50,60,80}.safetensors \
         /mnt/data/h3_v3/work/lora_run_v3/steps/step_0001{00,20}.safetensors
   export HF_HOME=/tmp/hf_cache MODELSCOPE_CACHE=/tmp/ms_cache
   du -h --max-depth=2 /mnt/data | sort -hr | head -n 15
   ```
2. **10 分钟跑通 Phase 2B `triton_bs` (`Zero-Gather`) 真机 A/B 提速门禁**：
   同步最新仓库代码至 `/mnt/data/h3_v3/comfyui-h3-seamkit` 后执行：
   ```bash
   cd /mnt/data/h3_v3/comfyui-h3-seamkit
   python3 train/bench_phase2_mi300x.py --seq-len 26624 --base-steps 2 --p2-steps 3 --upload-ms
   ```
   确认 `triton_bs` 在 MI300X 上峰值显存稳在 **`~73 GB`（零膨胀）** 且端到端步时从 `~253s` 大幅压降至 **`~65–85s`**！
3. **启动 `1,100` 步千步精训课程（详见 `docs/V3_LONG_HORIZON_1000STEP_AND_LIMB_FIX_PLAN.md`）**：
   - 上传 `D:/comfyui/ComfyUI/input/veo_cast/*.png` 至云端 `ComfyUI/input/veo_cast/`；
   - Stage 0：`boot.py --mode teacher --prompts train/prompts_v3_veo_240.jsonl --best-of-k 3` 采集零错位黄金二次元教师；
   - Stage I–III：开启 `--attn-backend triton_bs --train-refiner --vel-t-weight 0.20 --orth-weight 0.02 --grad-accum 2 --ema-decay 0.995` 推进至 `1,100` 步收官！
