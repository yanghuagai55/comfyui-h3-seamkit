#!/usr/bin/env bash
# 魔搭 AMD MI300X · 通宵一镜到底总控（与 docs/AMD_MI300X_V3_ACTION_LORA_PLAN.md Step 3 严格对应）
# 阶段：4A 32 条教师(20×39f + 12×73f，按 cache .pt 断点跳过) → 4A-BACKUP 备份 → 4B 420 步训练
#      → 4C 双档 action_stylekeep 切片(s420 + s250) → 4D 评测 → 4E 回传魔搭私有仓
# 纯本地模式：不触 HF；所有产物落 /mnt/data/h3_v3。可重复执行（幂等）。
set -uo pipefail

PERSIST="${PERSIST_ROOT:-/mnt/data/h3_v3}"
WORK_DIR="${PERSIST}/work"
MODEL_ROOT="${PERSIST}/models"
CODE_DIR="${PERSIST}/comfyui-h3-seamkit"
COMFY_DIR="${COMFY_DIR:-/content/ComfyUI}"
CACHE_DIR="${WORK_DIR}/teacher_cache"
RUN_DIR="${WORK_DIR}/lora_run_v3"
EVAL_DIR="${WORK_DIR}/eval_v3_s420"
LOG_DIR="${PERSIST}/logs"
MS_REPO="${MS_REPO:-coolwind123/h3-teacher-cache}"
PROMPTS="${CODE_DIR}/train/prompts_sakuga_action_32.jsonl"

mkdir -p "${LOG_DIR}" "${CACHE_DIR}" "${RUN_DIR}" "${EVAL_DIR}"
export PYTORCH_HIP_ALLOC_CONF="expandable_segments:True"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export MODELSCOPE_API_TOKEN="$(cat "${WORK_DIR}/mstoken.txt")"
CLIP_NAME="$(cat "${WORK_DIR}/rocm_clip_name.txt")"

rm -f "${LOG_DIR}/DONE_OVERNIGHT.txt"
cd "${CODE_DIR}" || { echo "FATAL: ${CODE_DIR} 不存在"; exit 2; }

log() { echo "[overnight $(date '+%F %T')] $*" | tee -a "${LOG_DIR}/milestones.log"; }

# 运行期防 1h 空闲误回收心跳（脚本退出时 trap 终止）
(
  while kill -0 $$ 2>/dev/null; do
    date -Iseconds > /mnt/workspace/.overnight_heartbeat 2>/dev/null || true
    curl -fsS --max-time 3 http://127.0.0.1:8888/ >/dev/null 2>&1 || true
    sleep 600
  done
) &
HEARTBEAT_PID=$!
cleanup() {
  kill "${HEARTBEAT_PID}" 2>/dev/null || true
  pkill -f "ComfyUI/main.py" 2>/dev/null || true
}
trap cleanup EXIT

comfy_up() { curl -sf --max-time 3 http://127.0.0.1:8188/system_stats >/dev/null 2>&1; }
ensure_comfy() {
  comfy_up && { log "[comfy] 已在运行"; return 0; }
  log "[comfy] 启动 ComfyUI ..."
  ( cd "${COMFY_DIR}" && nohup python3 main.py --listen 127.0.0.1 --port 8188 \
      --enable-assets --enable-manager --disable-auto-launch \
      > "${LOG_DIR}/comfyui_overnight.log" 2>&1 & )
  for _ in $(seq 1 60); do comfy_up && { log "[comfy] 就绪"; return 0; }; sleep 3; done
  log "[comfy] FATAL 180s 未就绪，见 ${LOG_DIR}/comfyui_overnight.log"; return 1
}

# ---------- STAGE 4A：32 条教师，按 frames 分两段（boot.py 不透传 --frames，故直接调 run_teacher.py） ----------
log "=== STAGE 4A: 全量 32 条零模糊作画教师生成 (20x39f + 12x73f) ==="

python3 - <<'PY' | tee -a "${LOG_DIR}/milestones.log"
import json
from pathlib import Path
src = Path("/mnt/data/h3_v3/comfyui-h3-seamkit/train/prompts_sakuga_action_32.jsonl")
cache = Path("/mnt/data/h3_v3/work/teacher_cache")
done = {p.stem for p in cache.glob("*.pt") if p.stat().st_size > 1024}
buckets = {39: [], 73: []}
for line in src.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    obj = json.loads(line)
    if str(obj["id"]) in done:
        continue
    fr = int(obj.get("frames", 39))
    buckets.setdefault(fr, []).append(line)
for fr, rows in buckets.items():
    dst = Path(f"/tmp/pending_sakuga_{fr}.jsonl")
    dst.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
    print(f"[filter] frames={fr} pending={len(rows)}")
print(f"[filter] total_in_cache={len(done)}")
PY

P39=$(wc -l < /tmp/pending_sakuga_39.jsonl 2>/dev/null | tr -d ' ')
P73=$(wc -l < /tmp/pending_sakuga_73.jsonl 2>/dev/null | tr -d ' ')
log "[teacher] pending 39f=${P39:-0} 73f=${P73:-0}"

teacher_pass() {  # $1=frames $2=pending文件 $3=预算分钟 $4=shard
  local frames="$1" prompts="$2" budget="$3" shard="$4"
  [ -s "${prompts}" ] || { log "[teacher] frames=${frames} 无待生成样本，跳过"; return 0; }
  ensure_comfy || return 1
  log "[teacher] frames=${frames} budget=${budget}min shard=${shard}"
  python3 train/run_teacher.py \
    --comfy "${COMFY_DIR}" \
    --prompts "${prompts}" \
    --frames "${frames}" \
    --steps 28 --cfg 5.5 \
    --zup-mode hybrid --min-motion-lapvar 75.0 --max-qa-retries 2 \
    --shard-size "${shard}" --budget-min "${budget}" \
    --unet minimax_h3_ref2va_pruned_bf16.safetensors \
    --clip "${CLIP_NAME}" \
    --video-vae minimax_h3_sol_vae_fp16.safetensors \
    --audio-vae minimax_h3_audio_vae_fp32.safetensors \
    --upscaler h3_upscaler_sharpness_2000steps_v0.1_fp32.safetensors \
    --base "${MODEL_ROOT}/diffusion_models/minimax_h3_ref2va_pruned_bf16.safetensors" \
    --cache "${CACHE_DIR}" --out /tmp/h3_native_raw \
    --repo "" \
    >> "${LOG_DIR}/overnight_full.log" 2>&1
  log "[teacher] frames=${frames} rc=$? cache=$(find "${CACHE_DIR}" -maxdepth 1 -name '*.pt' | wc -l)"
  return 0
}

# 上采样器文件名兼容：优先真实文件名，缺失则用约定别名
UPS="${MODEL_ROOT}/upscale_models/h3_upscaler_sharpness_2000steps_v0.1_fp32.safetensors"
[ -f "${UPS}" ] || log "[WARN] 缺少放大器 ${UPS}（教师 zup 可能失败）"

teacher_pass 39 /tmp/pending_sakuga_39.jsonl 110 5
teacher_pass 73 /tmp/pending_sakuga_73.jsonl 120 4

# ---------- STAGE 4A-BACKUP ----------
log "=== STAGE 4A-BACKUP: 关闭 ComfyUI，清理 raw，备份新增 sakuga 教师 ==="
pkill -f "ComfyUI/main.py" 2>/dev/null || true
sleep 6
rm -rf /tmp/h3_native_raw /tmp/h3_zup_tmp

SAKUGA_COUNT=$(find "${CACHE_DIR}" -maxdepth 1 -name 'sakuga*.pt' | wc -l | tr -d ' ')
TOTAL_COUNT=$(find "${CACHE_DIR}" -maxdepth 1 -name '*.pt' | wc -l | tr -d ' ')
log "teacher_cache 汇总: sakuga=${SAKUGA_COUNT}/32, total=${TOTAL_COUNT}"

if [ "${SAKUGA_COUNT}" -gt 0 ]; then
  tar --zstd -cf /tmp/sakuga_v3_teachers.tar.zst -C "${CACHE_DIR}" \
    $(cd "${CACHE_DIR}" && ls sakuga*.pt) 2>>"${LOG_DIR}/overnight_full.log" && {
    TARBALL=/tmp/sakuga_v3_teachers.tar.zst TOKEN_FILE="${WORK_DIR}/mstoken.txt" MS_REPO="${MS_REPO}" \
    python3 - >> "${LOG_DIR}/overnight_full.log" 2>&1 <<'PY'
import os
from pathlib import Path
src = os.environ["TARBALL"]
dst = "teacher_cache_v3_action/sakuga_v3_teachers.tar.zst"
tok = Path(os.environ["TOKEN_FILE"]).read_text(encoding="utf-8").strip()
try:
    from modelscope_hub.api import HubApi
    api = HubApi(token=tok)
    api.upload_file(repo_id=os.environ["MS_REPO"], repo_type="model",
                    path_or_fileobj=src, path_in_repo=dst,
                    commit_message="overnight sakuga teachers")
    print("[UPLOADED_TEACHER_SHARD]", dst)
except Exception as e:
    print("[WARN] 教师备份上传失败（本地 NAS 已存妥，不阻塞训练）:", e)
PY
      rm -f /tmp/sakuga_v3_teachers.tar.zst
    } || log "[WARN] 教师备份打包失败（不阻塞训练）"
fi

# ---------- STAGE 4B：420 步训练 ----------
log "=== STAGE 4B: 全桶 (22,39,73) 无损扩秩热启直训 420 步 ==="
run_train() {
  local frames_arg="$1"
  python3 train/train_h3_lora.py \
    --comfy "${COMFY_DIR}" \
    --base "${MODEL_ROOT}/diffusion_models/minimax_h3_ref2va_pruned_bf16.safetensors" \
    --cache "${CACHE_DIR}" \
    --out "${RUN_DIR}" \
    --phase A \
    --frames "${frames_arg}" \
    --steps 420 \
    --rank-attn 64 --rank-mlp 32 \
    --init-lora "${PERSIST}/assets/final/minimax_h3_sol_sharp_v2_final.safetensors" \
    --attn-backend sdpa_mask --block-size 64 \
    --lf-base-anchor --lf-kernel 5 \
    --motion-gate-tau 0.35 --grad-xy-weight 0.15 --action-boost 2.5 \
    --optim adamw --lr 7e-5 --warmup 25 --grad-clamp 10 \
    --save-every 50 --log-every 5 \
    --auto-resume \
    >> "${LOG_DIR}/overnight_full.log" 2>&1
}

run_train "22,39,73" || log "[WARN] 22,39,73 训练中途退出，检查是否需 22,39 自愈续训"

if [ ! -s "${RUN_DIR}/steps/step_000420.safetensors" ]; then
  log "[SELF-HEAL] 未检测到 step_000420.safetensors，切换 --frames 22,39 自动断点续训至 420 步"
  run_train "22,39"
fi

if [ ! -s "${RUN_DIR}/steps/step_000420.safetensors" ]; then
  LATEST="$(ls -1 "${RUN_DIR}"/steps/step_*.safetensors 2>/dev/null | sort | tail -1)"
  log "[FAIL] 420 步未达成，最新断点=${LATEST:-无}；写入 ABORTED 标记"
  echo "[OVERNIGHT_ABORTED] $(date -Iseconds) latest=${LATEST:-none}" | tee -a "${LOG_DIR}/DONE_OVERNIGHT.txt"
  exit 4
fi

log "420 步训练圆满落盘: $(ls -lh "${RUN_DIR}/steps/step_000420.safetensors" | awk '{print $5, $9}')"

# ---------- STAGE 4C：双档 action_stylekeep 切片 ----------
log "=== STAGE 4C: 导出双档 action_stylekeep 切片 (s420 主力 + s250 对照) ==="
python3 train/slice_lora_stylekeep.py \
  --input "${RUN_DIR}/steps/step_000420.safetensors" \
  --output "${RUN_DIR}/minimax_h3_sol_sharp_v3_final_action_stylekeep.safetensors" \
  --preset action_stylekeep >> "${LOG_DIR}/overnight_full.log" 2>&1 \
  || log "[WARN] s420 切片失败"

if [ -f "${RUN_DIR}/steps/step_000250.safetensors" ]; then
  python3 train/slice_lora_stylekeep.py \
    --input "${RUN_DIR}/steps/step_000250.safetensors" \
    --output "${RUN_DIR}/minimax_h3_sol_sharp_v3_s250_action_stylekeep.safetensors" \
    --preset action_stylekeep >> "${LOG_DIR}/overnight_full.log" 2>&1 \
    || log "[WARN] s250 切片失败"
fi

# ---------- STAGE 4D：评测 ----------
log "=== STAGE 4D: 峰值运动 ROI 锐度与三联视频 A/B 验收 ==="
python3 train/eval_lora_a100.py \
  --comfy "${COMFY_DIR}" \
  --base "${MODEL_ROOT}/diffusion_models/minimax_h3_ref2va_pruned_bf16.safetensors" \
  --vae "${MODEL_ROOT}/vae/minimax_h3_sol_vae_fp16.safetensors" \
  --cache "${CACHE_DIR}" \
  --lora "${RUN_DIR}/steps/step_000420.safetensors" \
  --eval-frames 39 --samples 2 \
  --out "${EVAL_DIR}" \
  > "${LOG_DIR}/eval_s420.log" 2>&1 || log "[WARN] eval_lora_a100 非致命异常，继续回传权重"

# ---------- STAGE 4E：回传魔搭私有仓 ----------
log "=== STAGE 4E: 全量成品回传 ${MS_REPO} -> candidates_v3/ ==="
TOKEN_FILE="${WORK_DIR}/mstoken.txt" MS_REPO="${MS_REPO}" RUN_DIR="${RUN_DIR}" EVAL_DIR="${EVAL_DIR}" \
python3 - > "${LOG_DIR}/upload_overnight.log" 2>&1 <<'PY'
import os
from pathlib import Path

tok = Path(os.environ["TOKEN_FILE"]).read_text(encoding="utf-8").strip()
repo = os.environ["MS_REPO"]
run_dir = Path(os.environ["RUN_DIR"])
eval_dir = Path(os.environ["EVAL_DIR"])

targets = [
    (run_dir / "minimax_h3_sol_sharp_v3_final_action_stylekeep.safetensors",
     "candidates_v3/minimax_h3_sol_sharp_v3_final_action_stylekeep.safetensors"),
    (run_dir / "steps" / "step_000420.safetensors", "candidates_v3/step_000420.safetensors"),
    (run_dir / "minimax_h3_sol_sharp_v3_s250_action_stylekeep.safetensors",
     "candidates_v3/minimax_h3_sol_sharp_v3_s250_action_stylekeep.safetensors"),
    (run_dir / "logs" / "metrics.jsonl", "candidates_v3/metrics.jsonl"),
]
if eval_dir.is_dir():
    for fp in sorted(eval_dir.iterdir()):
        if fp.is_file():
            targets.append((fp, f"candidates_v3/eval_v3_s420/{fp.name}"))

api = None
try:
    from modelscope_hub.api import HubApi
    api = HubApi(token=tok)
except Exception as e:
    print("[WARN] modelscope_hub 不可用，改走 CLI:", e)

ok = 0
for local_p, remote_p in targets:
    if not local_p.is_file():
        print("[SKIP]", local_p.name)
        continue
    uploaded = False
    if api is not None:
        for attempt in range(3):
            try:
                api.upload_file(repo_id=repo, repo_type="model",
                                path_or_fileobj=str(local_p), path_in_repo=remote_p,
                                commit_message=f"overnight {local_p.name}")
                uploaded = True
                break
            except Exception as e:
                print(f"[RETRY {attempt+1}] {local_p.name}: {e}")
    if not uploaded:
        print("[FAIL]", local_p.name)
        continue
    ok += 1
    print(f"[UPLOADED] {local_p.name} -> {remote_p} ({local_p.stat().st_size/1024/1024:.2f} MiB)")

print(f"[UPLOAD_SUMMARY] ok={ok}/{len(targets)}")
PY

cat "${LOG_DIR}/upload_overnight.log" | grep -E '^\[UPLOADED\]|^\[UPLOAD_SUMMARY\]' | tee -a "${LOG_DIR}/milestones.log"

{
  echo "FINISHED_AT=$(date -Iseconds)"
  echo "--- LORA OUTPUTS ---"
  ls -lh "${RUN_DIR}"/*.safetensors "${RUN_DIR}/steps/" "${RUN_DIR}/resume/" 2>/dev/null
  echo "--- EVAL OUTPUTS ---"
  ls -lh "${EVAL_DIR}/" 2>/dev/null || true
  echo "[ALL_OVERNIGHT_DONE]"
} | tee "${LOG_DIR}/DONE_OVERNIGHT.txt"

log "[ALL_OVERNIGHT_DONE] 通宵全流程完成，请立即停止魔搭实例！"
