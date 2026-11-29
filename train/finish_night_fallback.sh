#!/usr/bin/env bash
# 06:20 兜底收尾：若主脚本还没产出 DONE_TONIGHT，则优雅终止训练、取最新断点切片并回传魔搭仓。
# 幂等：DONE_TONIGHT 已存在则直接退出；不会重复上传。
set -uo pipefail

PERSIST="/mnt/data/h3_v3"
WORK="${PERSIST}/work"
RUN_DIR="${WORK}/lora_run_v3"
LOG_DIR="${PERSIST}/logs"
MS_REPO="coolwind123/h3-teacher-cache"
DONE="${LOG_DIR}/DONE_TONIGHT.txt"
MARK="${LOG_DIR}/DONE_TONIGHT_FALLBACK.txt"
TOKEN_FILE="${WORK}/mstoken.txt"

log() { echo "[fallback $(date '+%F %T')] $*" | tee -a "${LOG_DIR}/fallback_finish.log"; }

# 等到 06:20（显式东八区，避免容器时区漂移；若启动时已过则立即执行）
target=$(TZ=Asia/Shanghai date -d "2026-11-28 06:20:00 +0800" +%s)
while [ "$(date +%s)" -lt "${target}" ]; do
  sleep 120
done

[ -f "${MARK}" ] && { log "兜底已执行过，退出"; exit 0; }
[ -f "${DONE}" ] && { log "主脚本已完成，退出"; exit 0; }
log "06:20 主脚本未完成，执行兜底收尾"

pkill -TERM -f "train_h3_lora.py" 2>/dev/null || true
# 给主脚本 180s 窗口：TERM 后它会继续 Stage 3 切片/回传；若已完成则退出，避免双写竞态
sleep 180
if [ -f "${DONE}" ]; then
  log "主脚本在 180s 内完成，跳过兜底切片，避免竞态"
  exit 0
fi
pkill -f "ComfyUI/main.py" 2>/dev/null || true

LATEST=$(ls -1 "${RUN_DIR}"/steps/step_*.safetensors 2>/dev/null | sort | tail -n 1)
if [ -z "${LATEST}" ]; then
  log "[FAIL] 无断点，写 ABORTED"; echo "[TONIGHT_ABORTED] no step" > "${MARK}"; exit 4
fi
log "最新断点 ${LATEST}"

OUT_SLICE="${RUN_DIR}/minimax_h3_sol_sharp_v3_night1_fallback_stylekeep.safetensors"
python3 "${PERSIST}/comfyui-h3-seamkit/train/slice_lora_stylekeep.py" \
  --input "${LATEST}" --output "${OUT_SLICE}" --preset action_stylekeep \
  >> "${LOG_DIR}/fallback_finish.log" 2>&1 || log "[WARN] 切片失败"

LATEST_STEP="${LATEST}" OUT_SLICE="${OUT_SLICE}" RUN_DIR="${RUN_DIR}" \
TOKEN_FILE="${TOKEN_FILE}" MS_REPO="${MS_REPO}" \
python3 - >> "${LOG_DIR}/fallback_finish.log" 2>&1 <<'PY'
import os
from pathlib import Path
tok = Path(os.environ["TOKEN_FILE"]).read_text(encoding="utf-8").strip()
repo = os.environ["MS_REPO"]
run_dir = Path(os.environ["RUN_DIR"])
files = [
    (Path(os.environ["OUT_SLICE"]), "candidates_v3/minimax_h3_sol_sharp_v3_night1_fallback_stylekeep.safetensors"),
    (Path(os.environ["LATEST_STEP"]), f"candidates_v3/{Path(os.environ['LATEST_STEP']).name}"),
    (run_dir / "logs" / "metrics.jsonl", "candidates_v3/metrics_night1_fallback.jsonl"),
]
from modelscope_hub.api import HubApi
api = HubApi(token=tok)
for lp, rp in files:
    if not lp.is_file():
        print("[SKIP]", lp.name); continue
    for attempt in range(3):
        try:
            api.upload_file(repo_id=repo, repo_type="model",
                            path_or_fileobj=str(lp), path_in_repo=rp,
                            commit_message=f"fallback {lp.name}")
            print(f"[UPLOADED] {lp.name} -> {rp} ({lp.stat().st_size/1024/1024:.1f} MiB)")
            break
        except Exception as e:
            print(f"[RETRY {attempt+1}] {lp.name}: {e}")
PY

{
  echo "FINISHED_AT=$(date -Iseconds)"
  ls -lh "${OUT_SLICE}" "${RUN_DIR}/steps/" "${RUN_DIR}/resume/" 2>/dev/null
  echo "[ALL_TONIGHT_DONE_FALLBACK]"
} | tee "${MARK}"

log "[ALL_TONIGHT_DONE_FALLBACK] 兜底收尾完成，请停止实例！"
