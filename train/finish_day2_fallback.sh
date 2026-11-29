#!/usr/bin/env bash
set -uo pipefail
PERSIST="/mnt/data/h3_v3"; WORK="${PERSIST}/work"; RUN_DIR="${WORK}/lora_run_v3"; LOG_DIR="${PERSIST}/logs"
DONE="${LOG_DIR}/DONE_DAY2.txt"; MARK="${LOG_DIR}/DONE_DAY2_FALLBACK.txt"
# 从启动起算 405 分钟（6小时45分），彻底免疫容器 UTC/CST 时区差异！
DEADLINE=$(( $(date +%s) + 405 * 60 ))
while [ "$(date +%s)" -lt "${DEADLINE}" ]; do
  [ -f "${DONE}" ] && exit 0
  sleep 120
done
[ -f "${DONE}" ] || [ -f "${MARK}" ] && exit 0
echo "[fallback $(date '+%F %T')] 达到 6h45m 护栏，发 SIGTERM 触发收尾" >> "${LOG_DIR}/fallback_day2.log"
pkill -TERM -f "train_h3_lora.py" 2>/dev/null || true
sleep 180
[ -f "${DONE}" ] && exit 0
pkill -f "ComfyUI/main.py" 2>/dev/null || true
LATEST=$(ls -1 "${RUN_DIR}"/steps/step_*.safetensors 2>/dev/null | sort | tail -n 1)
[ -z "${LATEST}" ] && exit 4
OUT_SLICE="${RUN_DIR}/minimax_h3_sol_sharp_v3_day2_fallback_stylekeep.safetensors"
python3 "${PERSIST}/comfyui-h3-seamkit/train/slice_lora_stylekeep.py" \
  --input "${LATEST}" --output "${OUT_SLICE}" --preset action_stylekeep >> "${LOG_DIR}/fallback_day2.log" 2>&1
LATEST_STEP="${LATEST}" OUT_SLICE="${OUT_SLICE}" RUN_DIR="${RUN_DIR}" \
TOKEN_FILE="${WORK}/mstoken.txt" MS_REPO="coolwind123/h3-teacher-cache" \
python3 - >> "${LOG_DIR}/fallback_day2.log" 2>&1 <<'PY'
import os
from pathlib import Path
tok = Path(os.environ["TOKEN_FILE"]).read_text(encoding="utf-8").strip()
repo = os.environ["MS_REPO"]; run_dir = Path(os.environ["RUN_DIR"])
try:
    from modelscope_hub.api import HubApi
    api = HubApi(token=tok)
except ImportError:
    from modelscope.hub.api import HubApi
    api = HubApi(); api.login(tok)
for lp, rp in [
    (Path(os.environ["OUT_SLICE"]), "candidates_v3/minimax_h3_sol_sharp_v3_day2_fallback_stylekeep.safetensors"),
    (Path(os.environ["LATEST_STEP"]), f"candidates_v3/{Path(os.environ['LATEST_STEP']).name}"),
    (run_dir / "logs" / "metrics.jsonl", "candidates_v3/metrics_day2_fallback.jsonl"),
]:
    if lp.is_file():
        api.upload_file(repo_id=repo, repo_type="model", path_or_fileobj=str(lp), path_in_repo=rp, commit_message=f"day2 fb {lp.name}")
        print("[UPLOADED]", rp)
PY
echo "[ALL_DAY2_DONE_FALLBACK] $(date -Iseconds)" > "${MARK}"
