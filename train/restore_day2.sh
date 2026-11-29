#!/usr/bin/env bash
set -uo pipefail
PERSIST=/mnt/data/h3_v3
CODE=${PERSIST}/comfyui-h3-seamkit
COMFY=${PERSIST}/ComfyUI
LOG=${PERSIST}/logs/restore_day2.log
exec >> "${LOG}" 2>&1
echo "[restore] start $(date -Iseconds)"
mkdir -p /content
ln -sfn "${COMFY}" /content/ComfyUI
ln -sfn "${PERSIST}/work" /content/work
ln -sfn "${PERSIST}/models" /content/local_models
echo "[restore] symlinks done"
for req in "${COMFY}/requirements.txt" "${COMFY}/custom_nodes/comfyui-minimax-h3-audio-T8/requirements.txt"; do
  [ -f "${req}" ] || continue
  echo "[restore] pip from ${req}"
  grep -viE '^(torch|torchvision|torchaudio)([=<>!~ ]|$)' "${req}" > /tmp/req_filtered.txt || true
  pip install -q -r /tmp/req_filtered.txt || true
done
python3 "${CODE}/train/revert_full_ckpt.py"
mkdir -p "${COMFY}/custom_nodes/comfyui-h3-seamkit/train"
cp -f "${CODE}/train/dense_rope_patch.py" "${CODE}/train/run_teacher.py" "${COMFY}/custom_nodes/comfyui-h3-seamkit/train/"
python3 -c "import torch, safetensors, zstandard; print('[restore] deps', torch.__version__)"
test -s "${PERSIST}/work/lora_run_v3/resume/latest_state.pt" && echo "[restore] resume ok"
ls -l /content/
echo READY > "${PERSIST}/logs/restore_day2.ready"
echo "[restore] done $(date -Iseconds)"
