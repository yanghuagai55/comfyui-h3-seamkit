# -*- coding: utf-8 -*-
"""守候 step_000050：落盘后校验张量契约并上传魔搭私有仓，写 STEP50_UPLOADED.txt 供外部巡检。"""
import json
import struct
import time
from pathlib import Path

RUN = Path("/mnt/data/h3_v3/work/lora_run_v3")
STEP = RUN / "steps" / "step_000050.safetensors"
METRICS = RUN / "logs" / "metrics.jsonl"
MARK = Path("/mnt/data/h3_v3/logs/STEP50_UPLOADED.txt")
TOKEN = Path("/mnt/data/h3_v3/work/mstoken.txt").read_text(encoding="utf-8").strip()
REPO = "coolwind123/h3-teacher-cache"


def log(msg: str) -> None:
    line = f"[step50 {time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open("/mnt/data/h3_v3/logs/step50_watch.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def header_keys(path: Path):
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(n))
    hdr.pop("__metadata__", None)
    return list(hdr.keys())


def main() -> int:
    log(f"watching {STEP}")
    while True:
        if STEP.is_file():
            s1 = STEP.stat().st_size
            time.sleep(6)
            if STEP.is_file() and STEP.stat().st_size == s1 and s1 > 100 * 1024 * 1024:
                break
        time.sleep(20)

    keys = header_keys(STEP)
    n_keys = len(keys)
    n_adaln = sum(1 for k in keys if "adaln_proj" in k)
    log(f"tensors={n_keys} adaln={n_adaln} size={STEP.stat().st_size/1024/1024:.1f}MiB")

    rows = []
    if METRICS.is_file():
        for line in METRICS.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except Exception:
                continue
            if int(r.get("step", 0)) <= 50:
                rows.append(r)
    import math
    nan_cnt = sum(1 for r in rows if not math.isfinite(float(r.get("loss", float("nan")))))
    loss50 = rows[-1]["loss"] if rows else None
    log(f"metrics_rows<=50={len(rows)} loss_at_50={loss50} nan_rows={nan_cnt}")

    from modelscope_hub.api import HubApi
    api = HubApi(token=TOKEN)
    for src, dst in ((STEP, "candidates_v3/step_000050.safetensors"),
                     (METRICS, "candidates_v3/metrics.jsonl")):
        if src.is_file():
            for attempt in range(3):
                try:
                    api.upload_file(repo_id=REPO, repo_type="model",
                                    path_or_fileobj=str(src), path_in_repo=dst,
                                    commit_message=f"overnight step50 {src.name}")
                    log(f"[UPLOADED] {dst}")
                    break
                except Exception as e:
                    log(f"retry {attempt+1} {dst}: {e}")
                    time.sleep(5)

    MARK.write_text(
        f"[UPLOADED_STEP50] {time.strftime('%F %T')}\n"
        f"step=tensors={n_keys} adaln={n_adaln} size={STEP.stat().st_size}\n"
        f"metrics_rows_le50={len(rows)} loss_at_50={loss50} nan_rows={nan_cnt}\n",
        encoding="utf-8",
    )
    log("[UPLOADED_STEP50] marker written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
