#!/usr/bin/env bash
# Day2 状态心跳：每 10 分钟把进度 JSON 上传到魔搭私有仓，供本地无浏览器巡检
set -uo pipefail
PERSIST=/mnt/data/h3_v3
while true; do
  python3 - <<'PY'
import glob, json, time
from pathlib import Path

p = Path("/mnt/data/h3_v3")
run = p / "work/lora_run_v3"

def tail_metrics(n=3):
    f = run / "logs" / "metrics.jsonl"
    if not f.is_file():
        return []
    out = []
    for ln in f.read_text(encoding="utf-8", errors="ignore").strip().splitlines()[-n:]:
        try:
            out.append(json.loads(ln))
        except Exception:
            pass
    return out

steps = []
if (run / "steps").is_dir():
    steps = sorted(x.name for x in (run / "steps").glob("step_*.safetensors"))[-6:]

milestone = []
mf = p / "logs" / "milestones_day2.log"
if mf.is_file():
    milestone = mf.read_text(encoding="utf-8", errors="ignore").strip().splitlines()[-2:]

st = {
    "ts": time.strftime("%F %T"),
    "teacher_pts": len(glob.glob(str(p / "work/teacher_cache/sakuga*.pt"))),
    "steps": steps,
    "resume": (run / "resume" / "latest_state.pt").exists(),
    "metrics": tail_metrics(),
    "done_day2": (p / "logs" / "DONE_DAY2.txt").exists(),
    "done_fb": (p / "logs" / "DONE_DAY2_FALLBACK.txt").exists(),
    "milestone": milestone,
}
tmp = Path("/tmp/status_day2.json")
tmp.write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")
tok = Path("/mnt/data/h3_v3/work/mstoken.txt").read_text(encoding="utf-8").strip()
try:
    from modelscope_hub.api import HubApi
    api = HubApi(token=tok)
except ImportError:
    from modelscope.hub.api import HubApi
    api = HubApi(); api.login(tok)
for attempt in range(3):
    try:
        api.upload_file(repo_id="coolwind123/h3-teacher-cache", repo_type="model",
                        path_or_fileobj=str(tmp), path_in_repo="candidates_v3/status_day2.json",
                        commit_message="day2 status heartbeat")
        break
    except Exception as e:
        print("upload fail", attempt + 1, e)
        time.sleep(5)
PY
  sleep 600
done
