#!/usr/bin/env python3
"""Pull and hard-filter real 1080p animation cuts for H3 v3.1 teacher data.

Step 1 of docs/V3_REAL_SAKUGA_TEACHER_INGESTION_SPEC.md:
  - source: HuggingFace tar clip library (default heziiiii/anime_1080p_cliped),
            local 1080p directory, or sakugabooru2025 480p fallback URLs
  - hard gates: 1080p/16:9, no draft tags, safe/score, black-bar crop,
    hard-cut split, unbroken-shot windows, motion/flicker/blur/subtitle QC
  - output: work/real_sakuga_120/clips/sakugareal_XXXX.mp4 + metadata.jsonl
            previews/sheet_XX.jpg contact sheets (6 clips x 4 frames)

This script only fetches and cuts. Encoding to H3 latents is Step 2.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
import tarfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator, Optional

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont

try:
    import av
except Exception as exc:  # pragma: no cover
    raise SystemExit(f"PyAV required: {exc}")

REPO_ROOT = Path(__file__).resolve().parents[1]
TARGET_W, TARGET_H = 1920, 1088
TARGET_FPS = 24
PROXY_W = 480
PROXY_H = 272

# 120 clips: 39f 60%, 22f 25%, 73f 15%
BUCKETS = {39: 72, 22: 30, 73: 18}

EXCLUDE_TAGS = {
    "production materials", "genga", "genga comparison", "storyboard", "layout",
    "sketch", "rough", "unfinished", "key animation", "lineart", "black and white",
    "monochrome", "credits", "opening", "ending", "commercial", "3dcg raw",
}
ACTION_TAGS = {
    "fighting", "action", "weapons", "sword", "martial arts", "running", "jumping",
    "acrobatics", "rotation", "character acting",
}
CAMERA_TAGS = {
    "background animation", "camera movement", "3d background", "perspective", "hair",
    "fabric", "wind",
}
EFFECT_TAGS = {
    "smears", "impact frames", "liquid", "water", "smoke", "sparks", "debris",
}


@dataclass
class ClipRecord:
    id: str
    source: str
    work: str
    src_file: str
    frames: int
    native_width: int
    native_height: int
    src_fps: float
    crop: list[int]
    mean_diff: float
    half_diff_min: float
    max_diff: float
    mean_lum: float
    overexp_ratio: float
    lap_median: float
    subtitle_score: float
    tags: list[str]
    post_id: Optional[int] = None


def normalize_tag(tag: str) -> str:
    return re.sub(r"[_\-]+", " ", str(tag).strip().lower())


def metadata_gate(entry: dict) -> tuple[bool, str, str]:
    """Apply spec §2.1 hard gates. Returns (ok, tier, reason)."""
    url = str(entry.get("image_url") or "").lower()
    if not url.endswith((".mp4", ".webm")):
        return False, "", "not_video"
    w = int(entry.get("width") or 0)
    h = int(entry.get("height") or 0)
    if h <= 0:
        return False, "", "bad_size"
    ar = w / h
    if w >= 1920 and h >= 1080 and 1.70 <= ar <= 1.85:
        tier = "1080p"
    elif w >= 1280 and h >= 720 and 1.70 <= ar <= 1.85:
        tier = "720p"
    else:
        return False, "", "resolution_or_aspect"
    tags = entry.get("tags") or {}
    general = [normalize_tag(x) for x in (tags.get("tag-type-general") or [])]
    if any(t in EXCLUDE_TAGS for t in general):
        return False, "", "draft_or_material_tag"
    if str(entry.get("rating")) != "Safe":
        return False, "", "not_safe"
    try:
        score = int(entry.get("score") or 0)
    except Exception:
        score = 0
    try:
        fav = int(entry.get("favorite_count") or 0)
    except Exception:
        fav = 0
    if not (score >= 15 or fav >= 10):
        return False, "", "low_score"
    return True, tier, ""


def tag_score(entry: dict) -> float:
    tags = entry.get("tags") or {}
    general = {normalize_tag(x) for x in (tags.get("tag-type-general") or [])}
    score = 0.0
    score += 3.0 * len(general & ACTION_TAGS)
    score += 2.0 * len(general & CAMERA_TAGS)
    score += 1.5 * len(general & EFFECT_TAGS)
    try:
        score += min(3.0, math.log10(max(1.0, float(entry.get("score") or 1))) * 1.5)
    except Exception:
        pass
    return score


# ---------------------------------------------------------------- video probe
def probe_video(path: Path) -> dict:
    with av.open(str(path)) as c:
        if not c.streams.video:
            raise RuntimeError("no video stream")
        vs = c.streams.video[0]
        fps = float(vs.average_rate or 0.0) or 24.0
        width = int(vs.codec_context.width)
        height = int(vs.codec_context.height)
        frames = int(vs.frames or 0)
    return {"fps": fps, "width": width, "height": height, "frames": frames}


def iter_frames_24fps(path: Path, resize: Optional[tuple[int, int]] = None,
                      only: Optional[tuple[int, int]] = None) -> Iterator[tuple[int, np.ndarray]]:
    """Decode and resample to TARGET_FPS, yielding (out_index, rgb ndarray)."""
    with av.open(str(path)) as c:
        vs = c.streams.video[0]
        fps = float(vs.average_rate or 0.0) or 24.0
        step = fps / TARGET_FPS
        next_out = 0
        idx = 0
        for frame in c.decode(vs):
            out_idx = int(round(idx / step))
            if out_idx >= next_out:
                if only is None or only[0] <= out_idx < only[1]:
                    img = frame.to_ndarray(format="rgb24")
                    if resize is not None:
                        img = np.asarray(Image.fromarray(img).resize(resize, Image.BILINEAR))
                    yield out_idx, img
                    next_out = out_idx + 1
                elif only is not None and out_idx >= only[1]:
                    return
                if only is not None and out_idx < only[0]:
                    next_out = out_idx + 1
            idx += 1


def decode_proxy(path: Path, max_frames: int = 600) -> tuple[list[np.ndarray], dict]:
    meta = probe_video(path)
    frames: list[np.ndarray] = []
    for _, img in iter_frames_24fps(path, resize=(PROXY_W, PROXY_H)):
        frames.append(img)
        if len(frames) >= max_frames:
            break
    if not frames:
        raise RuntimeError("no frames decoded")
    meta["sampled_frames"] = len(frames)
    return frames, meta


# ------------------------------------------------------------- pure QC helpers
def luma(rgb: np.ndarray) -> np.ndarray:
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)


def detect_letterbox(frames: list[np.ndarray], dark: float = 12.0,
                     max_frac: float = 0.12) -> tuple[tuple[int, int, int, int], str]:
    """Return crop box (x0, y0, x1, y1) in proxy pixels and a reason string."""
    h, w = frames[0].shape[:2]
    band = max(1, int(h * 0.01))
    top = bottom = left = right = 0
    for img in frames[: min(5, len(frames))]:
        g = luma(img)
        if float(g[:band, :].mean()) < dark:
            top += 1
        if float(g[-band:, :].mean()) < dark:
            bottom += 1
        if float(g[:, :band].mean()) < dark:
            left += 1
        if float(g[:, -band:].mean()) < dark:
            right += 1
    n = min(5, len(frames))
    top = int(h * 0.10) if top >= n else 0
    bottom = int(h * 0.10) if bottom >= n else 0
    left = int(w * 0.10) if left >= n else 0
    right = int(w * 0.10) if right >= n else 0
    x0, y0, x1, y1 = left, top, w - right, h - bottom
    cw, ch = x1 - x0, y1 - y0
    if cw <= 8 or ch <= 8:
        return (0, 0, w, h), "empty_crop"
    frac = max(top, bottom, left, right) / max(w, h)
    ar = cw / ch
    if frac > max_frac and abs(ar / (16 / 9) - 1.0) > 0.08:
        return (0, 0, w, h), "letterbox_aspect"
    return (x0, y0, x1, y1), ""


def crop_resize(img: np.ndarray, crop: tuple[int, int, int, int],
                out_size: tuple[int, int] = (TARGET_W, TARGET_H)) -> np.ndarray:
    x0, y0, x1, y1 = crop
    sub = img[y0:y1, x0:x1]
    if sub.size == 0:
        sub = img
    return np.asarray(Image.fromarray(sub).resize(out_size, Image.LANCZOS))


def frame_diffs(frames: list[np.ndarray]) -> np.ndarray:
    if len(frames) < 2:
        return np.zeros((0,), dtype=np.float32)
    arr = np.stack([luma(f) for f in frames], axis=0)
    return np.abs(np.diff(arr, axis=0)).mean(axis=(1, 2)).astype(np.float32)


def lap_var(gray: np.ndarray) -> float:
    g = gray.astype(np.float32)
    if g.shape[0] < 3 or g.shape[1] < 3:
        return 0.0
    lap = (-4.0 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    return float(lap.var())


def find_hardcuts(diffs: np.ndarray, abs_thr: float = 38.0, rel: float = 2.2) -> list[int]:
    """Return indices t (1-based transition) where a hard cut occurs."""
    if diffs.size < 3:
        return []
    med = float(np.median(diffs)) + 1e-6
    cuts = []
    for i in range(1, len(diffs)):
        if diffs[i] > abs_thr and diffs[i] > rel * med and diffs[i] >= diffs[i - 1] * 0.95:
            cuts.append(i + 1)
    return cuts


def unbroken_segments(n_frames: int, cuts: list[int]) -> list[tuple[int, int]]:
    points = [0] + [c for c in cuts if 0 < c < n_frames] + [n_frames]
    segs = []
    for a, b in zip(points[:-1], points[1:]):
        if b - a >= 2:
            segs.append((a, b))
    return segs


def window_metrics(frames: list[np.ndarray]) -> dict:
    diffs = frame_diffs(frames)
    arr = np.stack([luma(f) for f in frames], axis=0)
    lum = arr.mean(axis=(1, 2))
    overexp = (arr > 250).mean(axis=(1, 2))
    lv = [lap_var(luma(f)) for f in frames]
    half = len(diffs) // 2
    return {
        "mean_diff": float(diffs.mean()) if diffs.size else 0.0,
        "half_diff_min": float(min(diffs[:half].mean() if half else 0.0,
                                   diffs[half:].mean() if half else 0.0)),
        "max_diff": float(diffs.max()) if diffs.size else 0.0,
        "mean_lum": float(lum.mean()),
        "min_lum": float(lum.min()),
        "max_lum": float(lum.max()),
        "overexp_ratio": float(overexp.max()),
        "lap_median": float(np.median(lv)),
        "diffs": diffs,
    }


def subtitle_band_score(frames: list[np.ndarray]) -> float:
    """High when a static bright text band sits in the bottom 12%."""
    band = [luma(f)[int(f.shape[0] * 0.88):, :] for f in frames]
    if not band:
        return 0.0
    ratios = np.array([(b > 235).mean() for b in band], dtype=np.float32)
    mean_ratio = float(ratios.mean())
    temporal_std = float(ratios.std())
    if mean_ratio < 0.004:
        return 0.0
    return float(min(1.0, mean_ratio * 40.0 + max(0.0, 0.03 - temporal_std) * 20.0))


def passes_qc(m: dict, subtitle: float) -> bool:
    return (
        4.5 <= m["mean_diff"] <= 45.0
        and m["half_diff_min"] >= 3.0
        and m["max_diff"] <= 55.0
        and 18.0 <= m["min_lum"]
        and m["max_lum"] <= 230.0
        and m["overexp_ratio"] <= 0.35
        and 45.0 <= m["lap_median"] <= 650.0
        and subtitle < 0.75
    )


def window_score(m: dict, subtitle: float) -> float:
    smooth = min(m["mean_diff"], 20.0) * 1.4 + min(m["half_diff_min"], 15.0) * 1.8
    sharp = math.log(max(1.0, m["lap_median"])) * 4.0
    return smooth + sharp - subtitle * 30.0 - max(0.0, m["overexp_ratio"] - 0.15) * 40.0


def candidate_windows(frames: list[np.ndarray], length: int, step: int = 2,
                      trim: int = 3, limit: int = 8) -> list[tuple[float, int]]:
    diffs = frame_diffs(frames)
    cuts = find_hardcuts(diffs)
    segs = unbroken_segments(len(frames), cuts)
    cands: list[tuple[float, int]] = []
    for a, b in segs:
        start = a + trim
        end = b - trim
        if end - start < length:
            continue
        for s in range(start, end - length + 1, step):
            win = frames[s:s + length]
            m = window_metrics(win)
            sub = subtitle_band_score(win)
            if not passes_qc(m, sub):
                continue
            cands.append((window_score(m, sub), s))
    cands.sort(reverse=True)
    return cands[:limit]


def materialize_window(path: Path, start: int, length: int,
                       crop_proxy: tuple[int, int, int, int],
                       proxy_shape: tuple[int, int]) -> tuple[list[np.ndarray], dict]:
    """Decode the chosen window at native resolution, crop and resize to 1920x1088."""
    ph, pw = proxy_shape
    x0, y0, x1, y1 = crop_proxy
    fx0, fy0 = x0 / pw, y0 / ph
    fx1, fy1 = x1 / pw, y1 / ph
    native = probe_video(path)
    nw, nh = native["width"], native["height"]
    crop = (int(fx0 * nw), int(fy0 * nh), int(fx1 * nw), int(fy1 * nh))
    out: list[np.ndarray] = []
    for _, img in iter_frames_24fps(path, only=(start, start + length)):
        out.append(crop_resize(img, crop))
    if len(out) < length:
        raise RuntimeError(f"short window {len(out)}/{length}")
    m = window_metrics(out)
    m["lap_median"] = float(np.median([lap_var(luma(f)) for f in out]))
    m["subtitle"] = subtitle_band_score(out)
    return out, m


def encode_clip(frames: list[np.ndarray], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.mp4")
    c = av.open(str(tmp), mode="w")
    try:
        s = c.add_stream("libx264", rate=TARGET_FPS)
        s.width, s.height = TARGET_W, TARGET_H
        s.pix_fmt = "yuv420p"
        s.options = {"crf": "18", "preset": "veryfast", "x264-params": "keyint=48:min-keyint=1"}
        for img in frames:
            vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(img), format="rgb24")
            for pkt in s.encode(vf):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)
    finally:
        c.close()
    tmp.replace(path)


# ------------------------------------------------------------------- sources
def _hf_headers(token: Optional[str]) -> dict:
    return {"Authorization": f"Bearer {token}"} if token else {}


def hf_list_tars(repo: str, token: Optional[str], include: Optional[str] = None) -> list[dict]:
    url = f"https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true"
    r = requests.get(url, headers=_hf_headers(token), timeout=60)
    r.raise_for_status()
    items = [x for x in r.json() if isinstance(x, dict) and x.get("type") == "file"]
    tars = [x for x in items if str(x.get("path", "")).endswith(".tar")]
    if include:
        rx = re.compile(include)
        tars = [x for x in tars if rx.search(x["path"])]
    return tars


def iter_hf_tar_clips(repo: str, token: Optional[str], work_dir: Path,
                      include: Optional[str], max_per_tar: int,
                      max_bytes: int = 900 * 1024 * 1024) -> Iterator[tuple[str, Path]]:
    work_dir.mkdir(parents=True, exist_ok=True)
    for item in hf_list_tars(repo, token, include):
        name = item["path"]
        url = f"https://huggingface.co/datasets/{repo}/resolve/main/{requests.utils.quote(name)}"
        work = Path(name).stem.replace("_clips", "").strip()
        got = 0
        r = None
        try:
            r = requests.get(url, headers=_hf_headers(token), stream=True, timeout=600)
            r.raise_for_status()
            tf = tarfile.open(fileobj=r.raw, mode="r|")
            for member in tf:
                if not member.isfile():
                    continue
                suffix = Path(member.name).suffix.lower()
                if suffix not in (".mp4", ".webm", ".mkv"):
                    continue
                fh = tf.extractfile(member)
                if fh is None:
                    continue
                dst = work_dir / f"clip_{abs(hash(work)) % 100000:05d}_{got:02d}{suffix}"
                with dst.open("wb") as out:
                    shutil.copyfileobj(fh, out, length=1 << 20)
                got += 1
                yield work, dst
                if got >= max_per_tar:
                    break
            r.close()
        except Exception as exc:
            print(f"[hf] {name} failed: {exc}", flush=True)
        finally:
            if r is not None:
                try:
                    r.close()
                except Exception:
                    pass


def iter_local_clips(root: Path) -> Iterator[tuple[str, Path]]:
    exts = {".mp4", ".mkv", ".webm", ".mov"}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in exts:
            yield p.parent.name or p.stem, p


def iter_sakuga480(meta_path: Path, limit: int = 400) -> Iterator[tuple[str, Path]]:
    """Fallback: metadata-gated 480p URLs (upscaled by caller if allowed)."""
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="sakuga480_"))
    picked = 0
    per_work: dict[str, int] = {}
    with meta_path.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                d = next(iter(json.loads(line).values()))
            except Exception:
                continue
            ok, tier, _ = metadata_gate(d)
            if not ok:
                continue
            tags = d.get("tags") or {}
            work = (tags.get("tag-type-copyright") or ["unknown"])[0]
            if per_work.get(work, 0) >= 3:
                continue
            url = d.get("image_url")
            try:
                r = requests.get(url, timeout=120)
                r.raise_for_status()
            except Exception:
                continue
            dst = tmp / f"sakuga_{d.get('post_id')}{Path(url).suffix}"
            dst.write_bytes(r.content)
            per_work[work] = per_work.get(work, 0) + 1
            picked += 1
            yield work, dst
            if picked >= limit:
                return


# ------------------------------------------------------------------ contacts
def _font(size: int = 16):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def make_contact_sheets(records: list[ClipRecord], clips_dir: Path,
                        previews_dir: Path, per_sheet: int = 6) -> list[Path]:
    previews_dir.mkdir(parents=True, exist_ok=True)
    thumbs_per_clip = 4
    thumb_w, thumb_h = 320, 180
    pad, label_h = 8, 42
    sheet_w = pad + thumbs_per_clip * (thumb_w + pad)
    sheet_h = pad + per_sheet * (thumb_h + label_h + pad)
    sheets: list[Path] = []
    font = _font(14)
    for si in range(0, len(records), per_sheet):
        chunk = records[si:si + per_sheet]
        sheet = Image.new("RGB", (sheet_w, sheet_h), (18, 18, 18))
        draw = ImageDraw.Draw(sheet)
        for ri, rec in enumerate(chunk):
            path = clips_dir / f"{rec.id}.mp4"
            if not path.is_file():
                continue
            frames = []
            want = {0, max(1, rec.frames // 3), max(1, 2 * rec.frames // 3), rec.frames - 1}
            for idx, img in iter_frames_24fps(path):
                if idx in want:
                    frames.append(Image.fromarray(img).resize((thumb_w, thumb_h), Image.BILINEAR))
                if len(frames) >= thumbs_per_clip:
                    break
            y = pad + ri * (thumb_h + label_h + pad)
            for ti, im in enumerate(frames[:thumbs_per_clip]):
                x = pad + ti * (thumb_w + pad)
                sheet.paste(im, (x, y))
            label = (f"{rec.id}  {rec.work[:38]}  {rec.frames}f  diff={rec.mean_diff:.1f}  "
                     f"lap={rec.lap_median:.0f}  src={rec.native_width}x{rec.native_height}")
            draw.text((pad, y + thumb_h + 4), label, fill=(230, 230, 230), font=font)
        out = previews_dir / f"sheet_{si // per_sheet:02d}.jpg"
        sheet.save(out, quality=88)
        sheets.append(out)
    return sheets


# --------------------------------------------------------------------- main
def run_source(args) -> Iterator[tuple[str, Path]]:
    if args.source == "hf-tar":
        token = None
        if args.hf_token_file and Path(args.hf_token_file).is_file():
            token = Path(args.hf_token_file).read_text(encoding="utf-8").strip()
        token = token or os.environ.get("HF_TOKEN") or None
        if not token:
            raise SystemExit("HF token required for gated hf-tar source: --hf-token-file or HF_TOKEN")
        yield from iter_hf_tar_clips(args.hf_repo, token, args.out / "_tmp_hf",
                                     args.hf_include, args.hf_max_per_tar)
    elif args.source == "local-dir":
        if not args.extra_dir:
            raise SystemExit("--extra-dir required for local-dir source")
        yield from iter_local_clips(Path(args.extra_dir))
    elif args.source == "sakuga480":
        if not args.meta:
            raise SystemExit("--meta required for sakuga480 source")
        yield from iter_sakuga480(Path(args.meta))
    else:
        raise SystemExit(f"unknown source {args.source}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch and hard-filter real 1080p sakuga cuts (Step 1)")
    ap.add_argument("--source", choices=["hf-tar", "local-dir", "sakuga480"], default="hf-tar")
    ap.add_argument("--hf-repo", default="heziiiii/anime_1080p_cliped")
    ap.add_argument("--hf-token-file", default=str(Path(r"D:\dev\colab\hf_token.txt")))
    ap.add_argument("--hf-include", default="")
    ap.add_argument("--hf-max-per-tar", type=int, default=3)
    ap.add_argument("--extra-dir", default="")
    ap.add_argument("--meta", default="")
    ap.add_argument("--out", default=str(REPO_ROOT / "work" / "real_sakuga_120"))
    ap.add_argument("--previews", default=str(REPO_ROOT / "previews"))
    ap.add_argument("--limit", type=int, default=120)
    ap.add_argument("--max-per-work", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    clips_dir = out / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    previews_dir = Path(args.previews)

    records: list[ClipRecord] = []
    per_work: dict[str, int] = {}
    bucket_done = {k: 0 for k in BUCKETS}
    idx = 0
    started = time.time()

    for work, src in run_source(args):
        if sum(bucket_done.values()) >= args.limit:
            break
        if per_work.get(work, 0) >= args.max_per_work:
            continue
        try:
            proxy, meta = decode_proxy(src)
        except Exception as exc:
            print(f"[skip] {src.name}: {exc}", flush=True)
            continue
        crop, reason = detect_letterbox(proxy)
        if reason == "letterbox_aspect" or meta["width"] < 1280 or meta["height"] < 720:
            print(f"[skip] {work} {meta['width']}x{meta['height']} {reason}", flush=True)
            continue
        take = 0
        for frames_wanted in (73, 39, 22):
            if bucket_done[frames_wanted] >= BUCKETS[frames_wanted]:
                continue
            cands = candidate_windows(proxy, frames_wanted)
            for _, start in cands[:3]:
                try:
                    full, m = materialize_window(src, start, frames_wanted, crop, proxy[0].shape[:2])
                except Exception as exc:
                    print(f"[skip-window] {work}: {exc}", flush=True)
                    continue
                if not passes_qc(m, m.get("subtitle", 0.0)):
                    continue
                idx += 1
                cid = f"sakugareal_{idx:04d}"
                dst = clips_dir / f"{cid}.mp4"
                if not args.dry_run:
                    encode_clip(full, dst)
                rec = ClipRecord(
                    id=cid, source=args.source, work=work, src_file=src.name,
                    frames=frames_wanted, native_width=meta["width"], native_height=meta["height"],
                    src_fps=meta["fps"], crop=list(crop),
                    mean_diff=round(m["mean_diff"], 3), half_diff_min=round(m["half_diff_min"], 3),
                    max_diff=round(m["max_diff"], 3), mean_lum=round(m["mean_lum"], 2),
                    overexp_ratio=round(m["overexp_ratio"], 4),
                    lap_median=round(m["lap_median"], 2),
                    subtitle_score=round(float(m.get("subtitle", 0.0)), 3),
                    tags=[],
                )
                records.append(rec)
                bucket_done[frames_wanted] += 1
                per_work[work] = per_work.get(work, 0) + 1
                take += 1
                print(f"[clip] {cid} {work[:40]} {frames_wanted}f diff={rec.mean_diff} lap={rec.lap_median}", flush=True)
                break
            if take >= 2:
                break
        try:
            src.unlink()
        except Exception:
            pass
        if args.dry_run and len(records) >= 10:
            break

    meta_path = out / "metadata.jsonl"
    with meta_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")

    sheets = []
    if records and not args.dry_run:
        sheets = make_contact_sheets(records, clips_dir, previews_dir)

    elapsed = (time.time() - started) / 60.0
    print("=" * 60)
    print(f"total={len(records)} buckets={bucket_done} elapsed={elapsed:.1f}m")
    print(f"metadata={meta_path}")
    for s in sheets:
        print("sheet", s)
    if sum(bucket_done.values()) < sum(BUCKETS.values()):
        print("[warn] bucket targets not fully filled", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
