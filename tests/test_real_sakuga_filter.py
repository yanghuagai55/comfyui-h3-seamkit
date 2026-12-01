"""Unit tests for train/fetch_real_sakuga.py (spec §2 gates).

Run with:
  D:\\dev\\miniconda3\\envs\\common_env\\python.exe -m pytest tests/test_real_sakuga_filter.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
import fetch_real_sakuga as F  # noqa: E402


def _gray_frame(h=272, w=480, value=128):
    return np.full((h, w, 3), value, dtype=np.uint8)


def test_metadata_gate_accepts_hd_action():
    entry = {
        "image_url": "https://example.com/a.mp4",
        "width": 1920,
        "height": 1080,
        "rating": "Safe",
        "score": "50",
        "favorite_count": 12,
        "tags": {"tag-type-general": ["fighting", "effects"], "tag-type-copyright": ["x"]},
    }
    ok, tier, reason = F.metadata_gate(entry)
    assert ok and tier == "1080p" and reason == ""


def test_metadata_gate_rejects_draft_tags():
    entry = {
        "image_url": "https://example.com/a.mp4",
        "width": 1920,
        "height": 1080,
        "rating": "Safe",
        "score": "50",
        "favorite_count": 12,
        "tags": {"tag-type-general": ["genga"], "tag-type-copyright": ["x"]},
    }
    ok, _, reason = F.metadata_gate(entry)
    assert not ok and reason == "draft_or_material_tag"


def test_metadata_gate_rejects_4x3_and_low_score():
    base = {
        "image_url": "https://example.com/a.mp4",
        "rating": "Safe",
        "score": "50",
        "favorite_count": 12,
        "tags": {"tag-type-general": ["fighting"]},
    }
    e1 = dict(base, width=1440, height=1080)
    assert not F.metadata_gate(e1)[0]
    e2 = dict(base, width=1920, height=1080, score="5", favorite_count=3)
    assert not F.metadata_gate(e2)[0]
    e3 = dict(base, width=1920, height=1080, image_url="https://example.com/a.jpg")
    assert not F.metadata_gate(e3)[0]


def test_detect_letterbox_crops_bars():
    frames = []
    f = _gray_frame(value=120)
    f[:40, :, :] = 0
    f[-40:, :, :] = 0
    frames.append(f)
    frames.extend([f.copy() for _ in range(4)])
    crop, reason = F.detect_letterbox(frames)
    x0, y0, x1, y1 = crop
    assert reason == ""
    assert y0 == int(272 * 0.10) and y1 == 272 - int(272 * 0.10)
    assert x0 == 0 and x1 == 480


def test_find_hardcuts_detects_jump():
    rng = np.random.default_rng(0)
    frames = []
    for i in range(40):
        base = 30 if i < 20 else 220
        frames.append(np.clip(rng.normal(base, 3, (64, 64, 3)), 0, 255).astype(np.uint8))
    diffs = F.frame_diffs(frames)
    cuts = F.find_hardcuts(diffs)
    assert 20 in cuts


def test_unbroken_segments_basic():
    segs = F.unbroken_segments(30, [10, 20])
    assert segs == [(0, 10), (10, 20), (20, 30)]


def test_static_window_rejected():
    frames = [_gray_frame() for _ in range(39)]
    m = F.window_metrics(frames)
    assert m["mean_diff"] == 0.0
    assert not F.passes_qc(m, 0.0)


def test_blown_white_rejected():
    frames = [_gray_frame(value=255) for _ in range(22)]
    m = F.window_metrics(frames)
    assert m["overexp_ratio"] == 1.0
    assert not F.passes_qc(m, 0.0)


def test_subtitle_band_score_high_for_static_bright_band():
    frames = []
    for i in range(10):
        f = _gray_frame(value=60)
        band = int(272 * 0.88)
        f[band:, 100:380, :] = 250
        band += 0
        frames.append(f)
    score = F.subtitle_band_score(frames)
    assert score > 0.2


def test_motion_window_metrics_pass_with_rich_content():
    rng = np.random.default_rng(1)
    frames = []
    for i in range(39):
        base = rng.normal(120, 35, (272, 480, 3)).clip(0, 255)
        # add moving bright block to guarantee motion and high-frequency detail
        x = 20 + i * 4
        base[80:180, x:x + 90, :] = 235
        frames.append(base.astype(np.uint8))
    m = F.window_metrics(frames)
    assert m["mean_diff"] > 4.5
    assert m["half_diff_min"] > 3.0


if __name__ == "__main__":
    funcs = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in funcs:
        try:
            fn()
            print("PASS", fn.__name__)
        except Exception as exc:
            failed += 1
            print("FAIL", fn.__name__, repr(exc))
    print(f"{len(funcs) - failed}/{len(funcs)} passed")
    sys.exit(1 if failed else 0)
