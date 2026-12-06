# -*- coding: utf-8 -*-
"""第七輪：斜面原片還原（禁正面貼）＋袍下半對齊上半光影。"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from carrier_clean import (
    _left_title_mask,
    _right_title_mask,
    _subtitle_mask,
    build_overlay_mask,
    clean_video_overlays,
    process_frame,
)

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "teachers" / "正國老師" / "A_集數載體_stage.mp4"
OUT_DIR = ROOT / "_qc_erase_round7_5060"
REF_R3 = ROOT / "_qc_erase_round3_5060" / "cleaned_10s.mp4"
REF_R6 = ROOT / "_qc_erase_round6c_5060" / "cleaned_10s.mp4"


def grab(path: Path, t: float = 0.5):
    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
    ok, fr = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(path)
    return fr


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fr0 = grab(SRC, 0.5)
    cv2.imwrite(str(OUT_DIR / "00_original.png"), fr0)
    cv2.imwrite(str(OUT_DIR / "01_mask.png"), build_overlay_mask(fr0))
    cv2.imwrite(str(OUT_DIR / "01b_left_mask.png"), _left_title_mask(fr0))
    cv2.imwrite(str(OUT_DIR / "01c_right_mask.png"), _right_title_mask(fr0))
    cv2.imwrite(str(OUT_DIR / "01d_sub_mask.png"), _subtitle_mask(fr0))

    cleaned, backend = process_frame(fr0, 0)
    cv2.imwrite(str(OUT_DIR / "02_cleaned_still.png"), cleaned)

    h, w = fr0.shape[:2]
    # 上半／下半袍亮度對照
    lab_c = cv2.cvtColor(cleaned, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_o = cv2.cvtColor(fr0, cv2.COLOR_BGR2LAB).astype(np.float32)
    upper = lab_c[int(h * 0.55) : int(h * 0.75), int(w * 0.30) : int(w * 0.70), 0]
    lower = lab_c[int(h * 0.90) : int(h * 0.99), int(w * 0.20) : int(w * 0.80), 0]
    metrics = {
        "backend": backend,
        "upper_L_mean": float(upper.mean()),
        "lower_L_mean": float(lower.mean()),
        "lower_minus_upper_L": float(lower.mean() - upper.mean()),
        "orig_lower_L": float(lab_o[int(h * 0.90) : int(h * 0.99), int(w * 0.20) : int(w * 0.80), 0].mean()),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print("METRICS", metrics)

    # 三欄：原｜R7｜R3
    panels = [fr0, cleaned]
    labels = ["ORIG", "R7"]
    if REF_R3.exists():
        panels.append(grab(REF_R3, 0.5))
        labels.append("R3")
    if REF_R6.exists():
        panels.append(grab(REF_R6, 0.5))
        labels.append("R6c")
    th = min(p.shape[0] for p in panels)
    tw = min(p.shape[1] for p in panels)
    row = []
    for p, lab in zip(panels, labels):
        p2 = cv2.resize(p, (tw, th))
        cv2.putText(p2, lab, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 2)
        row.append(p2)
    cv2.imwrite(str(OUT_DIR / "03_compare_still.png"), np.hstack(row))

    # 局部放大：左櫃斜面、右書櫃、袍下半
    crops = {
        "04_crop_left.png": (0, int(h * 0.15), int(w * 0.18), int(h * 0.75)),
        "05_crop_right.png": (int(w * 0.86), int(h * 0.10), w, int(h * 0.70)),
        "06_crop_robe.png": (int(w * 0.20), int(h * 0.84), int(w * 0.80), h),
        "07_crop_upper_robe.png": (int(w * 0.28), int(h * 0.52), int(w * 0.72), int(h * 0.78)),
    }
    for name, (x0, y0, x1, y1) in crops.items():
        cv2.imwrite(str(OUT_DIR / name), np.hstack([fr0[y0:y1, x0:x1], cleaned[y0:y1, x0:x1]]))

    out_vid = OUT_DIR / "cleaned_10s.mp4"
    info = clean_video_overlays(SRC, out_vid, max_sec=10.0, log_cb=print)
    print("VIDEO", info)

    # 影格對照影片
    if REF_R3.exists():
        a = cv2.VideoCapture(str(SRC))
        b = cv2.VideoCapture(str(out_vid))
        c = cv2.VideoCapture(str(REF_R3))
        fps = float(a.get(cv2.CAP_PROP_FPS) or 25.0)
        ww = int(a.get(cv2.CAP_PROP_FRAME_WIDTH))
        hh = int(a.get(cv2.CAP_PROP_FRAME_HEIGHT))
        tw2, th2 = ww // 3 * 3, hh
        import subprocess

        ff = subprocess.Popen(
            [
                "ffmpeg", "-v", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "bgr24",
                "-s", f"{tw2}x{th2}", "-r", str(fps),
                "-i", "-",
                "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                str(OUT_DIR / "compare_orig_r7_r3.mp4"),
            ],
            stdin=subprocess.PIPE,
        )
        assert ff.stdin is not None
        n = 0
        while n < int(10 * fps):
            ok1, f1 = a.read()
            ok2, f2 = b.read()
            ok3, f3 = c.read()
            if not (ok1 and ok2 and ok3):
                break
            f1 = cv2.resize(f1, (ww // 3, hh))
            f2 = cv2.resize(f2, (ww // 3, hh))
            f3 = cv2.resize(f3, (ww // 3, hh))
            for im, t in ((f1, "ORIG"), (f2, "R7"), (f3, "R3")):
                cv2.putText(im, t, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            ff.stdin.write(np.hstack([f1, f2, f3]).tobytes())
            n += 1
        a.release()
        b.release()
        c.release()
        ff.stdin.close()
        ff.wait(timeout=120)

    print("OUT", OUT_DIR)
    print("ROUND7_DONE")


if __name__ == "__main__":
    main()
