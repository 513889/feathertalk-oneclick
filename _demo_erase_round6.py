# -*- coding: utf-8 -*-
"""第六輪：銳利重繪左右背景 + 袍面光影對齊。"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from carrier_clean import build_overlay_mask, clean_video_overlays


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    src = Path(args.src)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cleaned = out / "cleaned_3s.mp4"
    info = clean_video_overlays(src, cleaned, log_cb=print, max_sec=3.0)
    print(info)

    cap = cv2.VideoCapture(str(src))
    ok, raw = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("讀不到 src")
    mask = build_overlay_mask(raw)
    cap2 = cv2.VideoCapture(str(cleaned))
    ok2, erased = cap2.read()
    cap2.release()
    if not ok2:
        raise RuntimeError("讀不到 cleaned")
    if erased.shape[:2] != raw.shape[:2]:
        erased = cv2.resize(erased, (raw.shape[1], raw.shape[0]), interpolation=cv2.INTER_LINEAR)

    cv2.imwrite(str(out / "r6_raw.jpg"), raw)
    cv2.imwrite(str(out / "r6_mask.jpg"), mask)
    cv2.imwrite(str(out / "r6_erased.jpg"), erased)
    h, w = raw.shape[:2]
    for name, box in {
        "r6_crop_left": (0, 0, int(w * 0.18), h),
        "r6_crop_right": (int(w * 0.82), 0, w, h),
        "r6_crop_robe": (int(w * 0.25), int(h * 0.72), int(w * 0.75), h),
    }.items():
        x0, y0, x1, y1 = box
        cv2.imwrite(str(out / f"{name}.jpg"), np.hstack([raw[y0:y1, x0:x1], erased[y0:y1, x0:x1]]))

    overview = np.hstack([raw, erased])
    cv2.putText(
        overview,
        f"RAW | ERASED ({info.get('backend', '?')})",
        (20, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(out / "r6_overview.jpg"), overview)
    (out / "README.txt").write_text(f"backend={info.get('backend')}\ninfo={info}\n", encoding="utf-8")
    print("backend", info.get("backend"), "OUT", out)


if __name__ == "__main__":
    main()
