# -*- coding: utf-8 -*-
"""第四輪：ProPainter 時序去字卡 + RAW|ERASED 對照。"""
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
        raise RuntimeError("讀不到 src 幀")
    mask = build_overlay_mask(raw)
    cap2 = cv2.VideoCapture(str(cleaned))
    ok2, erased = cap2.read()
    cap2.release()
    if not ok2:
        raise RuntimeError("讀不到 cleaned 幀")
    if erased.shape[:2] != raw.shape[:2]:
        erased = cv2.resize(erased, (raw.shape[1], raw.shape[0]), interpolation=cv2.INTER_LINEAR)

    cv2.imwrite(str(out / "r4_raw.jpg"), raw)
    cv2.imwrite(str(out / "r4_mask.jpg"), mask)
    cv2.imwrite(str(out / "r4_erased.jpg"), erased)
    # 左側櫃／右側書櫃／底部袍 裁切對照
    h, w = raw.shape[:2]
    crops = {
        "r4_crop_left": (0, 0, int(w * 0.18), h),
        "r4_crop_right": (int(w * 0.82), 0, w, h),
        "r4_crop_robe": (int(w * 0.25), int(h * 0.72), int(w * 0.75), h),
    }
    for name, (x0, y0, x1, y1) in crops.items():
        side = np.hstack([raw[y0:y1, x0:x1], erased[y0:y1, x0:x1]])
        cv2.imwrite(str(out / f"{name}.jpg"), side)

    label = f"RAW | ERASED ({info.get('backend', '?')})"
    overview = np.hstack([raw, erased])
    cv2.putText(overview, label, (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(out / "r4_overview.jpg"), overview)
    (out / "README.txt").write_text(
        f"backend={info.get('backend')}\ninfo={info}\n", encoding="utf-8"
    )
    print("backend", info.get("backend"), "OUT", out)


if __name__ == "__main__":
    main()
