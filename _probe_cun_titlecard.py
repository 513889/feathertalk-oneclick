# -*- coding: utf-8 -*-
"""cun 左側標題卡粗探：字罩面積、卡面顏色，供 Catalog-B 草案。"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "_qc_universal_day"
SRC = ROOT / "teachers" / "cun" / "A_carrier.mp4"


def main() -> None:
    cap = cv2.VideoCapture(str(SRC))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fi = n // 2
    cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
    ok, fr = cap.read()
    cap.release()
    assert ok
    H, W = fr.shape[:2]
    x1 = int(0.22 * W)
    card = fr[:, :x1]
    hsv = cv2.cvtColor(card, cv2.COLOR_BGR2HSV)
    yel = cv2.inRange(hsv, (12, 70, 100), (45, 255, 255))
    wht = cv2.inRange(hsv, (0, 0, 170), (180, 70, 255))
    # tan card body (warm beige)
    lab = cv2.cvtColor(card, cv2.COLOR_BGR2LAB)
    tan = (
        (lab[:, :, 0] > 80)
        & (lab[:, :, 0] < 200)
        & (lab[:, :, 2] > 130)
        & (hsv[:, :, 1] < 120)
    )
    mask = cv2.bitwise_or(yel, wht)
    # keep only on/near tan panel
    tan_u8 = (tan.astype(np.uint8) * 255)
    tan_d = cv2.dilate(tan_u8, np.ones((21, 9), np.uint8), 1)
    mask = cv2.bitwise_and(mask, tan_d)
    overlay = card.copy()
    overlay[mask > 0] = (0, 0, 255)
    vis = np.hstack([card, overlay])
    cv2.imwrite(str(OUT / "cun_titlecard_mask_probe.jpg"), vis)
    # crude fill: median of nearby tan non-text
    filled = card.copy()
    ys, xs = np.where(mask > 0)
    if ys.size:
        y0, y1 = max(0, ys.min() - 4), min(H, ys.max() + 4)
        band = card[y0:y1]
        band_m = mask[y0:y1] > 0
        src_px = band[~band_m & tan[y0:y1]]
        if src_px.size:
            med = np.median(src_px.reshape(-1, 3), axis=0)
            filled[mask > 0] = med.astype(np.uint8)
    out = fr.copy()
    out[:, :x1] = filled
    ba = np.hstack([fr, out])
    cv2.imwrite(str(OUT / "cun_titlecard_fill_ba.jpg"), ba)
    info = {
        "frame": fi,
        "yel_px": int(cv2.countNonZero(yel)),
        "wht_px": int(cv2.countNonZero(wht)),
        "mask_px": int(cv2.countNonZero(mask)),
        "tan_px": int(np.count_nonzero(tan)),
    }
    (OUT / "cun_titlecard_probe.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
