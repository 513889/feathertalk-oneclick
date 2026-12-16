# -*- coding: utf-8 -*-
"""集數 A 標題／字幕抹除驗證：固定版面遮罩 + 雙向 inpaint，輸出前後對照。"""
from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "_qc_erase_demo"
OUT.mkdir(parents=True, exist_ok=True)


def grab_frame(mp4: Path, t: float, out_jpg: Path) -> Path:
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-ss", f"{t:.3f}", "-i", str(mp4),
            "-frames:v", "1", str(out_jpg),
        ],
        check=True,
        timeout=60,
    )
    return out_jpg


def enlighten_roi_bands(h: int, w: int) -> np.ndarray:
    """只開「可能有字」的搜尋帶，不作整條硬抹。"""
    m = np.zeros((h, w), np.uint8)
    m[:, 0 : int(w * 0.095)] = 255  # 左直式標題
    m[int(h * 0.05) : int(h * 0.70), int(w * 0.91) : w] = 255  # 右老師名
    m[int(h * 0.90) : h, int(w * 0.18) : int(w * 0.82)] = 255  # 底字幕
    return m


def text_mask(bgr: np.ndarray) -> np.ndarray:
    """在版面帶內抓黃直式標題／白字幕（含黑邊），再適度膨脹。"""
    h, w = bgr.shape[:2]
    bands = enlighten_roi_bands(h, w)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # 兩段黃：飽和黃字 + 偏亮金字
    yellow = cv2.bitwise_or(
        cv2.inRange(hsv, (15, 70, 120), (45, 255, 255)),
        cv2.inRange(hsv, (10, 40, 160), (50, 255, 255)),
    )
    white = cv2.inRange(hsv, (0, 0, 185), (180, 70, 255))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # 字幕黑邊：局部暗邊緣
    edges = cv2.Canny(gray, 60, 160)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    bright = cv2.inRange(gray, 195, 255)
    sub = cv2.bitwise_and(cv2.bitwise_or(bright, edges), bands)
    # 左帶：黃字為主；底帶：白字＋邊
    left = np.zeros((h, w), np.uint8)
    left[:, 0 : int(w * 0.095)] = 255
    bottom = np.zeros((h, w), np.uint8)
    bottom[int(h * 0.90) : h, int(w * 0.18) : int(w * 0.82)] = 255
    textish = cv2.bitwise_or(
        cv2.bitwise_and(yellow, left),
        cv2.bitwise_and(cv2.bitwise_or(white, sub), bottom),
    )
    # 右老師名帶：白／黃
    right = np.zeros((h, w), np.uint8)
    right[int(h * 0.05) : int(h * 0.70), int(w * 0.91) : w] = 255
    textish = cv2.bitwise_or(textish, cv2.bitwise_and(cv2.bitwise_or(yellow, white), right))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    textish = cv2.morphologyEx(textish, cv2.MORPH_CLOSE, k, iterations=2)
    textish = cv2.dilate(textish, k, iterations=3)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(textish, 8)
    clean = np.zeros_like(textish)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= 30:
            clean[labels == i] = 255
    return clean


def erase(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mask = text_mask(bgr)
    if int(mask.sum()) == 0:
        return bgr.copy(), mask
    # 大核先抹字芯，再小核收邊；底字幕多跑一輪
    step1 = cv2.inpaint(bgr, mask, 9, cv2.INPAINT_TELEA)
    step2 = cv2.inpaint(step1, mask, 5, cv2.INPAINT_NS)
    h, w = bgr.shape[:2]
    bottom = np.zeros((h, w), np.uint8)
    bottom[int(h * 0.90) : h, int(w * 0.18) : int(w * 0.82)] = 255
    bottom_mask = cv2.bitwise_and(mask, bottom)
    if int(bottom_mask.sum()) > 0:
        step2 = cv2.inpaint(step2, bottom_mask, 11, cv2.INPAINT_TELEA)
    return step2, mask


def hstack_labeled(imgs: list[np.ndarray], labels: list[str]) -> np.ndarray:
    h = min(i.shape[0] for i in imgs)
    scaled = []
    for im, lab in zip(imgs, labels):
        if im.shape[0] != h:
            sc = h / im.shape[0]
            im = cv2.resize(im, (int(im.shape[1] * sc), h), interpolation=cv2.INTER_AREA)
        canvas = im.copy()
        cv2.rectangle(canvas, (0, 0), (len(lab) * 22 + 24, 42), (0, 0, 0), -1)
        cv2.putText(canvas, lab, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)
        scaled.append(canvas)
    return np.hstack(scaled)


def main() -> None:
    # 優先正國 A_carrier；沒有就用正光 delivery / qc 幀來源
    cands = [
        ROOT / "teachers" / "gao" / "A_carrier.mp4",
        ROOT / "teachers" / "正光老師" / "A_carrier.mp4",
    ]
    src = next((p for p in cands if p.exists()), None)
    if src is None:
        raise SystemExit("找不到可用 A_carrier")

    raw = OUT / "01_raw.jpg"
    grab_frame(src, 3.0, raw)
    bgr = cv2.imread(str(raw))
    if bgr is None:
        raise SystemExit("讀幀失敗")

    cleaned, mask = erase(bgr)
    mask_vis = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    mask_vis = cv2.addWeighted(bgr, 0.45, mask_vis, 0.55, 0)

    cv2.imwrite(str(OUT / "02_mask.jpg"), mask_vis)
    cv2.imwrite(str(OUT / "03_cleaned.jpg"), cleaned)

    # 局部放大：左標題帶 + 底字幕
    h, w = bgr.shape[:2]
    left_before = bgr[int(h * 0.15) : int(h * 0.75), 0 : int(w * 0.14)]
    left_after = cleaned[int(h * 0.15) : int(h * 0.75), 0 : int(w * 0.14)]
    bot_before = bgr[int(h * 0.86) : h, int(w * 0.15) : int(w * 0.85)]
    bot_after = cleaned[int(h * 0.86) : h, int(w * 0.15) : int(w * 0.85)]

    overview = hstack_labeled([bgr, mask_vis, cleaned], ["RAW A", "MASK", "ERASED"])
    cv2.imwrite(str(OUT / "04_overview.jpg"), overview)

    left_cmp = hstack_labeled(
        [cv2.resize(left_before, None, fx=2, fy=2), cv2.resize(left_after, None, fx=2, fy=2)],
        ["TITLE before", "TITLE after"],
    )
    cv2.imwrite(str(OUT / "05_title_crop.jpg"), left_cmp)

    bot_cmp = hstack_labeled(
        [cv2.resize(bot_before, None, fx=1.5, fy=1.5), cv2.resize(bot_after, None, fx=1.5, fy=1.5)],
        ["SUB before", "SUB after"],
    )
    cv2.imwrite(str(OUT / "06_subtitle_crop.jpg"), bot_cmp)

    # 簡易分數：遮罩區與鄰近背景的色差應下降
    ys, xs = np.where(mask > 0)
    if len(xs):
        pad = 8
        neigh = np.zeros_like(mask)
        neigh[max(0, ys.min() - pad) : min(h, ys.max() + pad), :] = 255
        neigh = cv2.bitwise_and(neigh, cv2.bitwise_not(mask))
        def mean_lab(img, m):
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float64)
            sel = m > 0
            return lab[sel].mean(axis=0) if sel.any() else np.zeros(3)
        # 只看底字幕帶
        band = np.zeros_like(mask)
        band[int(h * 0.88) : h, int(w * 0.2) : int(w * 0.8)] = 255
        mb = cv2.bitwise_and(mask, band)
        nb = cv2.bitwise_and(cv2.bitwise_not(mask), band)
        d0 = float(np.linalg.norm(mean_lab(bgr, mb) - mean_lab(bgr, nb)))
        d1 = float(np.linalg.norm(mean_lab(cleaned, mb) - mean_lab(cleaned, nb)))
    else:
        d0 = d1 = -1.0

    summary = OUT / "README.txt"
    summary.write_text(
        f"source={src}\n"
        f"subtitle_band_lab_delta before={d0:.2f} after={d1:.2f}\n"
        f"outputs: 01_raw 02_mask 03_cleaned 04_overview 05_title_crop 06_subtitle_crop\n",
        encoding="utf-8",
    )
    print(summary.read_text(encoding="utf-8"), flush=True)
    print("OUT", OUT, flush=True)


if __name__ == "__main__":
    main()
