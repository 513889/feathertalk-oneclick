# -*- coding: utf-8 -*-
"""集數載體去字卡（標題／字幕）→ 可當推論 A。

R10 原則（適用每位老師、每一幀）：
1. 右邊書櫃：永遠貼回原片
2. 左邊豎題：只挖「黃／白字」像素洞再補；木櫃／椅角／地面不進遮罩 → 構圖與紋理跟原片
3. 底字幕：只挖「白字」像素；無整條 force，避免吃掉袍／手
4. 合成：非字像素 100% 原片 → 動作／對嘴／桌書／香爐／盆栽不受影響
5. 殘字：左／底再各做一次小洞 TELEA（仍只動字色）

後端：FT_INPAINT_BACKEND=lama|propainter|opencv|auto
開關：FT_CLEAN_CATALOG_A=1 或 clean_overlays=True
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

LogCb = Callable[[str], None]


def clean_overlays_enabled(explicit: bool | None = None) -> bool:
    if explicit is not None:
        return bool(explicit)
    return os.environ.get("FT_CLEAN_CATALOG_A", "").strip().lower() in ("1", "true", "yes", "on")


def preferred_backend() -> str:
    v = os.environ.get("FT_INPAINT_BACKEND", "auto").strip().lower()
    return v or "auto"


def _left_title_mask(bgr: np.ndarray) -> np.ndarray:
    """左側豎字（黃／白）— 只取字形；白字須貼近黃字，避免誤吃椅角高光。"""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    yellow = cv2.bitwise_or(
        cv2.inRange(hsv, (15, 70, 120), (45, 255, 255)),
        cv2.inRange(hsv, (10, 40, 160), (50, 255, 255)),
    )
    white = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 0, 175), (180, 85, 255)),
        cv2.inRange(hsv, (0, 0, 150), (180, 45, 255)),
    )
    left = np.zeros((h, w), np.uint8)
    left[:, 0 : int(w * 0.16)] = 255
    yellow = cv2.bitwise_and(yellow, left)
    white = cv2.bitwise_and(white, left)
    # 白直題／集數號：必須靠近黃字或在中上帶（排除椅背反光）
    yel_near = cv2.dilate(yellow, np.ones((15, 15), np.uint8), iterations=2)
    upper = np.zeros((h, w), np.uint8)
    upper[: int(h * 0.82), : int(w * 0.16)] = 255
    white_ok = cv2.bitwise_and(white, cv2.bitwise_or(yel_near, upper))
    # 深色木上的孤立高光：鄰域中位很暗 → 不當字
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    med = cv2.medianBlur(gray, 7)
    specular = (gray > 150) & (med < 80)
    white_ok[specular] = 0
    m = cv2.bitwise_or(yellow, white_ok)
    # 黃／白字的黑描邊（必須進遮罩，否則去黃後留黑邊殘筆）
    core = m.copy()
    ring = cv2.subtract(cv2.dilate(core, np.ones((5, 5), np.uint8), 2), core)
    ring = cv2.bitwise_and(ring, left)
    m = cv2.bitwise_or(m, ring)
    # 集數號常在黃字正下方：黃字下方帶內的白／亮邊也收
    yel_below = np.zeros_like(yellow)
    ys_y, xs_y = np.where(yellow > 0)
    if ys_y.size:
        y_bot = int(ys_y.max())
        yel_below[y_bot : min(h, y_bot + int(h * 0.12)), : int(w * 0.16)] = 255
        num = cv2.bitwise_and(cv2.bitwise_or(white, cv2.inRange(gray, 160, 255)), yel_below)
        m = cv2.bitwise_or(m, num)
        core = cv2.bitwise_or(core, num)
    # 極暗木溝排除，但貼近字形的暗描邊保留
    near_glyph = cv2.dilate(core, np.ones((9, 9), np.uint8), iterations=2)
    deep_wood = (gray < 40) & (near_glyph == 0)
    m[deep_wood] = 0
    # 椅角高光保護：只清「離字形遠」的孤立亮點（避免誤殺集數號）
    m[specular & (near_glyph == 0)] = 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    m = cv2.dilate(m, k, iterations=2)
    return m


def _subtitle_mask_tight(bgr: np.ndarray) -> np.ndarray:
    """底字幕：白／亮字形＋黑描邊；不用整條 force（避免吃袍／手）。"""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 175), (180, 80, 255))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.dilate(cv2.Canny(gray, 50, 150), np.ones((3, 3), np.uint8), iterations=1)
    bright = cv2.inRange(gray, 185, 255)
    bottom = np.zeros((h, w), np.uint8)
    bottom[int(h * 0.855) : h, int(w * 0.14) : int(w * 0.86)] = 255
    core = cv2.bitwise_and(cv2.bitwise_or(white, cv2.bitwise_and(bright, edges)), bottom)
    # 黑描邊：白字外圍一圈（空心殘字主因）
    ring = cv2.subtract(cv2.dilate(core, np.ones((7, 7), np.uint8), iterations=3), core)
    ring = cv2.bitwise_and(ring, bottom)
    # 描邊常是暗邊：只收鄰近白字的暗邊，避免整片黑袖
    dark_edge = (gray < 90) & (cv2.dilate(core, np.ones((9, 9), np.uint8), 2) > 0)
    m = cv2.bitwise_or(core, ring)
    m[dark_edge] = 255
    m[:, : int(w * 0.14)] = 0
    m[:, int(w * 0.86) :] = 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    m = cv2.dilate(m, k, iterations=1)
    return m


# 舊名相容（demo／外部若仍呼叫）
def _subtitle_mask_r3(bgr: np.ndarray) -> np.ndarray:
    return _subtitle_mask_tight(bgr)


def build_overlay_mask(bgr: np.ndarray) -> np.ndarray:
    """R10：左字 + 底字幕字形；右永遠不進遮罩。左上天花／牆角線不進遮罩（防糊）。"""
    h, w = bgr.shape[:2]
    m = cv2.bitwise_or(_left_title_mask(bgr), _subtitle_mask_tight(bgr))
    m[:, int(w * 0.86) :] = 0
    # 保留左上樑線／牆角線：頂帶非字形像素不進 inpaint
    y_top = max(8, int(h * 0.10))
    x_top = max(8, int(w * 0.20))
    top = np.zeros((h, w), np.uint8)
    top[:y_top, :x_top] = 255
    glyph = _left_glyph_color_mask(bgr)
    protect = cv2.bitwise_and(top, cv2.bitwise_not(glyph))
    m[protect > 0] = 0
    return m


def _face_lock_mask(h: int, w: int) -> np.ndarray:
    """臉／嘴區域：永不改，保證對嘴推論。"""
    m = np.zeros((h, w), np.uint8)
    m[int(h * 0.06) : int(h * 0.50), int(w * 0.34) : int(w * 0.66)] = 255
    return m


def _fix_lama_size(arr: np.ndarray, h: int, w: int) -> np.ndarray:
    if arr.shape[0] == h and arr.shape[1] == w:
        return arr
    sh, sw = arr.shape[:2]
    y0 = max(0, (sh - h) // 2)
    x0 = max(0, (sw - w) // 2)
    crop = arr[y0 : y0 + h, x0 : x0 + w]
    if crop.shape[0] == h and crop.shape[1] == w:
        return crop
    return cv2.resize(arr, (w, h), interpolation=cv2.INTER_LINEAR)


def _feather_composite(original: np.ndarray, painted: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """只把遮罩區合成進去；其餘 100% 原片。"""
    if int(mask.sum()) == 0:
        return original.copy()
    a = mask.astype(np.float32)
    a = cv2.GaussianBlur(a, (0, 0), 0.9)
    peak = float(a.max())
    if peak < 1e-6:
        return original.copy()
    a = (a / peak)[..., None]
    return (painted.astype(np.float32) * a + original.astype(np.float32) * (1.0 - a)).astype(np.uint8)


def _left_glyph_color_mask(bgr: np.ndarray) -> np.ndarray:
    """左帶高飽和字黃／字白（比 title_mask 更寬，專門抓漏網殘色）。"""
    h, w = bgr.shape[:2]
    x1 = max(8, int(w * 0.16))
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, (12, 70, 110), (45, 255, 255))
    white = cv2.inRange(hsv, (0, 0, 170), (180, 70, 255))
    left = np.zeros((h, w), np.uint8)
    left[:, :x1] = 255
    yel = cv2.bitwise_and(yellow, left)
    wh = cv2.bitwise_and(white, left)
    near = cv2.dilate(yel, np.ones((17, 17), np.uint8), iterations=2)
    wh = cv2.bitwise_and(wh, near)  # 白須貼黃，避椅背高光
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    med = cv2.medianBlur(gray, 7)
    wh[(gray > 150) & (med < 85)] = 0
    return cv2.bitwise_or(yel, wh)


def _left_repair_mask(original: np.ndarray, out: np.ndarray, left_m: np.ndarray) -> np.ndarray:
    """左帶需重貼木紋：字洞 ∪ 字色 ∪ 殘字 ∪ inpaint 改動（不含椅背高光）。"""
    h, w = original.shape[:2]
    x1 = max(8, int(w * 0.16))
    m = np.zeros((h, w), np.uint8)
    core = left_m.copy()
    core[:, x1:] = 0
    # 只輕微外擴吃描邊／抗鋸齒，避免大片好木被換欄
    core = cv2.dilate(core, np.ones((3, 3), np.uint8), iterations=1)
    m = cv2.bitwise_or(m, core)
    m = cv2.bitwise_or(m, _left_glyph_color_mask(original))
    m = cv2.bitwise_or(m, _left_glyph_color_mask(out))
    m = cv2.bitwise_or(m, _residual_left_text(out))
    diff = cv2.absdiff(original, out).mean(axis=2)
    changed = (diff > 10).astype(np.uint8) * 255
    changed[:, x1:] = 0
    near_text = cv2.dilate(left_m, np.ones((21, 21), np.uint8), iterations=1)
    near_text[:, x1:] = 0
    changed = cv2.bitwise_and(changed, near_text)
    m = cv2.bitwise_or(m, changed)
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    med = cv2.medianBlur(gray, 7)
    # 椅背高光排除，但字形／集數號鄰域不排除
    near = cv2.dilate(left_m, np.ones((11, 11), np.uint8), iterations=2)
    specular = (gray > 150) & (med < 85) & (near == 0)
    m[specular] = 0
    m[:, x1:] = 0
    return m


def _left_is_solid_panel(bgr: np.ndarray, left_m: np.ndarray) -> bool:
    """存老師等：左題是大面積實心底板（bbox 填充率高）→ 走生成式 inpaint。

    透空黃字的字形遮罩填充率通常 < 0.65；實心板 ≥ 0.72。
    """
    del bgr  # 僅用遮罩幾何判斷，避免黃字比例把實心板誤判掉
    h, w = left_m.shape[:2]
    x1 = max(8, int(w * 0.16))
    band = left_m[:, :x1]
    pix = int(band.sum() // 255)
    if pix < 2500:
        return False
    ys, xs = np.where(band > 0)
    if ys.size == 0:
        return False
    bw = max(1, int(xs.max() - xs.min() + 1))
    bh = max(1, int(ys.max() - ys.min() + 1))
    fill_ratio = pix / float(bw * bh)
    if fill_ratio < 0.72:
        return False
    return bw >= int(x1 * 0.5) and bh >= int(h * 0.3)


def _right_cabinet_wood_mean(bgr: np.ndarray) -> np.ndarray:
    """右櫃木色均值（BGR），供左櫃同色系對齊。"""
    h, w = bgr.shape[:2]
    x0 = int(w * 0.86)
    roi = bgr[int(h * 0.12) : int(h * 0.78), x0:]
    if roi.size == 0:
        return np.array([40.0, 55.0, 70.0], np.float32)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    ok = (hsv[:, :, 2] > 25) & (hsv[:, :, 2] < 200) & (hsv[:, :, 1] < 160)
    if int(ok.sum()) < 80:
        return roi.reshape(-1, 3).mean(axis=0).astype(np.float32)
    return roi[ok].mean(axis=0).astype(np.float32)


def _left_floor_junction_y(original: np.ndarray, blocked: np.ndarray):
    """左帶：從底部亮地往上找櫃底接縫列。"""
    h, w = original.shape[:2]
    x1 = blocked.shape[1]
    gray = cv2.cvtColor(original[:, :x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    clean = ~blocked
    row_mean = np.full(h, np.nan, np.float32)
    for y in range(h):
        c = clean[y]
        if int(c.sum()) >= max(4, x1 // 10):
            row_mean[y] = float(gray[y, c].mean())
    bot = row_mean[int(h * 0.92) :]
    bot = bot[np.isfinite(bot)]
    if bot.size < 2:
        return int(h * 0.82)
    floor_ref = float(np.median(bot))
    thresh = floor_ref - 22.0
    dark_run = 0
    junction = None
    for y in range(h - 2, int(h * 0.45), -1):
        v = row_mean[y]
        if not np.isfinite(v):
            continue
        if v < thresh:
            dark_run += 1
            if dark_run >= 3:
                junction = y + dark_run
                break
        else:
            dark_run = 0
    if junction is None:
        best_y, best = None, -1e9
        for y in range(int(h * 0.55), h - 2):
            if not (np.isfinite(row_mean[y]) and np.isfinite(row_mean[y + 1])):
                continue
            jump = float(row_mean[y + 1] - row_mean[y])
            if jump > best:
                best, best_y = jump, y
        junction = best_y if best_y is not None else int(h * 0.82)
    return int(np.clip(junction, int(h * 0.5), h - 3))


def _medfilt1d(a: np.ndarray, k: int = 41) -> np.ndarray:
    k = max(3, int(k) | 1)
    pad = k // 2
    ap = np.pad(a.astype(np.float32), (pad, pad), mode="edge")
    return np.array([np.median(ap[i : i + k]) for i in range(a.size)], np.float32)


def _fit_left_cabinet_quad(
    original: np.ndarray, glyph: np.ndarray, y_floor: int
) -> tuple[np.ndarray, np.ndarray]:
    """描左櫃透視四邊形（斜櫃，非正面矩形）。

    用更寬探測帶找真實右緣，中段擬合後外推到櫃底（避開桌腳遮擋）。
    回傳：
      pts: (4,2) float32 — TL, TR, BR, BL
      mask: (h, x_cab) bool — 四邊形填實（接縫以上）；x_cab≥0.16w
    """
    h, w = original.shape[:2]
    # 0.16 太窄會把右緣裁成豎線→假正面；加寬探測才能看到斜邊
    x_cab = max(8, int(w * 0.26))
    band = original[:, :x_cab]
    gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    g_all = glyph > 0 if glyph.ndim == 2 else np.asarray(glyph) > 0
    if g_all.ndim != 2:
        g_all = np.zeros((h, w), np.bool_)
    gbin = np.zeros((h, x_cab), np.bool_)
    gbin[:, : min(x_cab, g_all.shape[1])] = g_all[:, : min(x_cab, g_all.shape[1])]

    wood = ((gray < 145) & (gray > 18) & (hsv[:, :, 1] < 140)) | gbin
    wood[y_floor:, :] = False
    wood = (
        cv2.morphologyEx(
            (wood.astype(np.uint8) * 255),
            cv2.MORPH_CLOSE,
            np.ones((7, 7), np.uint8),
            iterations=2,
        )
        > 0
    )

    # 頂：略過天花線腳
    y_top = int(h * 0.06)
    for y in range(int(h * 0.02), int(h * 0.25)):
        if float(wood[y].mean()) > 0.35:
            y_top = y
            break
    y_top = int(np.clip(y_top, 0, max(0, y_floor - 8)))
    y_bot = max(y_top + 4, y_floor - 1)

    # 只在中上段擬合（近地常被桌腳／座椅切開，會把右緣斜率拉爆）
    y_a = int(y_top + 0.05 * (y_bot - y_top))
    y_b = int(y_top + 0.62 * (y_bot - y_top))
    ys, xl, xr = [], [], []
    for y in range(y_a, max(y_a + 1, y_b)):
        xs = np.where(wood[y])[0]
        if xs.size < 8:
            continue
        ys.append(y)
        xl.append(int(xs.min()))
        xr.append(int(xs.max()))

    def _x_at(a: float, b: float, y: float) -> float:
        return float(np.clip(a * y + b, 0, x_cab - 1))

    if len(ys) < 12:
        x_right = max(12, x_cab // 3)
        if gbin.any():
            x_right = max(x_right, int(np.where(gbin.any(axis=0))[0].max()) + 2)
        x_right = min(x_right, x_cab - 1)
        pts = np.array(
            [[0, y_top], [x_right, y_top], [x_right, y_bot], [0, y_bot]], np.float32
        )
    else:
        ys_a = np.asarray(ys, np.float32)
        xl_a = _medfilt1d(np.asarray(xl, np.float32), 41)
        xr_a = _medfilt1d(np.asarray(xr, np.float32), 41)
        if gbin.any():
            gx = int(np.where(gbin.any(axis=0))[0].max()) + 2
            xr_a = np.maximum(xr_a, float(min(gx, x_cab - 1)))
        A = np.vstack([ys_a, np.ones_like(ys_a)]).T
        al, bl = np.linalg.lstsq(A, xl_a, rcond=None)[0]
        ar, br = np.linalg.lstsq(A, xr_a, rcond=None)[0]
        pts = np.array(
            [
                [_x_at(al, bl, y_top), float(y_top)],
                [_x_at(ar, br, y_top), float(y_top)],
                [_x_at(ar, br, y_bot), float(y_bot)],
                [_x_at(al, bl, y_bot), float(y_bot)],
            ],
            np.float32,
        )
        top_w = float(pts[1, 0] - pts[0, 0])
        bot_w = float(pts[2, 0] - pts[3, 0])
        # 保寬：外推後下寬不可塌掉（桌腳遮擋假斜率）
        if top_w < x_cab * 0.2:
            pts[1, 0] = min(x_cab - 1.0, pts[0, 0] + x_cab * 0.55)
            top_w = float(pts[1, 0] - pts[0, 0])
        if bot_w < top_w * 0.72:
            need = top_w * 0.78
            mid = 0.5 * (float(pts[2, 0]) + float(pts[3, 0]))
            pts[3, 0] = float(np.clip(mid - need * 0.5, 0, x_cab - 1))
            pts[2, 0] = float(np.clip(pts[3, 0] + need, 0, x_cab - 1))

    mask_full = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask_full, pts.astype(np.int32), 255)
    mask_full[y_floor:, :] = 0
    keep = mask_full[:, :x_cab] > 0
    return pts, keep


def _trace_left_cabinet_mask(original: np.ndarray, glyph: np.ndarray, y_floor: int) -> np.ndarray:
    """描出左櫃透視區（梯形 mask），非整塊正面矩形。"""
    _pts, keep = _fit_left_cabinet_quad(original, glyph, y_floor)
    return keep


def _estimate_slat_period(gray_band: np.ndarray, clean: np.ndarray) -> int:
    """從乾淨直木估木溝週期（規則化用）。"""
    h, x1 = gray_band.shape
    y0, y1 = int(h * 0.2), int(h * 0.7)
    row = []
    for x in range(x1):
        c = clean[y0:y1, x]
        if int(c.sum()) < max(8, (y1 - y0) // 5):
            row.append(np.nan)
        else:
            row.append(float(gray_band[y0:y1, x][c].mean()))
    row = np.array(row, np.float32)
    if np.isfinite(row).sum() < x1 // 3:
        return max(6, x1 // 12)
    idx = np.where(np.isfinite(row))[0]
    row = np.interp(np.arange(x1), idx, row[idx]).astype(np.float32)
    row = row - row.mean()
    best_p, best_s = max(6, x1 // 14), -1e9
    for p in range(max(5, x1 // 20), max(6, x1 // 5) + 1):
        if p >= x1 - 2:
            break
        s = float(np.dot(row[:-p], row[p:])) / (x1 - p)
        if s > best_s:
            best_s, best_p = s, p
    return int(best_p)


def _sample_slat_colors(
    original: np.ndarray, clean: np.ndarray, x1: int
) -> tuple[np.ndarray, np.ndarray]:
    """原片乾淨木：面板色（亮）與木溝色（暗）。"""
    band = original[:, :x1]
    gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY).astype(np.float32)
    pix = band[clean]
    g = gray[clean]
    if pix.size < 30:
        face = np.array([45.0, 62.0, 78.0], np.float32)
        groove = np.array([22.0, 30.0, 38.0], np.float32)
        return face, groove
    med = float(np.median(g))
    face = pix[g >= med].mean(axis=0).astype(np.float32)
    groove = pix[g < med].mean(axis=0).astype(np.float32)
    groove = np.clip(groove * 0.85, 0, 255)
    face = np.clip(face * 1.05, 0, 255)
    return face, groove


def _synthesize_frontal_slats(
    fh: int,
    fw: int,
    period: int,
    face: np.ndarray,
    groove: np.ndarray,
) -> np.ndarray:
    """正面正規化直條紋理（稍後再 warp 到透視四邊形）。"""
    period = max(4, int(period))
    groove_w = max(1, period // 5)
    phase = np.arange(fw) % period
    is_groove = phase < groove_w
    edge = (phase == groove_w) | (phase == period - 1)
    col = np.tile(face[None, :], (fw, 1)).astype(np.float32)
    col[is_groove] = groove
    col[edge] = np.clip(face * 1.12, 0, 255)
    cab = np.broadcast_to(col[None, :, :], (fh, fw, 3)).copy()
    # 上暗下略亮，貼近實拍頂光
    ramp = np.linspace(0.88, 1.08, fh, dtype=np.float32)
    cab *= ramp[:, None, None]
    return np.clip(cab, 0, 255).astype(np.uint8)


def _warp_slats_to_quad(
    frontal: np.ndarray, pts: np.ndarray, out_h: int, out_w: int
) -> np.ndarray:
    """把正面直條透視貼到四邊形 pts(TL,TR,BR,BL)。"""
    fh, fw = frontal.shape[:2]
    src = np.float32([[0, 0], [fw - 1, 0], [fw - 1, fh - 1], [0, fh - 1]])
    dst = pts.astype(np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(
        frontal, M, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


def _fill_left_glyph_from_original_columns(
    original: np.ndarray, result: np.ndarray, hole: np.ndarray, x1: int
) -> np.ndarray:
    """左牆字洞：用最近「乾淨直欄」整欄貼（直條紋牆，避免水平拉花）。"""
    out = result.copy()
    h = hole.shape[0]
    hole_b = hole[:h, :x1] > 0
    # 欄污染比例：低＝可當乾淨直條來源
    col_ratio = hole_b.mean(axis=0)
    clean_xs = np.where(col_ratio < 0.12)[0]
    if clean_xs.size < 2:
        clean_xs = np.where(col_ratio < 0.35)[0]
    if clean_xs.size == 0:
        clean_xs = np.arange(x1)
    dirty_xs = np.where(hole_b.any(axis=0))[0]
    for x in dirty_xs.tolist():
        # 最近乾淨欄
        cx = int(clean_xs[np.argmin(np.abs(clean_xs - x))])
        ys = np.where(hole_b[:, x])[0]
        if ys.size == 0:
            continue
        out[ys, x] = original[ys, cx]
    return out


def _restore_left_top_corner_line(
    original: np.ndarray, result: np.ndarray, glyph: np.ndarray, x1: int
) -> np.ndarray:
    """補回左上角糊掉的牆線／天花線腳：非字貼原片；字洞局部中位補（不拉花天花）。"""
    h, _w = original.shape[:2]
    y_top = max(12, int(h * 0.14))
    out = result.copy()
    g_full = _left_glyph_color_mask(original)[:, :x1] > 0
    g = g_full[:y_top, :x1].copy()
    g = cv2.dilate(g.astype(np.uint8), np.ones((3, 3), np.uint8), 1) > 0
    # 非字：強制原片（恢復被 inpaint 糊掉的樑／牆角線）
    out[:y_top, :x1][~g] = original[:y_top, :x1][~g]
    if not g.any():
        return out
    gray = cv2.cvtColor(original[:y_top, :x1], cv2.COLOR_BGR2GRAY)
    # 兩輪局部中位，清頂帶字
    for _ in range(2):
        ys, xs = np.where(g)
        for y, x in zip(ys.tolist(), xs.tolist()):
            y0, y1b = max(0, y - 5), min(y_top, y + 6)
            x0, x1w = max(0, x - 12), min(x1, x + 13)
            win = out[y0:y1b, x0:x1w]
            wg = g[y0:y1b, x0:x1w]
            wgray = gray[y0:y1b, x0:x1w]
            ok = ~wg
            if int(ok.sum()) < 4:
                # 用原片牆身同欄非字
                src = None
                for yy in range(y_top, min(h, y_top + 100)):
                    if not g_full[yy, x]:
                        src = yy
                        break
                if src is not None:
                    out[y, x] = original[src, x]
                continue
            if gray[y, x] > 110:
                bright = ok & (wgray > 90)
                if int(bright.sum()) >= 3:
                    ok = bright
            else:
                dark = ok & (wgray < 140)
                if int(dark.sum()) >= 3:
                    ok = dark
            out[y, x] = np.median(win[ok], axis=0).astype(np.uint8)
        # 更新殘字 mask
        g = (_left_glyph_color_mask(out)[:y_top, :x1] > 0) & g
        if not g.any():
            break
    return out


def _restore_left_slat_from_clean_columns(
    original: np.ndarray, out: np.ndarray, left_m: np.ndarray
) -> np.ndarray:
    """左直條紋牆：原片為底，只挖色字洞用乾淨直欄貼；頂角線非字鎖原片；地板貼原片。"""
    h, w = original.shape[:2]
    x1 = max(8, int(w * 0.20))
    glyph = _left_glyph_color_mask(original)[:, :x1] > 0
    # 集數號等：title mask 只在字形鄰域採用
    title = left_m[:, :x1] > 0
    near = cv2.dilate(glyph.astype(np.uint8), np.ones((11, 11), np.uint8), 2) > 0
    hole = glyph | (title & near)
    hole = cv2.dilate(hole.astype(np.uint8), np.ones((3, 3), np.uint8), 2) > 0

    y_junc = _left_floor_junction_y(original, hole)
    if y_junc is None:
        y_junc = int(h * 0.82)
    y_floor = max(0, y_junc - 1)
    y_top = max(12, int(h * 0.12))

    result = out.copy()
    result[:, :x1] = original[:, :x1]

    # 牆身字洞
    body = hole.copy()
    body[:y_top, :] = False
    body[y_floor:, :] = False
    result = _fill_left_glyph_from_original_columns(original, result, body, x1)

    # 殘色再一輪（牆身）＋小範圍 TELEA 收尾
    resid = (_residual_left_text(result)[:, :x1] > 0) | (
        _left_glyph_color_mask(result)[:, :x1] > 0
    )
    resid[:y_top, :] = False
    resid[y_floor:, :] = False
    if resid.any():
        result = _fill_left_glyph_from_original_columns(
            original, result, body | resid, x1
        )
        resid2 = (_left_glyph_color_mask(result)[:, :x1] > 0)
        resid2[:y_top, :] = False
        resid2[y_floor:, :] = False
        if resid2.any():
            m = resid2.astype(np.uint8) * 255
            band = cv2.inpaint(result[:, :x1], m, 3, cv2.INPAINT_TELEA)
            result[:, :x1] = band

    # 頂：非字鎖原片（補回 inpaint 糊線）；字洞局部清
    result = _restore_left_top_corner_line(
        original, result, _left_glyph_color_mask(original)[:, :x1], x1
    )

    # 地板
    result[y_floor:, :x1] = original[y_floor:, :x1]
    return result


def _fill_robe_neighborhood(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """袍字幕洞：用鄰域深色袍像素中位填（比單純上拉穩）。"""
    if int(mask.sum()) == 0:
        return bgr.copy()
    out = bgr.copy()
    # 先 TELEA 一次（小洞效果好）
    out = cv2.inpaint(out, mask, 4, cv2.INPAINT_TELEA)
    # 再對仍偏亮的洞用周圍暗像素覆寫
    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
    ys, xs = np.where(mask > 0)
    for y, x in zip(ys, xs):
        y0, y1 = max(0, y - 8), min(out.shape[0], y + 9)
        x0, x1 = max(0, x - 10), min(out.shape[1], x + 11)
        win = out[y0:y1, x0:x1]
        wmask = mask[y0:y1, x0:x1]
        wgray = gray[y0:y1, x0:x1]
        wlab = lab[y0:y1, x0:x1, 0]
        # 取非洞且夠暗的袍像素
        ok = (wmask == 0) & (wlab < 70)
        if int(ok.sum()) < 6:
            ok = (wmask == 0) & (wgray < 110)
        if int(ok.sum()) < 3:
            continue
        out[y, x] = np.median(win[ok], axis=0).astype(np.uint8)
    return out


def _residual_left_text(bgr: np.ndarray) -> np.ndarray:
    """左帶殘「字黃／字白」（高飽和），避免把木紋褐黃誤判成字。"""
    h, w = bgr.shape[:2]
    x1 = int(w * 0.16)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # 標題黃：高飽和；木紋褐黃通常 S 較低或偏暗
    yellow = cv2.inRange(hsv, (14, 90, 130), (42, 255, 255))
    white = cv2.inRange(hsv, (0, 0, 185), (180, 60, 255))
    left = np.zeros((h, w), np.uint8)
    left[:, :x1] = 255
    m = cv2.bitwise_and(cv2.bitwise_or(yellow, white), left)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    med = cv2.medianBlur(gray, 7)
    m[(gray > 150) & (med < 85)] = 0  # 椅角高光
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=1)
    m = cv2.dilate(m, k, iterations=1)
    return m


def _residual_sub_ghost(bgr: np.ndarray, seed_m: np.ndarray) -> np.ndarray:
    """底字幕殘影：仍亮的字芯，或貼著字洞的暗描邊髒點。"""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bottom = np.zeros((h, w), np.uint8)
    bottom[int(h * 0.855) : h, int(w * 0.14) : int(w * 0.86)] = 255
    white = cv2.inRange(hsv, (0, 0, 165), (180, 90, 255))
    bright = cv2.inRange(gray, 170, 255)
    near = cv2.dilate(seed_m, np.ones((11, 11), np.uint8), iterations=2)
    # 亮殘字
    resid = cv2.bitwise_and(cv2.bitwise_or(white, bright), bottom)
    resid = cv2.bitwise_and(resid, near)
    # 暗空心邊：在 seed 鄰域、比周圍袍更「字邊」的暗邊
    local = cv2.GaussianBlur(gray, (0, 0), 2.0)
    dark_ghost = (gray < 100) & ((local.astype(np.int16) - gray.astype(np.int16)) > 18) & (near > 0) & (bottom > 0)
    resid[dark_ghost] = 255
    resid[:, : int(w * 0.14)] = 0
    resid[:, int(w * 0.86) :] = 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    resid = cv2.morphologyEx(resid, cv2.MORPH_CLOSE, k, iterations=1)
    return resid


_LAMA = None
_LAMA_ERR = ""


def _get_lama():
    global _LAMA, _LAMA_ERR
    if _LAMA is not None or _LAMA_ERR:
        return _LAMA
    try:
        import sys
        from pathlib import Path as _P

        dep = _P(__file__).resolve().parent / "_deps_lama"
        if dep.exists() and str(dep) not in sys.path:
            sys.path.insert(0, str(dep))
        from simple_lama_inpainting import SimpleLama  # type: ignore

        _LAMA = SimpleLama()
        return _LAMA
    except Exception as e:
        _LAMA_ERR = str(e)
        return None


def inpaint_frame(bgr: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, str]:
    if int(mask.sum()) == 0:
        return bgr, "none"
    want = preferred_backend()
    # 明確指定 opencv／telea 時不走 LaMa（長片去字加速）
    if want not in ("opencv", "telea", "cv2"):
        lama = _get_lama()
        if lama is not None and want in ("auto", "lama", ""):
            from PIL import Image

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            out = lama(Image.fromarray(rgb), Image.fromarray(mask))
            arr = np.array(out)
            if arr.ndim == 2:
                arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
            else:
                arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            return arr, "lama"
    step = cv2.inpaint(bgr, mask, 9, cv2.INPAINT_TELEA)
    step = cv2.inpaint(step, mask, 5, cv2.INPAINT_NS)
    return step, "opencv"


def _book_roi(h: int, w: int) -> tuple[int, int, int, int]:
    """集數桌面右側立書大致位置（相對座標，適用同版型）。"""
    x0, x1 = int(w * 0.70), int(w * 0.82)
    y0, y1 = int(h * 0.52), int(h * 0.82)
    return x0, y0, x1, y1


def replace_desk_book(
    frame: np.ndarray,
    *,
    book_image: np.ndarray | None = None,
    no_book: bool = False,
) -> np.ndarray:
    """換書封面，或不要書（以鄰近桌面木紋填平）。"""
    if book_image is None and not no_book:
        return frame
    out = frame.copy()
    h, w = out.shape[:2]
    x0, y0, x1, y1 = _book_roi(h, w)
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    if no_book:
        # 從書左側桌面取木色，整塊填平
        sample = out[y0:y1, max(0, x0 - int(w * 0.06)) : x0]
        if sample.size == 0:
            sample = out[y0:y1, x1 : min(w, x1 + int(w * 0.04))]
        if sample.size == 0:
            return out
        med = np.median(sample.reshape(-1, 3), axis=0).astype(np.uint8)
        patch = np.zeros((bh, bw, 3), np.uint8)
        patch[:, :] = med
        # 加一點木紋噪點避免死色
        rng = np.random.RandomState(20261206)
        grain = rng.normal(0, 3.5, size=(bh, bw, 1)).astype(np.float32)
        patch = np.clip(patch.astype(np.float32) + grain, 0, 255).astype(np.uint8)
        # 柔邊
        a = np.ones((bh, bw), np.float32)
        a[:4, :] *= np.linspace(0, 1, 4)[:, None]
        a[-4:, :] *= np.linspace(1, 0, 4)[:, None]
        a[:, :4] *= np.linspace(0, 1, 4)[None, :]
        a[:, -4:] *= np.linspace(1, 0, 4)[None, :]
        roi = out[y0:y1, x0:x1].astype(np.float32)
        out[y0:y1, x0:x1] = (patch.astype(np.float32) * a[..., None] + roi * (1.0 - a[..., None])).astype(np.uint8)
        return out

    # 貼書圖（cover）
    cover = book_image
    if cover.ndim == 2:
        cover = cv2.cvtColor(cover, cv2.COLOR_GRAY2BGR)
    cover = cv2.resize(cover, (bw, bh), interpolation=cv2.INTER_AREA)
    a = np.ones((bh, bw), np.float32)
    a[:3, :] *= np.linspace(0, 1, 3)[:, None]
    a[-3:, :] *= np.linspace(1, 0, 3)[:, None]
    a[:, :3] *= np.linspace(0, 1, 3)[None, :]
    a[:, -3:] *= np.linspace(1, 0, 3)[None, :]
    roi = out[y0:y1, x0:x1].astype(np.float32)
    out[y0:y1, x0:x1] = (cover.astype(np.float32) * a[..., None] + roi * (1.0 - a[..., None])).astype(np.uint8)
    return out


def process_frame(
    frame: np.ndarray,
    frame_idx: int = 0,
    *,
    book_image: np.ndarray | None = None,
    no_book: bool = False,
) -> tuple[np.ndarray, str]:
    """R11：字形洞 LaMa/TELEA 主填＋左橫向／袍鄰域補殘；非字全鎖。
    可選：換書封面／不要書（桌面填平）。"""
    del frame_idx
    h, w = frame.shape[:2]
    left_m = _left_title_mask(frame)
    sub_m = _subtitle_mask_tight(frame)
    face = _face_lock_mask(h, w)
    left_m[face > 0] = 0
    sub_m[face > 0] = 0
    left_m[:, int(w * 0.86) :] = 0
    sub_m[:, int(w * 0.86) :] = 0

    solid_panel = _left_is_solid_panel(frame, left_m)
    # 字幕一定走 inpaint；實心底板（大面積）也走 inpaint；透空黃字左櫃改直欄硬貼
    inpaint_m = sub_m.copy()
    if solid_panel:
        inpaint_m = cv2.bitwise_or(inpaint_m, left_m)
    if int(inpaint_m.sum()) > 0:
        painted, backend = inpaint_frame(frame, inpaint_m)
        painted = _fix_lama_size(painted, h, w)
        out = _feather_composite(frame, painted, inpaint_m)
    else:
        out = frame.copy()
        backend = "opencv"

    if solid_panel:
        # 實心板：生成式為主；只清殘黃
        resid_l = _residual_left_text(out)
        resid_l[face > 0] = 0
        if int(resid_l[:, : int(w * 0.22)].sum()) > 40:
            patch, _ = inpaint_frame(out, resid_l)
            patch = _fix_lama_size(patch, h, w)
            out = _feather_composite(out, patch, resid_l)
        # 左上角線仍用原片直條補，避免 inpaint 糊樑
        out = _restore_left_slat_from_clean_columns(frame, out, left_m)
        tag = "panel"
    else:
        # 透空直題：原片直條紋牆補字洞＋左上角線
        out = _restore_left_slat_from_clean_columns(frame, out, left_m)
        resid_l = _residual_left_text(out)
        resid_l[face > 0] = 0
        if int(resid_l[:, : int(w * 0.22)].sum()) > 0:
            out = _restore_left_slat_from_clean_columns(
                frame, out, cv2.bitwise_or(left_m, resid_l)
            )
        tag = "wall"

    # 袍殘影：鄰域深色填
    for _ in range(2):
        resid_s = _residual_sub_ghost(out, sub_m)
        resid_s[face > 0] = 0
        resid_s[:, int(w * 0.86) :] = 0
        if int(resid_s.sum()) < 8:
            break
        patch = _fill_robe_neighborhood(out, resid_s)
        out = _feather_composite(out, patch, resid_s)

    out[:, int(w * 0.86) :] = frame[:, int(w * 0.86) :]
    out[face > 0] = frame[face > 0]

    # 左帶地板再保險貼回原片
    x1 = max(8, int(w * 0.22))
    glyph = _left_glyph_color_mask(frame)[:, :x1] > 0
    left_m2 = left_m.copy()
    left_m2[:, x1:] = 0
    blocked = (left_m2[:, :x1] > 0) | glyph
    y_junc = _left_floor_junction_y(frame, blocked)
    if y_junc is not None and y_junc < h - 1:
        y0 = max(0, y_junc - 2)
        floor = frame[y0:, :x1].copy()
        hole = (left_m2[y0:, :x1] > 0) | glyph[y0:]
        if hole.any():
            for yi, y in enumerate(range(y0, h)):
                dxs = np.where(hole[yi])[0]
                if dxs.size == 0:
                    continue
                cxs = np.where(~blocked[y])[0]
                if cxs.size == 0:
                    continue
                idx = np.clip(np.searchsorted(cxs, dxs), 0, cxs.size - 1)
                floor[yi, dxs] = frame[y, :x1][cxs[idx]]
        out[y0:, :x1] = floor

    # 最後再鎖一次左上角線（防後面步驟又糊）
    out = _restore_left_top_corner_line(
        frame, out, _left_glyph_color_mask(frame)[:, :x1], x1
    )

    if book_image is not None or no_book:
        out = replace_desk_book(out, book_image=book_image, no_book=no_book)

    return out, f"{backend}+r17_wall_{tag}"


def clean_video_overlays(
    src_mp4: Path,
    out_mp4: Path,
    *,
    log_cb: LogCb | None = None,
    max_sec: float | None = None,
    every_n: int = 1,
    book_image_path: Path | None = None,
    no_book: bool = False,
) -> dict:
    log = log_cb or (lambda m: None)
    # R20 釜底抽薪：動態摳圖＋時序背景高仿板（FT_CLEAN_MODE=cutout|rebuild|r20|plate）
    try:
        from cutout_bg_rebuild import clean_video_cutout_rebuild, cutout_mode_enabled
    except Exception:
        cutout_mode_enabled = lambda: False  # type: ignore
        clean_video_cutout_rebuild = None  # type: ignore
    if cutout_mode_enabled() and clean_video_cutout_rebuild is not None:
        plate_path = Path(out_mp4).parent / "_r20_bg_plate.jpg"
        return clean_video_cutout_rebuild(
            Path(src_mp4),
            Path(out_mp4),
            log_cb=log,
            max_sec=max_sec,
            plate_path=plate_path,
        )

    want = preferred_backend()
    book_img = None
    if book_image_path and Path(book_image_path).exists() and not no_book:
        book_img = cv2.imread(str(book_image_path))
        if book_img is None:
            log(f"警告：書封面讀取失敗，略過換書：{book_image_path}")
    if want == "propainter":
        from propainter_runner import propainter_root, run_propainter

        if propainter_root() is None:
            raise RuntimeError("FT_INPAINT_BACKEND=propainter 但找不到 ProPainter 安裝")
        return run_propainter(
            Path(src_mp4),
            Path(out_mp4),
            build_overlay_mask,
            log_cb=log,
            max_sec=max_sec,
            work_dir=Path(out_mp4).parent / "_propainter_work",
            fp16=True,
            mask_dilation=1,
        )

    cap = cv2.VideoCapture(str(src_mp4))
    if not cap.isOpened():
        raise RuntimeError(f"無法開啟載體：{src_mp4}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{w}x{h}", "-r", str(fps),
            "-i", "-",
            "-an",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            str(out_mp4),
        ],
        stdin=subprocess.PIPE,
    )
    assert ff.stdin is not None
    limit = int(max_sec * fps) if max_sec else None
    idx = 0
    used: dict[str, int] = {}
    backend_note = ""
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if limit is not None and idx >= limit:
                break
            if every_n > 1 and (idx % every_n) != 0:
                ff.stdin.write(frame.tobytes())
                idx += 1
                continue
            cleaned, backend = process_frame(
                frame, frame_idx=idx, book_image=book_img, no_book=no_book
            )
            used[backend] = used.get(backend, 0) + 1
            if not backend_note:
                backend_note = backend
                log(f"去字卡後端：{backend_note}")
            if cleaned.shape[1] != w or cleaned.shape[0] != h:
                cleaned = cv2.resize(cleaned, (w, h), interpolation=cv2.INTER_LINEAR)
            ff.stdin.write(cleaned.tobytes())
            idx += 1
            if idx % 50 == 0:
                log(f"去字卡進度 {idx} 幀…")
    finally:
        cap.release()
        try:
            ff.stdin.close()
        except Exception:
            pass
        ff.wait(timeout=120)
    info = {
        "src": str(src_mp4),
        "out": str(out_mp4),
        "frames": idx,
        "backend": backend_note or "none",
        "counts": used,
        "lama_error": _LAMA_ERR,
        "no_book": no_book,
        "book_image": str(book_image_path) if book_image_path else "",
    }
    log(f"去字卡完成：{out_mp4.name} frames={idx} backend={info['backend']}")
    return info


def maybe_clean_carrier(
    src: Path,
    jdir: Path,
    log_cb: LogCb,
    *,
    clean_overlays: bool | None = None,
    label: str = "載體",
    book_image_path: Path | None = None,
    no_book: bool = False,
) -> Path:
    if not clean_overlays_enabled(clean_overlays):
        return src
    out = jdir / "infer_carrier_cleaned.mp4"
    log_cb(f"去字卡開啟：將抹除標題／字幕後當推論載體（{label}）")
    if no_book:
        log_cb("去字卡選項：不要書（桌面填平）")
    elif book_image_path:
        log_cb(f"去字卡選項：換書封面 {Path(book_image_path).name}")
    clean_video_overlays(
        src,
        out,
        log_cb=log_cb,
        book_image_path=book_image_path,
        no_book=no_book,
    )
    return out if out.exists() else src
