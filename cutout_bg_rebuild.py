# -*- coding: utf-8 -*-
"""R20 高仿去字規則（Gemini 實戰結論落地）：

核心只有一句：只動「字＋描邊／光暈」遮罩；其餘像素 100% 鎖死原圖。
final = where(mask>0, repaired, original)

1) 左直題：HSV 字罩＋連通過濾＋斜向木紋平移克隆（禁整牆重畫／右櫃鏡像）
2) 底字幕：袍上用同欄布料插值／小半徑 TELEA；桌／背景另補
3) 禁止在袈裟上新增黃線；殘黃用原圖鄰近袍色蓋回
4) rembg 摳人＋時序板：僅補「人背後長期被擋」的洞；左牆／右櫃／非字區仍鎖原片

開關：FT_CLEAN_MODE=r20|cutout|rebuild|plate
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

LogCb = Callable[[str], None]

_REMBG_SESSION = None
_REMBG_ERR = ""
_MP_SEG = None
_MP_ERR = ""
_LAMA = None
_LAMA_ERR = ""
_FIXED_LEFT_TITLE_MASK: np.ndarray | None = None


def _log(cb: LogCb | None, msg: str) -> None:
    (cb or (lambda m: None))(msg)


def _get_rembg():
    global _REMBG_SESSION, _REMBG_ERR
    if _REMBG_SESSION is not None or _REMBG_ERR:
        return _REMBG_SESSION
    try:
        from rembg import new_session

        _REMBG_SESSION = new_session("u2net")
        return _REMBG_SESSION
    except Exception as e:  # noqa: BLE001
        _REMBG_ERR = str(e)
        return None


def _get_mp():
    global _MP_SEG, _MP_ERR
    if _MP_SEG is not None or _MP_ERR:
        return _MP_SEG
    try:
        import mediapipe as mp

        _MP_SEG = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)
        return _MP_SEG
    except Exception as e:  # noqa: BLE001
        _MP_ERR = str(e)
        return None


def _get_lama():
    global _LAMA, _LAMA_ERR
    if _LAMA is not None or _LAMA_ERR:
        return _LAMA
    try:
        from simple_lama_inpainting import SimpleLama

        _LAMA = SimpleLama()
        return _LAMA
    except Exception as e:  # noqa: BLE001
        _LAMA_ERR = str(e)
        return None


def person_alpha(bgr: np.ndarray) -> np.ndarray:
    """人 alpha 0~1。優先 rembg u2net。"""
    h, w = bgr.shape[:2]
    sess = _get_rembg()
    if sess is not None:
        from PIL import Image
        from rembg import remove

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        out = remove(Image.fromarray(rgb), session=sess)
        arr = np.asarray(out)
        if arr.ndim == 3 and arr.shape[2] == 4:
            a = arr[:, :, 3].astype(np.float32) / 255.0
            if a.shape[:2] != (h, w):
                a = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)
            return np.clip(a, 0.0, 1.0)

    seg = _get_mp()
    if seg is not None:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = seg.process(rgb)
        if res.segmentation_mask is not None:
            a = cv2.GaussianBlur(res.segmentation_mask.astype(np.float32), (0, 0), 1.2)
            return np.clip(a, 0.0, 1.0)
    raise RuntimeError(f"無摳圖後端 rembg={_REMBG_ERR!r} mp={_MP_ERR!r}")


def _left_title_pixels(bgr: np.ndarray, x1: int | None = None) -> np.ndarray:
    """亮黃／亮白直題像素（高飽和，避免把木牆當字）。"""
    h, w = bgr.shape[:2]
    if x1 is None:
        x1 = max(8, int(w * 0.16))
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # 真題字：亮黃＋亮白；紅描邊只留在黃字旁
    yel = cv2.inRange(hsv, (15, 100, 130), (40, 255, 255))
    wh = cv2.inRange(hsv, (0, 0, 200), (180, 45, 255))
    red = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 100, 100), (10, 255, 255)),
        cv2.inRange(hsv, (170, 100, 100), (180, 255, 255)),
    )
    yel_nb = cv2.dilate(yel[:, :x1], np.ones((9, 5), np.uint8), 1)
    red = cv2.bitwise_and(red[:, :x1], yel_nb)
    core = cv2.bitwise_or(cv2.bitwise_or(yel[:, :x1], wh[:, :x1]), red)
    # 直向多、橫向少，避免吞掉兩側乾淨直條
    core = cv2.dilate(core, np.ones((13, 3), np.uint8), iterations=1)
    m = np.zeros((h, w), np.uint8)
    m[:, :x1] = core
    return m


def _left_furniture_protect(bgr: np.ndarray) -> np.ndarray:
    """左椅牛角／香爐座／桌面：合成時優先保留原片。"""
    h, w = bgr.shape[:2]
    x1 = max(8, int(w * 0.28))
    gray = cv2.cvtColor(bgr[:, :x1], cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr[:, :x1], cv2.COLOR_BGR2HSV)
    # 亮木高光（牛角曲線）
    spec = (gray > 130) & (hsv[:, :, 1] < 90) & (np.arange(h)[:, None] >= int(h * 0.48))
    # 香爐／桌面：偏右下，不要整片左牆
    desk = np.zeros((h, x1), np.bool_)
    desk[int(h * 0.55) :, int(x1 * 0.45) :] = (gray[int(h * 0.55) :, int(x1 * 0.45) :] < 110) | (
        gray[int(h * 0.55) :, int(x1 * 0.45) :] > 140
    )
    # 下緣深色桌／地板
    floor = np.zeros((h, x1), np.bool_)
    floor[int(h * 0.82) :, :] = True
    m = np.zeros((h, w), np.uint8)
    m[:, :x1][spec | desk | floor] = 255
    # 不要保護字／近黑洞
    title = _left_title_pixels(bgr, x1) > 0
    m[title] = 0
    return m


def _left_title_mask(bgr: np.ndarray) -> np.ndarray:
    """左直題字帶；家具像素除外，但仍清下緣殘字。"""
    h, w = bgr.shape[:2]
    x1 = max(8, int(w * 0.16))
    m = _left_title_pixels(bgr, x1)
    # 只在真正家具像素上保護，不再硬砍 y>0.62（否則「義(三)54」永遠留下）
    furn = _left_furniture_protect(bgr) > 0
    m[furn] = 0
    return cv2.dilate(m, np.ones((7, 5), np.uint8), 2)


def _detect_peizhi_fude_mask(bgr: np.ndarray, x1: int | None = None) -> np.ndarray:
    """白字「培植福德」：低 S + 中高 V + 局部高出木條中值（防高光誤抓）。"""
    h, w = bgr.shape[:2]
    if x1 is None:
        x1 = max(8, int(w * 0.16))
    # 預設掃左牆中上帶；也接受全左帶
    hsv = cv2.cvtColor(bgr[:, :x1], cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr[:, :x1], cv2.COLOR_BGR2GRAY).astype(np.int16)
    low_sat_bright = (hsv[:, :, 1] <= 65) & (hsv[:, :, 2] >= 135)
    local_bg = cv2.medianBlur(gray.astype(np.uint8), 15).astype(np.int16)
    local_pop = (gray - local_bg) >= 18
    raw = (low_sat_bright & local_pop).astype(np.uint8) * 255
    nlab, labels, stats, _ = cv2.connectedComponentsWithStats(raw, 8)
    cleaned = np.zeros_like(raw)
    for i in range(1, nlab):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if 6 <= area <= 2500 and bw <= 45 and bh <= 60:
            cleaned[labels == i] = 255
    cleaned = cv2.dilate(cleaned, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), 1)
    m = np.zeros((h, w), np.uint8)
    m[:, :x1] = cleaned
    m[: max(4, int(h * 0.045)), :] = 0
    return m


def _glyph_paint_mask(bgr: np.ndarray, x1: int | None = None) -> np.ndarray:
    """左直題字罩：黃字＋培植福德白字＋字旁描邊；護天花板／木紋。"""
    h, w = bgr.shape[:2]
    if x1 is None:
        x1 = max(8, int(w * 0.16))
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    yel = cv2.inRange(hsv, (18, 110, 140), (38, 255, 255))
    peizhi = _detect_peizhi_fude_mask(bgr, x1)
    # 一般亮白（含 54）
    wh = cv2.inRange(hsv, (0, 0, 185), (180, 55, 255))
    core = cv2.bitwise_or(yel, wh)[:, :x1]
    core = cv2.bitwise_or(core, peizhi[:, :x1])
    near = cv2.dilate(core, np.ones((7, 5), np.uint8), 1)
    outline = ((gray[:, :x1] < 55) & (hsv[:, :x1, 1] < 90)).astype(np.uint8) * 255
    outline = cv2.bitwise_and(outline, near)
    raw = cv2.bitwise_or(core, outline)
    nlab, labels, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
    clean = np.zeros_like(raw)
    for i in range(1, nlab):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if 6 <= area <= 12000 and bw < x1 * 0.75 and bh < h * 0.75:
            clean[labels == i] = 255
    clean = cv2.dilate(clean, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), 1)
    m = np.zeros((h, w), np.uint8)
    m[:, :x1] = clean
    m[: max(4, int(h * 0.045)), :] = 0
    furn = _left_furniture_protect(bgr) > 0
    keep_on_furn = (yel > 0) | (wh > 0) | (peizhi > 0)
    m[furn & (~keep_on_furn)] = 0
    return m


def _estimate_wall_stripe_direction(
    gray: np.ndarray, mask: np.ndarray, wall_roi: tuple[int, int, int, int]
) -> tuple[int, int]:
    x1, y1, x2, y2 = wall_roi
    g = gray[y1:y2, x1:x2].astype(np.float32)
    m = mask[y1:y2, x1:x2] > 0
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)
    valid = (~m) & (grad_mag > 12.0)
    if int(valid.sum()) < 50:
        return -14, -18
    jxx = cv2.boxFilter(gx * gx, -1, (15, 15), normalize=False)
    jyy = cv2.boxFilter(gy * gy, -1, (15, 15), normalize=False)
    jxy = cv2.boxFilter(gx * gy, -1, (15, 15), normalize=False)
    a = float(np.median(jxx[valid]))
    b = float(np.median(jxy[valid]))
    c = float(np.median(jyy[valid]))
    trace = a + c
    diff = float(np.hypot(a - c, 2.0 * b))
    lam2 = 0.5 * (trace - diff)
    vx, vy = b, (lam2 - a)
    norm = float(np.hypot(vx, vy)) + 1e-6
    ux, uy = vx / norm, vy / norm
    step = 18.0
    dx, dy = int(round(ux * step)), int(round(uy * step))
    if dx == 0 and dy == 0:
        return -14, -18
    return dx, dy


def _build_forbidden_source_mask(text_mask: np.ndarray) -> np.ndarray:
    """字罩 + 外擴緩衝（包光暈／半髒邊），禁止當來源。"""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    return cv2.dilate(text_mask, k, iterations=1)


def _find_clean_source(
    y: int,
    x: int,
    r: int,
    gray: np.ndarray,
    allowed: np.ndarray,
    *,
    dx_stripe: int = 0,
    dy_stripe: int = -18,
    max_search: int = 110,
    early_stop: float = 5.0,
) -> tuple[int, int] | None:
    """1) 水平跨條紋 → 2) 沿木條方向 → 3) 更遠左側回退。"""
    h, w = gray.shape
    best_pt: tuple[int, int] | None = None
    best_score = 1e18

    def patch_ok(sx: int, sy: int) -> bool:
        if sx - r < 0 or sx + r >= w or sy - r < 0 or sy + r >= h:
            return False
        return bool(np.all(allowed[sy - r : sy + r + 1, sx - r : sx + r + 1]))

    def eval_cand(sx: int, sy: int, dist: float) -> None:
        nonlocal best_pt, best_score
        if not patch_ok(sx, sy):
            return
        score = 0.0
        cnt = 0
        for dy_i in range(-r, r + 1):
            for dx_i in range(-r, r + 1):
                ty, tx = y + dy_i, x + dx_i
                if 0 <= tx < w and 0 <= ty < h and allowed[ty, tx]:
                    score += abs(float(gray[ty, tx]) - float(gray[sy + dy_i, sx + dx_i]))
                    cnt += 1
        if cnt == 0:
            return
        s = score / cnt + 0.015 * dist
        if s < best_score:
            best_score = s
            best_pt = (sx, sy)

    # 1) 水平跨條紋（避開同欄垂直字影）
    for k in range(2, max_search + 1):
        for sign in (-1, 1):
            sx = x + sign * k
            slope_y = (dy_stripe / max(abs(dx_stripe), 1)) * (sign * k * 0.15)
            sy = int(round(y + slope_y))
            eval_cand(sx, sy, float(k))
        if best_pt is not None and best_score <= early_stop:
            return best_pt

    # 2) 沿木條方向
    norm = max(float(np.hypot(dx_stripe, dy_stripe)), 1.0)
    ux, uy = dx_stripe / norm, dy_stripe / norm
    for step in range(24, max_search + 1, 4):
        for sign in (-1, 1):
            sx = int(round(x + sign * ux * step))
            sy = int(round(y + sign * uy * step))
            eval_cand(sx, sy, float(step))
        if best_pt is not None and best_score <= early_stop:
            return best_pt

    # 3) 更遠左側同列乾淨點
    for k in range(max_search + 1, max_search + 120, 2):
        sx = x - k
        if 0 <= sx < w and allowed[y, sx]:
            return (sx, y)
    return best_pt


def _estimate_stripe_period(gray: np.ndarray, clean_cols: np.ndarray, y0: int, y1: int) -> int:
    """乾淨欄水平自相關估木條週期（通常 5~7）。"""
    if clean_cols.size < 8:
        return 6
    xs = clean_cols[clean_cols < clean_cols.min() + 48]
    if xs.size < 6:
        xs = clean_cols[: min(24, clean_cols.size)]
    mid = (y0 + y1) // 2
    row = gray[mid, xs].astype(np.float64)
    row = row - row.mean()
    if float(np.std(row)) < 1e-3:
        return 6
    ac = np.correlate(row, row, mode="full")
    ac = ac[len(ac) // 2 :]
    best_p, best_v = 6, -1.0
    for p in range(4, 10):
        if p >= len(ac) - 1:
            break
        v = float(ac[p])
        if v > best_v:
            best_v, best_p = v, p
    return int(best_p)


def _phase_templates(
    img: np.ndarray, clean_cols: np.ndarray, period: int, y0: int, y1: int
) -> dict[int, np.ndarray]:
    """每個相位取多支乾淨欄中位，當木條模板（避免同一欄反覆貼出假筆畫）。"""
    templates: dict[int, np.ndarray] = {}
    for ph in range(period):
        cols = clean_cols[clean_cols % period == ph]
        if cols.size == 0:
            continue
        # 左右各取，避免只用極左邊緣光
        if cols.size > 6:
            left = cols[: max(2, cols.size // 3)]
            right = cols[-max(2, cols.size // 3) :]
            mid = cols[len(cols) // 3 : 2 * len(cols) // 3]
            use = np.unique(np.concatenate([left, mid, right]))
        else:
            use = cols
        stack = np.stack([img[y0:y1, int(c)].astype(np.float32) for c in use.tolist()], axis=0)
        templates[ph] = np.median(stack, axis=0)
    return templates


def _repair_left_wall_sharp(
    img: np.ndarray,
    mask: np.ndarray,
    *,
    wall_roi: tuple[int, int, int, int] | None = None,
    max_search: int = 110,
) -> np.ndarray:
    """左牆主修：髒欄整段用「同相位乾淨模板」填，再水平亮度漸層。

    根因修正：寬髒帶若反覆貼最近左欄，會複製同一木條相位 → 偽筆畫／接縫鋸齒。
    改：period 對齊相位模板 + 左右邊界亮度插值；殘黃白再水平小塊匹配。
    """
    out = img.copy()
    h, w = img.shape[:2]
    if wall_roi is None:
        wall_roi = (8, 40, max(8, int(w * 0.16)), int(h * 0.78))
    x0, y0, x1, y1 = wall_roi
    x1 = min(x1, w)
    y1 = min(y1, h)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    dx_s, dy_s = _estimate_wall_stripe_direction(gray, mask, wall_roi)
    forbidden = _build_forbidden_source_mask(mask)
    allowed = forbidden == 0
    col_forbidden = (forbidden[y0:y1, x0:x1] > 0).mean(axis=0)
    clean_cols = np.where(col_forbidden < 0.02)[0] + x0
    dirty_cols = np.unique(np.where(mask[y0:y1, x0:x1].any(axis=0))[0] + x0)
    if clean_cols.size == 0 or dirty_cols.size == 0:
        return out

    period = _estimate_stripe_period(gray, clean_cols, y0, y1)
    d_lo = int(dirty_cols.min())
    d_hi = int(dirty_cols.max())
    left_pool = clean_cols[clean_cols < d_lo]
    right_pool = clean_cols[clean_cols > d_hi]
    if left_pool.size == 0:
        left_pool = clean_cols
    if right_pool.size == 0:
        right_pool = clean_cols
    left_anchor = int(left_pool.max())
    right_anchor = int(right_pool.min())
    span = float(max(right_anchor - left_anchor, 1))

    d_lo_i = int(dirty_cols.min())
    for x in dirty_cols.tolist():
        ph = int(x % period)
        left_same = left_pool[left_pool % period == ph]
        if left_same.size == 0:
            left_same = left_pool
        # 輪替同相位多支乾淨欄，避免同一欄連續橡皮圖章
        k = ((x - d_lo_i) // period) % int(left_same.size)
        cx_l = int(left_same[-(1 + k)])
        out[y0:y1, x] = img[y0:y1, cx_l]
    # 髒帶左右緣羽化，消接縫
    feather = 6
    for x in dirty_cols.tolist():
        # 距最近乾淨欄的距離
        dist_l = x - left_anchor
        dist_r = right_anchor - x
        edge = min(dist_l, dist_r) if right_pool.size else dist_l
        if edge >= feather or edge < 0:
            continue
        alpha = float(edge + 1) / float(feather + 1)
        # 與外側乾淨鄰欄混
        if dist_l <= dist_r:
            mix = img[y0:y1, left_anchor].astype(np.float32)
        else:
            mix = img[y0:y1, right_anchor].astype(np.float32)
        out[y0:y1, x] = np.clip(
            alpha * out[y0:y1, x].astype(np.float32) + (1.0 - alpha) * mix, 0, 255
        ).astype(np.uint8)

    # 殘黃／殘白再水平優先小塊匹配
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
    bad = (
        ((hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 40) & (hsv[:, :, 1] > 90) & (hsv[:, :, 2] > 130))
        | ((hsv[:, :, 1] <= 65) & (hsv[:, :, 2] >= 175))
    ) & (mask > 0)
    ys, xs = np.where(bad)
    r = 2
    for y, x in zip(ys.tolist(), xs.tolist()):
        pt = _find_clean_source(
            y,
            x,
            r,
            gray,
            allowed,
            dx_stripe=dx_s,
            dy_stripe=dy_s,
            max_search=max_search,
            early_stop=5.0,
        )
        if pt is not None and (pt[0] != x or pt[1] != y):
            out[y, x] = img[pt[1], pt[0]]
    return out


def _fill_slatted_wall_by_shift(
    img: np.ndarray,
    mask: np.ndarray,
    *,
    shifts: list[tuple[int, int]] | None = None,
) -> np.ndarray:
    """相容舊呼叫：改走銳利小塊匹配。"""
    _ = shifts
    return _repair_left_wall_sharp(img, mask)


def _paint_glyphs_to_local_bg(bgr: np.ndarray) -> np.ndarray:
    """左直題：字罩 + 小塊匹配。禁止整牆重畫。"""
    out = bgr.copy()
    h, w = out.shape[:2]
    x1 = max(8, int(w * 0.16))
    m = _glyph_paint_mask(out, x1)
    if int(m[:, :x1].sum()) == 0:
        return out
    fixed = _repair_left_wall_sharp(out, m)
    out[m > 0] = fixed[m > 0]
    return out


def _rebuild_left_wall_stripes(
    plate: np.ndarray,
    dirty_cols: np.ndarray | None = None,
    *,
    ref_bgr: np.ndarray | None = None,
) -> np.ndarray:
    """左牆去字：把字塗成附近背景色（不再整欄亂貼）。"""
    ref = ref_bgr if ref_bgr is not None else plate
    # 以原片塗字，再寫回左帶；家具非字區鎖原片
    painted = _paint_glyphs_to_local_bg(ref)
    out = plate.copy()
    h, w = out.shape[:2]
    x1 = max(8, int(w * 0.16))
    out[:, :x1] = painted[:, :x1]
    furn = _left_furniture_protect(ref) > 0
    title = _left_title_pixels(ref, x1) > 0
    out[furn & (~title)] = ref[furn & (~title)]
    # 若板／結果還有殘黃白，再直接塗一輪
    out = _paint_glyphs_to_local_bg(out)
    return out


def _dirty_left_columns(bgr: np.ndarray, x1: int) -> np.ndarray:
    """相容舊呼叫：字帶欄。"""
    h = bgr.shape[0]
    pix = _left_title_pixels(bgr, x1)[:, :x1] > 0
    ratio = pix[int(h * 0.05) : int(h * 0.58)].mean(axis=0)
    dirty = ratio > 0.08
    return cv2.dilate(dirty.astype(np.uint8).reshape(1, -1), np.ones((1, 3), np.uint8), 1)[0] > 0


def _subtitle_mask(bgr: np.ndarray) -> np.ndarray:
    """底字幕：亮白或深色半透明字（カタログ常是黑字壓袍）。"""
    h, w = bgr.shape[:2]
    y0, y1 = int(h * 0.82), h
    x0, x1 = int(w * 0.14), int(w * 0.86)
    roi = bgr[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    white = cv2.inRange(hsv, (0, 0, 175), (180, 80, 255))
    # 深色字：相對周圍偏暗的筆畫（半透明黑字幕）
    blur = cv2.GaussianBlur(gray, (21, 7), 0)
    dark = ((blur.astype(np.int16) - gray.astype(np.int16)) > 18).astype(np.uint8) * 255
    dark = cv2.bitwise_and(dark, (gray < 140).astype(np.uint8) * 255)
    raw = cv2.bitwise_or(white, dark)
    # 連通過濾，去掉桌面大塊陰影
    nlab, labels, stats, _ = cv2.connectedComponentsWithStats(raw, 8)
    clean = np.zeros_like(raw)
    rh, rw = raw.shape
    for i in range(1, nlab):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if 12 <= area <= 25000 and bw < rw * 0.85 and bh < rh * 0.7:
            clean[labels == i] = 255
    m = np.zeros((h, w), np.uint8)
    m[y0:y1, x0:x1] = clean
    return cv2.dilate(m, np.ones((5, 5), np.uint8), 2)


def _fill_left_wall_from_clean_columns(plate: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """左牆字洞：只用更左側的直條木欄當來源（避免蓮花屏／香爐欄）。"""
    out = plate.copy()
    h, w = out.shape[:2]
    x1 = max(8, int(w * 0.16))
    hole_b = hole[:, :x1] > 0
    if not hole_b.any():
        return out
    # 來源欄限在左 70% 直條牆，排除右緣道具
    x_src_max = max(4, int(x1 * 0.72))
    ratio = hole_b[:, :x_src_max].mean(axis=0)
    clean_xs = np.where(ratio < 0.15)[0]
    if clean_xs.size < 3:
        clean_xs = np.where(ratio < 0.45)[0]
    if clean_xs.size == 0:
        return out
    dirty_xs = np.where(hole_b.any(axis=0))[0]
    for x in dirty_xs.tolist():
        if x >= x1:
            continue
        cx = int(clean_xs[np.argmin(np.abs(clean_xs.astype(np.int32) - min(x, x_src_max - 1)))])
        ys = np.where(hole_b[:, x])[0]
        # 避開最底地板帶
        ys = ys[ys < int(h * 0.88)]
        if ys.size:
            out[ys, x] = out[ys, cx]
    return out


def _inpaint_strong(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if int(mask.sum()) == 0:
        return bgr
    lama = _get_lama()
    if lama is not None:
        from PIL import Image

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        out = lama(Image.fromarray(rgb), Image.fromarray(mask))
        arr = np.asarray(out)
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        elif arr.shape[2] == 4:
            arr = arr[:, :, :3]
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    return cv2.inpaint(bgr, mask, 5, cv2.INPAINT_TELEA)


def _repair_robe_subtitle_with_folds(frame: np.ndarray, robe_sub_mask: np.ndarray) -> np.ndarray:
    """袍上字幕：小半徑 NS + 衣摺細節；壓制黃邊／過亮。"""
    if int(robe_sub_mask.sum()) == 0:
        return frame
    base = cv2.inpaint(frame, robe_sub_mask, 3, cv2.INPAINT_NS)
    dil_outer = cv2.dilate(robe_sub_mask, np.ones((11, 11), np.uint8), 1)
    dil_inner = cv2.dilate(robe_sub_mask, np.ones((5, 5), np.uint8), 1)
    ring = (dil_outer > 0) & (dil_inner == 0)
    hsv_base = cv2.cvtColor(base, cv2.COLOR_BGR2HSV).astype(np.float32)
    ref_v = float(np.median(hsv_base[ring, 2])) if np.any(ring) else 75.0
    gray_f = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    smooth_f = cv2.GaussianBlur(gray_f, (9, 9), 2.0)
    fold_detail = np.clip(gray_f - smooth_f, -12.0, 12.0) * 0.45
    out = base.astype(np.float32)
    m = robe_sub_mask > 0
    for c in range(3):
        out[:, :, c][m] = np.clip(out[:, :, c][m] + fold_detail[m], 0, 255)
    out_u8 = np.clip(out, 0, 255).astype(np.uint8)
    out_hsv = cv2.cvtColor(out_u8, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = out_hsv[:, :, 0], out_hsv[:, :, 1], out_hsv[:, :, 2]
    bad = m & (
        ((h_ch >= 14) & (h_ch <= 42) & (s_ch >= 50) & (v_ch >= 105))
        | (v_ch > max(115, int(ref_v + 35)))
    )
    if bad.any():
        safe = cv2.inpaint(frame, robe_sub_mask, 5, cv2.INPAINT_TELEA)
        out_u8[bad] = safe[bad]
    return out_u8


def _scrub_text_on_person(bgr: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    sub = _subtitle_mask(bgr)
    robe_sub = ((sub > 0) & (alpha > 0.4)).astype(np.uint8) * 255
    if int(robe_sub.sum()) == 0:
        return bgr
    return _repair_robe_subtitle_with_folds(bgr, robe_sub)


def _left_title_mask_stable(frame: np.ndarray, *, refresh: bool = False) -> np.ndarray:
    """左題背景不動：整支片固定同一 text_mask + source_forbidden，提高逐幀穩定。"""
    global _FIXED_LEFT_TITLE_MASK
    h, w = frame.shape[:2]
    x1 = max(8, int(w * 0.16))
    if _FIXED_LEFT_TITLE_MASK is None or refresh or _FIXED_LEFT_TITLE_MASK.shape[:2] != (h, w):
        m = _glyph_paint_mask(frame, x1)
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), 1)
        m[: max(4, int(h * 0.045)), :] = 0
        _FIXED_LEFT_TITLE_MASK = m
    return _FIXED_LEFT_TITLE_MASK


def _ghost_residual_metrics(result: np.ndarray, mask: np.ndarray, clean_ref: np.ndarray) -> dict:
    """字形殘影粗驗：殘黃白比、遮罩內對比相對乾淨木條。"""
    m = mask > 0
    if not m.any():
        return {"residual_ratio": 0.0, "std_ratio": 1.0}
    hsv = cv2.cvtColor(result, cv2.COLOR_BGR2HSV)
    bright_or_yel = ((hsv[:, :, 2] > 190) & (hsv[:, :, 1] < 70)) | (
        (hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 40) & (hsv[:, :, 1] > 90) & (hsv[:, :, 2] > 140)
    )
    residual_ratio = float(np.count_nonzero(bright_or_yel & m) / max(int(m.sum()), 1))
    g = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
    std_m = float(np.std(g[m]))
    cref = clean_ref > 0
    std_c = float(np.std(g[cref])) if cref.any() else std_m
    std_ratio = std_m / (std_c + 1e-6)
    return {"residual_ratio": residual_ratio, "std_ratio": std_ratio}


def erase_text_lock_original(
    frame: np.ndarray, *, refresh_left_mask: bool = False, subtitle_robe: bool = True
) -> tuple[np.ndarray, dict]:
    """普遍去字：標題（A/B 路由）＋可選底字幕／袍重建外掛。"""
    _ = refresh_left_mask  # 幾何／字罩改為每幀自估；保留參數相容舊呼叫
    from universal_erase_rule import erase_universal

    out, meta = erase_universal(frame)
    if subtitle_robe:
        from subtitle_robe_rule import apply_after_title_erase

        out2, meta_sr = apply_after_title_erase(out, original=frame)
        meta = dict(meta)
        meta.update(meta_sr)
        return out2, meta
    return out, meta


def build_clean_background_plate(
    src_mp4: Path,
    *,
    sample_step: int = 10,
    max_samples: int = 24,
    log_cb: LogCb | None = None,
) -> tuple[np.ndarray, dict]:
    """時序中位背景＋左牆直欄高仿＋人洞 inpaint。"""
    log = log_cb
    cap = cv2.VideoCapture(str(src_mp4))
    if not cap.isOpened():
        raise RuntimeError(f"無法開啟：{src_mp4}")
    ok, fr0 = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError("無幀")
    h, w = fr0.shape[:2]
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    samples: list[np.ndarray] = []
    weights: list[np.ndarray] = []
    i = taken = 0
    _log(log, "R20：動態摳人採樣 → 時序背景板…")
    while taken < max_samples:
        ok, fr = cap.read()
        if not ok:
            break
        if i % sample_step == 0:
            a = person_alpha(fr)
            wgt = (a < 0.22).astype(np.float32)
            title = _left_title_mask(fr) > 0
            sub = _subtitle_mask(fr) > 0
            wgt[title] = 0.0
            wgt[sub] = 0.0
            samples.append(fr.astype(np.float32))
            weights.append(wgt)
            taken += 1
            if taken % 6 == 0:
                _log(log, f"R20 採樣 {taken}/{max_samples}")
        i += 1
    cap.release()

    stack = np.stack(samples, axis=0)
    wstack = np.stack(weights, axis=0)
    masked = stack.copy()
    masked[wstack < 0.5] = np.nan
    with np.errstate(all="ignore"):
        plate = np.nanmedian(masked, axis=0)
        meaned = np.nanmean(masked, axis=0)
    conf = (wstack >= 0.5).sum(axis=0).astype(np.float32)
    need = ~np.isfinite(plate).all(axis=2)
    if need.any():
        plate[need] = np.where(np.isfinite(meaned[need]), meaned[need], np.nan)
    # nan 洞先標，勿填黑（否則桌腳變黑洞）
    still_nan = ~np.isfinite(plate).all(axis=2)
    plate_u8 = np.clip(np.nan_to_num(plate, nan=0.0), 0, 255).astype(np.uint8)
    if still_nan.any():
        nan_mask = still_nan.astype(np.uint8) * 255
        nan_mask[:, int(w * 0.86) :] = 0
        plate_u8 = cv2.inpaint(plate_u8, nan_mask, 5, cv2.INPAINT_TELEA)

    x1 = max(8, int(w * 0.16))
    # —— 左牆專用時序板：只用「非字＋非人」的左直條累積 ——
    _log(log, "R20：左牆專用時序中位（真左牆，禁止右櫃鏡像）…")
    left_stack = []
    left_w = []
    for fr_f, wg in zip(samples, weights):
        fr_u = np.clip(fr_f, 0, 255).astype(np.uint8)
        title = _left_title_mask(fr_u)[:, :x1] > 0
        ww = wg[:, :x1].copy()
        ww[title] = 0.0
        left_stack.append(fr_f[:, :x1, :])
        left_w.append(ww)
    ls = np.stack(left_stack, axis=0)
    lw = np.stack(left_w, axis=0)
    lm = ls.copy()
    lm[lw < 0.5] = np.nan
    with np.errstate(all="ignore"):
        left_plate = np.nanmedian(lm, axis=0)
        left_mean = np.nanmean(lm, axis=0)
    left_need = ~np.isfinite(left_plate).all(axis=2)
    if left_need.any():
        left_plate[left_need] = np.where(
            np.isfinite(left_mean[left_need]), left_mean[left_need], 0
        )
    # 左牆：原片把字塗成附近背景色（不做整欄置換）
    _log(log, "R20：左牆字→附近背景色…")
    painted = _paint_glyphs_to_local_bg(fr0)
    plate_u8[:, :x1] = painted[:, :x1]
    furn0 = _left_furniture_protect(fr0) > 0
    title0 = _left_title_pixels(fr0) > 0
    plate_u8[furn0 & (~title0)] = fr0[furn0 & (~title0)]
    tmp = plate_u8.copy()

    # 人洞＋字幕洞 inpaint（中心被人蓋；左牆／右櫃／家具不動）
    person_hole = (conf < 1.0).astype(np.uint8) * 255
    sub0 = _subtitle_mask(fr0)
    hole = cv2.bitwise_or(person_hole, sub0)
    hole[:, :x1] = 0
    hole[int(h * 0.55) :, : int(w * 0.30)] = 0
    hole[:, int(w * 0.86) :] = 0
    if int(hole.sum()) > 0:
        _log(log, "R20：人洞／字幕洞強 inpaint…")
        plate_u8 = _inpaint_strong(plate_u8, hole)
        plate_u8[:, int(w * 0.86) :] = fr0[:, int(w * 0.86) :]
        plate_u8[:, :x1] = tmp[:, :x1]  # 左牆再鎖回直欄結果
    # 底緣地板／桌腳鎖原片，杜絕黑洞
    plate_u8[int(h * 0.88) :, : int(w * 0.35)] = fr0[int(h * 0.88) :, : int(w * 0.35)]
    plate_u8[int(h * 0.88) :, int(w * 0.65) :] = fr0[int(h * 0.88) :, int(w * 0.65) :]

    meta = {
        "samples": taken,
        "hole_px": int(hole.sum() // 255),
        "matte": "rembg" if _REMBG_SESSION is not None else "mediapipe",
        "lama": _LAMA is not None,
    }
    return plate_u8, meta


def composite_person_on_plate(
    frame: np.ndarray,
    plate: np.ndarray,
    *,
    refresh_left_mask: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """逐幀主路徑：erase_text_lock_original（字罩外＝原圖像素）。

    plate 僅作相容參數；左牆／字幕不再靠整板重畫。
    左題固定 mask：首幀 refresh_left_mask=True，其後沿用。
    """
    _ = plate  # 保留簽名相容
    out, _meta = erase_text_lock_original(frame, refresh_left_mask=refresh_left_mask)
    try:
        a = person_alpha(frame)
        a = np.clip(cv2.GaussianBlur(a, (0, 0), 0.9), 0.0, 1.0)
    except Exception:
        a = np.zeros(frame.shape[:2], np.float32)
    return out, (a * 255).astype(np.uint8)


def clean_video_cutout_rebuild(
    src_mp4: Path,
    out_mp4: Path,
    *,
    log_cb: LogCb | None = None,
    max_sec: float | None = None,
    plate_path: Path | None = None,
    sample_step: int = 10,
    max_samples: int = 24,
) -> dict:
    log = log_cb
    _log(log, "R20 釜底抽薪：動態摳圖＋背景高仿板（禁右半邊硬貼）")
    if plate_path and Path(plate_path).exists():
        plate = cv2.imread(str(plate_path))
        meta = {"samples": 0, "hole_px": 0, "matte": "cached", "lama": False}
        _log(log, f"快取背景板：{plate_path}")
    else:
        plate, meta = build_clean_background_plate(
            src_mp4,
            sample_step=sample_step,
            max_samples=max_samples,
            log_cb=log,
        )
        if plate_path:
            Path(plate_path).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(plate_path), plate)

    cap = cv2.VideoCapture(str(src_mp4))
    if not cap.isOpened():
        raise RuntimeError(f"無法開啟：{src_mp4}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            str(out_mp4),
        ],
        stdin=subprocess.PIPE,
    )
    assert ff.stdin is not None
    limit = int(max_sec * fps) if max_sec else None
    idx = 0
    _log(log, "R20：逐幀摳人合成…")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if limit is not None and idx >= limit:
                break
            composed, _ = composite_person_on_plate(
                frame, plate, refresh_left_mask=(idx == 0)
            )
            ff.stdin.write(composed.tobytes())
            idx += 1
            if idx % 25 == 0:
                _log(log, f"R20 進度 {idx} 幀…")
    finally:
        cap.release()
        try:
            ff.stdin.close()
        except Exception:
            pass
        ff.wait(timeout=180)
    if not out_mp4.exists() or idx == 0:
        raise RuntimeError("R20 失敗")
    _log(log, f"R20 完成：{out_mp4.name}（{idx} 幀）")
    return {"frames": idx, "out": str(out_mp4), **meta}


def cutout_mode_enabled() -> bool:
    v = os.environ.get("FT_CLEAN_MODE", "").strip().lower()
    return v in ("plate", "person", "r18", "r19", "r20", "cutout", "rebuild")
