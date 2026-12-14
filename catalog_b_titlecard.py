# -*- coding: utf-8 -*-
"""Catalog-B：左側靜態標題卡 mask-only 留卡擦字（Neon CONDITIONAL 三刀版）。"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def _tan_card_mask(bgr: np.ndarray) -> np.ndarray:
    """米黄卡底（不含深色 border 聯集，避免吞書架）。"""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    b = lab[:, :, 2]
    m = (
        (h >= 15)
        & (h <= 24)
        & (s >= 70)
        & (s <= 140)
        & (v >= 110)
        & (v <= 190)
        & (b >= 145)
        & (b <= 162)
    )
    return m.astype(np.uint8) * 255


def build_card_interior(frame: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
    """左 28% 米黄卡 → 最大外輪廓填孔 → 內縮避開金邊；回傳全圖 mask 與 bbox。"""
    H, W = frame.shape[:2]
    x_lim = int(0.28 * W)
    left = frame[:, :x_lim]
    tan = _tan_card_mask(left)
    tan = cv2.morphologyEx(tan, cv2.MORPH_CLOSE, np.ones((21, 15), np.uint8), 2)
    cnts, _ = cv2.findContours(tan, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return np.zeros((H, W), np.uint8), None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 0.04 * H * x_lim:
        return np.zeros((H, W), np.uint8), None
    interior_left = np.zeros_like(tan)
    cv2.drawContours(interior_left, [c], -1, 255, thickness=-1)
    # 向內侵蝕避開 3D 金邊／書架／桌緣
    er = max(10, int(round(12 * (W / 1280.0))))
    interior_left = cv2.erode(interior_left, np.ones((er, er), np.uint8), 1)
    if int(cv2.countNonZero(interior_left)) < 500:
        return np.zeros((H, W), np.uint8), None
    full = np.zeros((H, W), np.uint8)
    full[:, :x_lim] = interior_left
    ys, xs = np.where(full > 0)
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    return full, bbox


def detect_titlecard_roi(frame: np.ndarray) -> tuple[int, int, int, int] | None:
    _, bbox = build_card_interior(frame)
    return bbox


def is_catalog_b_titlecard_scene(active_frame: np.ndarray) -> tuple[bool, dict]:
    interior, bbox = build_card_interior(active_frame)
    if bbox is None or int(cv2.countNonZero(interior)) < 500:
        return False, {"is_cat_b": False, "reason": "no_card_interior"}
    x0, y0, x1, y1 = bbox
    hsv = cv2.cvtColor(active_frame, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(active_frame, cv2.COLOR_BGR2LAB)
    # 高純度字核（只為判定有字）
    yel = (
        (hsv[:, :, 0] >= 22)
        & (hsv[:, :, 0] <= 40)
        & (hsv[:, :, 1] >= 140)
        & (hsv[:, :, 2] >= 180)
        & (lab[:, :, 2] >= 168)
        & (interior > 0)
    )
    wht = (
        (hsv[:, :, 1] <= 55)
        & (hsv[:, :, 2] >= 185)
        & (lab[:, :, 2] <= 145)
        & (interior > 0)
    )
    ink = int(np.count_nonzero(yel | wht))
    area = int(cv2.countNonZero(interior))
    ratio = ink / max(1, area)
    ok = ratio >= 0.008 and (y1 - y0) >= int(0.25 * active_frame.shape[0])
    return ok, {
        "is_cat_b": bool(ok),
        "titlecard_roi": [int(x0), int(y0), int(x1), int(y1)],
        "ink_ratio": round(ratio, 4),
        "ink_px": ink,
        "interior_px": area,
    }


def build_titlecard_glyph_mask(
    frame: np.ndarray, interior: np.ndarray
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """字核＋相對乾淨米黄 Lab 偏離包描邊；全部限制在 card_interior。"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
    yel_core = (
        (hsv[:, :, 0] >= 22)
        & (hsv[:, :, 0] <= 40)
        & (hsv[:, :, 1] >= 140)
        & (hsv[:, :, 2] >= 180)
        & (lab[:, :, 2] >= 168)
        & (interior > 0)
    )
    wht_core = (
        (hsv[:, :, 1] <= 55)
        & (hsv[:, :, 2] >= 185)
        & (lab[:, :, 2] <= 145)
        & (interior > 0)
    )
    core = (yel_core | wht_core).astype(np.uint8) * 255
    if int(cv2.countNonZero(core)) == 0:
        return np.zeros(frame.shape[:2], np.uint8), (140.0, 132.0, 154.0)

    dil15 = cv2.dilate(core, np.ones((15, 15), np.uint8), 1)
    clean = (interior > 0) & (dil15 == 0)
    if np.count_nonzero(clean) < 50:
        clean = (interior > 0) & (cv2.dilate(core, np.ones((7, 7), np.uint8), 1) == 0)
    L0 = float(np.median(lab[:, :, 0][clean])) if np.any(clean) else 140.0
    a0 = float(np.median(lab[:, :, 1][clean])) if np.any(clean) else 132.0
    b0 = float(np.median(lab[:, :, 2][clean])) if np.any(clean) else 154.0

    near = cv2.dilate(core, np.ones((11, 11), np.uint8), 1) > 0
    dev = (
        (np.abs(lab[:, :, 0] - L0) > 24)
        | (np.abs(lab[:, :, 1] - a0) > 5)
        | (np.abs(lab[:, :, 2] - b0) > 7)
    )
    mask = ((core > 0) | (near & dev & (interior > 0))).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), 1)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), 1)
    mask = cv2.bitwise_and(mask, interior)

    # 去極小噪點
    nlab, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    clean_m = np.zeros_like(mask)
    min_a = max(10, int(0.00015 * max(1, int(cv2.countNonZero(interior)))))
    for i in range(1, nlab):
        if stats[i, cv2.CC_STAT_AREA] >= min_a:
            clean_m[labels == i] = 255
    return clean_m, (L0, a0, b0)


def _masked_autocorr_period(gray: np.ndarray, valid: np.ndarray, axis: int) -> int:
    """在 valid 區域估回紋週期；搜尋 15..90。"""
    g = gray.astype(np.float32)
    m = valid.astype(np.float32)
    best_p, best_c = 51 if axis == 1 else 67, -1.0
    for p in range(15, 91):
        if axis == 1:
            if g.shape[1] <= p:
                break
            a = g[:, :-p]
            b = g[:, p:]
            wa = m[:, :-p]
            wb = m[:, p:]
        else:
            if g.shape[0] <= p:
                break
            a = g[:-p, :]
            b = g[p:, :]
            wa = m[:-p, :]
            wb = m[p:, :]
        w = wa * wb
        if float(w.sum()) < 200:
            continue
        am = (a * w).sum() / (w.sum() + 1e-6)
        bm = (b * w).sum() / (w.sum() + 1e-6)
        av = a - am
        bv = b - bm
        num = float((av * bv * w).sum())
        den = float(np.sqrt(((av * av) * w).sum() * ((bv * bv) * w).sum()) + 1e-6)
        corr = num / den
        if corr > best_c:
            best_c, best_p = corr, p
    return int(best_p)


def _phase_clone_fill(
    frame: np.ndarray,
    mask: np.ndarray,
    interior: np.ndarray,
    lab_ref: tuple[float, float, float],
) -> np.ndarray:
    """2D 週期相位克隆；來源僅 clean_src。"""
    out = frame.copy()
    m = mask > 0
    if not np.any(m):
        return out
    dil5 = cv2.dilate(mask, np.ones((5, 5), np.uint8), 1)
    clean_src = (interior > 0) & (dil5 == 0)
    if np.count_nonzero(clean_src) < 80:
        clean_src = (interior > 0) & (mask == 0)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    Px = _masked_autocorr_period(gray, clean_src, axis=1)
    Py = _masked_autocorr_period(gray, clean_src, axis=0)

    # 相位 bin 中位數（B,G,R）
    bins: dict[tuple[int, int], list[np.ndarray]] = {}
    ys, xs = np.where(clean_src)
    for y, x in zip(ys.tolist(), xs.tolist()):
        key = (y % Py, x % Px)
        bins.setdefault(key, []).append(frame[y, x])
    bin_med: dict[tuple[int, int], np.ndarray] = {}
    for k, vals in bins.items():
        bin_med[k] = np.median(np.stack(vals, axis=0), axis=0).astype(np.uint8)

    # 預建 clean 座標加速最近同相位搜尋
    clean_by_phase: dict[tuple[int, int], np.ndarray] = {}
    if ys.size:
        for y, x in zip(ys, xs):
            key = (int(y) % Py, int(x) % Px)
            clean_by_phase.setdefault(key, []).append((int(y), int(x)))
        clean_by_phase = {k: np.array(v, dtype=np.int32) for k, v in clean_by_phase.items()}

    my, mx = np.where(m)
    for y, x in zip(my.tolist(), mx.tolist()):
        key = (y % Py, x % Px)
        if key in bin_med:
            out[y, x] = bin_med[key]
            continue
        pts = clean_by_phase.get(key)
        if pts is not None and len(pts):
            d = (pts[:, 0] - y) ** 2 + (pts[:, 1] - x) ** 2
            j = int(np.argmin(d))
            yy, xx = int(pts[j, 0]), int(pts[j, 1])
            out[y, x] = frame[yy, xx]
            continue
        # 退回 clean_src 局域中位
        y0, y1 = max(0, y - 7), min(frame.shape[0], y + 8)
        x0, x1 = max(0, x - 7), min(frame.shape[1], x + 8)
        patch = frame[y0:y1, x0:x1]
        pm = clean_src[y0:y1, x0:x1]
        if np.any(pm):
            out[y, x] = np.median(patch[pm], axis=0).astype(np.uint8)

    # Lab 偏差收尾守衛（不再對字邊 INPAINT_NS）
    L0, a0, b0 = lab_ref
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
    bad = m & (
        (np.abs(lab[:, :, 0] - L0) > 28)
        | (np.abs(lab[:, :, 1] - a0) > 6)
        | (np.abs(lab[:, :, 2] - b0) > 8)
        | (
            (hsv[:, :, 0] >= 22)
            & (hsv[:, :, 0] <= 40)
            & (hsv[:, :, 1] >= 140)
            & (hsv[:, :, 2] >= 180)
        )
        | ((hsv[:, :, 1] <= 55) & (hsv[:, :, 2] >= 195))
        | ((hsv[:, :, 2] <= 85) & (hsv[:, :, 1] <= 100))
    )
    by, bx = np.where(bad)
    for y, x in zip(by.tolist(), bx.tolist()):
        key = (y % Py, x % Px)
        if key in bin_med:
            out[y, x] = bin_med[key]
            continue
        y0, y1 = max(0, y - 7), min(frame.shape[0], y + 8)
        x0, x1 = max(0, x - 7), min(frame.shape[1], x + 8)
        patch = frame[y0:y1, x0:x1]
        pm = clean_src[y0:y1, x0:x1]
        if np.any(pm):
            out[y, x] = np.median(patch[pm], axis=0).astype(np.uint8)
        elif bin_med:
            # 任意相位中位
            out[y, x] = next(iter(bin_med.values()))

    # 邊界 2px 羽化（僅 mask 外緣）
    edge = (cv2.dilate(mask, np.ones((3, 3), np.uint8), 1) > 0) & (mask == 0) & (interior > 0)
    if np.any(edge):
        soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.0) / 255.0
        soft = np.clip(soft, 0, 1)[:, :, None]
        mix = out.astype(np.float32) * soft + frame.astype(np.float32) * (1.0 - soft)
        out = np.where(edge[:, :, None], mix, out).astype(np.uint8)
        # 羽化不得改非 mask：再鎖
        out[mask == 0] = frame[mask == 0]

    return out


def erase_catalog_b_titlecard(frame: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """只改卡內字＋描邊；其餘像素鎖死原圖。"""
    interior, bbox = build_card_interior(frame)
    if bbox is None:
        return frame.copy(), {
            "route": "catalog_b",
            "ok": False,
            "reason": "no_roi",
            "locked": True,
        }
    built = build_titlecard_glyph_mask(frame, interior)
    if isinstance(built, tuple):
        mask, lab_ref = built
    else:
        mask, lab_ref = built, (140.0, 132.0, 154.0)

    out = _phase_clone_fill(frame, mask, interior, lab_ref)
    keep = mask == 0
    out[keep] = frame[keep]

    x0, y0, x1, y1 = bbox
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
    yel_left = int(
        np.count_nonzero(
            (hsv[:, :, 0] >= 22)
            & (hsv[:, :, 0] <= 40)
            & (hsv[:, :, 1] >= 140)
            & (hsv[:, :, 2] >= 180)
            & (mask > 0)
        )
    )
    wht_left = int(
        np.count_nonzero(
            (hsv[:, :, 1] <= 55) & (hsv[:, :, 2] >= 195) & (mask > 0)
        )
    )
    mad_outside = float(
        np.mean(np.abs(out.astype(np.int16) - frame.astype(np.int16))[mask == 0])
    ) if np.any(mask == 0) else 0.0
    return out, {
        "route": "catalog_b",
        "ok": True,
        "rule": "CATALOG_B_TITLECARD_MASK_ONLY_V2",
        "titlecard_roi": [int(x0), int(y0), int(x1), int(y1)],
        "mask_px": int(cv2.countNonZero(mask)),
        "interior_px": int(cv2.countNonZero(interior)),
        "yel_residual_in_mask": yel_left,
        "wht_residual_in_mask": wht_left,
        "mad_outside": mad_outside,
        "locked": True,
    }
