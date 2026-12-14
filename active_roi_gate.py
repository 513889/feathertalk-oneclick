# -*- coding: utf-8 -*-
"""外層包裝：Active ROI 去黑邊 + 場景路由（不改動 fix243 核心）。"""
from __future__ import annotations

from typing import Callable

import cv2
import numpy as np


def detect_active_roi(
    frame: np.ndarray, thr: float = 12.0, min_ratio: float = 0.60
) -> tuple[int, int, int, int]:
    """自動剝除上下/左右純黑邊（letterbox/pillarbox），回傳 (x0, y0, x1, y1)。"""
    H, W = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    row_ok = np.percentile(gray, 95, axis=1) > thr
    col_ok = np.percentile(gray, 95, axis=0) > thr
    ys, xs = np.where(row_ok)[0], np.where(col_ok)[0]
    if ys.size == 0 or xs.size == 0:
        return 0, 0, W, H
    y0, y1 = int(ys[0]), int(ys[-1]) + 1
    x0, x1 = int(xs[0]), int(xs[-1]) + 1
    if (y1 - y0) < H * min_ratio or (x1 - x0) < W * min_ratio:
        return 0, 0, W, H
    pad_y = 2 if (y0 > 2 or y1 < H - 2) else 0
    pad_x = 2 if (x0 > 2 or x1 < W - 2) else 0
    return x0 + pad_x, y0 + pad_y, x1 - pad_x, y1 - pad_y


def is_catalog_a_slat_scene(active_frame: np.ndarray) -> tuple[bool, dict]:
    """判斷有效畫面是否為 Catalog-A（左斜頂＋垂直木條牆）。"""
    H, W = active_frame.shape[:2]
    tw = 640
    th = max(64, int(round(H * (tw / float(W)))))
    small = cv2.resize(active_frame, (tw, th), interpolation=cv2.INTER_AREA)

    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_L, lab_b = lab[:, :, 0], lab[:, :, 2]

    yel = (
        (hsv[:, :, 0] >= 12)
        & (hsv[:, :, 0] <= 45)
        & (hsv[:, :, 1] >= 75)
        & (hsv[:, :, 2] >= 110)
        & (lab_b >= 145)
    )
    wht = (hsv[:, :, 1] <= 60) & (hsv[:, :, 2] >= 165)
    pre_t = cv2.dilate((yel | wht).astype(np.uint8), np.ones((7, 7), np.uint8), 1) > 0

    y1, y2 = int(0.36 * th), int(0.72 * th)
    x1, x2 = int(0.015 * tw), int(0.165 * tw)
    gx = np.abs(cv2.Sobel(lab_L, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(lab_L, cv2.CV_32F, 0, 1, ksize=3))

    cln = ~pre_t[y1:y2, x1:x2]
    if np.count_nonzero(cln) < 80:
        return False, {"reason": "too_few_clean_px", "is_cat_a": False}

    gx_m = float(np.median(gx[y1:y2, x1:x2][cln]))
    gy_m = float(np.median(gy[y1:y2, x1:x2][cln]))
    aniso = gx_m / max(gy_m, 0.5)
    wall_L_med = float(np.median(lab_L[y1:y2, x1:x2][cln]))

    cy1, cy2 = int(0.06 * th), int(0.24 * th)
    cx1, cx2 = int(0.04 * tw), int(0.18 * tw)
    ceil_cln = ~pre_t[cy1:cy2, cx1:cx2]
    ceil_L_p75 = (
        float(np.percentile(lab_L[cy1:cy2, cx1:cx2][ceil_cln], 75))
        if np.count_nonzero(ceil_cln) >= 30
        else wall_L_med
    )
    ceil_contrast = ceil_L_p75 - wall_L_med

    is_cat_a = (
        (aniso >= 2.2)
        and (gx_m >= 3.5)
        and (wall_L_med <= 95.0)
        and (ceil_contrast >= 25.0)
    )
    info = {
        "is_cat_a": bool(is_cat_a),
        "aniso": round(aniso, 3),
        "gx_med": round(gx_m, 3),
        "gy_med": round(gy_m, 3),
        "wall_L_med": round(wall_L_med, 1),
        "ceil_contrast": round(ceil_contrast, 1),
    }
    return is_cat_a, info


def classify_scene(active_frame: np.ndarray) -> tuple[str, dict]:
    """場景路由器：catalog_a | catalog_b | unknown（不改 Catalog-A 判定本身）。"""
    is_cat_a, a_info = is_catalog_a_slat_scene(active_frame)
    if is_cat_a:
        return "catalog_a", a_info
    from catalog_b_titlecard import is_catalog_b_titlecard_scene

    is_cat_b, b_info = is_catalog_b_titlecard_scene(active_frame)
    if is_cat_b:
        return "catalog_b", {**a_info, **b_info}
    return "unknown", {**a_info, **b_info, "is_cat_a": False, "is_cat_b": False}


# Route C 可插拔兜底（人像輪廓／cutout）；未掛或失敗 → 鎖原圖
_ROUTE_C_CB: Callable[[np.ndarray], tuple[np.ndarray, dict]] | None = None


def set_route_c_callback(
    cb: Callable[[np.ndarray], tuple[np.ndarray, dict]] | None,
) -> None:
    global _ROUTE_C_CB
    _ROUTE_C_CB = cb


def run_with_roi_and_gate(
    frame: np.ndarray,
    run_fix243_fn: Callable[[np.ndarray], tuple[np.ndarray, dict]],
) -> tuple[np.ndarray, dict]:
    """去黑邊 → 場景路由 → A=fix243／B=標題卡／unknown→Route C 或鎖原圖。"""
    x0, y0, x1, y1 = detect_active_roi(frame)
    act = frame[y0:y1, x0:x1]
    route, gate_info = classify_scene(act)

    if route == "catalog_b":
        from catalog_b_titlecard import erase_catalog_b_titlecard

        act_out, meta = erase_catalog_b_titlecard(act)
        out = frame.copy()
        out[y0:y1, x0:x1] = act_out
        meta = dict(meta)
        meta.update({"route": "catalog_b", "roi": (x0, y0, x1, y1), **gate_info})
        return out, meta

    if route != "catalog_a":
        if _ROUTE_C_CB is not None:
            try:
                out_c, meta_c = _ROUTE_C_CB(frame)
                meta_c = dict(meta_c or {})
                meta_c.update(
                    {
                        "route": "route_c_cutout",
                        "roi": (x0, y0, x1, y1),
                        **gate_info,
                    }
                )
                return out_c, meta_c
            except Exception as e:  # noqa: BLE001
                return frame.copy(), {
                    "route": "unknown",
                    "roi": (x0, y0, x1, y1),
                    "locked": True,
                    "rule": "route_c_failed_lock_original",
                    "route_c_error": str(e)[:200],
                    "ghost_ok": False,
                    "left_yel": None,
                    "ceil_health": {"ceil_trim_frozen": True, "skipped": True},
                    "geo": {},
                    **gate_info,
                }
        return frame.copy(), {
            "route": "unknown",
            "roi": (x0, y0, x1, y1),
            "locked": True,
            "rule": "gate_skip_unknown_need_route_c",
            "ghost_ok": False,
            "left_yel": None,
            "ceil_health": {"ceil_trim_frozen": True, "skipped": True},
            "geo": {},
            **gate_info,
        }

    act_out, meta = run_fix243_fn(act)
    out = frame.copy()
    out[y0:y1, x0:x1] = act_out
    meta = dict(meta)
    meta.update({"route": "catalog_a", "roi": (x0, y0, x1, y1), **gate_info})
    return out, meta
