# -*- coding: utf-8 -*-
"""Catalog-B 長片：靜態乾淨卡面快取 + 固定 glyph mask（不動 Catalog-A）。"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np

from active_roi_gate import classify_scene, detect_active_roi
from catalog_a_longform import apply_bg_cache_safe, pick_ref_frames
from catalog_b_titlecard import erase_catalog_b_titlecard
from cutout_bg_rebuild import erase_text_lock_original

LogCb = Callable[[str], None]


def _log(cb: LogCb | None, msg: str) -> None:
    if cb:
        cb(msg)


def _read_frame(cap: cv2.VideoCapture, idx: int) -> np.ndarray | None:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
    ok, fr = cap.read()
    return fr if ok else None


def build_bg_clean_and_mask_b(
    src_mp4: Path | str,
    *,
    ref_frames: Iterable[int] | None = None,
    log_cb: LogCb | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    src_mp4 = Path(src_mp4)
    cap = cv2.VideoCapture(str(src_mp4))
    if not cap.isOpened():
        raise RuntimeError(f"無法開啟：{src_mp4}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    refs = list(ref_frames) if ref_frames is not None else pick_ref_frames(n, fps)
    cleaned: list[np.ndarray] = []
    originals: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    metas: list[dict] = []
    for fi in refs:
        fr = _read_frame(cap, fi)
        if fr is None:
            continue
        er, meta = erase_text_lock_original(fr, refresh_left_mask=True)
        if meta.get("route") != "catalog_b":
            _log(log_cb, f"ref f{fi}: skip route={meta.get('route')}")
            continue
        cleaned.append(er)
        originals.append(fr.copy())
        d = np.max(np.abs(er.astype(np.int16) - fr.astype(np.int16)), axis=2)
        m = (d >= 6).astype(np.uint8) * 255
        # 限制在標題卡 ROI 內
        roi = meta.get("titlecard_roi")
        rx0, ry0, rx1, ry1 = [int(v) for v in (meta.get("roi") or (0, 0, fr.shape[1], fr.shape[0]))]
        if roi:
            x0, y0, x1, y1 = [int(v) for v in roi]
            # titlecard_roi 相對 active
            ax0, ay0 = rx0 + x0, ry0 + y0
            ax1, ay1 = rx0 + x1, ry0 + y1
        else:
            ax0, ay0, ax1, ay1 = rx0, ry0, rx0 + int(0.28 * (rx1 - rx0)), ry1
        band = np.zeros_like(m)
        band[ay0:ay1, ax0:ax1] = 255
        m = cv2.bitwise_and(m, band)
        masks.append(m)
        metas.append({"frame": int(fi), **{k: meta.get(k) for k in (
            "route", "mask_px", "yel_residual_in_mask", "wht_residual_in_mask", "mad_outside"
        )}})
        _log(log_cb, f"ref f{fi}: mask={int(np.count_nonzero(m))} yel={meta.get('yel_residual_in_mask')}")
    cap.release()
    if not cleaned:
        raise RuntimeError("無可用 Catalog-B 參考幀")

    bg = np.median(np.stack(cleaned, axis=0).astype(np.float32), axis=0).astype(np.uint8)
    ref_orig = np.median(np.stack(originals, axis=0).astype(np.float32), axis=0).astype(np.uint8)
    mask_u = np.zeros(bg.shape[:2], dtype=np.uint8)
    for m in masks:
        mask_u = np.maximum(mask_u, m)
    s = bg.shape[1] / 1280.0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(round(3 * s))),) * 2)
    mask_u = cv2.morphologyEx(mask_u, cv2.MORPH_CLOSE, k)
    info = {
        "rule": "CATALOG_B_LONGFORM_BG_CACHE",
        "nframes": n,
        "fps": fps,
        "refs": refs,
        "ref_metas": metas,
        "mask_px": int(np.count_nonzero(mask_u)),
    }
    return bg, mask_u, ref_orig, info


def apply_bg_cache_b(
    frame: np.ndarray,
    bg_clean: np.ndarray,
    mask: np.ndarray,
    *,
    ref_orig: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    x0, y0, x1, y1 = detect_active_roi(frame)
    act = frame[y0:y1, x0:x1]
    route, gate = classify_scene(act)
    if route != "catalog_b":
        return frame.copy(), {"mode": f"passthrough_{route}", "route": route, **gate}
    s = frame.shape[1] / 1280.0
    ref = ref_orig if ref_orig is not None else bg_clean
    out, st = apply_bg_cache_safe(frame, ref, bg_clean, mask, s)
    from subtitle_robe_rule import apply_after_title_erase

    out2, meta_sr = apply_after_title_erase(out.astype(np.uint8), original=frame)
    st = {"route": "catalog_b", **gate, **st, **meta_sr}
    return out2, st
