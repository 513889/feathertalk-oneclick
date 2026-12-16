# -*- coding: utf-8 -*-
"""Catalog-A 長片：靜態無字底圖快取 + 切鏡／動態遮擋保護（不動 V5 核心）。"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np

from active_roi_gate import detect_active_roi, is_catalog_a_slat_scene
from cutout_bg_rebuild import erase_text_lock_original

LogCb = Callable[[str], None]


def _log(cb: LogCb | None, msg: str) -> None:
    if cb:
        cb(msg)


def _read_frame(cap: cv2.VideoCapture, idx: int) -> np.ndarray | None:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
    ok, fr = cap.read()
    return fr if ok else None


def pick_ref_frames(nframes: int, fps: float) -> list[int]:
    """固定機位取 1～3 張靜態參考幀（避開片頭／片尾）。"""
    if nframes <= 1:
        return [0]
    lo = max(0, int(round(0.08 * nframes)))
    hi = min(nframes - 1, int(round(0.85 * nframes)))
    if hi <= lo:
        return [min(nframes - 1, max(0, nframes // 2))]
    mid = (lo + hi) // 2
    span = max(1, int(round(max(fps, 1.0) * 8.0)))
    a = max(lo, mid - span)
    b = min(hi, mid + span)
    refs = sorted({a, mid, b})
    return refs[:3]


def build_bg_clean_and_mask(
    src_mp4: Path | str,
    *,
    ref_frames: Iterable[int] | None = None,
    log_cb: LogCb | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """對參考幀跑封版 CATALOG_A_FREEZE_V5，合成靜態無字底圖、字罩與有字參考原幀。"""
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
        if meta.get("route") != "catalog_a":
            _log(log_cb, f"ref f{fi}: skip route={meta.get('route')}")
            continue
        cleaned.append(er)
        originals.append(fr.copy())
        # 用差分估計穩定字罩（原↔修），再取聯集
        d = np.max(np.abs(er.astype(np.int16) - fr.astype(np.int16)), axis=2)
        m = (d >= 8).astype(np.uint8) * 255
        # 只保留 Active ROI 左側帶，避免右半誤入
        roi = meta.get("roi") or (0, 0, fr.shape[1], fr.shape[0])
        x0, y0, x1, y1 = [int(v) for v in roi]
        aw = max(1, x1 - x0)
        left_lim = x0 + int(0.28 * aw)
        m[:, left_lim:] = 0
        m[:y0, :] = 0
        m[y1:, :] = 0
        masks.append(m)
        metas.append({"frame": int(fi), **{k: meta.get(k) for k in (
            "route", "ghost_ok", "seam_jump", "contrast_ratio", "hf_x_ratio", "left_yel", "W"
        )}})
        _log(log_cb, f"ref f{fi}: ghost={meta.get('ghost_ok')} seam={meta.get('seam_jump')}")
    cap.release()
    if not cleaned:
        raise RuntimeError("無可用 Catalog-A 參考幀")

    stack = np.stack(cleaned, axis=0).astype(np.float32)
    bg = np.median(stack, axis=0).astype(np.uint8)
    # 多參考幀中位有字原圖，壓單幀壓縮雜訊
    ref_orig = np.median(np.stack(originals, axis=0).astype(np.float32), axis=0).astype(
        np.uint8
    )
    mask_u = np.zeros(bg.shape[:2], dtype=np.uint8)
    for m in masks:
        mask_u = np.maximum(mask_u, m)
    # 輕微閉運算，填字間縫
    s = bg.shape[1] / 1280.0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(round(5 * s))),) * 2)
    mask_u = cv2.morphologyEx(mask_u, cv2.MORPH_CLOSE, k)
    info = {
        "rule": "CATALOG_A_LONGFORM_BG_CACHE",
        "bundle": "ACTIVE_ROI_AND_GATE + fix243_frozen + WALL_P2_PHASELOCK_V5",
        "nframes": n,
        "fps": fps,
        "refs": refs,
        "ref_metas": metas,
        "mask_px": int(np.count_nonzero(mask_u)),
        "ref_orig_frame": int(metas[0]["frame"]) if metas else None,
    }
    return bg, mask_u, ref_orig, info


def apply_bg_cache_safe(
    frame: np.ndarray,
    ref_orig: np.ndarray,
    bg_clean: np.ndarray,
    mask: np.ndarray,
    s: float,
) -> tuple[np.ndarray, dict]:
    """長片底圖快取套用：防壓縮抖動漏字，同時保留切鏡與真實手部遮擋保護。"""
    H, W = frame.shape[:2]
    m_bool = mask > 0
    if not np.any(m_bool):
        return frame.copy(), {"mode": "empty_mask", "mask_px": 0, "used_px": 0}

    ys, xs = np.where(m_bool)
    pad = max(16, int(round(32 * s)))
    y0, y1 = max(0, int(ys.min()) - pad), min(H, int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(W, int(xs.max()) + pad + 1)

    # 黑場／近黑直通，避免亮底圖硬貼出發光色塊
    roi_mean = float(np.mean(frame[y0:y1, x0:x1]))
    if roi_mean < 12.0:
        return frame.copy(), {
            "mode": "passthrough_black",
            "mask_px": int(np.count_nonzero(m_bool)),
            "used_px": 0,
        }

    m_roi = m_bool[y0:y1, x0:x1]
    k_b = max(3, int(round(5 * s)) | 1)
    f_b = cv2.GaussianBlur(frame[y0:y1, x0:x1], (k_b, k_b), 0).astype(np.int16)
    r_b = cv2.GaussianBlur(ref_orig[y0:y1, x0:x1], (k_b, k_b), 0).astype(np.int16)
    diff = np.max(np.abs(f_b - r_b), axis=2)

    # 1) 切鏡／移機：只看 mask 外圍乾淨背景環
    k_out = max(5, int(round(9 * s)) | 1)
    out_ring = ~(cv2.dilate(m_roi.astype(np.uint8), np.ones((k_out, k_out), np.uint8)) > 0)
    if np.count_nonzero(out_ring) >= 80 and float(np.mean(diff[out_ring] > 18)) > 0.25:
        return frame.copy(), {
            "mode": "passthrough_cut",
            "mask_px": int(np.count_nonzero(m_bool)),
            "used_px": 0,
        }

    # 2) 真實前景入侵：開運算去零星壓縮點；大面積或連通至 mask 外才避讓
    k_op = max(3, int(round(5 * s)) | 1)
    m_raw = (diff > 22).astype(np.uint8)
    m_clean = cv2.morphologyEx(m_raw, cv2.MORPH_OPEN, np.ones((k_op, k_op), np.uint8))
    n_cc, lbl, stats, _ = cv2.connectedComponentsWithStats(m_clean, connectivity=8)

    k_ext = max(3, int(round(5 * s)) | 1)
    outside_m = ~(cv2.dilate(m_roi.astype(np.uint8), np.ones((k_ext, k_ext), np.uint8)) > 0)
    min_area_touch = max(180, int(round(320 * s * s)))
    min_area_huge = max(1200, int(round(2000 * s * s)))

    real_motion = np.zeros_like(m_roi, dtype=np.uint8)
    for i in range(1, n_cc):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area_touch:
            continue
        comp = lbl == i
        if area >= min_area_huge or np.any(comp & outside_m):
            real_motion[comp] = 1

    if np.any(real_motion):
        real_motion = cv2.dilate(real_motion, np.ones((k_op, k_op), np.uint8))

    use_roi = m_roi & (real_motion == 0)
    out = frame.copy()
    out_roi = out[y0:y1, x0:x1]
    bg_roi = bg_clean[y0:y1, x0:x1].astype(np.float32)
    fr_roi = frame[y0:y1, x0:x1].astype(np.float32)

    # 局部曝光對齊：外環 frame-ref 中位差，截斷後加到 bg
    if np.count_nonzero(out_ring) >= 80:
        delta = np.median(
            (fr_roi - ref_orig[y0:y1, x0:x1].astype(np.float32))[out_ring], axis=0
        )
        delta = np.clip(delta, -15.0, 15.0)
        bg_roi = np.clip(bg_roi + delta[None, None, :], 0, 255)

    # use_roi 內一律 100% 貼 bg（杜絕字緣描邊回滲）；僅向外擴張 2~3px 柔邊
    use_u8 = use_roi.astype(np.uint8) * 255
    if np.any(use_u8):
        k_fe = max(3, int(round(3 * s)) | 1)
        ext = cv2.dilate(use_u8, np.ones((k_fe, k_fe), np.uint8), 1)
        if np.any(real_motion):
            ext[real_motion > 0] = 0
        alpha = cv2.GaussianBlur(ext.astype(np.float32) / 255.0, (k_fe, k_fe), 0)
        alpha = np.where(use_roi, 1.0, np.clip(alpha, 0.0, 1.0))
        if np.any(real_motion):
            alpha[real_motion > 0] = 0.0
        alpha = alpha[:, :, None]
        blended = bg_roi * alpha + fr_roi * (1.0 - alpha)
        out_roi[:] = np.clip(blended, 0, 255).astype(np.uint8)

    return out, {
        "mode": "bg_cache",
        "mask_px": int(np.count_nonzero(m_bool)),
        "used_px": int(np.count_nonzero(use_roi)),
    }


def apply_bg_cache(
    frame: np.ndarray,
    bg_clean: np.ndarray,
    mask: np.ndarray,
    *,
    ref_orig: np.ndarray | None = None,
    prev_frame: np.ndarray | None = None,
    force_passthrough: bool = False,
) -> tuple[np.ndarray, dict]:
    """單幀：非 Catalog-A → 原片；否則走防壓縮抖動的安全貼圖。"""
    _ = prev_frame  # 舊介面相容；切鏡改由 mask 外環 vs ref_orig 判定
    if force_passthrough:
        return frame.copy(), {"mode": "passthrough_force"}

    x0, y0, x1, y1 = detect_active_roi(frame)
    act = frame[y0:y1, x0:x1]
    is_cat, gate = is_catalog_a_slat_scene(act)
    if not is_cat:
        return frame.copy(), {"mode": "passthrough_non_catalog_a", **gate}

    s = frame.shape[1] / 1280.0
    ref = ref_orig if ref_orig is not None else bg_clean
    out, st = apply_bg_cache_safe(frame, ref, bg_clean, mask, s)
    # 字幕逐幀變：標題快取後再跑通用字幕／袍外掛（永久字幕走 column_material）
    from subtitle_robe_rule import apply_after_title_erase

    out2, meta_sr = apply_after_title_erase(out.astype(np.uint8), original=frame)
    st = {**gate, **st, **meta_sr}
    return out2, st


def prime_subtitle_robe_ref(src_mp4: Path | str) -> dict:
    """長片量產前：建字幕底帶參照；僅無字幀充足時 trust=True。"""
    from subtitle_robe_rule import build_clean_band_from_video, set_clean_band_ref

    ref, info = build_clean_band_from_video(src_mp4, max_samples=24, step=10)
    valid = info.pop("valid_mask", None)
    set_clean_band_ref(ref, trust=bool(info.get("trust")), valid=valid)
    return info


def render_longform_preview(
    src_mp4: Path | str,
    out_mp4: Path | str,
    *,
    max_frames: int = 90,
    start_frame: int = 0,
    ref_frames: Iterable[int] | None = None,
    bg_clean: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    ref_orig: np.ndarray | None = None,
    log_cb: LogCb | None = None,
) -> dict:
    """短預覽：先建底圖，再對連續幀套快取（驗證提速路徑）。"""
    src_mp4, out_mp4 = Path(src_mp4), Path(out_mp4)
    if bg_clean is None or mask is None or ref_orig is None:
        bg, mask, ref_orig, info = build_bg_clean_and_mask(
            src_mp4, ref_frames=ref_frames, log_cb=log_cb
        )
    else:
        bg = bg_clean
        info = {
            "rule": "CATALOG_A_LONGFORM_BG_CACHE",
            "refs": list(ref_frames) if ref_frames is not None else [],
            "mask_px": int(np.count_nonzero(mask)),
            "reused_bg": True,
        }
    cap = cv2.VideoCapture(str(src_mp4))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or bg.shape[1])
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or bg.shape[0])
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_frame))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    wr = cv2.VideoWriter(str(out_mp4), fourcc, fps, (w, h))
    prev = None
    n_ok = n_pass = 0
    for i in range(max_frames):
        ok, fr = cap.read()
        if not ok:
            break
        er, st = apply_bg_cache(fr, bg, mask, ref_orig=ref_orig, prev_frame=prev)
        wr.write(er)
        n_ok += 1
        if st.get("mode") != "bg_cache":
            n_pass += 1
        prev = fr
        if (i + 1) % 30 == 0:
            _log(log_cb, f"preview {i+1}/{max_frames} mode={st.get('mode')}")
    cap.release()
    wr.release()
    info.update({"preview_frames": n_ok, "passthrough_frames": n_pass, "out": str(out_mp4)})
    return info
