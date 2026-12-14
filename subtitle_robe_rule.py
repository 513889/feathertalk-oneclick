# -*- coding: utf-8 -*-
"""通用底字幕抹除＋袍重建 V2（Neon QC pass_all stamp=20261208_232411；不改 Catalog-A V5）。

優先：同片無字幕幀建底帶乾淨袍底參照，mask 內直接貼回。
備援：隔離 letterbox 黑邊＋逐列由上方袍紋下延（禁跨材質全域中位）。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Neon QC pass_all stamp=20261208_232411；改刀前先清此標記
SEALED_SUBTITLE_ROBE_V2 = True

# 可選：外掛注入的乾淨底帶參照（與 frame 同尺寸 BGR）
_CLEAN_BAND_REF: np.ndarray | None = None
_CLEAN_BAND_VALID: np.ndarray | None = None  # bool 同尺寸：逐像素時間樣本足夠
_CLEAN_BAND_TRUST: bool = False  # True=有可用逐像素／整幀乾淨參照


def set_clean_band_ref(
    ref: np.ndarray | None,
    *,
    trust: bool | None = None,
    valid: np.ndarray | None = None,
) -> None:
    global _CLEAN_BAND_REF, _CLEAN_BAND_TRUST, _CLEAN_BAND_VALID
    _CLEAN_BAND_REF = None if ref is None else ref.copy()
    _CLEAN_BAND_VALID = None if valid is None else valid.astype(bool).copy()
    if trust is None:
        _CLEAN_BAND_TRUST = ref is not None and (
            _CLEAN_BAND_VALID is None or bool(np.any(_CLEAN_BAND_VALID))
        )
    else:
        _CLEAN_BAND_TRUST = bool(trust) and ref is not None


def build_subtitle_glyph_mask(bgr: np.ndarray) -> np.ndarray:
    """貼筆畫緊罩：白核＋細描邊；禁膨脹成矩形橫帶。"""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    black_h = _letterbox_h(gray)
    y1 = h - black_h if black_h > 0 else h
    y0 = int(h * 0.855)
    if y1 - y0 < 12:
        y0 = max(0, y1 - 40)
    bottom = np.zeros((h, w), np.uint8)
    bottom[y0:y1, int(w * 0.14) : int(w * 0.86)] = 255

    white = cv2.inRange(hsv, (0, 0, 175), (180, 80, 255))
    edges = cv2.dilate(cv2.Canny(gray, 50, 150), np.ones((3, 3), np.uint8), 1)
    bright = cv2.inRange(gray, 185, 255)
    core = cv2.bitwise_and(cv2.bitwise_or(white, cv2.bitwise_and(bright, edges)), bottom)
    pale = (
        (hsv[:, :, 1] <= 90)
        & (hsv[:, :, 2] >= 120)
        & (hsv[:, :, 2] <= 230)
        & (bottom > 0)
    ).astype(np.uint8) * 255
    pale = cv2.bitwise_and(pale, cv2.dilate(core, np.ones((5, 7), np.uint8), 1))
    core2 = cv2.bitwise_or(core, pale)
    ring = cv2.subtract(cv2.dilate(core2, np.ones((3, 3), np.uint8), 2), core2)
    ring = cv2.bitwise_and(ring, bottom)
    # 描邊外擴隨解析度：720p≈3px、1080p≈5px；刀2 略吃黑描邊
    stroke_r = 5 if h >= 1000 else 3
    near_stroke = cv2.dilate(core2, np.ones((stroke_r, stroke_r), np.uint8), 1) > 0
    dark_edge = (gray < 55) & near_stroke & (bottom > 0)
    gray_aa = (
        (gray >= 90) & (gray <= 200) & (hsv[:, :, 1] <= 50) & (bottom > 0)
    ).astype(np.uint8) * 255
    aa = cv2.bitwise_and(gray_aa, cv2.dilate(core2, np.ones((3, 3), np.uint8), 1))
    m = cv2.bitwise_or(core2, ring)
    m[dark_edge] = 255
    m = cv2.bitwise_or(m, aa)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, 2)
    m = cv2.dilate(m, k, 1)
    m = cv2.dilate(m, np.ones((3, 3), np.uint8), 1)
    ys, xs = np.where(core2 > 0)
    if ys.size:
        y_bot = h - black_h if black_h > 0 else y1
        yy_ext = min(y_bot, int(ys.max()) + 6)
        xx0 = max(int(w * 0.14), int(xs.min()) - 2)
        xx1 = min(int(w * 0.86), int(xs.max()) + 2)
        if yy_ext > int(ys.max()) and xx1 > xx0:
            sub = m[int(ys.max()) : yy_ext, xx0:xx1]
            col_has = (core2[int(ys.min()) : int(ys.max()) + 1, xx0:xx1] > 0).any(axis=0)
            for i, okc in enumerate(col_has.tolist()):
                if okc:
                    sub[:, i] = 255
            m[int(ys.max()) : yy_ext, xx0:xx1] = sub
    m[: int(h * 0.62), :] = 0
    m[:, : int(w * 0.14)] = 0
    m[:, int(w * 0.86) :] = 0
    if black_h > 0:
        m[h - black_h :, :] = 0
    return m

def _letterbox_h(gray: np.ndarray) -> int:
    """自底向上找純黑 letterbox；只用左右無字幕邊欄，避免白字撐高列均值。"""
    h, w = gray.shape[:2]
    x0, x1 = int(w * 0.14), int(w * 0.86)
    sides = np.concatenate([gray[:, : max(1, x0)], gray[:, min(w - 1, x1) :]], axis=1)
    row_mean = sides.mean(axis=1)
    y_active = h - 1
    for y in range(h - 1, int(h * 0.85), -1):
        if row_mean[y] >= 8.0:
            y_active = y
            break
        y_active = y - 1
    n = h - 1 - y_active
    return max(0, int(n))


def _column_above_floor(
    gray: np.ndarray,
    ya0: int,
    ya1: int,
    x0: int,
    x1: int,
    *,
    smooth: int = 29,
) -> np.ndarray:
    """逐欄上緣中位（寬 ~29px 平滑）。回傳 shape (w,)；無效欄為 nan。"""
    h, w = gray.shape[:2]
    col = np.full(w, np.nan, np.float32)
    if ya1 <= ya0 or x1 <= x0:
        return col
    x0 = max(0, x0)
    x1 = min(w, x1)
    strip = gray[ya0:ya1, x0:x1].astype(np.float32)
    if strip.size == 0:
        return col
    col[x0:x1] = np.median(strip, axis=0)
    k = int(smooth) | 1
    pad = k // 2
    seg = col[x0:x1].copy()
    finite = np.isfinite(seg)
    if np.count_nonzero(finite) < 8:
        return col
    if not np.all(finite):
        # 前向／後向填 nan
        idx = np.where(finite, np.arange(seg.size), 0)
        np.maximum.accumulate(idx, out=idx)
        filled = seg[idx]
        idx_b = np.where(finite, np.arange(seg.size), seg.size - 1)
        idx_b = np.minimum.accumulate(idx_b[::-1])[::-1]
        filled_b = seg[idx_b]
        seg = np.where(finite, seg, 0.5 * (filled + filled_b))
    tmp = np.pad(seg.astype(np.float32), (pad, pad), mode="edge")
    ker = np.ones(k, np.float32) / float(k)
    col[x0:x1] = np.convolve(tmp, ker, mode="valid")
    return col


def _column_extend_fill(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """殘洞小半徑 2D inpaint（禁 1D 垂直柱／跨材質左右插值）。"""
    out = bgr.copy()
    m = mask > 0
    if not np.any(m):
        return out
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lb = _letterbox_h(gray)
    h = gray.shape[0]
    y_active = h - lb if lb > 0 else h
    work = bgr.copy()
    sm = (m.astype(np.uint8) * 255)
    if lb > 0 and h > lb + 1:
        # 刀：letterbox 取同欄最近 ~m 乾淨列；禁 gray>=28 硬濾（暗袖／暗椅會填黑成條碼齒）
        sm[y_active:] = 0
        y0p = max(0, y_active - 48)
        for x in range(work.shape[1]):
            clean = ~m[y0p:y_active, x]
            if np.count_nonzero(clean) >= 2:
                pix = np.median(work[y0p:y_active, x][clean], axis=0).astype(np.uint8)
            else:
                up = np.where(~m[:y_active, x])[0]
                if up.size:
                    pix = work[int(up[-1]), x]
                else:
                    pix = np.zeros(3, np.uint8)
            work[y_active:, x] = pix
    telea = cv2.inpaint(work, sm, 3, cv2.INPAINT_TELEA)
    ns = cv2.inpaint(work, sm, 3, cv2.INPAINT_NS)
    # 同材質偏好：與洞口環帶色差較小者
    dil = cv2.dilate(sm, np.ones((7, 7), np.uint8), 1)
    ring = (dil > 0) & (~m)
    out_u8 = ns.copy()
    if np.count_nonzero(ring) >= 20:
        med = np.median(bgr.astype(np.float32)[ring], axis=0)
        d_ns = np.linalg.norm(ns.astype(np.float32) - med, axis=2)
        d_te = np.linalg.norm(telea.astype(np.float32) - med, axis=2)
        prefer_te = m & (d_te < d_ns - 2.0)
        out_u8[prefer_te] = telea[prefer_te]
    else:
        out_u8[m] = telea[m]
    # 輕水平混合壓殘柱
    blur_h = cv2.blur(out_u8, (5, 1))
    out_u8[m] = (
        0.75 * out_u8[m].astype(np.float32) + 0.25 * blur_h[m].astype(np.float32)
    ).astype(np.uint8)
    if lb > 0:
        out_u8[y_active:] = 0
    return out_u8

def _subtitle_band_roi(bgr: np.ndarray) -> tuple[int, int, int, int]:
    """回傳底字幕帶 (y0,y1,x0,x1)，已排除 letterbox。"""
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lb = _letterbox_h(gray)
    y1 = h - lb if lb > 0 else h
    y0 = int(h * 0.845)
    if y1 - y0 < 12:
        y0 = max(0, y1 - 40)
    x0, x1 = int(w * 0.14), int(w * 0.86)
    return y0, y1, x0, x1


def _apply_clean_ref(bgr: np.ndarray, mask: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """罩內 alpha=1 貼 clean_ref；羽化只在罩外 2–3px；禁 gray_r<40 誤殺暗袍。"""
    out = bgr.copy()
    if ref.shape != bgr.shape:
        ref = cv2.resize(ref, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
    hard = cv2.dilate(mask, np.ones((3, 3), np.uint8), 1)
    if int(cv2.countNonZero(hard)) == 0:
        return out
    hsv_r = cv2.cvtColor(ref, cv2.COLOR_BGR2HSV)
    # 僅跳過殘白字核，勿因暗袍／藍袖／木桌跳過
    dirty = (hsv_r[:, :, 1] <= 85) & (hsv_r[:, :, 2] >= 155)
    gray_f = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    chroma_f = bgr.max(axis=2).astype(np.int16) - bgr.min(axis=2).astype(np.int16)
    dil_out = cv2.dilate(hard, np.ones((11, 11), np.uint8), 1) > 0
    dil_in = hard > 0
    # 刀2：環帶排除低彩描邊，防 delta 被拉負
    ring = dil_out & (~dil_in) & (gray_f >= 35) & (chroma_f >= 15)
    if np.count_nonzero(ring) < 40:
        ring = dil_out & (~dil_in) & (gray_f >= 35)
    patch = ref.astype(np.float32)
    if np.count_nonzero(ring) >= 40:
        delta = np.median((bgr.astype(np.float32) - ref.astype(np.float32))[ring], axis=0)
        delta = np.clip(delta, -8, 8)
        patch = np.clip(patch + delta, 0, 255)
    out_f = out.astype(np.float32)
    # 罩內硬貼
    core = (hard > 0) & (~dirty)
    out_f[core] = patch[core]
    # 罩外 2–3px 羽化（禁混回罩內原字）
    outer = cv2.dilate(hard, np.ones((5, 5), np.uint8), 1)
    feather = (outer > 0) & (hard == 0)
    if np.any(feather):
        soft = cv2.GaussianBlur(outer, (0, 0), 1.2).astype(np.float32) / 255.0
        a3 = soft[..., None]
        blend = patch * a3 + bgr.astype(np.float32) * (1.0 - a3)
        out_f[feather] = blend[feather]
    # dirty 洞：小半徑 inpaint
    if np.any(dirty & (hard > 0)):
        sm = ((dirty & (hard > 0)).astype(np.uint8) * 255)
        tmp = np.clip(out_f, 0, 255).astype(np.uint8)
        tmp = cv2.inpaint(tmp, sm, 3, cv2.INPAINT_TELEA)
        out_f[sm > 0] = tmp[sm > 0].astype(np.float32)
    return np.clip(out_f, 0, 255).astype(np.uint8)


def _band_glyph_score(bgr: np.ndarray) -> int:
    """以正式 glyph mask 計分；無字幀分數≈0。"""
    return int(cv2.countNonZero(build_subtitle_glyph_mask(bgr)))


def _tight_sub_exclude_mask(bgr: np.ndarray) -> np.ndarray:
    """建 clean_ref 用：緊字核＋細描邊，禁止膨脹成整條橫帶。"""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lb = _letterbox_h(gray)
    y1 = h - lb if lb > 0 else h
    y0 = int(h * 0.855)
    bottom = np.zeros((h, w), np.uint8)
    bottom[y0:y1, int(w * 0.14) : int(w * 0.86)] = 255
    white = cv2.inRange(hsv, (0, 0, 165), (180, 90, 255))
    core = cv2.bitwise_and(white, bottom)
    # 刀3：閉運算封字內黑描邊腔，再算 ring／halo（防毒 clean_ref）
    close_k = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (9, 9) if h >= 1000 else (7, 7)
    )
    sealed = cv2.morphologyEx(core, cv2.MORPH_CLOSE, close_k, 1)
    ring = cv2.subtract(cv2.dilate(sealed, np.ones((3, 3), np.uint8), 2), sealed)
    r_halo = 9 if h >= 1000 else 7
    near_halo = cv2.dilate(sealed, np.ones((r_halo, r_halo), np.uint8), 1) > 0
    chroma = bgr.max(axis=2).astype(np.int16) - bgr.min(axis=2).astype(np.int16)
    halo = near_halo & (bottom > 0) & (((gray < 60) & (chroma <= 26)) | (gray < 35))
    dark = (halo.astype(np.uint8) * 255)
    m = cv2.bitwise_or(sealed, cv2.bitwise_and(ring, bottom))
    m = cv2.bitwise_or(m, dark)
    m = cv2.dilate(m, np.ones((3, 3), np.uint8), 1)
    if lb > 0:
        m[h - lb :, :] = 0
    return m > 0


def _is_subtitleish_px(bgr: np.ndarray) -> np.ndarray:
    """底帶內疑似字幕／描邊像素（供逐像素中位排除；含黑描邊）。"""
    return _tight_sub_exclude_mask(bgr)


def _fill_robe_neighborhood(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """袍洞填：NS/TELEA 後只取鄰域同材質（禁原圖 mask 內高頻反灌灰齒）。"""
    if int(mask.sum()) == 0:
        return bgr.copy()
    work = bgr.copy()
    gray0 = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    lb = _letterbox_h(gray0)
    # 防黑邊倒吸：inpaint 前把 letterbox 暫換成上緣內容列
    if lb > 0 and work.shape[0] > lb + 1:
        work[-lb:] = work[-(lb + 1)]
    base = cv2.inpaint(work, mask, 4, cv2.INPAINT_NS)
    telea = cv2.inpaint(work, mask, 5, cv2.INPAINT_TELEA)
    dil_outer = cv2.dilate(mask, np.ones((11, 11), np.uint8), 1)
    dil_inner = cv2.dilate(mask, np.ones((5, 5), np.uint8), 1)
    ring = (dil_outer > 0) & (dil_inner == 0)
    hsv_base = cv2.cvtColor(base, cv2.COLOR_BGR2HSV).astype(np.float32)
    ref_v = float(np.median(hsv_base[ring, 2])) if np.any(ring) else 75.0
    out_u8 = base.copy()
    m = mask > 0
    out_hsv = cv2.cvtColor(out_u8, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = out_hsv[:, :, 0], out_hsv[:, :, 1], out_hsv[:, :, 2]
    bad = m & (
        ((h_ch >= 14) & (h_ch <= 42) & (s_ch >= 50) & (v_ch >= 105))
        | (v_ch > max(115, int(ref_v + 35)))
    )
    if np.any(bad):
        out_u8[bad] = telea[bad]

    # 罩內：鄰域暗袍中位；採樣排除過暗（防黑邊／字腳拉入）
    gray = cv2.cvtColor(out_u8, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(out_u8, cv2.COLOR_BGR2LAB)
    ys, xs = np.where(m)
    above_floor: dict[int, float] = {}
    for x in set(xs.tolist()):
        col_ys = ys[xs == x]
        y_top = int(col_ys.min())
        y_a = max(0, y_top - 36)
        y_b = max(0, y_top - 4)
        if y_b > y_a:
            gcol = gray[y_a:y_b, x]
            ok = (mask[y_a:y_b, x] == 0) & (gcol >= 28) & (gcol <= 185)
            if np.count_nonzero(ok) >= 3:
                above_floor[x] = float(np.median(gcol[ok]))
    for y, x in zip(ys.tolist(), xs.tolist()):
        y0, y1 = max(0, y - 8), min(out_u8.shape[0], y + 9)
        x0, x1 = max(0, x - 10), min(out_u8.shape[1], x + 11)
        win = out_u8[y0:y1, x0:x1]
        wmask = mask[y0:y1, x0:x1]
        wgray = gray[y0:y1, x0:x1]
        wlab = lab[y0:y1, x0:x1, 0]
        ok = (wmask == 0) & (wlab < 85) & (wgray >= 28)
        if int(ok.sum()) < 6:
            ok = (wmask == 0) & (wgray >= 28) & (wgray < 130)
        if int(ok.sum()) < 3:
            y_top = int(ys[xs == x].min())
            y_a = max(0, y_top - 36)
            y_b = max(0, y_top - 4)
            if y_b > y_a:
                ok2 = (mask[y_a:y_b, x] == 0) & (gray[y_a:y_b, x] >= 28)
                if np.count_nonzero(ok2) >= 2:
                    out_u8[y, x] = np.median(out_u8[y_a:y_b, x][ok2], axis=0).astype(
                        np.uint8
                    )
            continue
        pix = np.median(win[ok], axis=0).astype(np.uint8)
        floor = above_floor.get(x)
        if floor is not None and float(np.mean(pix)) < floor - 8:
            pix = np.clip(
                pix.astype(np.int16) + int(round((floor - 8) - float(np.mean(pix)))),
                0,
                255,
            ).astype(np.uint8)
        out_u8[y, x] = pix
    # 輕平滑即可，禁 medianBlur(5) 拍平衣褶
    soft = cv2.GaussianBlur(out_u8, (0, 0), 0.6)
    edge = cv2.dilate(mask, np.ones((3, 3), np.uint8), 1) > 0
    out_u8[edge & m] = soft[edge & m]
    return out_u8


def _residual_sub_ghost(bgr: np.ndarray, seed_m: np.ndarray) -> np.ndarray:
    """殘白字芯＋貼字洞的暗描邊髒點＋貼底鋸齒暗塊。"""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    y0, y1, x0, x1 = _subtitle_band_roi(bgr)
    bottom = np.zeros((h, w), np.uint8)
    bottom[y0:y1, x0:x1] = 255
    white = cv2.inRange(hsv, (0, 0, 165), (180, 90, 255))
    bright = cv2.inRange(gray, 170, 255)
    near = cv2.dilate(seed_m, np.ones((11, 11), np.uint8), 2)
    resid = cv2.bitwise_and(cv2.bitwise_or(white, bright), bottom)
    resid = cv2.bitwise_and(resid, near)
    local = cv2.GaussianBlur(gray, (0, 0), 2.0)
    # 僅袍區低彩殘描邊；勿把靜態暗椅柱當 ghost 送 2D inpaint 糊縫
    chroma_g = bgr.max(axis=2).astype(np.int16) - bgr.min(axis=2).astype(np.int16)
    dark_ghost = (
        (gray < 110)
        & ((local.astype(np.int16) - gray.astype(np.int16)) > 16)
        & (near > 0)
        & (bottom > 0)
        & (chroma_g <= 22)
    )
    resid[dark_ghost] = 255
    # 貼 letterbox 上緣的白齒／深色鋸齒（刀1）
    lb = _letterbox_h(gray)
    if lb > 0:
        y_lo = max(0, h - lb - 14)
        y_hi = h - lb
        band = np.zeros((h, w), bool)
        band[y_lo:y_hi, x0:x1] = True
        # 刀1：只抓高亮低彩殘白齒；禁 gray<55 把暗桌／藍袖當齒送 inpaint
        teeth = band & (near > 0) & (gray >= 165) & (chroma_g <= 60)
        resid[teeth] = 255
    resid[:, : int(w * 0.14)] = 0
    resid[:, int(w * 0.86) :] = 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.morphologyEx(resid, cv2.MORPH_CLOSE, k, 1)


def _harmonize_patch(frame: np.ndarray, out: np.ndarray, allow: np.ndarray) -> np.ndarray:
    """2D 上緣／環帶低頻色偏對齊（壓 smear；禁逐欄硬蓋）。"""
    a = allow > 0
    if not np.any(a):
        return out
    res = out.copy().astype(np.float32)
    gray_f = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(a)
    y_top = int(ys.min())
    y_a = max(0, y_top - 36)
    y_b = max(0, y_top - 2)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    above = np.zeros(frame.shape[:2], bool)
    if y_b > y_a:
        above[y_a:y_b, x0:x1] = (allow[y_a:y_b, x0:x1] == 0) & (gray_f[y_a:y_b, x0:x1] >= 28)
    dil = cv2.dilate(allow, np.ones((15, 15), np.uint8), 1) > 0
    ring = dil & (~a) & (gray_f >= 35)
    ref_m = above if np.count_nonzero(above) >= 80 else ring
    if np.count_nonzero(ref_m) < 40:
        return out
    med_ref = np.median(frame.astype(np.float32)[ref_m], axis=0)
    med_zone = np.median(res[a], axis=0)
    delta = np.clip(med_ref - med_zone, -12, 12)
    # 輕量對齊即可；過猛會把袍色拉離材質、smear 反升
    res[a] = np.clip(res[a] + delta * 0.4, 0, 255)
    return res.astype(np.uint8)


def _protect_dark_blotches(frame: np.ndarray, out: np.ndarray, allow: np.ndarray) -> np.ndarray:
    """刀2：chroma／低彩炭雲；上緣＋同帶乾淨欄 floor（解 cun 上方暗褶盲區）。"""
    a = allow > 0
    if not np.any(a):
        return out
    res = out.copy()
    gray = cv2.cvtColor(res, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_f = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    chroma_f = frame.max(axis=2).astype(np.float32) - frame.min(axis=2).astype(np.float32)
    hsv = cv2.cvtColor(res, cv2.COLOR_BGR2HSV)
    vv = hsv[:, :, 2].astype(np.float32)
    chroma = res.max(axis=2).astype(np.float32) - res.min(axis=2).astype(np.float32)
    seed = build_subtitle_glyph_mask(frame)
    near_glyph = cv2.dilate(seed, np.ones((9, 9), np.uint8), 2) > 0
    ys, xs = np.where(a)
    y_top = int(ys.min())
    y_bot = int(ys.max())
    y_a = max(0, y_top - 40)
    y_b = max(0, y_top - 2)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    if y_b <= y_a:
        return out
    col_floor = _column_above_floor(gray_f, y_a, y_b, x0, x1, smooth=29)
    # 同字幕帶 ~allow 乾淨像素逐欄中位（解上方暗褶把 floor 拉低）
    col_band = np.full(gray_f.shape[1], np.nan, np.float32)
    clean_band = (~a) & (gray_f >= 28) & (chroma_f >= 18)
    clean_band[: max(0, y_top - 2), :] = False
    clean_band[min(gray_f.shape[0], y_bot + 1) :, :] = False
    for x in range(x0, x1):
        vals = gray_f[y_top : y_bot + 1, x][clean_band[y_top : y_bot + 1, x]]
        if vals.size >= 4:
            col_band[x] = float(np.median(vals))
    # 平滑 col_band
    finite = np.isfinite(col_band)
    if np.count_nonzero(finite[x0:x1]) >= 8:
        seg = col_band[x0:x1].copy()
        idx = np.where(np.isfinite(seg), np.arange(seg.size), 0)
        np.maximum.accumulate(idx, out=idx)
        filled = seg[idx]
        idx_b = np.where(np.isfinite(seg), np.arange(seg.size), seg.size - 1)
        idx_b = np.minimum.accumulate(idx_b[::-1])[::-1]
        seg = np.where(np.isfinite(seg), seg, 0.5 * (filled + seg[idx_b]))
        ker = np.ones(29, np.float32) / 29.0
        seg = np.convolve(np.pad(seg, 14, mode="edge"), ker, mode="valid")
        col_band[x0:x1] = seg
    cf1d = np.fmax(col_floor, col_band)
    robe_col = np.isfinite(cf1d) & (cf1d >= 28)
    if int(np.count_nonzero(robe_col[x0:x1])) < 8:
        return out
    cf = np.repeat(cf1d[np.newaxis, :].astype(np.float32), gray.shape[0], axis=0)
    robe_m = np.repeat(robe_col[np.newaxis, :], gray.shape[0], axis=0)
    # 加嚴：勿把椅木紋／袍褶陰影當炭雲（需更暗離群＋低彩）
    # 刀2：只攔真低彩炭灰；禁 vv/gray 備援誤傷暗椅柱／藍袖
    soft_ash = (
        a
        & near_glyph
        & robe_m
        & ((gray < cf - 14) | ((chroma <= 18) & (gray < cf - 8)))
        & (chroma <= 20)
    )
    if int(np.count_nonzero(soft_ash)) < 20:
        return out
    sm0 = (soft_ash.astype(np.uint8) * 255)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    sm0 = cv2.morphologyEx(sm0, cv2.MORPH_CLOSE, k, 2)
    nlab, labels, stats, _ = cv2.connectedComponentsWithStats(sm0, 8)
    keep = np.zeros_like(sm0)
    h_img = gray.shape[0]
    allow_n = max(1, int(np.count_nonzero(a & near_glyph)))
    for i in range(1, nlab):
        area = int(stats[i, cv2.CC_STAT_AREA])
        comp = labels == i
        if area < 28 or area > 30000:
            continue
        ys_c, _ = np.where(comp)
        spans_out = bool(ys_c.min() < y_top - 2 or ys_c.max() > min(h_img - 1, y_bot + 2))
        if spans_out and area < 400:
            continue
        keep[comp] = 255
    if int(cv2.countNonZero(keep)) > int(0.35 * allow_n):
        thr = float(np.percentile(gray[keep > 0], 55))
        keep[(keep > 0) & (gray > thr)] = 0
    if int(cv2.countNonZero(keep)) < 20:
        return out
    keep = cv2.dilate(keep, np.ones((3, 3), np.uint8), 1)
    keep[~a] = 0
    filled = _column_extend_fill(res, keep)
    mix = (0.90 * filled.astype(np.float32) + 0.10 * res.astype(np.float32)).astype(np.uint8)
    res[keep > 0] = mix[keep > 0]
    return res


def build_clean_band_from_video(
    src_mp4: str | Path,
    *,
    max_samples: int = 24,
    step: int = 8,
) -> tuple[np.ndarray | None, dict]:
    """建乾淨底帶：有無字幀就用無字中位；否則逐像素排除白字再中位（常駐字幕）。"""
    src_mp4 = Path(src_mp4)
    cap = cv2.VideoCapture(str(src_mp4))
    if not cap.isOpened():
        return None, {"ok": False, "reason": "open_fail"}
    ok, fr0 = cap.read()
    if not ok:
        cap.release()
        return None, {"ok": False, "reason": "no_frame"}
    h, w = fr0.shape[:2]
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    # 全片均勻抽幀（避免只掃片頭）
    # 高密抽幀（通吃規則：句長差自然露出乾淨袍底）
    targets = max(80, max_samples * 5)
    targets = min(targets, max(24, n_frames // 2) if n_frames > 0 else targets)
    if n_frames > targets * 2:
        idxs = np.linspace(0, max(0, n_frames - 1), targets, dtype=int)
    else:
        idxs = np.arange(0, max(1, n_frames), max(1, step))
    scored: list[tuple[int, np.ndarray]] = []
    for fi in idxs.tolist():
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, fr = cap.read()
        if not ok:
            continue
        scored.append((_band_glyph_score(fr), fr.copy()))
    cap.release()
    if not scored:
        return None, {"ok": False, "reason": "no_samples"}
    scored.sort(key=lambda t: t[0])
    n_clean0 = int(sum(1 for s, _ in scored if s <= 80))
    clean = [t for t in scored if t[0] <= 80]
    y0, y1, x0, x1 = _subtitle_band_roi(fr0)

    if len(clean) >= 3:
        cut = clean[: max(3, min(12, len(clean)))]
        samples = [fr.astype(np.float32) for _, fr in cut]
        ref = np.median(np.stack(samples, axis=0), axis=0).astype(np.uint8)
        mode = "clean_frames"
        white_min = int(cut[0][0])
        white_max_used = int(cut[-1][0])
        n_used = len(samples)
    else:
        # 常駐字幕：緊罩排除後逐像素中位（cnt>=2）；禁二次大膨脹成橫帶
        pool = [fr for _, fr in scored]
        stack = np.stack([fr.astype(np.float32) for fr in pool], axis=0)
        bad = np.stack([_tight_sub_exclude_mask(fr) for fr in pool], axis=0)
        ref = np.median(stack, axis=0).astype(np.uint8)
        band = np.zeros((h, w), bool)
        band[y0:y1, x0:x1] = True
        acc = np.zeros((h, w, 3), np.float64)
        cnt = np.zeros((h, w), np.float64)
        for fr, bmask in zip(pool, bad):
            good = band & (~bmask)
            acc[good] += fr[good]
            cnt[good] += 1.0
        # 刀3：靜態亮背景鎖有效；動態區提高 min_cnt；禁二次 TELEA 覆寫
        gray_stack = np.mean(stack, axis=3)
        std_gray = np.std(gray_stack, axis=0)
        static_bg = band & (std_gray <= 6.0)
        min_cnt = max(8, int(0.07 * len(pool)))
        has = (cnt >= min_cnt) | static_bg
        for c in range(3):
            ch = stack[:, :, :, c].copy()
            ch[bad] = np.nan
            with np.errstate(all="ignore"):
                med = np.nanmedian(ch, axis=0)
            fallback = np.where(np.isfinite(med), med, ref[:, :, c].astype(np.float64))
            ref[:, :, c] = np.where(has & np.isfinite(med), med, fallback).astype(np.uint8)
        valid_px = has.copy()
        still_dyn = band & (~static_bg) & ((cnt < min_cnt) | _tight_sub_exclude_mask(ref))
        if np.any(still_dyn):
            sm = cv2.dilate((still_dyn.astype(np.uint8) * 255), np.ones((5, 5), np.uint8), 1)
            g_r = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
            near_s = cv2.dilate(sm, np.ones((5, 5), np.uint8), 1) > 0
            low_cnt_dark = (
                near_s
                & band
                & (~static_bg)
                & (g_r < 38)
                & (cnt < max(20, int(0.18 * len(pool))))
            )
            sm[low_cnt_dark] = 255
            sm[(~band)] = 0
            ref = _column_extend_fill(ref, sm)
            lb = _letterbox_h(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY))
            if lb > 0:
                ref[-lb:] = 0
        # scrape 改由 _protect_dark_blotches 做（ref 內刮除易把 gao smear 打到 35+）
        mode = "pixel_exclude_median"
        white_min = int(scored[0][0])
        white_max_used = int(scored[min(4, len(scored) - 1)][0])
        n_used = len(pool)

    if mode == "clean_frames":
        valid_px = np.ones((h, w), bool)
        trust = n_clean0 >= 3
    else:
        trust = bool(np.count_nonzero(valid_px & band) >= 200)
    return ref, {
        "ok": True,
        "n": n_used,
        "white_min": white_min,
        "white_max_used": white_max_used,
        "shape": [h, w],
        "n_clean0": n_clean0,
        "ref_mode": mode,
        "trust": trust,
        "valid_px": int(np.count_nonzero(valid_px & band)) if mode != "clean_frames" else h * w,
        "valid_mask": valid_px,
    }


def erase_subtitle_robe(frame: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    mask = build_subtitle_glyph_mask(frame)
    meta: dict[str, Any] = {
        "sub_robe": True,
        "sub_mask_px": int(cv2.countNonZero(mask)),
        "rule_sub": "SUBTITLE_ROBE_V2",
    }
    if int(cv2.countNonZero(mask)) == 0:
        meta.update({"sub_changed": False, "white_residual": 0, "mode": "empty"})
        return frame.copy(), meta

    gray0 = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    lb = _letterbox_h(gray0)
    h, w = mask.shape
    y_active = h - lb if lb > 0 else h
    # 貼底硬切上收 3px：吞 letterbox 過渡白齒／壓縮噪（wei）
    y_cut = max(0, y_active - 3) if lb > 0 else y_active

    # 允許修補＝字罩輕外擴吃描邊 AA；貼底灰齒併入（刀1）
    allow = cv2.dilate(mask, np.ones((3, 3), np.uint8), 2)
    x0b, x1b = int(w * 0.14), int(w * 0.86)
    if lb > 0:
        y_lo = max(0, y_active - 14)
        band = np.zeros_like(allow)
        band[y_lo:y_active, x0b:x1b] = 255
        near = cv2.dilate(mask, np.ones((11, 11), np.uint8), 2)
        g = gray0
        lap = cv2.Laplacian(g, cv2.CV_32F)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        teeth = (
            (band > 0)
            & (near > 0)
            & (
                (np.abs(lap) > 16)
                | ((hsv[:, :, 1] <= 95) & (hsv[:, :, 2] >= 130))  # 刀1：貼底白齒
                | ((hsv[:, :, 1] < 55) & (hsv[:, :, 2] > 90) & (hsv[:, :, 2] < 210))
                | ((g < 70) & (g > 8))
            )
        )
        allow[teeth] = 255
        allow[y_cut:] = 0

    out = frame.copy()
    # 刀1：立刻清 y_cut: 原字白腳，禁後段 inpaint 倒吸白字成條碼齒
    if lb > 0:
        out[y_cut:] = 0
    a = allow > 0
    mode = "spatial_inpaint"
    trusted_ref = np.zeros_like(a)
    ref_a: np.ndarray | None = None

    # 逐像素時間參照；有效像優先直貼
    if _CLEAN_BAND_REF is not None and _CLEAN_BAND_TRUST:
        ref_a = _apply_clean_ref(frame, allow, _CLEAN_BAND_REF)
        if _CLEAN_BAND_VALID is not None and _CLEAN_BAND_VALID.shape[:2] == (h, w):
            use = a & _CLEAN_BAND_VALID
        else:
            use = a
        trusted_ref = use.copy()
        ys_u, xs_u = np.where(a)
        y_tu = int(ys_u.min())
        col_u = _column_above_floor(
            gray0.astype(np.float32), max(0, y_tu - 40), max(0, y_tu - 2),
            int(xs_u.min()), int(xs_u.max()) + 1, smooth=29,
        )
        cf_u = np.repeat(col_u[np.newaxis, :], h, axis=0)
        g_ref = cv2.cvtColor(ref_a, cv2.COLOR_BGR2GRAY).astype(np.float32)
        ch_ref = ref_a.max(axis=2).astype(np.float32) - ref_a.min(axis=2).astype(np.float32)
        safe = use.copy()
        inv = a & (~use)
        if np.any(inv):
            bright = np.isfinite(cf_u) & (cf_u >= 28)
            poison = inv & bright & (
                (g_ref < cf_u - 22) | ((ch_ref <= 18) & (g_ref < cf_u - 8))
            )
            safe = safe | (inv & (~poison))
        out[safe] = ref_a[safe]
        hole = a & (~safe)
        if np.any(hole):
            filled = _column_extend_fill(out, (hole.astype(np.uint8) * 255))
            out[hole] = filled[hole]
        mode = "pixel_temporal+inpaint"
    else:
        col0 = _column_extend_fill(frame, allow)
        out[a] = col0[a]

    untrusted = a & (~trusted_ref)
    untrusted_u8 = (untrusted.astype(np.uint8) * 255)

    # 殘白／殘描邊：只動未信任洞
    ghost = cv2.bitwise_and(_residual_sub_ghost(out, allow), allow)
    ghost[trusted_ref] = 0
    if int(cv2.countNonZero(ghost)) > 0:
        col = _column_extend_fill(out, ghost)
        out[ghost > 0] = col[ghost > 0]
        still_m = cv2.bitwise_and(build_subtitle_glyph_mask(out), allow)
        still_m[trusted_ref] = 0
        if int(cv2.countNonZero(still_m)) > 0:
            col2 = _column_extend_fill(out, still_m)
            out[still_m > 0] = col2[still_m > 0]

    def _paste_trusted() -> None:
        nonlocal out
        if ref_a is not None and np.any(trusted_ref):
            out[trusted_ref] = ref_a[trusted_ref]

    # 刀2：protect／harmonize 只打 untrusted，禁反塗椅縫／袍面有效 ref
    if int(cv2.countNonZero(untrusted_u8)) > 0:
        out = _protect_dark_blotches(frame, out, untrusted_u8)
        out = _protect_dark_blotches(frame, out, untrusted_u8)
        out = _harmonize_patch(frame, out, untrusted_u8)
        _paste_trusted()

    # 刀1 續：貼底 mush 只清高亮低彩白點／未信任洞
    if lb > 0 and np.any(a):
        y_lo_b = max(0, y_active - 22)
        bot = a.copy()
        bot[:y_lo_b, :] = False
        bot[y_active:, :] = False
        g_b = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(np.float32)
        ch_b = out.max(axis=2).astype(np.float32) - out.min(axis=2).astype(np.float32)
        mush = bot & (untrusted | ((ch_b <= 45) & (g_b >= 135))) & (
            ((ch_b <= 45) & (g_b >= 85) & (g_b <= 220))
            | ((ch_b <= 22) & (g_b < 90))
        )
        if int(np.count_nonzero(mush)) >= 30:
            sm_b = (mush.astype(np.uint8) * 255)
            filled_b = _column_extend_fill(out, sm_b)
            out[mush] = filled_b[mush]
            _paste_trusted()

    # 死鎖：罩外＝原圖；y_cut 以下純黑
    out[~a] = frame[~a]
    if lb > 0:
        out[y_cut:] = 0
        allow[y_cut:] = 0
        a = allow > 0
        trusted_ref = trusted_ref & a
        y_lo = max(0, y_cut - 12)
        near_bot = np.zeros_like(allow)
        near_bot[y_lo:y_cut, :] = allow[y_lo:y_cut, :]
        g_nb = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        ch_nb = out.max(axis=2).astype(np.int16) - out.min(axis=2).astype(np.int16)
        teeth_only = (near_bot > 0) & ((~trusted_ref) | ((g_nb >= 165) & (ch_nb <= 60)))
        near_bot_u8 = (teeth_only.astype(np.uint8) * 255)
        if int(cv2.countNonZero(near_bot_u8)) > 0:
            col3 = _column_extend_fill(out, near_bot_u8)
            out[near_bot_u8 > 0] = col3[near_bot_u8 > 0]
            out = _harmonize_patch(frame, out, near_bot_u8)
            out[~a] = frame[~a]
            out[y_cut:] = 0
            _paste_trusted()

    # 刀3：炭殘終清只打未信任洞；禁中性灰硬抬亮（防袖褶變 W 灰齒）
    if np.any(a):
        g_f = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(np.float32)
        ch_f = out.max(axis=2).astype(np.float32) - out.min(axis=2).astype(np.float32)
        ys_f, xs_f = np.where(a)
        col_f2 = _column_above_floor(
            gray0.astype(np.float32),
            max(0, int(ys_f.min()) - 40),
            max(0, int(ys_f.min()) - 2),
            int(xs_f.min()),
            int(xs_f.max()) + 1,
            smooth=29,
        )
        cf2 = np.repeat(col_f2[np.newaxis, :], h, axis=0)
        bright2 = np.isfinite(cf2) & (cf2 >= 28)
        y_hi2 = max(0, y_active - 12) if lb > 0 else h
        # 未信任洞：一般炭殘；信任區只清「真黑毒點」（字腔漏網），禁中性抬亮
        near_glyph = cv2.dilate(build_subtitle_glyph_mask(frame), np.ones((9, 9), np.uint8), 2) > 0
        cand_u = (
            a
            & (~trusted_ref)
            & bright2
            & (np.arange(h)[:, None] < y_hi2)
            & (g_f < cf2 - 18)
            & (ch_f <= 20)
        )
        cand_tb = (
            a
            & trusted_ref
            & near_glyph
            & (np.arange(h)[:, None] < y_hi2)
            & (g_f < 38)
            & (ch_f <= 12)
        )
        cand2 = (cand_u | cand_tb).astype(np.uint8) * 255
        nlab2, lab2, st2, _ = cv2.connectedComponentsWithStats(cand2, 8)
        area_min = max(25, int(round(80 * (h / 1080.0) ** 2)))
        keep2 = np.zeros_like(cand2)
        for i2 in range(1, nlab2):
            if int(st2[i2, cv2.CC_STAT_AREA]) >= area_min:
                keep2[lab2 == i2] = 255
        if int(cv2.countNonZero(keep2)) >= max(20, area_min // 2):
            keep2 = cv2.dilate(keep2, np.ones((3, 3), np.uint8), 1)
            keep2[~a] = 0
            filled2 = _column_extend_fill(out, keep2)
            out[keep2 > 0] = filled2[keep2 > 0]

    if np.any(a):
        # 罩內硬貼；刀2：低於基準／低彩暗邊強制硬貼，禁混回原幀描邊
        hard = cv2.erode(allow, np.ones((3, 3), np.uint8), 1)
        if lb > 0:
            hard[max(0, y_cut - 2) : y_cut, :] = allow[max(0, y_cut - 2) : y_cut, :]
        ring = (allow > 0) & (hard == 0)
        ys_a, xs_a = np.where(a)
        y_top_a = int(ys_a.min())
        ya0f, ya1f = max(0, y_top_a - 40), max(0, y_top_a - 2)
        x0f, x1f = int(xs_a.min()), int(xs_a.max()) + 1
        col_f = _column_above_floor(gray0.astype(np.float32), ya0f, ya1f, x0f, x1f, smooth=29)
        cf_map = np.repeat(col_f[np.newaxis, :], h, axis=0)
        chroma0 = frame.max(axis=2).astype(np.float32) - frame.min(axis=2).astype(np.float32)
        g0 = gray0.astype(np.float32)
        force_hard = ring & (
            (np.isfinite(cf_map) & (cf_map >= 28) & (g0 < cf_map - 8))
            | ((chroma0 <= 18) & (g0 < 90))
        )
        final = frame.astype(np.float32)
        final[hard > 0] = out[hard > 0].astype(np.float32)
        final[force_hard] = out[force_hard].astype(np.float32)
        # 其餘 ring 也優先貼 out，不再混 frame 描邊
        ring_rest = ring & (~force_hard)
        final[ring_rest] = out[ring_rest].astype(np.float32)
        out = np.clip(final, 0, 255).astype(np.uint8)
        out[allow == 0] = frame[allow == 0]
        if lb > 0:
            out[y_cut:] = 0
        still = cv2.bitwise_and(build_subtitle_glyph_mask(out), allow)
        if int(cv2.countNonZero(still)) > 0:
            col4 = _column_extend_fill(out, still)
            out[still > 0] = col4[still > 0]
            out[allow == 0] = frame[allow == 0]
            if lb > 0:
                out[y_cut:] = 0

    # 殘白硬清：罩內／貼底高亮白點再 inpaint（刀1：勿把已補齒蓋回原圖）
    hsv2 = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
    white_m = ((hsv2[:, :, 1] <= 80) & (hsv2[:, :, 2] >= 175)).astype(np.uint8) * 255
    white_m = cv2.bitwise_and(white_m, cv2.dilate(allow, np.ones((5, 5), np.uint8), 1))
    if lb > 0:
        bot = max(0, y_cut - 10)
        bot_teeth = (
            (hsv2[bot:y_cut, x0b:x1b, 1] <= 95) & (hsv2[bot:y_cut, x0b:x1b, 2] >= 120)
        ).astype(np.uint8) * 255
        # 高梯度筆畫殘屑
        lap2 = np.abs(cv2.Laplacian(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY), cv2.CV_32F))
        bot_teeth = cv2.bitwise_or(
            bot_teeth,
            ((lap2[bot:y_cut, x0b:x1b] > 16) & (hsv2[bot:y_cut, x0b:x1b, 2] >= 100)).astype(np.uint8) * 255,
        )
        near_bot = cv2.dilate(allow[bot:y_cut, x0b:x1b], np.ones((7, 7), np.uint8), 1)
        bot_teeth = cv2.bitwise_and(bot_teeth, near_bot)
        white_m[bot:y_cut, x0b:x1b] = cv2.bitwise_or(white_m[bot:y_cut, x0b:x1b], bot_teeth)
        # 併入 allow，避免後續 allow==0 覆回原圖白齒
        allow[bot:y_cut, x0b:x1b] = cv2.bitwise_or(allow[bot:y_cut, x0b:x1b], bot_teeth)
        allow[y_cut:] = 0
        white_m[y_cut:] = 0
        a = allow > 0
    if int(cv2.countNonZero(white_m)) > 0:
        out = _column_extend_fill(out, white_m)
        # 僅還原「非 allow 且非 white_m」的原圖像素
        restore = (allow == 0) & (white_m == 0)
        out[restore] = frame[restore]
        if lb > 0:
            out[y_cut:] = 0

    # 刀3：wei 最底 1–3px 灰白縫點，用上方乾淨列柔和下延
    if lb > 0 and y_cut >= 6:
        src = out[max(0, y_cut - 6) : max(0, y_cut - 3)].astype(np.float32)
        if src.shape[0] >= 1:
            pad = np.median(src, axis=0).astype(np.uint8)
            seam = allow[max(0, y_cut - 3) : y_cut, :] > 0
            if np.any(seam):
                zone = out[max(0, y_cut - 3) : y_cut].astype(np.float32)
                # 越近 letterbox 越貼 pad
                n = zone.shape[0]
                for i in range(n):
                    t = 0.45 + 0.35 * (i / max(1, n - 1))
                    row = zone[i]
                    mrow = seam[i]
                    row[mrow] = (1.0 - t) * row[mrow] + t * pad[mrow]
                    zone[i] = row
                out[max(0, y_cut - 3) : y_cut] = np.clip(zone, 0, 255).astype(np.uint8)
            out[y_cut:] = 0

    m = allow > 0
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    white_res = int(np.count_nonzero((hsv[:, :, 1] <= 80) & (hsv[:, :, 2] >= 175) & m))
    dark_res = int(np.count_nonzero((gray < 25) & m))
    meta.update(
        {
            "sub_changed": True,
            "white_residual": white_res,
            "dark_residual": dark_res,
            "mode": mode,
            "trust_ref": bool(_CLEAN_BAND_TRUST),
            "paste_px": int(np.count_nonzero(m)),
        }
    )
    return out, meta


def restore_bottom_band_from_original(
    title_erased: np.ndarray, original: np.ndarray
) -> np.ndarray:
    """上游標題擦除若已動到底字幕帶，先還原原幀再交給本規則。"""
    out = title_erased.copy()
    y0, y1, x0, x1 = _subtitle_band_roi(original)
    out[y0:y1, x0:x1] = original[y0:y1, x0:x1]
    lb = _letterbox_h(cv2.cvtColor(original, cv2.COLOR_BGR2GRAY))
    if lb > 0:
        out[-lb:] = original[-lb:]
    return out


def apply_after_title_erase(
    title_erased: np.ndarray, *, original: np.ndarray | None = None
) -> tuple[np.ndarray, dict[str, Any]]:
    fr = title_erased
    if original is not None and original.shape == title_erased.shape:
        fr = restore_bottom_band_from_original(title_erased, original)
    return erase_subtitle_robe(fr)
