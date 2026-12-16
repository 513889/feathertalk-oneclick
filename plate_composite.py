# -*- coding: utf-8 -*-
"""R19 釜底抽薪：識別書櫃 → 鏡像補左牆字區；扣人貼回。

禁止：整片右半邊硬貼（會把花盆／桌面道具鏡過來，並蓋住左椅牛角）。
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

LogCb = Callable[[str], None]

_SEG = None
_SEG_ERR = ""


def _left_x(w: int) -> int:
    return max(8, int(w * 0.22))


def _right_x0(w: int) -> int:
    return int(w * 0.78)


def _quick_left_glyph_score(bgr: np.ndarray) -> int:
    h, w = bgr.shape[:2]
    x1 = _left_x(w)
    hsv = cv2.cvtColor(bgr[:, :x1], cv2.COLOR_BGR2HSV)
    yel = cv2.inRange(hsv, (12, 70, 110), (45, 255, 255))
    wh = cv2.inRange(hsv, (0, 0, 175), (180, 80, 255))
    return int((yel | wh).sum() // 255)


def _subtitle_white_mask(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 175), (180, 80, 255))
    m = np.zeros((h, w), np.uint8)
    m[int(h * 0.855) : h, int(w * 0.14) : int(w * 0.86)] = white[
        int(h * 0.855) : h, int(w * 0.14) : int(w * 0.86)
    ]
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.dilate(m, k, iterations=2)


def find_left_clean_frames(
    src_mp4: Path,
    *,
    step: int = 20,
    max_check: int = 200,
    score_thresh: int = 80,
) -> list[tuple[int, np.ndarray, int]]:
    cap = cv2.VideoCapture(str(src_mp4))
    if not cap.isOpened():
        return []
    out: list[tuple[int, np.ndarray, int]] = []
    i = checked = 0
    while checked < max_check:
        ok, fr = cap.read()
        if not ok:
            break
        if i % step == 0:
            sc = _quick_left_glyph_score(fr)
            checked += 1
            if sc <= score_thresh:
                out.append((i, fr.copy(), sc))
        i += 1
    cap.release()
    return out


def detect_right_bookshelf_mask(bgr: np.ndarray) -> np.ndarray:
    """只抓右書櫃（書脊＋櫃木），排除花盆／綠植／桌面道具。"""
    h, w = bgr.shape[:2]
    x0 = _right_x0(w)
    roi = bgr[:, x0:]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))

    # 綠植／花盆
    green = cv2.inRange(hsv, (35, 40, 40), (95, 255, 255))
    green = cv2.dilate(green, np.ones((7, 7), np.uint8), 2)

    # 書櫃：暗／中木＋直向邊緣密（書脊）
    woodish = (
        (hsv[:, :, 2] > 25)
        & (hsv[:, :, 2] < 200)
        & (hsv[:, :, 1] < 170)
        & ((hsv[:, :, 0] < 40) | (hsv[:, :, 0] > 150) | (hsv[:, :, 1] < 60))
    )
    edge = sx > max(12.0, float(np.percentile(sx, 70)))
    # 直欄密度：每欄邊緣比例
    col_e = edge.mean(axis=0)
    col_ok = col_e > max(0.08, float(np.median(col_e)) * 0.9)
    shelf = woodish & edge
    # 擴成書脊帶
    shelf = cv2.dilate(shelf.astype(np.uint8) * 255, np.ones((3, 5), np.uint8), 2)
    # 只留「直欄夠像書櫃」的 x
    for x in range(shelf.shape[1]):
        if not col_ok[x]:
            shelf[:, x] = 0

    m = shelf > 0
    m[green > 0] = False
    # 桌面／花盆帶：下方前景道具不進書櫃
    m[int(h * 0.62) :, :] = False
    # 天花太頂可留一點櫃頂
    # 形態學連成櫃面
    m_u = (m.astype(np.uint8) * 255)
    m_u = cv2.morphologyEx(m_u, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8), 2)
    m_u = cv2.morphologyEx(m_u, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), 1)
    # 最大連通（書櫃本體）
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m_u, 8)
    full = np.zeros((h, w), np.uint8)
    if n <= 1:
        # 後備：右上角木紋帶（仍排除綠與下半）
        fb = woodish.copy()
        fb[green > 0] = False
        fb[int(h * 0.62) :] = False
        full[:, x0:][fb] = 255
        return full
    areas = stats[1:, cv2.CC_STAT_AREA]
    i = 1 + int(np.argmax(areas))
    full[:, x0:][lab == i] = 255
    # 再排除綠
    gfull = np.zeros((h, w), np.uint8)
    gfull[:, x0:] = green
    full[gfull > 0] = 0
    full[int(h * 0.62) :, :] = 0
    return full


def detect_left_wall_replace_mask(bgr: np.ndarray) -> np.ndarray:
    """左牆要換的區域：直條木牆＋字洞；排除椅牛角／桌／香爐。"""
    h, w = bgr.shape[:2]
    x1 = _left_x(w)
    band = bgr[:, :x1]
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)

    # 黃／白字
    yel = cv2.inRange(hsv, (12, 60, 100), (45, 255, 255))
    wh = cv2.inRange(hsv, (0, 0, 170), (180, 85, 255))
    glyph = cv2.bitwise_or(yel, wh)

    # 直條暗木
    sx = np.abs(cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3))
    wood = (gray > 18) & (gray < 150) & (hsv[:, :, 1] < 140)
    vert = sx > max(8.0, float(np.percentile(sx, 65)))
    wall = (wood & vert) | (glyph > 0)
    wall = cv2.dilate(wall.astype(np.uint8), np.ones((5, 5), np.uint8), 2) > 0

    # 椅牛角／高光曲線：亮且局部不像直條
    spec = (gray > 130) & (hsv[:, :, 1] < 90)
    # 下半前景家具保護
    protect = np.zeros_like(wall)
    protect[int(h * 0.55) :, :] = True
    # 牛角常在左帶右緣下方
    protect[:, int(x1 * 0.55) :][int(h * 0.45) :] = True
    protect[spec] = True

    wall[protect] = False
    # 地板
    wall[int(h * 0.88) :, :] = False

    # 字洞一定要蓋到（在牆身上）
    g2 = cv2.dilate(glyph, np.ones((5, 5), np.uint8), 2) > 0
    g2[protect] = False
    g2[int(h * 0.88) :] = False
    wall |= g2

    full = np.zeros((h, w), np.uint8)
    full[:, :x1][wall] = 255
    return full


def _bookshelf_texture_strip(bgr: np.ndarray, shelf_m: np.ndarray) -> np.ndarray:
    """取出書櫃 bbox 內容（無花盆），左右翻轉成貼圖條。"""
    h, w = bgr.shape[:2]
    ys, xs = np.where(shelf_m > 0)
    if ys.size < 80:
        # 後備：右上角木帶
        x0 = _right_x0(w)
        strip = bgr[int(h * 0.05) : int(h * 0.60), x0:]
        return cv2.flip(strip, 1)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    # 再保險裁掉下緣道具
    y1 = min(y1, int(h * 0.62))
    crop = bgr[y0:y1, x0:x1].copy()
    # 綠清掉用鄰域木色
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (35, 40, 40), (95, 255, 255))
    if int(green.sum()) > 0:
        crop = cv2.inpaint(crop, green, 3, cv2.INPAINT_TELEA)
    return cv2.flip(crop, 1)


def paste_mirrored_bookshelf_to_left_wall(
    bgr: np.ndarray, shelf_m: np.ndarray, wall_m: np.ndarray
) -> np.ndarray:
    """把「識別出的書櫃」鏡像，只填左牆 mask。"""
    out = bgr.copy()
    h, w = bgr.shape[:2]
    if int(wall_m.sum()) < 50:
        return out
    tex = _bookshelf_texture_strip(bgr, shelf_m)
    th, tw = tex.shape[:2]
    ys, xs = np.where(wall_m > 0)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    bh, bw = y1 - y0, x1 - x0
    if bh < 4 or bw < 4:
        return out
    resized = cv2.resize(tex, (bw, bh), interpolation=cv2.INTER_AREA)
    # 只寫入 wall mask
    local = wall_m[y0:y1, x0:x1] > 0
    patch = out[y0:y1, x0:x1]
    patch[local] = resized[local]
    out[y0:y1, x0:x1] = patch
    return out


def build_background_plate(
    src_mp4: Path | None,
    ref_frame: np.ndarray,
    *,
    log_cb: LogCb | None = None,
) -> tuple[np.ndarray, str]:
    """無字背景板：優先空檔左牆；否則「只鏡像書櫃」填左牆字區。"""
    log = log_cb or (lambda m: None)
    h, w = ref_frame.shape[:2]
    x1 = _left_x(w)
    plate = ref_frame.copy()
    method = "mirror_bookshelf"

    wall_m = detect_left_wall_replace_mask(ref_frame)
    shelf_m = detect_right_bookshelf_mask(ref_frame)

    if src_mp4 is not None and Path(src_mp4).exists():
        cleans = find_left_clean_frames(Path(src_mp4))
        if cleans:
            stack = np.stack([c[1][:, :x1] for c in cleans[:8]], axis=0)
            left_clean = np.median(stack, axis=0).astype(np.uint8)
            # 只貼到 wall mask
            band = plate[:, :x1]
            local = wall_m[:, :x1] > 0
            band[local] = left_clean[local]
            plate[:, :x1] = band
            method = "gap_left"
            log(f"背景板：{len(cleans)} 個左無字空檔 → 只貼左牆 mask")
        else:
            log("背景板：無空檔 → 識別右書櫃後鏡像，只填左牆（不貼花盆／不蓋牛角）")
            plate = paste_mirrored_bookshelf_to_left_wall(plate, shelf_m, wall_m)
    else:
        log("背景板：無影片 → 書櫃鏡像填左牆")
        plate = paste_mirrored_bookshelf_to_left_wall(plate, shelf_m, wall_m)

    # 右書櫃整帶鎖原片（含花盆位置也不動左邊邏輯）
    plate[:, int(w * 0.86) :] = ref_frame[:, int(w * 0.86) :]

    # 底字幕清板
    sub = _subtitle_white_mask(ref_frame)
    if int(sub.sum()) > 0:
        # 不清右書櫃、不清左牆已貼區外的保護物：只 inpaint 字幕帶
        plate = cv2.inpaint(plate, sub, 4, cv2.INPAINT_TELEA)
        plate[:, int(w * 0.86) :] = ref_frame[:, int(w * 0.86) :]

    return plate, method


def _get_selfie_seg():
    global _SEG, _SEG_ERR
    if _SEG is not None or _SEG_ERR:
        return _SEG
    try:
        import mediapipe as mp

        _SEG = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)
        return _SEG
    except Exception as e:  # noqa: BLE001
        _SEG_ERR = str(e)
        return None


def person_alpha(bgr: np.ndarray) -> np.ndarray:
    """人物 alpha。左牆字區壓低；右書櫃不吃人。"""
    h, w = bgr.shape[:2]
    x1 = _left_x(w)
    seg = _get_selfie_seg()
    if seg is not None:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = seg.process(rgb)
        if res.segmentation_mask is not None:
            a = res.segmentation_mask.astype(np.float32)
            a = cv2.GaussianBlur(a, (0, 0), 1.5)
            # 左牆替換區：不要用人把字帶回來；但椅牛角若被判成人要保留 → 用較高 alpha 於 protect
            wall = detect_left_wall_replace_mask(bgr) > 0
            a[wall] = np.minimum(a[wall], 0.08)
            a[:, int(w * 0.86) :] = np.minimum(a[:, int(w * 0.86) :], 0.05)
            return np.clip(a, 0.0, 1.0)

    a = np.zeros((h, w), np.float32)
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, 1.1, 4, minSize=(50, 50))
    if len(faces) == 0:
        cv2.ellipse(
            a,
            (w // 2, int(h * 0.55)),
            (int(w * 0.18), int(h * 0.42)),
            0,
            0,
            360,
            1.0,
            -1,
        )
    else:
        cx0, cy0 = w / 2, h * 0.35
        faces = sorted(
            faces,
            key=lambda f: (f[0] + f[2] / 2 - cx0) ** 2 + (f[1] + f[3] / 2 - cy0) ** 2,
        )
        x, y, fw, fh = faces[0]
        cx, cy = x + fw // 2, y + fh // 2
        cv2.ellipse(
            a,
            (cx, cy + int(fh * 1.6)),
            (int(fw * 1.55), int(fh * 3.2)),
            0,
            0,
            360,
            1.0,
            -1,
        )
        cv2.ellipse(a, (cx, cy), (int(fw * 0.85), int(fh * 1.05)), 0, 0, 360, 1.0, -1)
    a = cv2.GaussianBlur(a, (0, 0), 3.0)
    wall = detect_left_wall_replace_mask(bgr) > 0
    a[wall] = np.minimum(a[wall], 0.08)
    a[:, int(w * 0.86) :] = 0
    return np.clip(a, 0.0, 1.0)


def _scrub_overlay_on_person(bgr: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    out = bgr.copy()
    sub = _subtitle_white_mask(bgr)
    on_person = (sub > 0) & (alpha > 0.35)
    if not on_person.any():
        return out
    m = on_person.astype(np.uint8) * 255
    filled = cv2.inpaint(out, m, 3, cv2.INPAINT_TELEA)
    out[on_person] = filled[on_person]
    return out


def composite_person_on_plate(
    frame: np.ndarray, plate: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    h, w = frame.shape[:2]
    bg = (
        plate
        if plate.shape[:2] == (h, w)
        else cv2.resize(plate, (w, h), interpolation=cv2.INTER_AREA)
    )
    a = person_alpha(frame)
    fg = _scrub_overlay_on_person(frame, a)
    aa = a[..., None]
    out = (fg.astype(np.float32) * aa + bg.astype(np.float32) * (1.0 - aa)).astype(
        np.uint8
    )
    # 右書櫃＋花盆等原片鎖死
    out[:, int(w * 0.86) :] = frame[:, int(w * 0.86) :]
    # 左椅牛角等非牆區：保留原片（wall mask 外）
    wall = detect_left_wall_replace_mask(frame) > 0
    left_keep = np.zeros((h, w), np.bool_)
    left_keep[:, : _left_x(w)] = True
    left_keep &= ~wall
    # 非人區域的左保護物用原片
    keep = left_keep & (a < 0.35)
    out[keep] = frame[keep]
    return out, (np.clip(a * 255, 0, 255)).astype(np.uint8)


def process_frame_plate(
    frame: np.ndarray, plate: np.ndarray
) -> tuple[np.ndarray, str]:
    out, _a = composite_person_on_plate(frame, plate)
    return out, "r19_bookshelf_person"


def clean_video_plate_person(
    src_mp4: Path,
    out_mp4: Path,
    *,
    log_cb: LogCb | None = None,
    max_sec: float | None = None,
    plate_path: Path | None = None,
) -> dict:
    log = log_cb or (lambda m: None)
    cap = cv2.VideoCapture(str(src_mp4))
    if not cap.isOpened():
        raise RuntimeError(f"無法開啟：{src_mp4}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ok, ref = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError("影片無幀")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    if plate_path and Path(plate_path).exists():
        plate = cv2.imread(str(plate_path))
        method = "cached_plate"
        log(f"使用既有背景板：{plate_path}")
    else:
        plate, method = build_background_plate(src_mp4, ref, log_cb=log)
        if plate_path:
            Path(plate_path).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(plate_path), plate)

    # 診斷圖
    dbg = Path(out_mp4).parent
    cv2.imwrite(str(dbg / "_r19_shelf_mask.jpg"), detect_right_bookshelf_mask(ref))
    cv2.imwrite(str(dbg / "_r19_wall_mask.jpg"), detect_left_wall_replace_mask(ref))
    cv2.imwrite(str(dbg / "_r19_plate.jpg"), plate)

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
    log(f"R19 扣人＋書櫃鏡像板開始（{method}）")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if limit is not None and idx >= limit:
                break
            composed, _ = composite_person_on_plate(frame, plate)
            ff.stdin.write(composed.tobytes())
            idx += 1
            if idx % 40 == 0:
                log(f"R19 進度 {idx} 幀…")
    finally:
        cap.release()
        try:
            ff.stdin.close()
        except Exception:
            pass
        ff.wait(timeout=180)
    if not out_mp4.exists() or idx == 0:
        raise RuntimeError("R19 合成失敗")
    log(f"R19 完成：{out_mp4.name}（{idx} 幀, {method}）")
    return {"frames": idx, "method": method, "out": str(out_mp4)}


def plate_mode_enabled() -> bool:
    return os.environ.get("FT_CLEAN_MODE", "").strip().lower() in (
        "plate",
        "person",
        "r18",
        "r19",
        "cutout",
    )
