# -*- coding: utf-8 -*-
"""綠幕正面半身 A ＋ 靜態背景圖 → 乾淨載體（不含標題字卡）。

加強：軟邊 alpha、去綠溢色、短時序平滑，減輕暗袍邊緣鋸齒閃爍。
"""
from __future__ import annotations

import collections
import subprocess
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

LogCb = Callable[[str], None]


def _green_screen_mask(bgr: np.ndarray) -> np.ndarray:
    """回傳 float32 screen 機率 0..1（1=綠幕／應變透明）。"""
    b = bgr[..., 0].astype(np.float32)
    g = bgr[..., 1].astype(np.float32)
    r = bgr[..., 2].astype(np.float32)
    # 經典色差鍵：G 高於 R/B 才當綠幕（暗袍幾乎不進）
    diff = g - np.maximum(r, b)
    screen = np.clip((diff - 18.0) / 55.0, 0.0, 1.0)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s = hsv[..., 0], hsv[..., 1]
    h_gate = ((h > 40.0) & (h < 95.0) & (s > 40.0)).astype(np.float32)
    screen = screen * (0.35 + 0.65 * h_gate)
    screen = np.clip(screen, 0.0, 1.0)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    u8 = (screen * 255.0).astype(np.uint8)
    u8 = cv2.morphologyEx(u8, cv2.MORPH_CLOSE, k, iterations=2)
    u8 = cv2.morphologyEx(u8, cv2.MORPH_OPEN, k, iterations=1)
    return u8.astype(np.float32) / 255.0


def _fg_alpha_from_screen(screen: np.ndarray) -> np.ndarray:
    """screen=綠幕 → alpha=前景不透明度；邊緣多羽化。"""
    # 先略侵蝕綠幕（擴前景）再大羽化，吃掉壓縮鋸齒
    u8 = (np.clip(screen, 0, 1) * 255).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    u8 = cv2.erode(u8, k, iterations=1)  # 綠幕收縮 → 前景略脹，蓋住毛邊
    soft = cv2.GaussianBlur(u8, (0, 0), 2.8).astype(np.float32) / 255.0
    soft = cv2.GaussianBlur(soft, (0, 0), 1.6)
    alpha = 1.0 - soft  # 前景
    return np.clip(alpha, 0.0, 1.0)


def _despill(bgr: np.ndarray, screen: np.ndarray) -> np.ndarray:
    """邊緣去綠溢色：把偏綠像素的 G 往 R/B 拉。"""
    out = bgr.astype(np.float32)
    b, g, r = out[..., 0], out[..., 1], out[..., 2]
    # 邊緣帶（部分透明）才強去溢
    edge = np.clip(screen * 2.5, 0.0, 1.0)[..., None]
    max_rb = np.maximum(r, b)
    g2 = np.minimum(g, max_rb * 1.05)
    g_new = g * (1.0 - edge[..., 0]) + g2 * edge[..., 0]
    out[..., 1] = g_new
    return np.clip(out, 0, 255).astype(np.uint8)


def composite_frame(
    person_bgr: np.ndarray,
    bg_bgr: np.ndarray,
    *,
    prev_alpha: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    h, w = person_bgr.shape[:2]
    if bg_bgr.shape[0] != h or bg_bgr.shape[1] != w:
        bg = cv2.resize(bg_bgr, (w, h), interpolation=cv2.INTER_AREA)
    else:
        bg = bg_bgr
    screen = _green_screen_mask(person_bgr)
    alpha = _fg_alpha_from_screen(screen)
    if prev_alpha is not None and prev_alpha.shape == alpha.shape:
        # 時序平滑：降袍邊閃爍
        alpha = 0.55 * alpha + 0.45 * prev_alpha
    # 雙次去溢色，壓暗袍綠邊閃爍
    person = _despill(person_bgr, np.clip(screen * 1.8, 0.0, 1.0))
    person = _despill(person, np.clip(screen * 1.2, 0.0, 1.0))
    alpha = cv2.GaussianBlur(alpha, (0, 0), 2.0)
    alpha = np.clip(alpha, 0.0, 1.0)
    a = alpha[..., None]
    out = (person.astype(np.float32) * a + bg.astype(np.float32) * (1.0 - a)).astype(np.uint8)
    return out, alpha


def composite_greenscreen_to_bg(
    greenscreen_mp4: Path,
    background_image: Path,
    out_mp4: Path,
    *,
    log_cb: LogCb | None = None,
    max_sec: float | None = None,
    out_fps: float | None = 25.0,
) -> Path:
    """逐幀去綠幕貼靜態背景，輸出無聲 mp4（預設轉 25fps 對齊管線）。"""
    log = log_cb or (lambda m: None)
    bg = cv2.imread(str(background_image))
    if bg is None:
        raise ValueError(f"無法讀取背景圖：{background_image}")

    cap = cv2.VideoCapture(str(greenscreen_mp4))
    if not cap.isOpened():
        raise RuntimeError(f"無法開啟綠幕影片：{greenscreen_mp4}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 29.97)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)
    write_fps = float(out_fps) if out_fps else src_fps
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{w}x{h}", "-r", str(write_fps),
            "-i", "-",
            "-an",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
            str(out_mp4),
        ],
        stdin=subprocess.PIPE,
    )
    assert ff.stdin is not None
    limit = int(max_sec * src_fps) if max_sec else None
    idx = 0
    written = 0
    prev_alpha: np.ndarray | None = None
    # 29.97→25：依時間抽幀，避免整段加速
    next_t = 0.0
    step = 1.0 / write_fps
    log(f"綠幕合成開始：{greenscreen_mp4.name} × {background_image.name} → {write_fps:.2f}fps")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = idx / src_fps
            idx += 1
            if limit is not None and idx > limit:
                break
            if t + 1e-6 < next_t:
                continue
            composed, prev_alpha = composite_frame(frame, bg, prev_alpha=prev_alpha)
            ff.stdin.write(composed.tobytes())
            written += 1
            next_t += step
            if written % 50 == 0:
                log(f"綠幕合成進度 {written} 幀…")
    finally:
        cap.release()
        try:
            ff.stdin.close()
        except Exception:
            pass
        ff.wait(timeout=120)
    if not out_mp4.exists() or written == 0:
        raise RuntimeError("綠幕合成失敗：無輸出幀")
    log(f"綠幕合成完成：{out_mp4.name}（{written} 幀）")
    return out_mp4
