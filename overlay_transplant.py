# -*- coding: utf-8 -*-
"""驗證線：把 B 畫面指定區（預設僅下方字幕）移植到對嘴成片 C。

量產線不走此模組——量產改由全新字幕／字卡與 UI 拖拉框決定位置。
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np

from media_utils import run_cmd
from rules import OUTPUT_AUDIO_SR, TARGET_FPS, TARGET_HEIGHT, TARGET_WIDTH

LogCb = Callable[[str], None]

# 驗證預設：只貼下方字幕。左／右標題需明確指定才貼。
DEFAULT_REGIONS = ("bottom",)
VALID_REGIONS = frozenset({"bottom", "left", "right"})

FFMPEG_BT709 = [
    "-colorspace", "bt709",
    "-color_primaries", "bt709",
    "-color_trc", "bt709",
    "-color_range", "tv",
]


def _norm_regions(regions: Iterable[str] | str | None) -> tuple[str, ...]:
    if regions is None:
        return DEFAULT_REGIONS
    if isinstance(regions, str):
        parts = [p.strip().lower() for p in regions.replace("+", ",").split(",") if p.strip()]
    else:
        parts = [str(p).strip().lower() for p in regions if str(p).strip()]
    out = []
    for p in parts:
        if p in ("all", "left+bottom", "full"):
            out.extend(["left", "bottom"])
        elif p in VALID_REGIONS:
            out.append(p)
        elif p in ("title", "titles", "left_title"):
            out.append("left")
        elif p in ("sub", "subtitle", "subs"):
            out.append("bottom")
    # 去重保序
    seen = set()
    uniq = []
    for p in out:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    return tuple(uniq) if uniq else DEFAULT_REGIONS


def _overlay_mask(bgr: np.ndarray, regions: tuple[str, ...]) -> np.ndarray:
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, (18, 80, 120), (40, 255, 255))
    white = cv2.inRange(hsv, (0, 0, 180), (180, 60, 255))
    mask = np.zeros((h, w), np.uint8)
    if "left" in regions:
        left = int(w * 0.22)
        mask[:, :left] = yellow[:, :left]
    if "right" in regions:
        right0 = int(w * 0.78)
        mask[:, right0:] = np.maximum(mask[:, right0:], yellow[:, right0:])
        mask[:, right0:] = np.maximum(mask[:, right0:], white[:, right0:])
    if "bottom" in regions:
        bot0 = int(h * 0.82)
        mask[bot0:, :] = np.maximum(mask[bot0:, :], white[bot0:, :])
    return cv2.dilate(mask, np.ones((3, 3), np.uint8), 1)


def estimate_face_luma_gain(src_bgr: np.ndarray, ref_bgr: np.ndarray) -> float:
    """用中央臉區 Y 均值估增益，把 src 拉近 ref（B）。"""
    def face_y(img: np.ndarray) -> float:
        h, w = img.shape[:2]
        face = img[int(h * 0.18) : int(h * 0.62), int(w * 0.30) : int(w * 0.70)]
        y = cv2.cvtColor(face, cv2.COLOR_BGR2YUV)[:, :, 0].astype(np.float32)
        return float(y.mean()) + 1e-3

    gain = face_y(ref_bgr) / face_y(src_bgr)
    return float(np.clip(gain, 0.85, 1.25))


def apply_luma_gain(bgr: np.ndarray, gain: float) -> np.ndarray:
    if abs(gain - 1.0) < 0.008:
        return bgr
    yuv = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV).astype(np.float32)
    yuv[:, :, 0] = np.clip(yuv[:, :, 0] * gain, 0, 255)
    return cv2.cvtColor(yuv.astype(np.uint8), cv2.COLOR_YUV2BGR)


def match_video_brightness_to_ref(
    src_mp4: Path,
    ref_mp4: Path,
    out_mp4: Path,
    *,
    sample_times: tuple[float, ...] = (5.0, 30.0, 120.0, 300.0),
    log_cb: LogCb | None = None,
) -> tuple[Path, float]:
    """整段把 src 亮度對齊 ref（用數個時間點臉區均值）。保留音軌與 bt709。"""
    src_mp4, ref_mp4, out_mp4 = Path(src_mp4), Path(ref_mp4), Path(out_mp4)
    gains = []
    for t in sample_times:
        cap_s = cv2.VideoCapture(str(src_mp4))
        cap_r = cv2.VideoCapture(str(ref_mp4))
        cap_s.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        cap_r.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok_s, fr_s = cap_s.read()
        ok_r, fr_r = cap_r.read()
        cap_s.release()
        cap_r.release()
        if ok_s and ok_r:
            if fr_r.shape[:2] != fr_s.shape[:2]:
                fr_r = cv2.resize(fr_r, (fr_s.shape[1], fr_s.shape[0]), interpolation=cv2.INTER_AREA)
            gains.append(estimate_face_luma_gain(fr_s, fr_r))
    gain = float(np.median(gains)) if gains else 1.0
    gain = float(np.clip(gain, 0.85, 1.25))
    if log_cb:
        log_cb(f"亮度對齊增益={gain:.4f}（樣本={len(gains)}）")
    run_cmd(
        [
            "ffmpeg", "-v", "error", "-y",
            "-i", str(src_mp4),
            "-vf", f"lutyuv=y='val*{gain:.6f}'",
            "-c:v", "libx264", "-preset", "fast", "-crf", "17",
            "-pix_fmt", "yuv420p",
            *FFMPEG_BT709,
            "-c:a", "copy",
            "-movflags", "+faststart",
            str(out_mp4),
        ],
        timeout=3600,
    )
    return out_mp4, gain


def _paint_black_plates(frame: np.ndarray, regions: tuple[str, ...]) -> np.ndarray:
    """先鋪黑底（黑帶／黑區），再貼 B 字幕像素，避免殘字透底。"""
    out = frame.copy()
    h, w = out.shape[:2]
    if "bottom" in regions:
        bot0 = int(h * 0.82)
        out[bot0:, :] = 0
    if "left" in regions:
        left = int(w * 0.22)
        out[:, :left] = 0
    if "right" in regions:
        right0 = int(w * 0.78)
        out[:, right0:] = 0
    return out


def _extract_bottom_subtitle_alpha(fr_b: np.ndarray) -> np.ndarray:
    """從 B 下方字幕區（y: 82%..98.5%）透明擷取白字＋黑邊框，過濾非字幕反光。

    回傳 float32 alpha mask (h, w, 1)，範圍 [0.0, 1.0]。
    """
    h, w = fr_b.shape[:2]
    alpha_full = np.zeros((h, w, 1), dtype=np.float32)
    y0, y1 = int(h * 0.82), int(h * 0.985)
    x0, x1 = int(w * 0.05), int(w * 0.95)
    roi = fr_b[y0:y1, x0:x1]
    if roi.size == 0:
        return alpha_full

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    white_core = ((hsv[:, :, 1] <= 75) & (hsv[:, :, 2] >= 165)).astype(np.uint8) * 255
    dark_stroke = (hsv[:, :, 2] <= 105).astype(np.uint8) * 255

    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(white_core, connectivity=8)
    valid_white = np.zeros_like(white_core)
    max_ch_h = max(12, int(h * 0.11))
    max_ch_w = max(12, int(w * 0.12))
    k3 = np.ones((3, 3), np.uint8)
    rh, rw = white_core.shape

    for lbl in range(1, n_lbl):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if area < 6 or cw > max_ch_w or ch > max_ch_h:
            continue
        bx = max(0, int(stats[lbl, cv2.CC_STAT_LEFT]) - 3)
        by = max(0, int(stats[lbl, cv2.CC_STAT_TOP]) - 3)
        bx2 = min(rw, int(stats[lbl, cv2.CC_STAT_LEFT]) + cw + 3)
        by2 = min(rh, int(stats[lbl, cv2.CC_STAT_TOP]) + ch + 3)
        comp = (labels[by:by2, bx:bx2] == lbl).astype(np.uint8) * 255
        ring = cv2.dilate(comp, k3, iterations=1)
        ring[comp > 0] = 0
        ring_n = int(np.count_nonzero(ring))
        if ring_n == 0:
            continue
        dark_hits = int(np.count_nonzero(ring & dark_stroke[by:by2, bx:bx2]))
        if dark_hits / ring_n >= 0.15:
            valid_white[by:by2, bx:bx2][comp > 0] = 255

    if int(np.count_nonzero(valid_white)) < 40:
        return alpha_full

    core_dil = cv2.dilate(valid_white, k3, iterations=1)
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    stroke_band = cv2.dilate(valid_white, k7, iterations=1) & dark_stroke
    full_glyph = np.maximum(core_dil, stroke_band)
    blurred = cv2.GaussianBlur(full_glyph.astype(np.float32), (3, 3), 0.6)
    alpha_roi = np.maximum(core_dil.astype(np.float32), blurred) / 255.0
    alpha_full[y0:y1, x0:x1, 0] = np.clip(alpha_roi, 0.0, 1.0)
    return alpha_full


def transplant_b_overlays_onto_c(
    c_mp4: Path,
    b_mp4: Path,
    out_mp4: Path,
    *,
    regions: Iterable[str] | str | None = None,
    match_brightness: bool = False,
    black_plate: bool = False,
    log_cb: LogCb | None = None,
) -> Path:
    """把 B 下方字幕透明（或可選黑底）移植到成片 C；保留 C 原背景與色調。"""
    c_mp4, b_mp4, out_mp4 = Path(c_mp4), Path(b_mp4), Path(out_mp4)
    regs = _norm_regions(regions)
    if log_cb:
        log_cb(
            f"移植 B 指定區到 C… regions={'+'.join(regs)} "
            f"black_plate={black_plate} brightness_match={match_brightness}"
        )

    # 先貼字幕，再對 B 做亮度對齊（避免貼字前對齊後又被重編碼壓暗）
    cap_c = cv2.VideoCapture(str(c_mp4))
    cap_b = cv2.VideoCapture(str(b_mp4))
    if not cap_c.isOpened() or not cap_b.isOpened():
        raise RuntimeError("無法開啟 C 或 B 以移植字幕")

    fps = float(cap_c.get(cv2.CAP_PROP_FPS) or TARGET_FPS)
    w = int(cap_c.get(cv2.CAP_PROP_FRAME_WIDTH) or TARGET_WIDTH)
    h = int(cap_c.get(cv2.CAP_PROP_FRAME_HEIGHT) or TARGET_HEIGHT)
    # 避免 OpenCV mp4v 中間檔把銳度打掉：改走 ffmpeg rawvideo pipe 直出 h264
    import subprocess

    tmp_mux = out_mp4.with_suffix(".ovr_mux.mp4")
    encode_target = tmp_mux if match_brightness else out_mp4
    ff_cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{w}x{h}", "-r", f"{fps:.6f}",
        "-i", "-",
        "-i", str(c_mp4),
        "-map", "0:v:0", "-map", "1:a:0?",
        "-c:v", "libx264", "-preset", "fast", "-crf", "15",
        "-pix_fmt", "yuv420p",
        *FFMPEG_BT709,
        "-c:a", "aac", "-ar", str(OUTPUT_AUDIO_SR), "-ac", "1", "-b:a", "192k",
        "-shortest", "-movflags", "+faststart",
        str(encode_target),
    ]
    proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    n = 0
    err_b = b""
    non_bot_regs = tuple(r for r in regs if r != "bottom")
    try:
        while True:
            ok_c, fr_c = cap_c.read()
            if not ok_c:
                break
            ok_b, fr_b = cap_b.read()
            if not ok_b:
                out = fr_c
            else:
                if fr_b.shape[1] != w or fr_b.shape[0] != h:
                    fr_b = cv2.resize(fr_b, (w, h), interpolation=cv2.INTER_AREA)
                if black_plate:
                    out = _paint_black_plates(fr_c, regs)
                    m = _overlay_mask(fr_b, regs)
                    if int(np.count_nonzero(m)) > 80:
                        out[m > 0] = fr_b[m > 0]
                else:
                    out = fr_c.copy()
                    if non_bot_regs:
                        m = _overlay_mask(fr_b, non_bot_regs)
                        if int(np.count_nonzero(m)) > 80:
                            out[m > 0] = fr_b[m > 0]
                    if "bottom" in regs:
                        alpha = _extract_bottom_subtitle_alpha(fr_b)
                        if float(alpha.max()) > 0.0:
                            out = np.clip(
                                fr_b.astype(np.float32) * alpha + out.astype(np.float32) * (1.0 - alpha),
                                0,
                                255,
                            ).astype(np.uint8)
            assert proc.stdin is not None
            proc.stdin.write(np.ascontiguousarray(out).tobytes())
            n += 1
            if log_cb and n % 500 == 0:
                log_cb(f"字幕移植進度 {n} 格…")
    finally:
        if proc.stdin:
            try:
                proc.stdin.close()
            except Exception:
                pass
        try:
            _out, err_b = proc.communicate(timeout=3600)
        except Exception:
            proc.kill()
            _out, err_b = proc.communicate()
        cap_c.release()
        cap_b.release()
        if proc.returncode not in (0, None):
            raise RuntimeError(
                f"字幕移植 ffmpeg 失敗 code={proc.returncode}: "
                f"{(err_b or b'').decode('utf-8', 'ignore')[:500]}"
            )

    if match_brightness:
        match_video_brightness_to_ref(tmp_mux, b_mp4, out_mp4, log_cb=log_cb)
        try:
            tmp_mux.unlink(missing_ok=True)
        except Exception:
            pass
    if log_cb:
        log_cb(f"字幕移植完成：{out_mp4.name}（{n} 格，regions={'+'.join(regs)}）")
    return out_mp4
