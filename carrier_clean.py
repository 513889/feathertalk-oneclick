# -*- coding: utf-8 -*-
"""集數載體去字卡（標題／字幕）→ 可當推論 A。

後端優先序：
1) simple-lama-inpainting（LaMa，GPU）
2) OpenCV TELEA/NS 後備

管線開關：
- 環境變數 FT_CLEAN_CATALOG_A=1
- 或函式參數 clean_overlays=True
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


def _enlighten_bands(h: int, w: int) -> np.ndarray:
    """左側標題欄加寬到 ~16%，含黃字內欄；底字幕帶略上移。"""
    m = np.zeros((h, w), np.uint8)
    m[:, 0 : int(w * 0.16)] = 255
    m[int(h * 0.05) : int(h * 0.70), int(w * 0.91) : w] = 255
    m[int(h * 0.86) : h, int(w * 0.12) : int(w * 0.88)] = 255
    return m


def build_overlay_mask(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    bands = _enlighten_bands(h, w)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    yellow = cv2.bitwise_or(
        cv2.inRange(hsv, (15, 70, 120), (45, 255, 255)),
        cv2.inRange(hsv, (10, 40, 160), (50, 255, 255)),
    )
    white = cv2.inRange(hsv, (0, 0, 185), (180, 70, 255))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.dilate(cv2.Canny(gray, 60, 160), np.ones((3, 3), np.uint8), iterations=1)
    bright = cv2.inRange(gray, 195, 255)
    left = np.zeros((h, w), np.uint8)
    left[:, 0 : int(w * 0.16)] = 255
    bottom = np.zeros((h, w), np.uint8)
    bottom[int(h * 0.86) : h, int(w * 0.12) : int(w * 0.88)] = 255
    right = np.zeros((h, w), np.uint8)
    right[int(h * 0.05) : int(h * 0.70), int(w * 0.91) : w] = 255
    # 左側整條標題帶強制納入（黃字常落在 9%~16% 區，純 yellow∩left 會漏）
    left_force = np.zeros((h, w), np.uint8)
    left_force[int(h * 0.02) : int(h * 0.92), 0 : int(w * 0.145)] = 255
    textish = cv2.bitwise_or(
        cv2.bitwise_and(cv2.bitwise_or(yellow, white), left),
        cv2.bitwise_and(cv2.bitwise_or(white, cv2.bitwise_and(bright, edges)), bottom),
    )
    textish = cv2.bitwise_or(textish, left_force)
    textish = cv2.bitwise_or(textish, cv2.bitwise_and(cv2.bitwise_or(yellow, white), right))
    textish = cv2.bitwise_and(textish, bands)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    textish = cv2.morphologyEx(textish, cv2.MORPH_CLOSE, k, iterations=2)
    textish = cv2.dilate(textish, k, iterations=4)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(textish, 8)
    clean = np.zeros_like(textish)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= 30:
            clean[labels == i] = 255
    return clean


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
    lama = _get_lama()
    if lama is not None:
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


def clean_video_overlays(
    src_mp4: Path,
    out_mp4: Path,
    *,
    log_cb: LogCb | None = None,
    max_sec: float | None = None,
    every_n: int = 1,
) -> dict:
    """對影片逐幀去字卡。max_sec 僅用於短驗證。"""
    log = log_cb or (lambda m: None)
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
    used = {"lama": 0, "opencv": 0, "none": 0}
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
            mask = build_overlay_mask(frame)
            cleaned, backend = inpaint_frame(frame, mask)
            used[backend] = used.get(backend, 0) + 1
            if not backend_note and backend != "none":
                backend_note = backend
                log(f"去字卡後端：{backend}")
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
        "backend": backend_note or ("opencv" if used.get("opencv") else "none"),
        "counts": used,
        "lama_error": _LAMA_ERR,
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
) -> Path:
    if not clean_overlays_enabled(clean_overlays):
        return src
    out = jdir / "infer_carrier_cleaned.mp4"
    log_cb(f"去字卡開啟：將抹除標題／字幕後當推論載體（{label}）")
    clean_video_overlays(src, out, log_cb=log_cb)
    return out if out.exists() else src
