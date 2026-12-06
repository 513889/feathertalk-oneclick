# -*- coding: utf-8 -*-
"""集數載體去字卡（標題／字幕）→ 可當推論 A。

後端優先序（FT_INPAINT_BACKEND 可覆寫）：
1) ProPainter（時序，幾乎無痕）
2) simple-lama-inpainting（LaMa，GPU）
3) OpenCV TELEA/NS 後備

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


def preferred_backend() -> str:
    """propainter | lama | opencv | auto"""
    v = os.environ.get("FT_INPAINT_BACKEND", "auto").strip().lower()
    return v or "auto"


def _enlighten_bands(h: int, w: int) -> np.ndarray:
    """搜尋帶：左側含黃字內欄；底字幕；右側豎字。不整片強制塗掉。"""
    m = np.zeros((h, w), np.uint8)
    m[:, 0 : int(w * 0.155)] = 255
    m[int(h * 0.05) : int(h * 0.70), int(w * 0.91) : w] = 255
    m[int(h * 0.90) : h, int(w * 0.15) : int(w * 0.85)] = 255
    return m


def build_overlay_mask(bgr: np.ndarray) -> np.ndarray:
    """只遮「像字」的像素，保留櫃紋／書櫃／袍面（交給 ProPainter 時序補）。"""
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
    bright = cv2.inRange(gray, 200, 255)
    left = np.zeros((h, w), np.uint8)
    left[:, 0 : int(w * 0.155)] = 255
    bottom = np.zeros((h, w), np.uint8)
    bottom[int(h * 0.90) : h, int(w * 0.15) : int(w * 0.85)] = 255
    right = np.zeros((h, w), np.uint8)
    right[int(h * 0.05) : int(h * 0.70), int(w * 0.91) : w] = 255
    # 左側：黃／白字 + 高亮邊緣（不整條 force，避免櫃紋被抹）
    left_text = cv2.bitwise_and(
        cv2.bitwise_or(yellow, cv2.bitwise_or(white, cv2.bitwise_and(bright, edges))),
        left,
    )
    bottom_text = cv2.bitwise_and(cv2.bitwise_or(white, cv2.bitwise_and(bright, edges)), bottom)
    right_text = cv2.bitwise_and(cv2.bitwise_or(yellow, white), right)
    textish = cv2.bitwise_or(left_text, cv2.bitwise_or(bottom_text, right_text))
    textish = cv2.bitwise_and(textish, bands)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    textish = cv2.morphologyEx(textish, cv2.MORPH_CLOSE, k, iterations=2)
    textish = cv2.dilate(textish, k, iterations=2)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(textish, 8)
    clean = np.zeros_like(textish)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= 25:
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
    """對影片去字卡。優先 ProPainter 時序；否則逐幀 LaMa／OpenCV。"""
    log = log_cb or (lambda m: None)
    want = preferred_backend()
    if want in ("auto", "propainter"):
        try:
            from propainter_runner import propainter_root, run_propainter

            if propainter_root() is not None:
                return run_propainter(
                    Path(src_mp4),
                    Path(out_mp4),
                    build_overlay_mask,
                    log_cb=log,
                    max_sec=max_sec,
                    work_dir=Path(out_mp4).parent / "_propainter_work",
                    fp16=True,
                    mask_dilation=2,
                )
            if want == "propainter":
                raise RuntimeError("FT_INPAINT_BACKEND=propainter 但找不到 ProPainter 安裝")
            log("ProPainter 未安裝，改用逐幀 LaMa／OpenCV")
        except Exception as e:
            if want == "propainter":
                raise
            log(f"ProPainter 不可用（{e}），改用逐幀後備")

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
    used = {"lama": 0, "opencv": 0, "none": 0, "propainter": 0}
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
