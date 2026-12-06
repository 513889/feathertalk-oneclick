# -*- coding: utf-8 -*-
"""集數載體去字卡（標題／字幕）→ 可當推論 A。

後端優先序（FT_INPAINT_BACKEND 可覆寫）：
1) simple-lama-inpainting（LaMa，預設／auto）
2) ProPainter（僅 FT_INPAINT_BACKEND=propainter）
3) OpenCV TELEA/NS 後備

遮罩策略（第三輪底＋第五輪強化）：
- 左櫃／右書櫃：整帶強制重繪（不追求還原原紋，直接重畫乾淨背景）
- 底字幕：白字偵測＋強制字幕帶，袍面不得留字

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
    """propainter | lama | opencv | auto（auto=lama）"""
    v = os.environ.get("FT_INPAINT_BACKEND", "auto").strip().lower()
    return v or "auto"


def build_overlay_mask(bgr: np.ndarray) -> np.ndarray:
    """第三輪底：左櫃整帶重繪、右僅抹字、底字幕強制清乾淨。"""
    h, w = bgr.shape[:2]
    m = np.zeros((h, w), np.uint8)

    # 左櫃：整帶強制重繪（稍後用木紋橫向複製，避免 LaMa 糊帶）
    m[int(h * 0.01) : int(h * 0.96), 0 : int(w * 0.15)] = 255

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    yellow = cv2.bitwise_or(
        cv2.inRange(hsv, (15, 70, 120), (45, 255, 255)),
        cv2.inRange(hsv, (10, 40, 160), (50, 255, 255)),
    )
    white = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 0, 170), (180, 90, 255)),
        cv2.inRange(hsv, (0, 0, 145), (180, 45, 255)),
    )
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.dilate(cv2.Canny(gray, 50, 150), np.ones((3, 3), np.uint8), iterations=1)
    bright = cv2.inRange(gray, 185, 255)

    # 右書櫃：只抹黃／白豎字，不整帶重繪（避免毁掉書脊／盆栽）
    right = np.zeros((h, w), np.uint8)
    right[int(h * 0.02) : int(h * 0.75), int(w * 0.90) : w] = 255
    right_text = cv2.bitwise_and(cv2.bitwise_or(yellow, white), right)
    right_text = cv2.dilate(right_text, np.ones((5, 5), np.uint8), iterations=2)
    m = cv2.bitwise_or(m, right_text)

    # 底字幕：白字／描邊 + 強制字幕帶（袍面不得留字）
    bottom = np.zeros((h, w), np.uint8)
    bottom[int(h * 0.84) : h, int(w * 0.10) : int(w * 0.90)] = 255
    bottom_text = cv2.bitwise_and(cv2.bitwise_or(white, cv2.bitwise_and(bright, edges)), bottom)
    bottom_text = cv2.dilate(bottom_text, np.ones((9, 9), np.uint8), iterations=2)
    bottom_force = np.zeros((h, w), np.uint8)
    bottom_force[int(h * 0.895) : int(h * 0.998), int(w * 0.12) : int(w * 0.88)] = 255
    m = cv2.bitwise_or(m, bottom_text)
    m = cv2.bitwise_or(m, bottom_force)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    m = cv2.dilate(m, k, iterations=2)
    return m


def redraw_left_cabinet(bgr: np.ndarray) -> np.ndarray:
    """左櫃索性重繪：取更右側乾淨木紋直條（避開黃字），中位合成後橫向舖滿。"""
    h, w = bgr.shape[:2]
    x1 = int(w * 0.15)
    # 0.15 附近仍可能貼著黃字描邊；改取 ~0.18–0.22 香爐側木紋
    xd0 = min(w - 8, int(w * 0.18))
    xd1 = min(w, int(w * 0.22))
    donor = bgr[:, xd0:xd1].astype(np.float32)
    col = np.median(donor, axis=1, keepdims=True)
    # 加一點直向紋理變化，避免死平板
    noise = (donor[:, :1] - col) * 0.35
    strip = np.repeat(col + noise, x1, axis=1)
    strip = np.clip(strip, 0, 255).astype(np.uint8)
    out = bgr.copy()
    out[:, 0:x1] = strip
    feather = max(6, int(w * 0.012))
    for i in range(feather):
        a = (i + 1) / (feather + 1)
        x = x1 - feather + i
        if 0 <= x < w:
            out[:, x] = (
                out[:, x].astype(np.float32) * (1 - a) + bgr[:, x].astype(np.float32) * a
            ).astype(np.uint8)
    return out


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
    """對影片去字卡。預設 LaMa；僅明確指定才走 ProPainter。"""
    log = log_cb or (lambda m: None)
    want = preferred_backend()
    if want == "propainter":
        from propainter_runner import propainter_root, run_propainter

        if propainter_root() is None:
            raise RuntimeError("FT_INPAINT_BACKEND=propainter 但找不到 ProPainter 安裝")
        return run_propainter(
            Path(src_mp4),
            Path(out_mp4),
            build_overlay_mask,
            log_cb=log,
            max_sec=max_sec,
            work_dir=Path(out_mp4).parent / "_propainter_work",
            fp16=True,
            mask_dilation=1,
        )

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
            # 左櫃不用 LaMa 糊帶：改木紋橫向重繪
            cleaned = redraw_left_cabinet(cleaned)
            used[backend] = used.get(backend, 0) + 1
            if not backend_note and backend != "none":
                backend_note = backend
                log(f"去字卡後端：{backend}+left_redraw")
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
