# -*- coding: utf-8 -*-
"""集數載體去字卡（標題／字幕）→ 可當推論 A。

第七輪策略（尊重斜面透視）：
- 左右櫃／書櫃：保留原片斜面幾何，只抹字（禁止正面貼圖）
- 底字幕：LaMa 去字 → 袍下半光影對齊上半（勿過亮）

後端：FT_INPAINT_BACKEND=lama|propainter|opencv|auto（auto=lama）
開關：FT_CLEAN_CATALOG_A=1 或 clean_overlays=True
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
    v = os.environ.get("FT_INPAINT_BACKEND", "auto").strip().lower()
    return v or "auto"


def _left_title_mask(bgr: np.ndarray) -> np.ndarray:
    """左側豎字（黃／白），緊貼字形以保留斜面櫃體。"""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    yellow = cv2.bitwise_or(
        cv2.inRange(hsv, (15, 70, 120), (45, 255, 255)),
        cv2.inRange(hsv, (10, 40, 160), (50, 255, 255)),
    )
    white = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 0, 175), (180, 85, 255)),
        cv2.inRange(hsv, (0, 0, 150), (180, 45, 255)),
    )
    left = np.zeros((h, w), np.uint8)
    left[:, 0 : int(w * 0.16)] = 255
    m = cv2.bitwise_and(cv2.bitwise_or(yellow, white), left)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    m = cv2.dilate(m, k, iterations=2)
    return m


def _right_title_mask(bgr: np.ndarray) -> np.ndarray:
    """右側豎字（若有）；無字則全黑，完整保留斜面書櫃。"""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    yellow = cv2.bitwise_or(
        cv2.inRange(hsv, (15, 70, 120), (45, 255, 255)),
        cv2.inRange(hsv, (10, 40, 160), (50, 255, 255)),
    )
    white = cv2.inRange(hsv, (0, 0, 175), (180, 80, 255))
    right = np.zeros((h, w), np.uint8)
    right[int(h * 0.02) : int(h * 0.78), int(w * 0.90) : w] = 255
    m = cv2.bitwise_and(cv2.bitwise_or(yellow, white), right)
    if int(m.sum()) == 0:
        return m
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return cv2.dilate(cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2), k, iterations=2)


def _subtitle_mask(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    white = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 0, 170), (180, 90, 255)),
        cv2.inRange(hsv, (0, 0, 145), (180, 45, 255)),
    )
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.dilate(cv2.Canny(gray, 50, 150), np.ones((3, 3), np.uint8), iterations=1)
    bright = cv2.inRange(gray, 185, 255)
    bottom = np.zeros((h, w), np.uint8)
    bottom[int(h * 0.84) : h, int(w * 0.10) : int(w * 0.90)] = 255
    text = cv2.bitwise_and(cv2.bitwise_or(white, cv2.bitwise_and(bright, edges)), bottom)
    text = cv2.dilate(text, np.ones((9, 9), np.uint8), iterations=2)
    force = np.zeros((h, w), np.uint8)
    force[int(h * 0.90) : int(h * 0.995), int(w * 0.14) : int(w * 0.86)] = 255
    m = cv2.bitwise_or(text, force)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    return cv2.dilate(cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2), k, iterations=1)


def build_overlay_mask(bgr: np.ndarray) -> np.ndarray:
    return cv2.bitwise_or(
        _subtitle_mask(bgr),
        cv2.bitwise_or(_left_title_mask(bgr), _right_title_mask(bgr)),
    )


def match_robe_lighting(original: np.ndarray, cleaned: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """袍下半對齊上半光影：以下半過亮為主，把 L 均值壓向上半。"""
    if int(mask.sum()) == 0:
        return cleaned
    h, w = cleaned.shape[:2]
    out = cleaned.copy()
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32)

    # 上半袍（參考）：字幕上方的胸口／腹部
    uy0, uy1 = int(h * 0.52), int(h * 0.78)
    ux0, ux1 = int(w * 0.28), int(w * 0.72)
    upper = np.zeros((h, w), np.uint8)
    upper[uy0:uy1, ux0:ux1] = 255
    upper = cv2.bitwise_and(upper, cv2.bitwise_not(mask))
    if int(upper.sum()) < 200:
        # fallback：遮罩上方帶
        ys, xs = np.where(mask > 0)
        y0 = int(ys.min()) if len(ys) else int(h * 0.85)
        upper = np.zeros((h, w), np.uint8)
        upper[max(0, y0 - int(h * 0.12)) : y0, ux0:ux1] = 255

    m = mask > 0
    u = upper > 0
    mu_u = float(lab[:, :, 0][u].mean())
    mu_m = float(lab[:, :, 0][m].mean())
    # 下半相對上半的亮度差；過亮就壓暗，過暗略抬（但不超過上半）
    delta = mu_u - mu_m
    # 略偏暗 2，避免「測上半後下半仍顯亮」
    delta -= 2.0
    lab[:, :, 0][m] = np.clip(lab[:, :, 0][m] + delta, 0, 255)

    # a/b 也往上半靠，減少色塊感
    for c in (1, 2):
        mu_uc = float(lab[:, :, c][u].mean())
        mu_mc = float(lab[:, :, c][m].mean())
        lab[:, :, c][m] = np.clip(lab[:, :, c][m] + (mu_uc - mu_mc) * 0.85, 0, 255)

    matched = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    # 結構只取 cleaned，避免原圖字幕回流
    struct = cv2.bilateralFilter(out, 5, 30, 30)
    mixed = cv2.addWeighted(matched, 0.88, struct, 0.12, 0)
    mask_f = cv2.GaussianBlur(mask, (0, 0), 2.0).astype(np.float32) / 255.0
    mask_f = mask_f[..., None]
    return (mixed.astype(np.float32) * mask_f + out.astype(np.float32) * (1.0 - mask_f)).astype(np.uint8)


def _gentle_sharpen_masked(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """只在補洞區輕微銳化，不整片糊補、不換透視。"""
    if int(mask.sum()) == 0:
        return bgr
    sharp = cv2.addWeighted(bgr, 1.25, cv2.GaussianBlur(bgr, (0, 0), 1.0), -0.25, 0)
    sharp = np.clip(sharp, 0, 255).astype(np.uint8)
    m = (cv2.GaussianBlur(mask, (0, 0), 1.2).astype(np.float32) / 255.0)[..., None]
    return (sharp.astype(np.float32) * m + bgr.astype(np.float32) * (1.0 - m)).astype(np.uint8)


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


def process_frame(frame: np.ndarray, frame_idx: int = 0) -> tuple[np.ndarray, str]:
    """單幀：只抹字（保斜面）→ 袍光影對齊上半。"""
    del frame_idx  # 保留簽名相容
    h, w = frame.shape[:2]
    left_m = _left_title_mask(frame)
    right_m = _right_title_mask(frame)
    sub_m = _subtitle_mask(frame)
    mask = cv2.bitwise_or(sub_m, cv2.bitwise_or(left_m, right_m))
    cleaned, backend = inpaint_frame(frame, mask)
    if cleaned.shape[0] != h or cleaned.shape[1] != w:
        cleaned = cv2.resize(cleaned, (w, h), interpolation=cv2.INTER_LINEAR)
    # 非字區強制回原片，徹底保住斜面櫃／書櫃透視與清晰度
    keep = mask == 0
    cleaned[keep] = frame[keep]
    cleaned = match_robe_lighting(frame, cleaned, sub_m)
    cleaned = _gentle_sharpen_masked(cleaned, cv2.bitwise_or(left_m, right_m))
    return cleaned, backend


def clean_video_overlays(
    src_mp4: Path,
    out_mp4: Path,
    *,
    log_cb: LogCb | None = None,
    max_sec: float | None = None,
    every_n: int = 1,
) -> dict:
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
            cleaned, backend = process_frame(frame, frame_idx=idx)
            used[backend] = used.get(backend, 0) + 1
            if not backend_note:
                backend_note = f"{backend}+keep_perspective"
                log(f"去字卡後端：{backend_note}")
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
