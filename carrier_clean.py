# -*- coding: utf-8 -*-
"""集數載體去字卡（標題／字幕）→ 可當推論 A。

第八輪（回到 R3 袍 + 右原片 + 左紋理）：
- 袍／底字幕：沿用 R3 LaMa（不另做亮暗硬調）
- 右邊：整片貼回原片（書櫃斜面完全不動）
- 左邊：只抹黃／白豎字（不用整條 force），讓斜面木紋自己留下再補洞

後端：FT_INPAINT_BACKEND=lama|propainter|opencv|auto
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
    """左側豎字（黃／白）— 貼字形，保留斜面木紋引導。"""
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


def _subtitle_mask_r3(bgr: np.ndarray) -> np.ndarray:
    """R3 風格底字幕遮罩（袍面去字用）。"""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 185), (180, 70, 255))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.dilate(cv2.Canny(gray, 60, 160), np.ones((3, 3), np.uint8), iterations=1)
    bright = cv2.inRange(gray, 195, 255)
    bottom = np.zeros((h, w), np.uint8)
    bottom[int(h * 0.86) : h, int(w * 0.12) : int(w * 0.88)] = 255
    textish = cv2.bitwise_and(cv2.bitwise_or(white, cv2.bitwise_and(bright, edges)), bottom)
    # R3 會把底帶也納入 bands；再補一條力保字幕區清乾淨
    force = np.zeros((h, w), np.uint8)
    force[int(h * 0.90) : h, int(w * 0.18) : int(w * 0.82)] = 255
    m = cv2.bitwise_or(textish, force)
    # 絕不碰到左右櫃
    m[:, : int(w * 0.16)] = 0
    m[:, int(w * 0.86) :] = 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    m = cv2.dilate(m, k, iterations=3)
    return m


def _left_texture_boost_mask(bgr: np.ndarray) -> np.ndarray:
    """左櫃：字遮罩略膨，供紋理還原（仍遠小於 R3 整條 force）。"""
    m = _left_title_mask(bgr)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    return cv2.dilate(m, k, iterations=1)


def build_overlay_mask(bgr: np.ndarray) -> np.ndarray:
    """R8：左字 + R3 字幕；右永遠不進遮罩。"""
    h, w = bgr.shape[:2]
    m = cv2.bitwise_or(_left_title_mask(bgr), _subtitle_mask_r3(bgr))
    m[:, int(w * 0.86) :] = 0
    return m


def _fix_lama_size(arr: np.ndarray, h: int, w: int) -> np.ndarray:
    if arr.shape[0] == h and arr.shape[1] == w:
        return arr
    sh, sw = arr.shape[:2]
    y0 = max(0, (sh - h) // 2)
    x0 = max(0, (sw - w) // 2)
    crop = arr[y0 : y0 + h, x0 : x0 + w]
    if crop.shape[0] == h and crop.shape[1] == w:
        return crop
    return cv2.resize(arr, (w, h), interpolation=cv2.INTER_LINEAR)


def restore_left_wood_texture(original: np.ndarray, cleaned: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """左斜面木紋還原：同柱上下借色 + 往內側推進，殘洞 TELEA。"""
    if int(mask.sum()) == 0:
        return cleaned
    h, w = cleaned.shape[:2]
    out = cleaned.copy()
    m = (mask > 0).astype(np.uint8)
    # 優先用「已去字但仍在左區」的 cleaned 當基底；缺洞再從 original 乾淨柱借
    base = cleaned.copy()
    ys, xs = np.where(m > 0)
    for x in np.unique(xs):
        clean_y = np.where(m[:, x] == 0)[0]
        # 也接受右鄰柱（更靠畫面內、常較乾淨）
        x_in = min(w - 1, x + 3)
        clean_in = np.where(m[:, x_in] == 0)[0]
        for y in np.where(m[:, x] > 0)[0]:
            donors = []
            if clean_y.size:
                j = int(np.argmin(np.abs(clean_y.astype(np.int32) - y)))
                donors.append(base[clean_y[j], x])
            if clean_in.size:
                j = int(np.argmin(np.abs(clean_in.astype(np.int32) - y)))
                donors.append(base[clean_in[j], x_in])
            if donors:
                out[y, x] = np.median(np.stack(donors, axis=0), axis=0).astype(np.uint8)
                m[y, x] = 0
    # 往內側推進
    cur_m = m.copy()
    for _ in range(24):
        donor = np.roll(out, -1, axis=1)
        donor_ok = np.roll((cur_m == 0).astype(np.uint8), -1, axis=1)
        take = (cur_m > 0) & (donor_ok > 0)
        if not np.any(take):
            break
        out[take] = donor[take]
        cur_m[take] = 0
    if int(cur_m.sum()) > 0:
        out = cv2.inpaint(out, (cur_m * 255).astype(np.uint8), 5, cv2.INPAINT_TELEA)
    # 非左字區回 cleaned（袍等已由 R3 LaMa 決定）
    keep = mask == 0
    out[keep] = cleaned[keep]
    # 輕銳化左補區
    sharp = cv2.addWeighted(out, 1.2, cv2.GaussianBlur(out, (0, 0), 1.0), -0.2, 0)
    sharp = np.clip(sharp, 0, 255).astype(np.uint8)
    mf = (cv2.GaussianBlur(mask, (0, 0), 1.0).astype(np.float32) / 255.0)[..., None]
    out = (sharp.astype(np.float32) * mf + out.astype(np.float32) * (1.0 - mf)).astype(np.uint8)
    out[keep] = cleaned[keep]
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


def process_frame(frame: np.ndarray, frame_idx: int = 0) -> tuple[np.ndarray, str]:
    """R8：R3 LaMa 袍字幕 → 右貼回原片 → 左木紋還原。"""
    del frame_idx
    h, w = frame.shape[:2]
    left_m = _left_title_mask(frame)
    sub_m = _subtitle_mask_r3(frame)
    mask = cv2.bitwise_or(left_m, sub_m)
    mask[:, int(w * 0.86) :] = 0

    cleaned, backend = inpaint_frame(frame, mask)
    cleaned = _fix_lama_size(cleaned, h, w)

    # 非遮罩回原片（保住中間／右細節）
    keep = mask == 0
    cleaned[keep] = frame[keep]

    # 右邊整片原片
    cleaned[:, int(w * 0.86) :] = frame[:, int(w * 0.86) :]

    # 左紋理還原（在 LaMa 結果上補強斜面木紋）
    left_boost = _left_texture_boost_mask(frame)
    left_boost[:, int(w * 0.16) :] = 0
    cleaned = restore_left_wood_texture(frame, cleaned, left_boost)

    # 再鎖一次右＋非字區
    cleaned[:, int(w * 0.86) :] = frame[:, int(w * 0.86) :]
    protect = (sub_m == 0) & (left_boost == 0)
    cleaned[protect] = frame[protect]
    cleaned[:, int(w * 0.86) :] = frame[:, int(w * 0.86) :]

    return cleaned, f"{backend}+r8_r3robe_rightorig_lefttex"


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
    used: dict[str, int] = {}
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
                backend_note = backend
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
        "backend": backend_note or "none",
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
