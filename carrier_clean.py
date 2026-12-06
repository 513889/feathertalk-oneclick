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


def _sample_left_wood_colors(original: np.ndarray, x1: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """從原片左櫃非字區取木色（底／面／溝）。"""
    h, w = original.shape[:2]
    hsv = cv2.cvtColor(original, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, (12, 40, 100), (50, 255, 255))
    white = cv2.inRange(hsv, (0, 0, 170), (180, 80, 255))
    text = cv2.bitwise_or(yellow, white)
    zone = np.zeros((h, w), np.uint8)
    zone[:, :x1] = 255
    clean = cv2.bitwise_and(zone, cv2.bitwise_not(text))
    # 偏好中下段木紋（字較少）
    prefer = np.zeros((h, w), np.uint8)
    prefer[int(h * 0.55) : int(h * 0.88), :x1] = 255
    sample = cv2.bitwise_and(clean, prefer)
    if int(cv2.countNonZero(sample)) < 80:
        sample = clean
    pix = original[sample > 0]
    if pix.size == 0:
        base = np.array([28.0, 42.0, 62.0], np.float32)
    else:
        base = np.median(pix.astype(np.float32), axis=0)
    hi = np.clip(base * 1.22 + 8, 0, 255)
    lo = np.clip(base * 0.55, 0, 255)
    return base, hi, lo


def redraw_left_cabinet(original: np.ndarray, cleaned: np.ndarray) -> np.ndarray:
    """依斜度／亮度／色彩重繪左櫃豎向木紋並貼回（不用正面貼圖）。"""
    h, w = cleaned.shape[:2]
    x1 = int(w * 0.155)
    base, hi, lo = _sample_left_wood_colors(original, x1)
    canvas = np.zeros((h, x1, 3), np.float32)
    # 斜度：隨 y 往右傾（對應原片透視）
    slant = 10.0
    n_slats = max(10, x1 // 9)
    spacing = x1 / float(n_slats)
    xs = np.arange(x1, dtype=np.float32)[None, :]
    ys = np.arange(h, dtype=np.float32)[:, None]
    # 局部座標：扣掉斜移後的週期
    local = (xs - (ys / max(h - 1, 1)) * slant) % spacing
    # 溝在週期邊緣，面在中間
    edge = np.minimum(local, spacing - local)
    groove_w = max(1.2, spacing * 0.10)
    face = np.clip(edge / groove_w, 0.0, 1.0)
    # 垂直漸層（上略亮）
    vshade = 0.92 + 0.16 * (1.0 - ys / max(h - 1, 1))
    # 微木紋噪點
    rng = np.random.RandomState(20261206)
    grain = rng.normal(0.0, 4.5, size=(h, x1, 1)).astype(np.float32)
    for c in range(3):
        face_col = lo[c] + (hi[c] - lo[c]) * face
        mid = base[c] * 0.35 + face_col * 0.65
        canvas[:, :, c] = np.clip(mid * vshade + grain[:, :, 0], 0, 255)
    # 右側邊緣與畫面內柔和銜接
    synth = canvas.astype(np.uint8)
    out = cleaned.copy()
    # 上沿：保留天花板線附近原結構一點點（避免硬切）
    y_ceil = int(h * 0.04)
    alpha = np.ones((h, x1), np.float32)
    alpha[:y_ceil, :] *= np.linspace(0.35, 1.0, y_ceil, dtype=np.float32)[:, None]
    # 右緣羽化
    feather = min(14, x1 // 3)
    alpha[:, x1 - feather : x1] *= np.linspace(1.0, 0.15, feather, dtype=np.float32)[None, :]
    a3 = alpha[..., None]
    out[:, :x1] = (
        synth.astype(np.float32) * a3 + cleaned[:, :x1].astype(np.float32) * (1.0 - a3)
    ).astype(np.uint8)
    return out


def unify_black_sleeve(cleaned: np.ndarray) -> np.ndarray:
    """人物右手側（畫面左）黑袍：下半拉成與上半同色。"""
    h, w = cleaned.shape[:2]
    out = cleaned.copy()
    # 人物右手黑袍約在畫面左中
    x0, x1 = int(w * 0.16), int(w * 0.40)
    yu0, yu1 = int(h * 0.36), int(h * 0.70)
    yl0 = int(h * 0.78)

    upper = out[yu0:yu1, x0:x1]
    lab_u = cv2.cvtColor(upper, cv2.COLOR_BGR2LAB).astype(np.float32)
    # 取真正偏黑／深藍的像素當參考（避開蓮花畫、棕袈裟）
    Lu, au, bu = lab_u[:, :, 0], lab_u[:, :, 1], lab_u[:, :, 2]
    dark_u = (Lu < 48) & (np.abs(au - 128) < 18) & ((bu - au) < 10)
    if int(dark_u.sum()) < 40:
        dark_u = (Lu < 60) & ((bu - au) < 12)
    if int(dark_u.sum()) < 20:
        return out
    mu = lab_u[dark_u].mean(axis=0)  # L,a,b
    # 結構樣本：上半黑袍
    sample_ys, sample_xs = np.where(dark_u)
    lower = out[yl0:h, x0:x1]
    lab_l = cv2.cvtColor(lower, cv2.COLOR_BGR2LAB).astype(np.float32)
    Ll, al, bl = lab_l[:, :, 0], lab_l[:, :, 1], lab_l[:, :, 2]
    # 棕袈裟／木桌高光不碰
    is_brown = ((bl - al) > 8) & (Ll > 32) & (Ll < 95)
    is_bright = Ll > 85
    # 該變黑：偏亮／偏棕灰／髒色，但仍在袍區亮度範圍
    need = (~is_brown) & (~is_bright) & (
        (Ll > mu[0] + 6) | (np.abs(al - mu[1]) > 5) | (np.abs(bl - mu[2]) > 5) | ((bl - al) > 2)
    )
    # 也包含已偏暗但色相不對的泥色
    need |= (~is_brown) & (~is_bright) & (Ll < 70) & ((bl - al) > 1.5)
    if not np.any(need):
        return out

    fixed = lab_l.copy()
    # 先對齊均值
    fixed[:, :, 0][need] = np.clip(Ll[need] + (mu[0] - float(Ll[need].mean())), 0, 255)
    fixed[:, :, 1][need] = np.clip(al[need] + (mu[1] - float(al[need].mean())), 0, 255)
    fixed[:, :, 2][need] = np.clip(bl[need] + (mu[2] - float(bl[need].mean())), 0, 255)
    # 再壓到接近上半黑（避免仍偏亮）
    fixed[:, :, 0][need] = np.clip(fixed[:, :, 0][need] * 0.35 + mu[0] * 0.65, 0, mu[0] + 12)
    bgr_fix = cv2.cvtColor(np.clip(fixed, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)

    # 同 x 從上半黑袍借一點紋理
    tex = lower.copy()
    lh, lw = lower.shape[:2]
    for yy, xx in zip(*np.where(need)):
        j = int(sample_ys[np.argmin(np.abs(sample_xs - xx))])
        sy = int(sample_ys[np.clip(j, 0, len(sample_ys) - 1)])
        sx = int(sample_xs[np.clip(j, 0, len(sample_xs) - 1)])
        # 在 upper 內的相對座標
        tex[yy, xx] = upper[sy, sx]
    # 色＋紋混合
    mf = need.astype(np.float32)
    mf = cv2.GaussianBlur(mf, (0, 0), 1.2)
    mf = (mf / max(mf.max(), 1e-6))[..., None]
    blended = (
        bgr_fix.astype(np.float32) * 0.55 + tex.astype(np.float32) * 0.45
    )
    lower2 = (blended * mf + lower.astype(np.float32) * (1.0 - mf)).astype(np.uint8)
    out[yl0:h, x0:x1] = lower2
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
    """R9：R3 LaMa 袍字幕 → 右原片 → 左櫃重繪貼回 → 右手黑袍下半統一。"""
    del frame_idx
    h, w = frame.shape[:2]
    left_m = _left_title_mask(frame)
    sub_m = _subtitle_mask_r3(frame)
    # 字幕／左字送 LaMa；右永不進遮罩
    mask = cv2.bitwise_or(left_m, sub_m)
    mask[:, int(w * 0.86) :] = 0

    cleaned, backend = inpaint_frame(frame, mask)
    cleaned = _fix_lama_size(cleaned, h, w)

    keep = mask == 0
    cleaned[keep] = frame[keep]
    cleaned[:, int(w * 0.86) :] = frame[:, int(w * 0.86) :]

    # 左櫃：整帶重繪斜面木紋（依原片色／亮度）
    cleaned = redraw_left_cabinet(frame, cleaned)

    # 右手黑袍下半與上半同色
    cleaned = unify_black_sleeve(cleaned)

    # 右再鎖；字幕／左櫃區不回原片
    left_band = np.zeros((h, w), np.uint8)
    left_band[:, : int(w * 0.155)] = 255
    protect = (sub_m == 0) & (left_band == 0)
    cleaned[protect] = frame[protect]
    cleaned[:, int(w * 0.86) :] = frame[:, int(w * 0.86) :]
    # 黑袍修復在 protect 之後會被原片字幕蓋回 → 再修一次黑袍
    cleaned = unify_black_sleeve(cleaned)
    cleaned[:, int(w * 0.86) :] = frame[:, int(w * 0.86) :]

    return cleaned, f"{backend}+r9_leftredraw_blackfix"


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
