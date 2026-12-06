# -*- coding: utf-8 -*-
"""集數載體去字卡（標題／字幕）→ 可當推論 A。

第六輪策略：
- 左櫃／右書櫃：銳利重繪後貼回（禁止在原圖糊補）
- 底字幕：LaMa 去字 → 袍面光影對齊（避免過暗／光影不一致）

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


def _subtitle_mask(bgr: np.ndarray) -> np.ndarray:
    """只抓底字幕（供 LaMa）；不含左右櫃。"""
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
    force[int(h * 0.895) : int(h * 0.998), int(w * 0.12) : int(w * 0.88)] = 255
    m = cv2.bitwise_or(text, force)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    return cv2.dilate(cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2), k, iterations=1)


def _right_title_mask(bgr: np.ndarray) -> np.ndarray:
    """右側豎字（若有）→ 之後整帶書櫃重繪會蓋掉，此遮罩僅供預覽。"""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    yellow = cv2.bitwise_or(
        cv2.inRange(hsv, (15, 70, 120), (45, 255, 255)),
        cv2.inRange(hsv, (10, 40, 160), (50, 255, 255)),
    )
    white = cv2.inRange(hsv, (0, 0, 170), (180, 80, 255))
    right = np.zeros((h, w), np.uint8)
    right[int(h * 0.02) : int(h * 0.78), int(w * 0.90) : w] = 255
    return cv2.dilate(cv2.bitwise_and(cv2.bitwise_or(yellow, white), right), np.ones((5, 5), np.uint8), 2)


def build_overlay_mask(bgr: np.ndarray) -> np.ndarray:
    """預覽用：字幕 + 右豎字 + 左／右重繪帶外框。"""
    h, w = bgr.shape[:2]
    m = _subtitle_mask(bgr)
    m = cv2.bitwise_or(m, _right_title_mask(bgr))
    # 標出重繪區（方便 QC）
    m[:, 0 : int(w * 0.15)] = np.maximum(m[:, 0 : int(w * 0.15)], 180)
    m[int(h * 0.02) : int(h * 0.78), int(w * 0.88) : w] = np.maximum(
        m[int(h * 0.02) : int(h * 0.78), int(w * 0.88) : w], 180
    )
    return m.astype(np.uint8)


def _sharpen(bgr: np.ndarray, amount: float = 1.35) -> np.ndarray:
    blur = cv2.GaussianBlur(bgr, (0, 0), 1.2)
    out = cv2.addWeighted(bgr, 1.0 + amount, blur, -amount, 0)
    return np.clip(out, 0, 255).astype(np.uint8)


def synthesize_left_wood(h: int, w_band: int, seed: int = 0) -> np.ndarray:
    """銳利直紋木櫃（莊嚴深色，禁止糊感）。"""
    rng = np.random.default_rng(seed)
    # 底板：深胡桃
    base = np.zeros((h, w_band, 3), np.float32)
    base[:] = (28, 42, 62)  # BGR
    # 垂直板條
    x = 0
    while x < w_band:
        plank = int(rng.integers(10, 18))
        tone = float(rng.uniform(-10, 14))
        highlight = float(rng.uniform(8, 22))
        for dx in range(plank):
            xx = x + dx
            if xx >= w_band:
                break
            # 板縫暗線
            edge = 1.0 if dx in (0, plank - 1) else 0.0
            v = tone - edge * 18
            # 右緣微亮（立體）
            if dx == plank - 2:
                v += highlight * 0.45
            base[:, xx, :] += v
        x += plank
    # 直向木紋噪訊（高頻，保持銳利）
    grain = rng.normal(0, 4.5, size=(h, 1, 1)).astype(np.float32)
    grain = np.repeat(grain, w_band, axis=1)
    # 細直紋
    fine = (np.arange(w_band)[None, :] * 0.7 + rng.normal(0, 1.0, size=(h, w_band))).astype(np.float32)
    fine = (np.sin(fine) * 3.0)[:, :, None]
    out = np.clip(base + grain + fine, 0, 255).astype(np.uint8)
    # 上下橫框
    cv2.rectangle(out, (0, 0), (w_band - 1, max(6, h // 40)), (18, 28, 40), -1)
    cv2.rectangle(out, (0, h - max(8, h // 35)), (w_band - 1, h - 1), (18, 28, 40), -1)
    return _sharpen(out, 1.5)


def synthesize_right_bookshelf(h: int, w_band: int, seed: int = 1) -> np.ndarray:
    """銳利書櫃重繪：層板 + 書脊色塊，莊嚴清楚、不糊。"""
    rng = np.random.default_rng(seed)
    canvas = np.zeros((h, w_band, 3), np.uint8)
    canvas[:] = (22, 32, 48)
    shelf_h = max(28, h // 7)
    y = int(h * 0.04)
    wood = (30, 48, 72)
    while y < int(h * 0.78):
        # 層板
        cv2.rectangle(canvas, (0, y), (w_band - 1, min(h - 1, y + 6)), wood, -1)
        # 書脊
        x = 3
        row_bottom = min(int(h * 0.78) - 2, y + shelf_h - 4)
        while x < w_band - 4:
            bw = int(rng.integers(7, 14))
            bh = int(rng.integers(shelf_h // 2, shelf_h - 8))
            color = (
                int(rng.integers(40, 210)),
                int(rng.integers(40, 180)),
                int(rng.integers(40, 160)),
            )
            y0 = row_bottom - bh
            cv2.rectangle(canvas, (x, y0), (min(w_band - 2, x + bw), row_bottom), color, -1)
            # 書脊高光邊（銳利）
            cv2.line(canvas, (x, y0), (x, row_bottom), (min(255, color[0] + 40),) * 3, 1)
            x += bw + int(rng.integers(1, 3))
        y += shelf_h
    # 玻璃門框感
    cv2.rectangle(canvas, (0, int(h * 0.03)), (w_band - 1, int(h * 0.78)), (40, 55, 75), 2)
    cv2.line(canvas, (w_band // 2, int(h * 0.03)), (w_band // 2, int(h * 0.78)), (40, 55, 75), 1)
    return _sharpen(canvas, 1.4)


def paste_band(dst: np.ndarray, patch: np.ndarray, x0: int, y0: int, y1: int, feather: int = 8) -> np.ndarray:
    out = dst.copy()
    h, w = out.shape[:2]
    ph, pw = patch.shape[:2]
    x1 = min(w, x0 + pw)
    y0c, y1c = max(0, y0), min(h, y1)
    use = patch[: y1c - y0c, : x1 - x0]
    out[y0c:y1c, x0:x1] = use
    # 水平羽化與原圖銜接（僅邊緣，不糊內部）
    for i in range(max(1, feather)):
        a = (i + 1) / (feather + 1)
        xl = x0 + i
        xr = x1 - 1 - i
        if 0 <= xl < w:
            out[y0c:y1c, xl] = (
                out[y0c:y1c, xl].astype(np.float32) * (1 - a * 0.35)
                + dst[y0c:y1c, xl].astype(np.float32) * (a * 0.35)
            ).astype(np.uint8)
        if 0 <= xr < w and xr != xl:
            out[y0c:y1c, xr] = (
                out[y0c:y1c, xr].astype(np.float32) * (1 - a * 0.25)
                + dst[y0c:y1c, xr].astype(np.float32) * (a * 0.25)
            ).astype(np.uint8)
    return out


def redraw_left_cabinet(bgr: np.ndarray, frame_idx: int = 0) -> np.ndarray:
    h, w = bgr.shape[:2]
    x1 = int(w * 0.15)
    wood = synthesize_left_wood(h, x1, seed=1000 + (frame_idx % 7))
    # 色調貼近原片左側平均（保持莊嚴一致）
    src = bgr[:, 0:x1].astype(np.float32)
    mean_s = src.reshape(-1, 3).mean(axis=0)
    mean_w = wood.reshape(-1, 3).mean(axis=0)
    scale = mean_s / np.maximum(mean_w, 1.0)
    scale = np.clip(scale, 0.75, 1.25)
    wood = np.clip(wood.astype(np.float32) * scale, 0, 255).astype(np.uint8)
    wood = _sharpen(wood, 1.2)
    return paste_band(bgr, wood, 0, 0, h, feather=10)


def redraw_right_bookshelf(bgr: np.ndarray, frame_idx: int = 0) -> np.ndarray:
    h, w = bgr.shape[:2]
    x0 = int(w * 0.88)
    band_w = w - x0
    y0, y1 = int(h * 0.02), int(h * 0.78)
    shelf = synthesize_right_bookshelf(y1 - y0, band_w, seed=2000 + (frame_idx % 5))
    # 對齊原片書櫃平均色
    src = bgr[y0:y1, x0:w].astype(np.float32)
    mean_s = src.reshape(-1, 3).mean(axis=0)
    mean_p = shelf.reshape(-1, 3).mean(axis=0)
    scale = np.clip(mean_s / np.maximum(mean_p, 1.0), 0.7, 1.3)
    shelf = np.clip(shelf.astype(np.float32) * scale, 0, 255).astype(np.uint8)
    shelf = _sharpen(shelf, 1.25)
    return paste_band(bgr, shelf, x0, y0, y1, feather=8)


def match_robe_lighting(original: np.ndarray, cleaned: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """去字區光影對齊：用字幕上方乾淨袍面做 LAB 均值／方差匹配，並避免過暗。"""
    if int(mask.sum()) == 0:
        return cleaned
    h, w = cleaned.shape[:2]
    ys, xs = np.where(mask > 0)
    if len(ys) < 20:
        return cleaned
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    # 參考帶：字幕區上方
    ref_y1 = max(0, y0 - 2)
    ref_y0 = max(0, ref_y1 - max(12, int(h * 0.06)))
    ref = original[ref_y0:ref_y1, max(0, x0) : min(w, x1)]
    if ref.size < 100:
        ref = original[max(0, y0 - 40) : y0, max(0, x0) : min(w, x1)]
    if ref.size < 100:
        return cleaned

    out = cleaned.copy()
    lab_o = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_r = cv2.cvtColor(ref, cv2.COLOR_BGR2LAB).astype(np.float32)
    tgt = lab_o.copy()
    m = mask > 0
    for c in range(3):
        src_vals = lab_o[:, :, c][m]
        ref_vals = lab_r[:, :, c].ravel()
        mu_s, sd_s = float(src_vals.mean()), float(src_vals.std() + 1e-6)
        mu_r, sd_r = float(ref_vals.mean()), float(ref_vals.std() + 1e-6)
        mapped = (lab_o[:, :, c] - mu_s) * (sd_r / sd_s) + mu_r
        # L 通道：若比參考暗，再抬一點
        if c == 0 and mu_s < mu_r - 3:
            mapped = mapped + (mu_r - mu_s) * 0.55
        tgt[:, :, c][m] = mapped[m]
    tgt = np.clip(tgt, 0, 255).astype(np.uint8)
    matched = cv2.cvtColor(tgt, cv2.COLOR_LAB2BGR)

    # 柔邊合成，避免硬邊
    mask_f = cv2.GaussianBlur(mask, (0, 0), 3).astype(np.float32) / 255.0
    mask_f = mask_f[..., None]
    blended = (matched.astype(np.float32) * mask_f + out.astype(np.float32) * (1.0 - mask_f)).astype(
        np.uint8
    )
    return blended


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
    """單幀：字幕 LaMa → 袍光影 → 左右銳利重繪貼回。"""
    h, w = frame.shape[:2]
    sub_m = _subtitle_mask(frame)
    cleaned, backend = inpaint_frame(frame, sub_m)
    if cleaned.shape[0] != h or cleaned.shape[1] != w:
        cleaned = cv2.resize(cleaned, (w, h), interpolation=cv2.INTER_LINEAR)
    cleaned = match_robe_lighting(frame, cleaned, sub_m)
    cleaned = redraw_left_cabinet(cleaned, frame_idx=frame_idx)
    cleaned = redraw_right_bookshelf(cleaned, frame_idx=frame_idx)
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
                backend_note = f"{backend}+sharp_redraw"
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
