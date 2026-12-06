# -*- coding: utf-8 -*-
"""集數載體去字卡（標題／字幕）→ 可當推論 A。

第七／八輪策略（尊重斜面透視）：
- 右書櫃：預設完全不動（除非確認黃字豎排）
- 左櫃：只抹字，用斜面鄰域複製還原（禁止正面貼圖／避免 LaMa 亂補透視）
- 底字幕：LaMa 去字 → 袍下半對齊上半並略偏暗

後端：FT_INPAINT_BACKEND=lama|propainter|opencv|auto（auto=lama，僅用於字幕）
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
    """左側豎字（黃／白），盡量貼字形，少膨脹以保留斜面木紋引導。"""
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
    left[:, 0 : int(w * 0.155)] = 255
    m = cv2.bitwise_and(cv2.bitwise_or(yellow, white), left)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=1)
    m = cv2.dilate(m, k, iterations=1)
    return m


def _right_title_mask(bgr: np.ndarray) -> np.ndarray:
    """右側僅在「明確黃字豎排」時才動；書櫃原片預設全保留。"""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # 只要黃，不要白（書脊／反光常被誤判）
    yellow = cv2.bitwise_or(
        cv2.inRange(hsv, (18, 90, 140), (40, 255, 255)),
        cv2.inRange(hsv, (15, 70, 160), (42, 255, 255)),
    )
    right = np.zeros((h, w), np.uint8)
    right[int(h * 0.02) : int(h * 0.70), int(w * 0.92) : w] = 255
    m = cv2.bitwise_and(yellow, right)
    # 需要有一定垂直連通才當字，否則當書脊雜訊
    if int(cv2.countNonZero(m)) < 80:
        return np.zeros((h, w), np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros_like(m)
    for i in range(1, num):
        x, y, bw, bh, area = stats[i]
        if area < 40:
            continue
        if bh >= max(18, int(bw * 1.6)):  # 豎長
            keep[labels == i] = 255
    if int(cv2.countNonZero(keep)) < 80:
        return np.zeros((h, w), np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.dilate(keep, k, iterations=1)


def _subtitle_mask(bgr: np.ndarray) -> np.ndarray:
    """底字幕：只蓋中央袍面，避開左右斜櫃。"""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    white = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 0, 170), (180, 90, 255)),
        cv2.inRange(hsv, (0, 0, 145), (180, 45, 255)),
    )
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.dilate(cv2.Canny(gray, 50, 150), np.ones((3, 3), np.uint8), iterations=1)
    bright = cv2.inRange(gray, 185, 255)
    # 中央帶，避開左右櫃
    x0, x1 = int(w * 0.26), int(w * 0.74)
    bottom = np.zeros((h, w), np.uint8)
    bottom[int(h * 0.86) : h, x0:x1] = 255
    text = cv2.bitwise_and(cv2.bitwise_or(white, cv2.bitwise_and(bright, edges)), bottom)
    text = cv2.dilate(text, np.ones((7, 7), np.uint8), iterations=2)
    force = np.zeros((h, w), np.uint8)
    force[int(h * 0.905) : int(h * 0.995), int(w * 0.30) : int(w * 0.70)] = 255
    m = cv2.bitwise_or(text, force)
    # 再保險：左右 18% 永不進字幕遮罩
    m[:, : int(w * 0.18)] = 0
    m[:, int(w * 0.82) :] = 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    return cv2.dilate(cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=1), k, iterations=1)


def build_overlay_mask(bgr: np.ndarray) -> np.ndarray:
    return cv2.bitwise_or(
        _subtitle_mask(bgr),
        cv2.bitwise_or(_left_title_mask(bgr), _right_title_mask(bgr)),
    )


def slant_restore_region(bgr: np.ndarray, mask: np.ndarray, *, bias_x: int = 1) -> np.ndarray:
    """斜面櫃還原：同柱木紋上下借色＋往內側推進，最後 TELEA 補殘洞。"""
    if int(mask.sum()) == 0:
        return bgr
    h, w = bgr.shape[:2]
    m = (mask > 0).astype(np.uint8)
    out = bgr.copy()
    # 1) 同 x 柱：用最近的乾淨 y 填（保留豎向木紋／斜線連續）
    ys, xs = np.where(m > 0)
    for x in np.unique(xs):
        col_mask = m[:, x] > 0
        clean = np.where(m[:, x] == 0)[0]
        if clean.size < 3:
            continue
        for y in np.where(col_mask)[0]:
            j = int(np.argmin(np.abs(clean.astype(np.int32) - y)))
            # 略往內側借一點，強化斜面連續
            x2 = int(np.clip(x + (2 if bias_x >= 0 else -2), 0, w - 1))
            if m[clean[j], x2] == 0:
                out[y, x] = bgr[clean[j], x2]
            else:
                out[y, x] = bgr[clean[j], x]
            m[y, x] = 0
    # 2) 殘洞：往內側逐步推進
    cur_m = m.copy()
    for _ in range(28):
        if bias_x >= 0:
            donor = np.roll(out, -1, axis=1)
            donor_ok = np.roll((cur_m == 0).astype(np.uint8), -1, axis=1)
        else:
            donor = np.roll(out, 1, axis=1)
            donor_ok = np.roll((cur_m == 0).astype(np.uint8), 1, axis=1)
        take = (cur_m > 0) & (donor_ok > 0)
        if not np.any(take):
            break
        out[take] = donor[take]
        cur_m[take] = 0
    if int(cur_m.sum()) > 0:
        out = cv2.inpaint(out, (cur_m * 255).astype(np.uint8), 4, cv2.INPAINT_TELEA)
    keep = mask == 0
    out[keep] = bgr[keep]
    return out


def match_robe_lighting(original: np.ndarray, cleaned: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """袍下半硬對齊上半：目標 = 上半 L − 10，硬貼後只羽化邊緣。"""
    del original
    if int(mask.sum()) == 0:
        return cleaned
    h, w = cleaned.shape[:2]
    out = cleaned.copy()
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32)

    uy0, uy1 = int(h * 0.52), int(h * 0.78)
    ux0, ux1 = int(w * 0.30), int(w * 0.70)
    upper = np.zeros((h, w), np.uint8)
    upper[uy0:uy1, ux0:ux1] = 255
    upper = cv2.bitwise_and(upper, cv2.bitwise_not(mask))
    if int(upper.sum()) < 200:
        ys = np.where(mask > 0)[0]
        y0 = int(ys.min()) if len(ys) else int(h * 0.85)
        upper = np.zeros((h, w), np.uint8)
        upper[max(0, y0 - int(h * 0.12)) : y0, ux0:ux1] = 255

    m = mask > 0
    u = upper > 0
    mu_u = float(lab[:, :, 0][u].mean())
    mu_m = float(lab[:, :, 0][m].mean())
    target = mu_u - 10.0
    lab[:, :, 0][m] = np.clip(lab[:, :, 0][m] + (target - mu_m), 0, 255)
    for c in (1, 2):
        mu_uc = float(lab[:, :, c][u].mean())
        mu_mc = float(lab[:, :, c][m].mean())
        lab[:, :, c][m] = np.clip(lab[:, :, c][m] + (mu_uc - mu_mc), 0, 255)

    matched = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    hard = out.copy()
    hard[m] = matched[m]
    # 只羽化遮罩邊緣，避免中心亮度被軟混合拉回
    edge = cv2.subtract(cv2.dilate(mask, np.ones((3, 3), np.uint8), 1), cv2.erode(mask, np.ones((3, 3), np.uint8), 1))
    if int(edge.sum()) > 0:
        ef = cv2.GaussianBlur(edge, (0, 0), 1.0).astype(np.float32) / 255.0
        ef = ef[..., None]
        hard = (matched.astype(np.float32) * ef + hard.astype(np.float32) * (1.0 - ef)).astype(np.uint8)
        hard[m & (edge == 0)] = matched[m & (edge == 0)]
    return hard


def _gentle_sharpen_masked(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if int(mask.sum()) == 0:
        return bgr
    sharp = cv2.addWeighted(bgr, 1.2, cv2.GaussianBlur(bgr, (0, 0), 1.0), -0.2, 0)
    sharp = np.clip(sharp, 0, 255).astype(np.uint8)
    m = (cv2.GaussianBlur(mask, (0, 0), 1.0).astype(np.float32) / 255.0)[..., None]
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


def inpaint_lama(bgr: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, str]:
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
    """單幀：左斜面還原、右盡量原片、字幕 LaMa、袍下半偏暗對齊上半。"""
    del frame_idx
    h, w = frame.shape[:2]
    left_m = _left_title_mask(frame)
    right_m = _right_title_mask(frame)
    sub_m = _subtitle_mask(frame)

    out = frame.copy()
    # 左右：斜面鄰域還原（不用 LaMa，避免正面亂補）
    if int(left_m.sum()) > 0:
        out = slant_restore_region(out, left_m, bias_x=+1)
    if int(right_m.sum()) > 0:
        out = slant_restore_region(out, right_m, bias_x=-1)
    else:
        # 明確保證右書櫃像素＝原片
        out[:, int(w * 0.88) :] = frame[:, int(w * 0.88) :]

    # 字幕：LaMa（或 opencv）
    sub_cleaned, backend = inpaint_lama(out, sub_m)
    # LaMa 常 pad 到 8 的倍數：置中裁回，避免拉伸改變光影
    if sub_cleaned.shape[0] != h or sub_cleaned.shape[1] != w:
        sh, sw = sub_cleaned.shape[:2]
        y0 = max(0, (sh - h) // 2)
        x0 = max(0, (sw - w) // 2)
        crop = sub_cleaned[y0 : y0 + h, x0 : x0 + w]
        if crop.shape[0] == h and crop.shape[1] == w:
            sub_cleaned = crop
        else:
            sub_cleaned = cv2.resize(sub_cleaned, (w, h), interpolation=cv2.INTER_LINEAR)
    # 只在字幕遮罩內採用
    sm = sub_m > 0
    out[sm] = sub_cleaned[sm]
    # 非字幕／非左字區回原片（右已保證）
    protect = (sub_m == 0) & (left_m == 0) & (right_m == 0)
    out[protect] = frame[protect]
    # 右再鎖一次
    if int(right_m.sum()) == 0:
        out[:, int(w * 0.88) :] = frame[:, int(w * 0.88) :]

    out = match_robe_lighting(frame, out, sub_m)
    out = _gentle_sharpen_masked(out, left_m)
    note = f"{backend}+slant_restore"
    return out, note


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
    used = {"lama": 0, "opencv": 0, "none": 0, "lama+slant_restore": 0, "opencv+slant_restore": 0}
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
