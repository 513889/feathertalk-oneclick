# -*- coding: utf-8 -*-
"""把 A／C 的清晰度、銳利度、亮度對齊對照片 B。

目標（人話）：看起來跟 B 一樣清楚、一樣銳、一樣亮。
不做膚色／唇色臆測加飽和——同集談話鏡下那些本來就接近；
人眼讀成「蒼白暗淡」主要是 A／C 太軟（Laplacian ≪ B）。
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from media_utils import run_cmd
from rules import OUTPUT_AUDIO_SR

LogCb = Callable[[str], None]

FFMPEG_BT709 = [
    "-colorspace", "bt709",
    "-color_primaries", "bt709",
    "-color_trc", "bt709",
    "-color_range", "tv",
]


def _face_roi(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    return bgr[int(h * 0.18) : int(h * 0.62), int(w * 0.30) : int(w * 0.70)]


def _roi_stats(bgr: np.ndarray) -> dict[str, float]:
    face = _face_roi(bgr)
    face_hsv = cv2.cvtColor(face, cv2.COLOR_BGR2HSV).astype(np.float32)
    face_lab = cv2.cvtColor(face, cv2.COLOR_BGR2LAB).astype(np.float32)
    face_y = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sharp = float(cv2.Laplacian(face_y, cv2.CV_32F).var())
    return {
        "face_L": float(face_lab[:, :, 0].mean()),
        "face_V": float(face_hsv[:, :, 2].mean()),
        "face_std": float(face_y.std()),
        "sharp": sharp,
    }


def _sample_stats(mp4: Path, times: tuple[float, ...]) -> dict[str, float] | None:
    """只採談話半身鏡；經文字卡（超高銳度）與過均畫面剔除。"""
    cap = cv2.VideoCapture(str(mp4))
    if not cap.isOpened():
        return None
    rows: list[dict[str, float]] = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
        ok, fr = cap.read()
        if not ok:
            continue
        face = _face_roi(fr)
        if face.size < 100:
            continue
        st = _roi_stats(fr)
        # 經文全頁：邊緣極多 → Laplacian 暴衝；或臉區對比過低
        if st["face_std"] < 12.0 or st["sharp"] > 400.0:
            continue
        rows.append(st)
    cap.release()
    if not rows:
        return None
    keys = rows[0].keys()
    return {k: float(np.median([r[k] for r in rows])) for k in keys}


def estimate_look_params(
    src_mp4: Path,
    ref_mp4: Path,
    *,
    sample_times: tuple[float, ...] = (5.0, 15.0, 30.0, 45.0, 90.0, 120.0, 150.0),
) -> dict[str, float]:
    """估 ffmpeg 參數：銳化量、亮度、對比。飽和固定 1.0。"""
    src_s = _sample_stats(Path(src_mp4), sample_times)
    ref_s = _sample_stats(Path(ref_mp4), sample_times)
    if not src_s or not ref_s:
        return {
            "brightness": 0.015,
            "contrast": 1.05,
            "unsharp": 1.35,
            "gamma": 0.98,
            "src_sharp": 0.0,
            "ref_sharp": 0.0,
            "src_V": 0.0,
            "ref_V": 0.0,
        }

    sharp_ratio = ref_s["sharp"] / max(src_s["sharp"], 1.0)
    # 軟很多時加重銳化；已接近則輕觸
    if sharp_ratio >= 4.0:
        unsharp = 1.85
    elif sharp_ratio >= 3.0:
        unsharp = 1.65
    elif sharp_ratio >= 2.0:
        unsharp = 1.40
    elif sharp_ratio >= 1.35:
        unsharp = 1.10
    elif sharp_ratio >= 1.10:
        unsharp = 0.75
    else:
        unsharp = 0.35
    unsharp = float(np.clip(unsharp, 0.25, 2.0))

    v_ratio = ref_s["face_V"] / max(src_s["face_V"], 1.0)
    # ffmpeg eq brightness 約 -1..1；軟圖常略暗，給一點地板
    brightness = float(
        np.clip((v_ratio - 1.0) * 0.85 + (0.012 if sharp_ratio >= 2.0 else 0.0), -0.05, 0.08)
    )
    contrast = float(
        np.clip(
            1.0
            + (ref_s["face_L"] - src_s["face_L"]) / 140.0
            + (0.04 if sharp_ratio >= 2.5 else 0.0),
            0.97,
            1.14,
        )
    )
    # 略降 gamma → 中間調提亮，人眼讀成「比較亮」
    gamma = float(np.clip(1.0 - max(0.0, (v_ratio - 1.0)) * 0.35 - (0.02 if sharp_ratio >= 2.5 else 0.0), 0.90, 1.02))

    return {
        "brightness": brightness,
        "contrast": contrast,
        "unsharp": unsharp,
        "gamma": gamma,
        "src_sharp": src_s["sharp"],
        "ref_sharp": ref_s["sharp"],
        "src_V": src_s["face_V"],
        "ref_V": ref_s["face_V"],
        "src_L": src_s["face_L"],
        "ref_L": ref_s["face_L"],
    }


def match_look_to_ref(
    src_mp4: Path,
    ref_mp4: Path,
    out_mp4: Path,
    *,
    log_cb: LogCb | None = None,
    force: bool | None = None,
) -> tuple[Path, dict[str, float]]:
    """整段把 src 清晰度／銳利度／亮度對齊 ref，保留音軌。"""
    src_mp4, ref_mp4, out_mp4 = Path(src_mp4), Path(ref_mp4), Path(out_mp4)
    enabled = os.environ.get("FT_MATCH_LOOK_TO_B", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )
    if force is not None:
        enabled = bool(force)
    if not enabled:
        if log_cb:
            log_cb("略過對齊 B 清晰／銳利／亮度（FT_MATCH_LOOK_TO_B=0）")
        if src_mp4.resolve() != out_mp4.resolve():
            run_cmd(["ffmpeg", "-v", "error", "-y", "-i", str(src_mp4), "-c", "copy", str(out_mp4)], timeout=600)
        return out_mp4, {"skipped": 1.0}

    params = estimate_look_params(src_mp4, ref_mp4)
    if log_cb:
        log_cb(
            "對齊 B 清晰／銳利／亮度："
            f"unsharp={params['unsharp']:.2f} contrast={params['contrast']:.3f} "
            f"bright={params['brightness']:+.3f} gamma={params['gamma']:.3f} "
            f"(sharp {params.get('src_sharp', 0):.0f}→目標≈{params.get('ref_sharp', 0):.0f}; "
            f"V {params.get('src_V', 0):.0f}→{params.get('ref_V', 0):.0f})"
        )

    # 只動曝光／對比／銳化；飽和度不動
    # 雙段 unsharp：主銳化 + 輕微細銳，把軟圖拉近 B
    u = params["unsharp"]
    u2 = float(np.clip(u * 0.35, 0.2, 0.85))
    vf = (
        f"eq=saturation=1.0:"
        f"contrast={params['contrast']:.4f}:"
        f"brightness={params['brightness']:.4f}:"
        f"gamma={params['gamma']:.4f},"
        f"unsharp=7:7:{u:.3f}:7:7:0.0,"
        f"unsharp=3:3:{u2:.3f}:3:3:0.0"
    )
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    run_cmd(
        [
            "ffmpeg", "-v", "error", "-y",
            "-i", str(src_mp4),
            "-vf", vf,
            "-c:v", "libx264", "-preset", "fast", "-crf", "15",
            "-pix_fmt", "yuv420p",
            *FFMPEG_BT709,
            "-c:a", "aac", "-ar", str(OUTPUT_AUDIO_SR), "-ac", "1", "-b:a", "192k",
            "-movflags", "+faststart",
            str(out_mp4),
        ],
        timeout=3600,
    )
    return out_mp4, params
