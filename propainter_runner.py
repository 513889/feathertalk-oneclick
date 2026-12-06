# -*- coding: utf-8 -*-
"""呼叫官方 sczhou/ProPainter 做時序去字卡。"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Callable

import cv2

LogCb = Callable[[str], None]


def propainter_root() -> Path | None:
    env = os.environ.get("FT_PROPAINTER_ROOT", "").strip()
    candidates = []
    if env:
        candidates.append(Path(env))
    here = Path(__file__).resolve().parent
    candidates.extend(
        [
            here / "ProPainter",
            here / "_deps_propainter" / "ProPainter",
            Path(r"D:\AI_Experiments\ProPainter"),
            Path(r"C:\pinokio\api\ProPainter"),
        ]
    )
    for p in candidates:
        if (p / "inference_propainter.py").exists():
            return p
    return None


def dump_frames_and_masks(
    src_mp4: Path,
    frames_dir: Path,
    masks_dir: Path,
    build_mask,
    *,
    max_sec: float | None = None,
    log_cb: LogCb | None = None,
) -> tuple[int, float, int, int]:
    log = log_cb or (lambda m: None)
    frames_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)
    for p in list(frames_dir.glob("*")) + list(masks_dir.glob("*")):
        p.unlink()
    cap = cv2.VideoCapture(str(src_mp4))
    if not cap.isOpened():
        raise RuntimeError(f"無法開啟：{src_mp4}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    limit = int(max_sec * fps) if max_sec else None
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if limit is not None and idx >= limit:
                break
            mask = build_mask(frame)
            name = f"{idx:05d}.png"
            cv2.imwrite(str(frames_dir / name), frame)
            cv2.imwrite(str(masks_dir / name), mask)
            idx += 1
            if idx % 50 == 0:
                log(f"ProPainter 匯出幀 {idx}…")
    finally:
        cap.release()
    return idx, fps, w, h


def run_propainter(
    src_mp4: Path,
    out_mp4: Path,
    build_mask,
    *,
    log_cb: LogCb | None = None,
    max_sec: float | None = None,
    work_dir: Path | None = None,
    fp16: bool = True,
    mask_dilation: int = 2,
    height: int = -1,
    width: int = -1,
) -> dict:
    log = log_cb or (lambda m: None)
    root = propainter_root()
    if root is None:
        raise RuntimeError("找不到 ProPainter（設 FT_PROPAINTER_ROOT 或放到 D:\\AI_Experiments\\ProPainter）")

    work = work_dir or (out_mp4.parent / "_propainter_work")
    if work.exists():
        shutil.rmtree(work, ignore_errors=True)
    frames_dir = work / "frames"
    masks_dir = work / "masks"
    results_dir = work / "results"

    n, fps, w, h = dump_frames_and_masks(
        src_mp4, frames_dir, masks_dir, build_mask, max_sec=max_sec, log_cb=log
    )
    if n == 0:
        raise RuntimeError("沒有可處理幀")

    # 僅當長邊 >960 才縮；960x540 等級維持原尺寸以保櫃紋／袍面細節
    if height < 0 and width < 0 and max(h, w) > 960:
        if w >= h:
            width = 960
            height = max(8, (int(h * 960 / w) // 8) * 8)
        else:
            height = 960
            width = max(8, (int(w * 960 / h) // 8) * 8)
        log(f"ProPainter 為省顯存縮至 {width}x{height}（原 {w}x{h}）")
    elif height < 0 and width < 0:
        # 對齊 8 的倍數（ProPainter 需求），不額外縮小
        width = max(8, (w // 8) * 8)
        height = max(8, (h // 8) * 8)
        if width != w or height != h:
            log(f"ProPainter 對齊 8：{width}x{height}（原 {w}x{h}）")

    py = os.environ.get("FT_PROPAINTER_PYTHON", "").strip() or os.environ.get("FT_PYTHON", "") or "python"
    cmd = [
        py,
        str(root / "inference_propainter.py"),
        "--video",
        str(frames_dir),
        "--mask",
        str(masks_dir),
        "--output",
        str(results_dir),
        "--save_fps",
        str(int(round(fps)) or 25),
        "--mask_dilation",
        str(mask_dilation),
        "--neighbor_length",
        "10",
        "--ref_stride",
        "10",
        "--subvideo_length",
        "60",
    ]
    if fp16:
        cmd.append("--fp16")
    if height > 0 and width > 0:
        cmd.extend(["--height", str(height), "--width", str(width)])

    log(f"去字卡後端：propainter（{root}）")
    env = os.environ.copy()
    # 確保能 import model.*
    env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        cmd,
        cwd=str(root),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        tail = (proc.stdout or "")[-1500:] + "\n" + (proc.stderr or "")[-2000:]
        raise RuntimeError(f"ProPainter 失敗 code={proc.returncode}\n{tail}")

    # results/<dirname>/inpaint_out.mp4
    outs = list(results_dir.rglob("inpaint_out.mp4"))
    if not outs:
        raise RuntimeError(f"ProPainter 無輸出：{results_dir}")
    src_out = outs[0]
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    # 放大回原解析度（若有縮）
    if height > 0 and width > 0 and (height != h or width != w):
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-i",
                str(src_out),
                "-an",
                "-vf",
                f"scale={w}:{h}:flags=lanczos",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                str(out_mp4),
            ],
            check=True,
        )
    else:
        shutil.copy2(src_out, out_mp4)

    log(f"去字卡完成：{out_mp4.name} frames={n} backend=propainter")
    return {
        "src": str(src_mp4),
        "out": str(out_mp4),
        "frames": n,
        "backend": "propainter",
        "propainter_root": str(root),
        "process_size": [width, height] if width > 0 else [w, h],
        "stdout_tail": (proc.stdout or "")[-800:],
    }
