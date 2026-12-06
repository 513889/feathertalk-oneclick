# -*- coding: utf-8 -*-
"""第二輪驗證：LaMa（若可用）去字卡短片 + 前後對照幀。"""
from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

from carrier_clean import clean_video_overlays, build_overlay_mask, inpaint_frame

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "_qc_erase_round2"
OUT.mkdir(parents=True, exist_ok=True)


def grab(mp4: Path, t: float, out: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.2f}", "-i", str(mp4), "-frames:v", "1", str(out)],
        check=True,
        timeout=60,
    )


def main() -> None:
    src = ROOT / "teachers" / "gao" / "A_carrier.mp4"
    if not src.exists():
        raise SystemExit(f"missing {src}")
    # 先抽 3 秒短片加速驗證
    clip = OUT / "src_3s.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-ss", "2", "-i", str(src), "-t", "3",
            "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(clip),
        ],
        check=True,
        timeout=120,
    )
    cleaned = OUT / "cleaned_3s.mp4"
    info = clean_video_overlays(clip, cleaned, log_cb=print, max_sec=3.0)
    print(info)

    # 單幀對照
    grab(clip, 1.0, OUT / "r2_raw.jpg")
    raw = cv2.imread(str(OUT / "r2_raw.jpg"))
    mask = build_overlay_mask(raw)
    erased, backend = inpaint_frame(raw, mask)
    cv2.imwrite(str(OUT / "r2_mask.jpg"), cv2.addWeighted(raw, 0.4, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), 0.6, 0))
    cv2.imwrite(str(OUT / "r2_erased.jpg"), erased)
    h = min(raw.shape[0], erased.shape[0])
    overview = np.hstack([raw[:h], erased[:h]])
    cv2.putText(overview, f"RAW | ERASED ({backend})", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 2)
    cv2.imwrite(str(OUT / "r2_overview.jpg"), overview)
    (OUT / "README.txt").write_text(
        f"backend={backend}\ninfo={info}\n",
        encoding="utf-8",
    )
    print("OUT", OUT, "backend", backend)


if __name__ == "__main__":
    main()
