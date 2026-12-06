# -*- coding: utf-8 -*-
"""5060 第二輪：對指定短片跑 LaMa/OpenCV 去字卡並輸出對照。"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np

from carrier_clean import build_overlay_mask, clean_video_overlays, inpaint_frame


def grab(mp4: Path, t: float, out: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.2f}", "-i", str(mp4), "-frames:v", "1", str(out)],
        check=True,
        timeout=60,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    src = Path(args.src)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cleaned = out / "cleaned_3s.mp4"
    info = clean_video_overlays(src, cleaned, log_cb=print, max_sec=3.0)
    print(info)

    grab(src, 1.0, out / "r2_raw.jpg")
    raw = cv2.imread(str(out / "r2_raw.jpg"))
    if raw is None:
        raise SystemExit("raw frame missing")
    mask = build_overlay_mask(raw)
    erased, backend = inpaint_frame(raw, mask)
    if erased.shape[:2] != raw.shape[:2]:
        erased = cv2.resize(erased, (raw.shape[1], raw.shape[0]), interpolation=cv2.INTER_LINEAR)
    cv2.imwrite(
        str(out / "r2_mask.jpg"),
        cv2.addWeighted(raw, 0.4, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), 0.6, 0),
    )
    cv2.imwrite(str(out / "r2_erased.jpg"), erased)
    overview = np.hstack([raw, erased])
    cv2.putText(
        overview,
        f"RAW | ERASED ({backend})",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 255),
        2,
    )
    cv2.imwrite(str(out / "r2_overview.jpg"), overview)
    (out / "README.txt").write_text(f"backend={backend}\ninfo={info}\n", encoding="utf-8")
    print("backend", backend, "OUT", out)


if __name__ == "__main__":
    main()
