# -*- coding: utf-8 -*-
"""Fast A clean: paste static plate into title/subtitle bands only."""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np


def overlay_mask(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, (15, 60, 100), (45, 255, 255))
    white = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 0, 175), (180, 70, 255)),
        cv2.inRange(hsv, (0, 0, 150), (180, 40, 255)),
    )
    mask = np.zeros((h, w), np.uint8)
    left = int(w * 0.20)
    bot0 = int(h * 0.80)
    mask[:, :left] = yellow[:, :left]
    # white near yellow or in left title band
    yel_d = cv2.dilate(yellow, np.ones((17, 17), np.uint8), 2)
    white_l = cv2.bitwise_and(white, yel_d)
    mask[:, :left] = np.maximum(mask[:, :left], white_l[:, :left])
    mask[bot0:, :] = np.maximum(mask[bot0:, :], white[bot0:, :])
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), 1)
    # protect face center
    mask[int(h * 0.12) : int(h * 0.72), int(w * 0.28) : int(w * 0.72)] = 0
    return mask


def main() -> None:
    src = Path(sys.argv[1])
    plate_p = Path(sys.argv[2])
    out = Path(sys.argv[3])
    plate = cv2.imread(str(plate_p))
    if plate is None:
        raise SystemExit(f"NO_PLATE {plate_p}")
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise SystemExit(f"NO_SRC {src}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if plate.shape[1] != w or plate.shape[0] != h:
        plate = cv2.resize(plate, (w, h), interpolation=cv2.INTER_AREA)
    out.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            str(out),
        ],
        stdin=subprocess.PIPE,
    )
    assert ff.stdin is not None
    t0 = time.time()
    idx = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        m = overlay_mask(fr)
        if int(np.count_nonzero(m)) > 40:
            out_fr = fr.copy()
            out_fr[m > 0] = plate[m > 0]
        else:
            out_fr = fr
        ff.stdin.write(out_fr.tobytes())
        idx += 1
        if idx % 100 == 0:
            print(f"fast_clean {idx} frames {time.time()-t0:.1f}s", flush=True)
    cap.release()
    ff.stdin.close()
    ff.wait(timeout=180)
    print(f"FAST_CLEAN_OK frames={idx} sec={time.time()-t0:.1f} size={out.stat().st_size}", flush=True)


if __name__ == "__main__":
    main()
