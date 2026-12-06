# -*- coding: utf-8 -*-
"""第九輪：左櫃斜面木紋重繪貼回 + 右手黑袍下半統一。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from carrier_clean import build_overlay_mask, clean_video_overlays, process_frame

ROOT = Path(__file__).resolve().parent


def grab(path: Path, t: float = 0.4):
    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    idx = min(int(t * fps), max(0, n - 1))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, fr = cap.read()
    if not ok:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, fr = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(path)
    return fr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "_qc_erase_round2" / "src_3s.mp4"))
    ap.add_argument("--out", default=str(ROOT / "_qc_erase_round9"))
    ap.add_argument("--sec", type=float, default=3.0)
    args = ap.parse_args()
    src = Path(args.src)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    fr0 = grab(src, 0.4)
    cleaned, backend = process_frame(fr0, 0)
    h, w = fr0.shape[:2]
    print("SRC", src, "backend", backend)

    cv2.imwrite(str(out_dir / "00_original.png"), fr0)
    cv2.imwrite(str(out_dir / "01_mask.png"), build_overlay_mask(fr0))
    cv2.imwrite(str(out_dir / "02_cleaned_still.png"), cleaned)

    diff = cv2.absdiff(fr0, cleaned)
    lab = cv2.cvtColor(cleaned, cv2.COLOR_BGR2LAB).astype(np.float32)
    # black sleeve upper/lower
    u = lab[int(h * 0.40) : int(h * 0.65), int(w * 0.18) : int(w * 0.36), 0]
    lo = lab[int(h * 0.82) : int(h * 0.98), int(w * 0.18) : int(w * 0.36), 0]
    metrics = {
        "backend": backend,
        "right_absdiff": float(diff[:, int(w * 0.86) :].mean()),
        "left_absdiff": float(diff[:, : int(w * 0.16)].mean()),
        "sleeve_upper_L": float(u.mean()),
        "sleeve_lower_L": float(lo.mean()),
        "sleeve_lower_minus_upper_L": float(lo.mean() - u.mean()),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print("METRICS", metrics)

    panels = [fr0, cleaned]
    labels = ["ORIG", "R9"]
    for ref, labn in (
        (ROOT / "_qc_frames" / "r8_02_cleaned.jpg", "R8"),
        (ROOT / "_qc_erase_round8" / "r8_02_cleaned.jpg", "R8"),
        (ROOT / "_qc_frames" / "r3_erased.jpg", "R3"),
    ):
        if ref.exists() and labn not in labels:
            panels.append(cv2.imread(str(ref)))
            labels.append(labn)
    th = min(p.shape[0] for p in panels)
    tw = min(p.shape[1] for p in panels)
    row = []
    for p, lb in zip(panels, labels):
        p2 = cv2.resize(p, (tw, th))
        cv2.putText(p2, lb, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 2)
        row.append(p2)
    compare = np.hstack(row)
    cv2.imwrite(str(out_dir / "03_compare_still.png"), compare)

    left = np.hstack([fr0[:, : int(w * 0.18)], cleaned[:, : int(w * 0.18)]])
    right = np.hstack([fr0[:, int(w * 0.86) :], cleaned[:, int(w * 0.86) :]])
    sleeve = np.hstack(
        [
            fr0[int(h * 0.70) : h, int(w * 0.16) : int(w * 0.42)],
            cleaned[int(h * 0.70) : h, int(w * 0.16) : int(w * 0.42)],
        ]
    )
    cv2.imwrite(str(out_dir / "04_crop_left.png"), left)
    cv2.imwrite(str(out_dir / "05_crop_right.png"), right)
    cv2.imwrite(str(out_dir / "06_crop_sleeve.png"), sleeve)

    cv2.imwrite(str(out_dir / "r9_00_original.jpg"), fr0)
    cv2.imwrite(str(out_dir / "r9_02_cleaned.jpg"), cleaned)
    cv2.imwrite(str(out_dir / "r9_03_compare.jpg"), compare)
    cv2.imwrite(str(out_dir / "r9_04_left.jpg"), left)
    cv2.imwrite(str(out_dir / "r9_05_right.jpg"), right)
    cv2.imwrite(str(out_dir / "r9_06_sleeve.jpg"), sleeve)
    (out_dir / "README.txt").write_text(
        "Round9: redraw slanted left cabinet; unify black sleeve lower to upper.\n"
        + json.dumps(metrics, ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )

    info = clean_video_overlays(src, out_dir / "cleaned_3s.mp4", max_sec=float(args.sec), log_cb=print)
    print("VIDEO", info)
    print("ROUND9_DONE")


if __name__ == "__main__":
    main()
