# -*- coding: utf-8 -*-
"""第七輪：斜面原片還原（禁正面貼）＋袍下半對齊上半光影。"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from carrier_clean import (
    _left_title_mask,
    _right_title_mask,
    _subtitle_mask,
    build_overlay_mask,
    clean_video_overlays,
    process_frame,
)

ROOT = Path(__file__).resolve().parent
CANDIDATES = [
    ROOT / "_qc_erase_round2" / "src_3s.mp4",
    ROOT / "teachers" / "gao" / "A_carrier.mp4",
    ROOT / "teachers" / "正國老師" / "A_集數載體_stage.mp4",
]


def resolve_src(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(p)
        return p
    for c in CANDIDATES:
        if c.exists():
            return c
    raise FileNotFoundError("找不到載體：" + " | ".join(str(c) for c in CANDIDATES))


def grab(path: Path, t: float = 0.5):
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
    ap.add_argument("--src", default="")
    ap.add_argument("--out", default=str(ROOT / "_qc_erase_round7_5060"))
    ap.add_argument("--sec", type=float, default=3.0)
    args = ap.parse_args()

    src = resolve_src(args.src or None)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("SRC", src)

    fr0 = grab(src, 0.4)
    cv2.imwrite(str(out_dir / "00_original.png"), fr0)
    cv2.imwrite(str(out_dir / "01_mask.png"), build_overlay_mask(fr0))
    cv2.imwrite(str(out_dir / "01b_left_mask.png"), _left_title_mask(fr0))
    cv2.imwrite(str(out_dir / "01c_right_mask.png"), _right_title_mask(fr0))
    cv2.imwrite(str(out_dir / "01d_sub_mask.png"), _subtitle_mask(fr0))

    cleaned, backend = process_frame(fr0, 0)
    cv2.imwrite(str(out_dir / "02_cleaned_still.png"), cleaned)

    h, w = fr0.shape[:2]
    lab_c = cv2.cvtColor(cleaned, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_o = cv2.cvtColor(fr0, cv2.COLOR_BGR2LAB).astype(np.float32)
    upper = lab_c[int(h * 0.55) : int(h * 0.75), int(w * 0.30) : int(w * 0.70), 0]
    lower = lab_c[int(h * 0.90) : int(h * 0.99), int(w * 0.20) : int(w * 0.80), 0]
    metrics = {
        "src": str(src),
        "backend": backend,
        "upper_L_mean": float(upper.mean()),
        "lower_L_mean": float(lower.mean()),
        "lower_minus_upper_L": float(lower.mean() - upper.mean()),
        "orig_lower_L": float(
            lab_o[int(h * 0.90) : int(h * 0.99), int(w * 0.20) : int(w * 0.80), 0].mean()
        ),
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("METRICS", metrics)

    panels = [fr0, cleaned]
    labels = ["ORIG", "R7"]
    for ref_name, lab in (
        ("_qc_erase_round3_5060/cleaned_10s.mp4", "R3"),
        ("_qc_erase_round3_5060/cleaned_3s.mp4", "R3"),
        ("_qc_erase_round6c_5060/cleaned_10s.mp4", "R6c"),
        ("_qc_erase_round6c/cleaned_3s.mp4", "R6c"),
    ):
        rp = ROOT / ref_name
        if rp.exists() and lab not in labels:
            panels.append(grab(rp, 0.4))
            labels.append(lab)
    th = min(p.shape[0] for p in panels)
    tw = min(p.shape[1] for p in panels)
    row = []
    for p, lab in zip(panels, labels):
        p2 = cv2.resize(p, (tw, th))
        cv2.putText(p2, lab, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 2)
        row.append(p2)
    cv2.imwrite(str(out_dir / "03_compare_still.png"), np.hstack(row))

    crops = {
        "04_crop_left.png": (0, int(h * 0.15), int(w * 0.18), int(h * 0.75)),
        "05_crop_right.png": (int(w * 0.86), int(h * 0.10), w, int(h * 0.70)),
        "06_crop_robe.png": (int(w * 0.20), int(h * 0.84), int(w * 0.80), h),
        "07_crop_upper_robe.png": (int(w * 0.28), int(h * 0.52), int(w * 0.72), int(h * 0.78)),
    }
    for name, (x0, y0, x1, y1) in crops.items():
        cv2.imwrite(str(out_dir / name), np.hstack([fr0[y0:y1, x0:x1], cleaned[y0:y1, x0:x1]]))

    # 靜態 QC 檔（與舊輪同風格，方便 http.server 看）
    cv2.imwrite(str(out_dir / "r7_00_original.jpg"), fr0)
    cv2.imwrite(str(out_dir / "r7_02_cleaned.jpg"), cleaned)
    cv2.imwrite(str(out_dir / "r7_03_compare.jpg"), np.hstack(row))
    cv2.imwrite(str(out_dir / "r7_04_left.jpg"), np.hstack([fr0[crops["04_crop_left.png"][1]:crops["04_crop_left.png"][3], crops["04_crop_left.png"][0]:crops["04_crop_left.png"][2]], cleaned[crops["04_crop_left.png"][1]:crops["04_crop_left.png"][3], crops["04_crop_left.png"][0]:crops["04_crop_left.png"][2]]]))
    cv2.imwrite(str(out_dir / "r7_05_right.jpg"), np.hstack([fr0[crops["05_crop_right.png"][1]:crops["05_crop_right.png"][3], crops["05_crop_right.png"][0]:crops["05_crop_right.png"][2]], cleaned[crops["05_crop_right.png"][1]:crops["05_crop_right.png"][3], crops["05_crop_right.png"][0]:crops["05_crop_right.png"][2]]]))
    cv2.imwrite(str(out_dir / "r7_06_robe.jpg"), np.hstack([fr0[crops["06_crop_robe.png"][1]:crops["06_crop_robe.png"][3], crops["06_crop_robe.png"][0]:crops["06_crop_robe.png"][2]], cleaned[crops["06_crop_robe.png"][1]:crops["06_crop_robe.png"][3], crops["06_crop_robe.png"][0]:crops["06_crop_robe.png"][2]]]))
    (out_dir / "README.txt").write_text(
        "Round7: keep original slanted L/R (text-only inpaint); robe lower L matched to upper.\n"
        + json.dumps(metrics, ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )

    out_vid = out_dir / "cleaned_3s.mp4"
    info = clean_video_overlays(src, out_vid, max_sec=float(args.sec), log_cb=print)
    print("VIDEO", info)
    print("OUT", out_dir)
    print("ROUND7_DONE")


if __name__ == "__main__":
    main()
