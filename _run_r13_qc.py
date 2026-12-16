# -*- coding: utf-8 -*-
"""5060 LaMa + R13 left-slat/panel multi-teacher QC."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

_here = Path(__file__).resolve().parent
ROOT = _here if (_here / "carrier_clean.py").exists() else _here.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carrier_clean import (  # noqa: E402
    _left_glyph_color_mask,
    _left_is_solid_panel,
    _left_title_mask,
    process_frame,
)


def grab(path: Path, t: float = 0.4) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25)
    n = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, min(int(t * fps), n))
    ok, fr = cap.read()
    cap.release()
    assert ok, f"no frame {path}"
    return fr


def main() -> None:
    out = ROOT / "_qc_erase_round13_5060"
    out.mkdir(exist_ok=True)
    samples: list[tuple[str, np.ndarray]] = []
    still = ROOT / "_qc_gemini_ref" / "00_original.jpg"
    if still.exists():
        samples.append(("still", cv2.imread(str(still))))
    for name, rel in [
        ("gao", "teachers/gao/A_carrier.mp4"),
        ("wei", "teachers/wei/A_carrier.mp4"),
        ("cun", "teachers/cun/A_carrier.mp4"),
        ("src3s", "_qc_erase_round2/src_3s.mp4"),
        ("zhengdun", "teachers/正墩老師/A_carrier.mp4"),
        ("zhengyuan", "teachers/正源老師/A_carrier.mp4"),
    ]:
        p = ROOT / rel
        if p.exists():
            try:
                samples.append((name, grab(p)))
            except Exception as e:  # noqa: BLE001
                print("skip", name, e)

    rows = []
    for name, fr in samples:
        if fr is None:
            continue
        lm = _left_title_mask(fr)
        t0 = time.time()
        cleaned, backend = process_frame(fr, 0)
        dt = time.time() - t0
        h, w = fr.shape[:2]
        x1 = int(w * 0.16)
        d = out / name
        d.mkdir(exist_ok=True)
        cv2.imwrite(str(d / "03_side.jpg"), np.hstack([fr, cleaned]))
        cv2.imwrite(
            str(d / "04_left.jpg"),
            np.hstack(
                [
                    fr[:, :x1],
                    cleaned[:, :x1],
                    cv2.cvtColor(lm[:, :x1], cv2.COLOR_GRAY2BGR),
                ]
            ),
        )
        cv2.imwrite(
            str(d / "06_robe.jpg"),
            np.hstack(
                [
                    fr[int(h * 0.84) :, int(w * 0.2) : int(w * 0.8)],
                    cleaned[int(h * 0.84) :, int(w * 0.2) : int(w * 0.8)],
                ]
            ),
        )
        diff = cv2.absdiff(fr, cleaned)
        hsv = cv2.cvtColor(cleaned, cv2.COLOR_BGR2HSV)
        yel = cv2.inRange(hsv, (14, 90, 130), (42, 255, 255))
        yel[:, x1:] = 0
        left_o = fr[:, :x1].astype(np.float32)
        left_c = cleaned[:, :x1].astype(np.float32)
        seam_o = float(np.mean(np.abs(left_o[:, 1:] - left_o[:, :-1])))
        seam_c = float(np.mean(np.abs(left_c[:, 1:] - left_c[:, :-1])))
        m = {
            "name": name,
            "backend": backend,
            "panel": _left_is_solid_panel(fr, lm),
            "sec": round(dt, 3),
            "face": round(
                float(
                    diff[
                        int(h * 0.1) : int(h * 0.45), int(w * 0.38) : int(w * 0.62)
                    ].mean()
                ),
                3,
            ),
            "right": round(float(diff[:, int(w * 0.86) :].mean()), 3),
            "resid_yel": int(yel.sum() // 255),
            "glyph_left": int(_left_glyph_color_mask(cleaned)[:, :x1].sum() // 255),
            "seam_ratio": round(seam_c / max(seam_o, 1e-6), 3),
        }
        rows.append(m)
        print("METRICS", json.dumps(m, ensure_ascii=False))

    (out / "metrics.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("R13_5060_DONE", len(rows))


if __name__ == "__main__":
    main()
