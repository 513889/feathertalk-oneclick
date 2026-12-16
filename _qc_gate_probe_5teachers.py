# -*- coding: utf-8 -*-
import json
from pathlib import Path

import cv2

from active_roi_gate import detect_active_roi, is_catalog_a_slat_scene

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "_qc_universal_day"
OUT.mkdir(exist_ok=True)

TEACHERS = {
    "cun": ROOT / "teachers" / "cun" / "A_carrier.mp4",
    "gao": ROOT / "teachers" / "gao" / "A_carrier.mp4",
    "wei": ROOT / "teachers" / "wei" / "A_carrier.mp4",
    "zhengdun": ROOT / "teachers" / "正墩老師" / "A_carrier.mp4",
    "zhengyuan": ROOT / "teachers" / "正源老師" / "A_carrier.mp4",
}


def main() -> None:
    rows = []
    for name, p in TEACHERS.items():
        cap = cv2.VideoCapture(str(p))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        mid = max(0, n // 2)
        for tag, fi in [("head", 0), ("mid", mid), ("tail", max(0, n - 1))]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, fr = cap.read()
            if not ok:
                continue
            x0, y0, x1, y1 = detect_active_roi(fr)
            act = fr[y0:y1, x0:x1]
            is_a, info = is_catalog_a_slat_scene(act)
            jpg = OUT / f"{name}_{tag}_f{fi:05d}.jpg"
            cv2.imwrite(str(jpg), fr)
            rows.append(
                {
                    "teacher": name,
                    "tag": tag,
                    "frame": fi,
                    "frames": n,
                    "is_cat_a": is_a,
                    "jpg": str(jpg),
                    **info,
                }
            )
            print(name, tag, "is_cat_a", is_a, info)
        cap.release()
    (OUT / "gate_probe.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("WROTE", OUT / "gate_probe.json")


if __name__ == "__main__":
    main()
