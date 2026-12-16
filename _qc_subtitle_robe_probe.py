# -*- coding: utf-8 -*-
"""字幕／袍：現行 universal 入口 vs R20 scrub 對比探測。"""
from __future__ import annotations

import importlib
import json
import time
from pathlib import Path

import cv2
import numpy as np

import cutout_bg_rebuild as m
importlib.reload(m)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "_qc_sub_robe_day"
OUT.mkdir(exist_ok=True)

CASES = [
    ("gao", ROOT / "teachers" / "gao" / "A_carrier.mp4", 750),
    ("wei", ROOT / "teachers" / "wei" / "A_carrier.mp4", 750),
    ("cun", ROOT / "teachers" / "cun" / "A_carrier.mp4", 750),
    ("zhengdun", ROOT / "teachers" / "正墩老師" / "A_carrier.mp4", 1500),
    ("zhengyuan", ROOT / "teachers" / "正源老師" / "A_carrier.mp4", 1500),
]


def sub_band(fr):
    H, W = fr.shape[:2]
    y0, y1 = int(0.72 * H), int(0.92 * H)
    x0, x1 = int(0.18 * W), int(0.82 * W)
    return fr[y0:y1, x0:x1]


def white_sub_px(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # 亮白字幕
    return int(cv2.countNonZero(cv2.inRange(hsv, (0, 0, 180), (180, 70, 255))))


def label_ba(a, b, title):
    h = max(a.shape[0], b.shape[0])
    a2 = cv2.resize(a, (int(a.shape[1] * h / a.shape[0]), h))
    b2 = cv2.resize(b, (int(b.shape[1] * h / b.shape[0]), h))
    gap = np.full((h, 6, 3), 40, np.uint8)
    row = np.hstack([a2, gap, b2])
    bar = np.full((32, row.shape[1], 3), 18, np.uint8)
    cv2.putText(bar, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, row])


def apply_r20_sub_robe(frame):
    """在現行擦題結果上再跑 R20 袍字幕 scrub（人 alpha）。"""
    er, meta = m.erase_text_lock_original(frame, refresh_left_mask=True)
    a = m.person_alpha(er)
    scrubbed = m._scrub_text_on_person(er, a)
    # 非字幕帶鎖回 er（只允許底帶改動）
    H, W = frame.shape[:2]
    y0, y1 = int(0.70 * H), int(0.95 * H)
    x0, x1 = int(0.12 * W), int(0.88 * W)
    out = er.copy()
    band = np.zeros((H, W), np.uint8)
    band[y0:y1, x0:x1] = 255
    sub = m._subtitle_mask(er)
    use = (band > 0) & (cv2.dilate(sub, np.ones((9, 9), np.uint8), 1) > 0)
    # 袍區優先
    use = use | ((a > 0.35) & (sub > 0))
    out = np.where(use[:, :, None], scrubbed, er)
    # 非 use 鎖原擦題結果
    out = np.where(use[:, :, None], out, er)
    meta2 = dict(meta)
    meta2["sub_robe"] = "r20_scrub"
    meta2["sub_mask_px"] = int(cv2.countNonZero(sub))
    return out, meta2


def main():
    stamp = time.strftime("%Y%m%d_%H%M%S")
    rows = []
    for tag, path, fi in CASES:
        cap = cv2.VideoCapture(str(path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        cap.release()
        assert ok, tag
        er_u, meta_u = m.erase_text_lock_original(fr, refresh_left_mask=True)
        er_r, meta_r = apply_r20_sub_robe(fr)
        bu, au = sub_band(fr), sub_band(er_u)
        br, ar = sub_band(fr), sub_band(er_r)
        wu, wr = white_sub_px(au), white_sub_px(ar)
        wb = white_sub_px(bu)
        cv2.imwrite(str(OUT / f"{tag}_univ_sub_ba.jpg"), label_ba(bu, au, f"{tag} UNIV sub white {wb}->{wu}"))
        cv2.imwrite(str(OUT / f"{tag}_r20_sub_ba.jpg"), label_ba(br, ar, f"{tag} R20 sub white {wb}->{wr}"))
        # full mid for neon
        full = label_ba(fr, er_r, f"{tag} FULL r20+title route={meta_r.get('route')}")
        cv2.imwrite(str(OUT / f"{tag}_full_r20_ba.jpg"), full)
        rows.append({
            "teacher": tag,
            "frame": fi,
            "route": meta_u.get("route"),
            "white_before": wb,
            "white_after_univ": wu,
            "white_after_r20": wr,
            "drop_univ": wb - wu,
            "drop_r20": wb - wr,
            "sub_mask_px": meta_r.get("sub_mask_px"),
        })
        print(tag, rows[-1])
    summary = {"stamp": stamp, "rows": rows, "rule": "SUB_ROBE_PROBE"}
    (OUT / "00_probe.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
