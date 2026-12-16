# -*- coding: utf-8 -*-
from __future__ import annotations

import importlib
from pathlib import Path

import cv2
import numpy as np

import cutout_bg_rebuild as m
import universal_erase_rule as u

ROOT = Path(__file__).resolve().parent


def main() -> None:
    importlib.reload(u)
    importlib.reload(m)
    if hasattr(m, "_FIXED_LEFT_TITLE_MASK"):
        m._FIXED_LEFT_TITLE_MASK = None

    cap = cv2.VideoCapture(str(ROOT / "teachers" / "gao" / "A_carrier.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 25)
    ok, fr = cap.read()
    cap.release()
    assert ok

    er, meta = m.erase_text_lock_original(fr, refresh_left_mask=True)
    wall, ceil, desk, geo = u.estimate_three_regions(fr)
    left_m, sub_m = u.estimate_text_masks_adaptive(fr, geo)
    s = fr.shape[1] / 1280.0
    pool, _ = u.build_frozen_clean_pool(left_m, wall, s)
    work, target_m = u.repair_wall_region(fr, left_m, wall, geo)

    g_er = cv2.cvtColor(er, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g_fr = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    msk = target_m > 0
    gx = np.abs(cv2.Sobel(g_er, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(g_er, cv2.CV_32F, 0, 1, ksize=3))
    gx_o = np.abs(cv2.Sobel(g_fr, cv2.CV_32F, 1, 0, ksize=3))
    gy_o = np.abs(cv2.Sobel(g_fr, cv2.CV_32F, 0, 1, ksize=3))

    print("meta", {k: meta[k] for k in meta if k != "geo"})
    print("mask_px", int(msk.sum()), "left_m", int((left_m > 0).sum()))
    print("gx_res", float(gx[msk].mean()), "gy_res", float(gy[msk].mean()))
    print("gx_pool", float(gx_o[pool].mean()), "gy_pool", float(gy_o[pool].mean()))
    print("aniso_res", float(gx[msk].mean()) / max(float(gy[msk].mean()), 1e-3))
    print("aniso_ref", float(gx_o[pool].mean()) / max(float(gy_o[pool].mean()), 1e-3))

    # yellow residual anywhere left of wall
    x1 = int(geo["x_wall_end"])
    hsv = cv2.cvtColor(er, cv2.COLOR_BGR2HSV)
    yel = cv2.inRange(hsv[:, :x1], (18, 110, 140), (38, 255, 255))
    ys, xs = np.where(yel > 0)
    print("left_yel_px", int(yel.sum() // 255), "yel_cols", sorted(set(xs.tolist()))[:20] if xs.size else [])
    if xs.size:
        print("yel sample", list(zip(ys[:10].tolist(), xs[:10].tolist())))

    # white residual in peizhi crop
    pei = er[120:360, 55:110]
    hsv_p = cv2.cvtColor(pei, cv2.COLOR_BGR2HSV)
    wh = (hsv_p[:, :, 1] <= 65) & (hsv_p[:, :, 2] >= 175)
    print("peizhi_white_px", int(wh.sum()))

    # per-column aniso inside mask
    cols = np.where(np.any(msk, axis=0))[0]
    bad = []
    for c in cols:
        ys_c = np.where(msk[:, c])[0]
        if ys_c.size < 8:
            continue
        a = float(gx[ys_c, c].mean()) / max(float(gy[ys_c, c].mean()), 1e-3)
        if a < 1.5:
            bad.append((int(c), round(a, 3), int(ys_c.size)))
    print("low_aniso_cols_count", len(bad), "examples", bad[:15])

    # save annotated
    out = ROOT / "_qc_erase_round20"
    ann = er.copy()
    ann[msk] = (ann[msk] * 0.5 + np.array([0, 80, 0], np.uint8) * 0.5).astype(np.uint8)
    if xs.size:
        ann[ys, xs] = (0, 0, 255)
    cv2.imwrite(str(out / "32_fix7_mask_overlay.jpg"), ann[:, :x1])
    cv2.imwrite(str(out / "10_yellow_band_zoom.jpg"), np.hstack([fr[100:400, 120:185], er[100:400, 120:185]]))
    cv2.imwrite(str(out / "09_peizhi_zoom.jpg"), np.hstack([fr[120:360, 55:110], er[120:360, 55:110]]))
    cv2.imwrite(str(out / "20_result_only_zoom.jpg"), er[60:420, 60:200])


if __name__ == "__main__":
    main()
