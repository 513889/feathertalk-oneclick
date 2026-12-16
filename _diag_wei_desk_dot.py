# -*- coding: utf-8 -*-
import importlib
from pathlib import Path

import cv2
import numpy as np

import cutout_bg_rebuild as m
import universal_erase_rule as u

importlib.reload(u)
importlib.reload(m)

path = Path(__file__).resolve().parent / "teachers" / "wei" / "A_carrier.mp4"
cap = cv2.VideoCapture(str(path))
cap.set(cv2.CAP_PROP_POS_FRAMES, 25)
ok, fr = cap.read()
cap.release()
assert ok

er, meta = m.erase_text_lock_original(fr, refresh_left_mask=True)
roi = meta["roi"]
x0, y0, x1, y1 = map(int, roi)
act, act_er = fr[y0:y1, x0:x1], er[y0:y1, x0:x1]
H, W = act.shape[:2]
s = W / 1280.0
geo = meta.get("geo") or {}
a = float(geo.get("a_slope", 0.79))
b = float(geo.get("b_inter", 0.0))
xx0 = int(max(4, 0.06 * W))
xx1 = int(min(W - 4, 0.22 * W))
ys = [int(round(a * x + b)) for x in range(xx0, xx1)]
y_line = int(np.median(ys))
yy0 = int(max(0, y_line + int(6 * s)))
yy1 = int(min(H, yy0 + int(320 * s)))
bef, aft = act[yy0:yy1, xx0:xx1], act_er[yy0:yy1, xx0:xx1]
diff = np.abs(aft.astype(np.int16) - bef.astype(np.int16)).max(axis=2)
h, w = diff.shape
br = diff[int(h * 0.7) :, int(w * 0.55) :]
ysx = np.column_stack(np.where(br >= 12))
print("ghost", meta.get("ghost_ok"), "seam", meta.get("seam_jump"))
print(
    "br max",
    int(br.max()),
    "n>=12",
    len(ysx),
    "n>=20",
    int((br >= 20).sum()),
    "n>=40",
    int((br >= 40).sum()),
)
if len(ysx):
    order = np.argsort(-br[ysx[:, 0], ysx[:, 1]])
    for y, x in ysx[order][:10]:
        Y = yy0 + int(h * 0.7) + int(y)
        X = xx0 + int(w * 0.55) + int(x)
        print(
            "hot act",
            X,
            Y,
            "diff",
            int(br[y, x]),
            "bef",
            bef[int(h * 0.7) + y, int(w * 0.55) + x].tolist(),
            "aft",
            aft[int(h * 0.7) + y, int(w * 0.55) + x].tolist(),
        )

wall, ceil, desk, geo2 = u.estimate_three_regions(act)
left, sub = u.estimate_text_masks_adaptive(act, geo2)
print("left&desk", int(((left > 0) & desk).sum()), "sub&desk", int(((sub > 0) & desk).sum()))
xs_ld = np.where(np.any((left > 0) & desk, axis=0))[0]
xs_sd = np.where(np.any((sub > 0) & desk, axis=0))[0]
print("left desk xs", xs_ld[:10], "...", xs_ld[-10:] if xs_ld.size else None)
print("sub desk xs", xs_sd[:10], "...", xs_sd[-10:] if xs_sd.size else None)
print("x_wall_end", geo2.get("x_wall_end"), "y_desk", geo2.get("y_desk"))
# yel right from yellow core
hsv = cv2.cvtColor(act, cv2.COLOR_BGR2HSV)
yel = (
    (hsv[:, :, 0] >= 12)
    & (hsv[:, :, 0] <= 45)
    & (hsv[:, :, 1] >= 70)
    & (hsv[:, :, 2] >= 110)
    & (np.arange(W)[None, :] < int(geo2.get("x_wall_end", W // 6)))
)
yel_xs = np.where(np.any(yel, axis=0))[0]
print("yel_xmax", int(yel_xs.max()) if yel_xs.size else None, "gate", int(yel_xs.max() + round(16 * s)) if yel_xs.size else None)
