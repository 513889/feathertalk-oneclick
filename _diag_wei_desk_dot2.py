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

er, meta = m.erase_text_lock_original(fr, refresh_left_mask=True)
roi = meta["roi"]
x0, y0, x1, y1 = map(int, roi)
act = fr[y0:y1, x0:x1]
act_er = er[y0:y1, x0:x1]
H, W = act.shape[:2]

# probe hotspot
X, Y = 402, 783
print("bef", act[Y, X].tolist(), "aft", act_er[Y, X].tolist())

wall, ceil, desk, geo = u.estimate_three_regions(act)
left, sub = u.estimate_text_masks_adaptive(act, geo)
print("masks @hot", dict(
    wall=bool(wall[Y, X]),
    ceil=bool(ceil[Y, X]),
    desk=bool(desk[Y, X]),
    left=int(left[Y, X]),
    sub=int(sub[Y, X]),
))

# re-run core pieces to see who writes
work, wall_target = u.repair_wall_region(act, left, wall, geo)
print("after wall", work[Y, X].tolist(), "wall_target", int(wall_target[Y, X]))
final, ceil_target = u.repair_non_wall_branches(act, work, left, sub, ceil, desk, geo)
print("after nonwall", final[Y, X].tolist(), "ceil_target", int(ceil_target[Y, X]))
union = ((wall_target > 0) | (left > 0) | (sub > 0) | (ceil_target > 0))
print("union", bool(union[Y, X]))

# scan all large diffs near bottom-right of left zone
diff = np.abs(act_er.astype(np.int16) - act.astype(np.int16)).max(axis=2)
zone = diff.copy()
zone[:, :300] = 0
zone[:, 450:] = 0
zone[:700] = 0
ys, xs = np.where(zone >= 40)
print("zone>=40 count", len(ys), "x range", xs.min() if len(xs) else None, xs.max() if len(xs) else None)
# which masks cover those
if len(ys):
    cov = {
        "left": int(((left > 0)[ys, xs]).sum()),
        "sub": int(((sub > 0)[ys, xs]).sum()),
        "wall_t": int(((wall_target > 0)[ys, xs]).sum()),
        "ceil_t": int(((ceil_target > 0)[ys, xs]).sum()),
        "desk": int((desk[ys, xs]).sum()),
        "wall": int((wall[ys, xs]).sum()),
    }
    print("coverage of hot pixels", cov)
    # sample a few with mask flags
    for i in range(min(12, len(ys))):
        y, x = int(ys[i]), int(xs[i])
        print(
            x,
            y,
            "d",
            int(zone[y, x]),
            "L",
            int(left[y, x]),
            "S",
            int(sub[y, x]),
            "WT",
            int(wall_target[y, x]),
            "CT",
            int(ceil_target[y, x]),
            "D",
            int(desk[y, x]),
        )
