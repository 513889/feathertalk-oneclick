# -*- coding: utf-8 -*-
import cv2
import numpy as np
import importlib
import universal_erase_rule as u

importlib.reload(u)
from universal_erase_rule import odd, coarse_pre_text_mask

cap = cv2.VideoCapture("teachers/gao/A_carrier.mp4")
cap.set(cv2.CAP_PROP_POS_FRAMES, 25)
ok, f = cap.read()
cap.release()
h, w = f.shape[:2]
s = w / 1280.0
wall, ceil_band, desk, geo = u.estimate_three_regions(f)
cs = geo["ceiling_smooth"]
tb = geo["trim_band"]
a_sl = geo["a_slope"]
b_inter = geo["b_inter"]
trim_half = geo["trim_half"]
x_right = geo["x_right"]
left_m, sub_m = u.estimate_text_masks_adaptive(f, geo)
pre = coarse_pre_text_mask(f)
hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB).astype(np.float32)
L = lab[:, :, 0]
yel = (hsv[:, :, 0] >= 12) & (hsv[:, :, 0] <= 42) & (hsv[:, :, 1] > 55) & (hsv[:, :, 2] > 95)
yy, xx = np.mgrid[0:h, 0:w]
x_lim = int(x_right + 48 * s)
y_trim = a_sl * xx.astype(np.float64) + b_inter
ceil_mask = cs & (xx < x_lim)
trim_mask = (np.abs(yy.astype(np.float64) - y_trim) <= max(2.0, trim_half * 1.35)) & (xx < x_lim)
seed = ((left_m > 0) | yel | pre) & (ceil_mask | trim_mask)
m_raw = cv2.dilate(seed.astype(np.uint8), np.ones((odd(9 * s), odd(9 * s)), np.uint8), 1) > 0
ex = cv2.dilate(m_raw.astype(np.uint8), np.ones((max(3, odd(5 * s)),) * 2, np.uint8), 1) > 0
m = m_raw & (ceil_mask | trim_mask)
c_ref = ceil_mask & (~ex) & (~trim_mask) & (~yel)
th = float(np.percentile(L[c_ref], 45)) if c_ref.any() else 120.0
c_pool = c_ref & (L >= th * 0.85)
c_tgt = m & ceil_mask & (~trim_mask)
print("c_ref", int(c_ref.sum()), "th", th, "c_pool", int(c_pool.sum()), "c_tgt", int(c_tgt.sum()), "m", int(m.sum()))
if c_pool.any():
    print("c_pool L", float(np.median(L[c_pool])), "BGR med", np.median(f[c_pool], axis=0))
    ys, xs = np.where(c_pool)
    print("c_pool y", int(ys.min()), int(ys.max()), "x", int(xs.min()), int(xs.max()))
if c_tgt.any():
    ys, xs = np.where(c_tgt)
    print("c_tgt y", int(ys.min()), int(ys.max()), "x", int(xs.min()), int(xs.max()))
print("left_m&cs", int(((left_m > 0) & cs).sum()), "left_m&wall", int(((left_m > 0) & wall).sum()))
print("yel&cs not in m", int((yel & cs & (~m)).sum()))

er, meta = u.erase_universal(f)
Lr = cv2.cvtColor(er, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
if c_tgt.any():
    print("after c_tgt L med", float(np.median(Lr[c_tgt])))
g0 = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
g1 = cv2.cvtColor(er, cv2.COLOR_BGR2GRAY).astype(np.float32)
dark = (g1 + 15 < g0) & ceil_mask
print(
    "dark ceil",
    int(dark.sum()),
    "in c_tgt",
    int((dark & c_tgt).sum()),
    "not c_tgt",
    int((dark & ~c_tgt).sum()),
    "in wall geom",
    int((dark & wall).sum()),
)
# sample a few dark ceil pixels
ys, xs = np.where(dark)
for i in range(min(5, ys.size)):
    y, x = int(ys[i]), int(xs[i])
    print(
        "px",
        y,
        x,
        "orig",
        f[y, x].tolist(),
        "res",
        er[y, x].tolist(),
        "in_ctg",
        bool(c_tgt[y, x]),
        "in_m",
        bool(m[y, x]),
        "L",
        float(L[y, x]),
    )

# visualize pools
vis = f.copy()
vis[c_pool] = (0, 255, 0)
vis[c_tgt] = (0, 255, 255)
vis[dark & ~c_tgt] = (0, 0, 255)
cv2.imwrite("_qc_erase_round20/diag_ceil_pools.jpg", vis[0:220, 0:280])
print("wrote diag")
