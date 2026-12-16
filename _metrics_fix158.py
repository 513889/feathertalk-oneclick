# -*- coding: utf-8 -*-
import json
import cv2
import numpy as np
from pathlib import Path
import cutout_bg_rebuild as m
import universal_erase_rule as u

ROOT = Path(__file__).resolve().parent
cap = cv2.VideoCapture(str(ROOT / "teachers" / "gao" / "A_carrier.mp4"))
cap.set(cv2.CAP_PROP_POS_FRAMES, 25)
ok, fr = cap.read()
cap.release()
assert ok
er, meta = m.erase_text_lock_original(fr, refresh_left_mask=True)
h, w = fr.shape[:2]
s = w / 1280.0
geo = meta.get("geo", {})
a = float(geo.get("a_slope", 0.77))
b = float(geo.get("b_inter", 0.0))
th = max(2.0, float(geo.get("trim_half", 8 * s)))
yy, xx = np.indices((h, w), dtype=np.float32)
d = yy - (a * xx + b)
x_lim = int(geo.get("x_right", int(0.2 * w)) + 48 * s)
lab = cv2.cvtColor(er, cv2.COLOR_BGR2LAB).astype(np.float32)
junc = (xx < x_lim) & (np.abs(d) <= 2.4 * th)
far = (xx < x_lim) & (d < -3.5 * th)
core = (xx < x_lim) & (np.abs(d) <= 1.2 * th)
out = {
    "rule": meta.get("rule"),
    "ghost_ok": meta.get("ghost_ok"),
    "left_yel": meta.get("left_yel"),
    "seam_jump": meta.get("seam_jump"),
    "aniso_ratio": meta.get("aniso_ratio"),
    "junc_Lmed": float(np.median(lab[junc, 0])) if np.any(junc) else None,
    "junc_Llt20": int(np.sum((junc) & (lab[:, :, 0] < 20))),
    "junc_Lgt100": int(np.sum((junc) & (lab[:, :, 0] > 100))),
    "far_Lmed": float(np.median(lab[far, 0])) if np.any(far) else None,
    "core_Lmed": float(np.median(lab[core, 0])) if np.any(core) else None,
}
print(json.dumps(out, ensure_ascii=False, indent=2))
