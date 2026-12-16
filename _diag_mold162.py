# -*- coding: utf-8 -*-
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
er, meta = m.erase_text_lock_original(fr, refresh_left_mask=True)
geo = meta["geo"]
h, w = fr.shape[:2]
s = w / 1280.0
a, b = float(geo["a_slope"]), float(geo["b_inter"])
th = max(2.0, float(geo.get("trim_half", 8 * s)))
yy, xx = np.indices((h, w), dtype=np.float32)
d = yy - (a * xx + b)
x_lim = int(geo.get("x_right", int(0.2 * w)) + 48 * s)
# approximate mask from diff
diff = np.any(np.abs(er.astype(np.int16) - fr.astype(np.int16)) > 2, axis=2)
mold = diff & (xx < x_lim) & (np.abs(d + 0.5 * th) <= 2.2 * th)
lab_e = cv2.cvtColor(er, cv2.COLOR_BGR2LAB)
lab_f = cv2.cvtColor(fr, cv2.COLOR_BGR2LAB)
clean = (~diff) & (xx < x_lim) & (np.abs(d) <= 2.2 * th) & (lab_f[:, :, 0] >= 22) & (lab_f[:, :, 0] <= 62)
print(
    {
        "rule": meta.get("rule"),
        "mold_px": int(mold.sum()),
        "er_mold_Lmed": float(np.median(lab_e[mold, 0])) if mold.any() else None,
        "er_mold_BGR": np.median(er[mold], axis=0).tolist() if mold.any() else None,
        "clean_Lmed": float(np.median(lab_f[clean, 0])) if clean.any() else None,
        "clean_BGR": np.median(fr[clean], axis=0).tolist() if clean.any() else None,
        "er_Llt15_in_diff": int(((lab_e[:, :, 0] < 15) & diff & (xx < x_lim)).sum()),
    }
)
