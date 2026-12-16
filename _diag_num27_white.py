# -*- coding: utf-8 -*-
"""定位編號 27 底緣殘白／藍斑像素。"""
from pathlib import Path
import cv2
import numpy as np

OUT = Path(__file__).resolve().parent / "_qc_route_a_longform"
bg = cv2.imread(str(OUT / "04_wei_bg_clean.jpg"))
f25 = cv2.imread(str(OUT / "06_wei_cache_f25_ba.jpg"))
# ba is side by side; use bg and also left crop of after from cache ba right half
H, W = bg.shape[:2]
# yellow number roughly under title: x~230-300, y~780-860 on 1080p wei
for name, img in [("bg", bg)]:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    y0, y1, x0, x1 = 760, 880, 200, 320
    crop = img[y0:y1, x0:x1]
    lab_c = lab[y0:y1, x0:x1]
    hsv_c = hsv[y0:y1, x0:x1]
    blue = (lab_c[:, :, 2] < 105) & (lab_c[:, :, 0] > 35)
    white = (hsv_c[:, :, 1] <= 55) & (hsv_c[:, :, 2] >= 200)
    print(name, "blue", int(blue.sum()), "white", int(white.sum()), "lab_b_min", int(lab_c[:, :, 2].min()))
    if np.any(white):
        ys, xs = np.where(white)
        print(" white y", ys.min(), ys.max(), "x", xs.min(), xs.max())
        # save overlay
        ov = crop.copy()
        ov[white] = (0, 0, 255)
        cv2.imwrite(str(OUT / "_diag_white_overlay.jpg"), ov)
    if np.any(blue):
        ovb = crop.copy()
        ovb[blue] = (255, 0, 0)
        cv2.imwrite(str(OUT / "_diag_blue_overlay.jpg"), ovb)

# also compare original f25 number area vs bg
import cutout_bg_rebuild as m
cap = cv2.VideoCapture(str(Path(__file__).resolve().parent / "teachers" / "wei" / "A_carrier.mp4"))
cap.set(cv2.CAP_PROP_POS_FRAMES, 25)
ok, fr = cap.read()
cap.release()
er, meta = m.erase_text_lock_original(fr, refresh_left_mask=True)
y0, y1, x0, x1 = 760, 880, 200, 320
d = np.max(np.abs(er[y0:y1, x0:x1].astype(np.int16) - fr[y0:y1, x0:x1].astype(np.int16)), axis=2)
print("erase diff max in num band", int(d.max()), "mean", float(d.mean()))
hsv_e = cv2.cvtColor(er[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
white_e = (hsv_e[:, :, 1] <= 55) & (hsv_e[:, :, 2] >= 200)
hsv_f = cv2.cvtColor(fr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
white_f = (hsv_f[:, :, 1] <= 55) & (hsv_f[:, :, 2] >= 200)
print("white orig", int(white_f.sum()), "white erased", int(white_e.sum()))
cv2.imwrite(str(OUT / "_diag_num_bef.jpg"), fr[y0:y1, x0:x1])
cv2.imwrite(str(OUT / "_diag_num_aft.jpg"), er[y0:y1, x0:x1])
