# -*- coding: utf-8 -*-
"""嘴貼色偏：對齊後 a/b 色度應接近原圖膚色。"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mouth_paste import match_prediction_color_to_frame, mouth_blend_mask, paste_mouth_only


def test_color_match_reduces_yellow_bias() -> None:
    h, w = 80, 100
    # 原圖：偏冷粉膚
    orig = np.zeros((h, w, 3), np.uint8)
    orig[:] = (90, 110, 140)  # BGR
    # 預測：明顯偏黃
    pred = np.zeros((h, w, 3), np.uint8)
    pred[:] = (40, 160, 200)
    alpha = np.ones((h, w), np.float32) * 0.85
    matched = match_prediction_color_to_frame(pred, orig, alpha)
    pred_lab = cv2.cvtColor(pred, cv2.COLOR_BGR2LAB).astype(np.float32)
    match_lab = cv2.cvtColor(matched, cv2.COLOR_BGR2LAB).astype(np.float32)
    orig_lab = cv2.cvtColor(orig, cv2.COLOR_BGR2LAB).astype(np.float32)
    # b 通道（黃－藍）應對齊得更接近原圖
    before = abs(float(pred_lab[:, :, 2].mean()) - float(orig_lab[:, :, 2].mean()))
    after = abs(float(match_lab[:, :, 2].mean()) - float(orig_lab[:, :, 2].mean()))
    assert after < before * 0.35, (before, after)


def test_mask_stops_above_chin() -> None:
    h, w = 200, 160
    # 假 landmark：下巴在 y=150，嘴巴在 y=120
    lms = np.zeros((110, 2), np.float32)
    lms[:, 0] = 80
    lms[:, 1] = 100
    lms[90:110, 0] = np.linspace(60, 100, 20)
    lms[90:110, 1] = np.linspace(110, 130, 20)
    lms[:, 1] = np.maximum(lms[:, 1], 0)
    lms[-1, 1] = 150  # chin max
    bbox = (40, 40, 120, 160)
    mask = mouth_blend_mask((h, w), lms, bbox)
    assert float(mask[155:, :].max()) < 0.05
    assert float(mask[115:128, 70:90].max()) > 0.4


def test_paste_keeps_neck_pixels() -> None:
    img = np.zeros((200, 160, 3), np.uint8)
    img[:] = (80, 100, 120)
    neck_before = img[170:190, 60:100].copy()
    pred = np.full((144, 144, 3), (30, 180, 220), np.uint8)
    lms = np.zeros((110, 2), np.float32)
    lms[:, 0] = 80
    lms[:, 1] = 90
    lms[90:110, 0] = np.linspace(65, 95, 20)
    lms[90:110, 1] = 115
    lms[-1, 1] = 140
    paste_mouth_only(img, pred, (40, 40, 120, 160), lms)
    assert np.allclose(img[170:190, 60:100], neck_before)


if __name__ == "__main__":
    test_color_match_reduces_yellow_bias()
    test_mask_stops_above_chin()
    test_paste_keeps_neck_pixels()
    print("ok")
