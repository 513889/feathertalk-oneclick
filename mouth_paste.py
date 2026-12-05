# -*- coding: utf-8 -*-
"""把模型預測只羽化貼回嘴巴，領口、領夾、脖子、臉頰維持原片像素。

FeatherTalk 原版 paste 會把整個臉部正方形（含下巴以下的脖子與領夾）
先縮到 152 再整塊蓋回原圖。高對比邊緣（黑領夾、白脖子）因此每格都在
模糊與漂移。模型輸入幾何不變，只改合成。
"""
from __future__ import annotations

import cv2
import numpy as np

# 與 face_utils 的 144 協議一致：先 152，再取中心 144。
FACE_CROP_SIZE = 152
FACE_INNER_SIZE = 144
FACE_BORDER = 4

# 110 點裡 90:110 是嘴巴（與訓練 mouth ROI 相同）。
MOUTH_START = 90
MOUTH_END = 110


def _clip_bbox(shape: tuple[int, ...], bbox: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    height, width = int(shape[0]), int(shape[1])
    xmin, ymin, xmax, ymax = (int(v) for v in bbox)
    xmin = max(0, min(width - 1, xmin))
    xmax = max(xmin + 1, min(width, xmax))
    ymin = max(0, min(height - 1, ymin))
    ymax = max(ymin + 1, min(height, ymax))
    return xmin, ymin, xmax, ymax


def mouth_blend_mask(
    image_shape: tuple[int, ...],
    landmarks: np.ndarray | None,
    bbox: tuple[int, int, int, int],
) -> np.ndarray:
    """全圖 0..1 遮罩。只蓋嘴巴，下巴以下（脖子、領口、領夾）強制為 0。"""
    height, width = int(image_shape[0]), int(image_shape[1])
    mask = np.zeros((height, width), np.float32)
    xmin, ymin, xmax, ymax = _clip_bbox(image_shape, bbox)
    box_w = xmax - xmin
    box_h = ymax - ymin
    if box_w < 8 or box_h < 8:
        return mask

    chin_y = None
    ellipse = None
    if landmarks is not None and len(landmarks) >= MOUTH_END:
        pts = np.asarray(landmarks, dtype=np.float32)
        mouth = pts[MOUTH_START:MOUTH_END]
        if mouth.shape[0] >= 3 and np.isfinite(mouth).all():
            x1, y1 = mouth.min(axis=0)
            x2, y2 = mouth.max(axis=0)
            cx = float((x1 + x2) * 0.5)
            mw = max(float(x2 - x1) * 1.55, box_w * 0.42, 12.0)
            chin_y = float(pts[:, 1].max())
            top = float(y1) - max(6.0, float(y2 - y1) * 0.45)
            # 張嘴時下唇可到下巴附近，但不進脖子。
            bottom = min(chin_y - 1.0, float(y2) + max(box_w * 0.20, float(y2 - y1) * 1.15))
            bottom = max(bottom, float(y2) + 4.0)
            bottom = min(bottom, chin_y + 3.0)
            mh = max(bottom - top, 8.0)
            cy = top + mh * 0.5
            ellipse = (int(round(cx)), int(round(cy)), int(round(mw * 0.5)), int(round(mh * 0.5)))

    if ellipse is None:
        # 沒有嘴巴點時，只蓋正方形中下段，底部 32%（脖子／領夾）留白。
        cx = (xmin + xmax) * 0.5
        top = ymin + box_h * 0.42
        bottom = ymin + box_h * 0.68
        ellipse = (
            int(round(cx)),
            int(round((top + bottom) * 0.5)),
            int(round(box_w * 0.28)),
            int(round((bottom - top) * 0.5)),
        )
        chin_y = float(ymin + box_h * 0.70)

    axes = (max(1, ellipse[2]), max(1, ellipse[3]))
    cv2.ellipse(mask, (ellipse[0], ellipse[1]), axes, 0, 0, 360, 1.0, thickness=-1)
    sigma = max(2.0, min(axes) * 0.22)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma, sigmaY=sigma)

    if chin_y is not None:
        fade0 = int(round(chin_y - 1.0))
        fade1 = int(round(chin_y + max(5.0, box_w * 0.03)))
        if fade1 <= fade0:
            fade1 = fade0 + 1
        ramp = np.ones((height, 1), np.float32)
        if fade0 < height:
            ramp[max(0, fade1):, 0] = 0.0
        if fade0 < height and fade1 > fade0:
            a = max(0, fade0)
            b = min(height, fade1)
            if b > a:
                ramp[a:b, 0] = np.linspace(1.0, 0.0, b - a, dtype=np.float32)
        mask *= ramp

    np.clip(mask, 0.0, 1.0, out=mask)
    return mask


def paste_mouth_only(
    image: np.ndarray,
    prediction: np.ndarray,
    bbox: tuple[int, int, int, int],
    landmarks: np.ndarray | None,
) -> None:
    """就地合成。嘴巴以外的原圖像素（含領夾與脖子）不經過 152 縮放。"""
    if image.size == 0 or prediction is None:
        return
    xmin, ymin, xmax, ymax = _clip_bbox(image.shape, bbox)
    crop_w = xmax - xmin
    crop_h = ymax - ymin
    if crop_w < 2 or crop_h < 2:
        return

    pred = prediction
    if pred.shape[0] != FACE_INNER_SIZE or pred.shape[1] != FACE_INNER_SIZE:
        pred = cv2.resize(pred, (FACE_INNER_SIZE, FACE_INNER_SIZE), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((FACE_CROP_SIZE, FACE_CROP_SIZE, pred.shape[2]), np.uint8)
    canvas[
        FACE_BORDER : FACE_BORDER + FACE_INNER_SIZE,
        FACE_BORDER : FACE_BORDER + FACE_INNER_SIZE,
    ] = pred
    pred_box = cv2.resize(canvas, (crop_w, crop_h), interpolation=cv2.INTER_LINEAR)

    mask = mouth_blend_mask(image.shape, landmarks, (xmin, ymin, xmax, ymax))
    alpha = mask[ymin:ymax, xmin:xmax][..., None]
    orig = image[ymin:ymax, xmin:xmax].astype(np.float32)
    blended = pred_box.astype(np.float32) * alpha + orig * (1.0 - alpha)
    image[ymin:ymax, xmin:xmax] = np.clip(blended, 0, 255).astype(np.uint8)
