# -*- coding: utf-8 -*-
"""把模型預測只羽化貼回嘴巴，領口、領夾、脖子、臉頰維持原片像素。

FeatherTalk 原版 paste 會把整個臉部正方形（含下巴以下的脖子與領夾）
先縮到 152 再整塊蓋回原圖。高對比邊緣（黑領夾、白脖子）因此每格都在
模糊與漂移。模型輸入幾何不變，只改合成。

另外：模型輸出常帶暖黃色偏，若直接 alpha 混到原片，嘴巴／下巴會出現
「貼回去偏黃」與下巴－脖子接縫。貼回前先對齊原圖膚色（LAB），
並把遮罩硬性停在下巴線以上。
"""
from __future__ import annotations

import os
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


def match_prediction_color_to_frame(
    prediction_bgr: np.ndarray,
    frame_bgr: np.ndarray,
    alpha: np.ndarray,
) -> np.ndarray:
    """把預測塊的膚色對齊原圖（Reinhard LAB）。

    只用「會被貼上、且夠亮」的像素估計膚色，避免把張開的嘴洞／牙齒
    算進平均而把整塊拉歪。亮度通道弱對齊，色度通道強對齊——專門消黃偏。
    """
    if prediction_bgr is None or frame_bgr is None:
        return prediction_bgr
    if prediction_bgr.shape[:2] != frame_bgr.shape[:2]:
        return prediction_bgr
    if alpha.ndim == 3:
        a = alpha[..., 0]
    else:
        a = alpha
    if a.shape[:2] != prediction_bgr.shape[:2]:
        return prediction_bgr

    pred_u8 = np.clip(prediction_bgr, 0, 255).astype(np.uint8)
    ref_u8 = np.clip(frame_bgr, 0, 255).astype(np.uint8)
    pred_lab = cv2.cvtColor(pred_u8, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref_u8, cv2.COLOR_BGR2LAB).astype(np.float32)

    skin = (a > 0.18) & (ref_lab[:, :, 0] > 55.0) & (ref_lab[:, :, 0] < 230.0)
    # 再排除過暗／過飽和（牙齒、嘴唇內側）
    skin &= (pred_lab[:, :, 0] > 45.0)
    if int(skin.sum()) < 48:
        skin = a > 0.25
    if int(skin.sum()) < 24:
        return prediction_bgr

    out = pred_lab.copy()
    for c in range(3):
        src = pred_lab[:, :, c]
        ref = ref_lab[:, :, c]
        s_mean = float(src[skin].mean())
        r_mean = float(ref[skin].mean())
        s_std = float(src[skin].std()) + 1e-3
        r_std = float(ref[skin].std()) + 1e-3
        if c == 0:
            # 亮度：保留模型明暗（唇形陰影），只做輕微均值對齊
            mapped = (src - s_mean) * (0.55 * (r_std / s_std) + 0.45) + (
                0.40 * r_mean + 0.60 * s_mean
            )
        else:
            # a/b 色度：完整對齊，消掉黃／紅偏
            mapped = (src - s_mean) * (r_std / s_std) + r_mean
        out[:, :, c] = mapped

    matched = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    # 只在有 alpha 的區域採用對齊結果，其餘保持預測（實際上外面會再乘 alpha）
    a3 = a.astype(np.float32)[..., None]
    blended = matched.astype(np.float32) * a3 + prediction_bgr.astype(np.float32) * (1.0 - a3)
    return np.clip(blended, 0, 255).astype(np.uint8)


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
            # 略收窄，減少臉頰／下頷被蓋到而露出色差塊
            mw = max(float(x2 - x1) * 1.35, box_w * 0.36, 12.0)
            chin_y = float(pts[:, 1].max())
            top = float(y1) - max(5.0, float(y2 - y1) * 0.40)
            # 張嘴時下唇可近下巴，但硬性停在下巴線上方，不進脖子。
            bottom = min(chin_y - 2.0, float(y2) + max(box_w * 0.12, float(y2 - y1) * 0.90))
            bottom = max(bottom, float(y2) + 3.0)
            bottom = min(bottom, chin_y - 1.0)
            mh = max(bottom - top, 8.0)
            cy = top + mh * 0.5
            ellipse = (int(round(cx)), int(round(cy)), int(round(mw * 0.5)), int(round(mh * 0.5)))

    if ellipse is None:
        # 沒有嘴巴點時，只蓋正方形中下段，底部 35%（脖子／領夾）留白。
        cx = (xmin + xmax) * 0.5
        top = ymin + box_h * 0.42
        bottom = ymin + box_h * 0.65
        ellipse = (
            int(round(cx)),
            int(round((top + bottom) * 0.5)),
            int(round(box_w * 0.26)),
            int(round((bottom - top) * 0.5)),
        )
        chin_y = float(ymin + box_h * 0.66)

    axes = (max(1, ellipse[2]), max(1, ellipse[3]))
    cv2.ellipse(mask, (ellipse[0], ellipse[1]), axes, 0, 0, 360, 1.0, thickness=-1)
    sigma = max(2.0, min(axes) * 0.20)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma, sigmaY=sigma)

    if chin_y is not None:
        # 下巴線以上開始衰減，到下巴線歸零——避免黃塊蓋到脖子接縫
        fade0 = int(round(chin_y - max(4.0, box_w * 0.04)))
        fade1 = int(round(chin_y - 0.5))
        if fade1 <= fade0:
            fade1 = fade0 + 1
        ramp = np.ones((height, 1), np.float32)
        if fade1 < height:
            ramp[max(0, fade1):, 0] = 0.0
        if fade0 < height and fade1 > fade0:
            a = max(0, fade0)
            b = min(height, fade1)
            if b > a:
                ramp[a:b, 0] = np.linspace(1.0, 0.0, b - a, dtype=np.float32)
        mask *= ramp

    np.clip(mask, 0.0, 1.0, out=mask)
    return mask


def paste_mouth_legacy(
    image: np.ndarray,
    prediction: np.ndarray,
    bbox: tuple[int, int, int, int],
    landmarks: np.ndarray | None,
) -> None:
    """就地合成（舊版保守模式）。嘴巴以外的原圖像素（含領夾與脖子）不經過 152 縮放。"""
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
    orig = image[ymin:ymax, xmin:xmax]
    pred_matched = match_prediction_color_to_frame(pred_box, orig, alpha[..., 0])
    blended = pred_matched.astype(np.float32) * alpha + orig.astype(np.float32) * (1.0 - alpha)
    image[ymin:ymax, xmin:xmax] = np.clip(blended, 0, 255).astype(np.uint8)


class MouthPasteUniversalV2:
    """跨老師／跨光線普適自適應嘴貼合器（預設開啟；FT_EXTREME_B=0 逐像素回退舊版）。"""

    def __init__(self, force_extreme: bool | None = None) -> None:
        self.force_extreme = force_extreme
        self.fallback_count = 0
        self._inner_cache: dict[tuple[int, int], np.ndarray] = {}
        self._grain_152: np.ndarray | None = None
        self._grain_cache: dict[tuple[int, int], np.ndarray] = {}
        self.reset()

    def reset(self) -> None:
        self.extra_down: float | None = None
        self.L_skin: float | None = None
        self.a_skin: float | None = None
        self.color_bias: np.ndarray | None = None
        self.clarity_gain: float | None = None
        self.grain_amp: float | None = None

    def _is_extreme_enabled(self) -> bool:
        if self.force_extreme is not None:
            return bool(self.force_extreme)
        return os.environ.get("FT_EXTREME_B", "1").strip().lower() not in ("0", "false", "off", "no")

    def _get_inner_guard(self, crop_w: int, crop_h: int) -> np.ndarray:
        key = (crop_w, crop_h)
        cached = self._inner_cache.get(key)
        if cached is not None:
            return cached
        inner152 = np.zeros((FACE_CROP_SIZE, FACE_CROP_SIZE), np.float32)
        inner152[6:146, 6:146] = 1.0
        inner152 = cv2.GaussianBlur(inner152, (0, 0), sigmaX=1.5, sigmaY=1.5)
        guard = cv2.resize(inner152, (crop_w, crop_h), interpolation=cv2.INTER_LINEAR)
        self._inner_cache[key] = guard
        return guard

    def _get_canonical_grain(self, crop_w: int, crop_h: int) -> np.ndarray:
        key = (crop_w, crop_h)
        cached = self._grain_cache.get(key)
        if cached is not None:
            return cached
        if self._grain_152 is None:
            rng = np.random.default_rng(20261215)
            raw = rng.normal(0.0, 1.0, (FACE_CROP_SIZE, FACE_CROP_SIZE)).astype(np.float32)
            bp = cv2.GaussianBlur(raw, (0, 0), 0.65) - cv2.GaussianBlur(raw, (0, 0), 1.8)
            std = float(bp.std()) + 1e-6
            self._grain_152 = (bp - float(bp.mean())) / std
        g = cv2.resize(self._grain_152, (crop_w, crop_h), interpolation=cv2.INTER_LINEAR)
        self._grain_cache[key] = g
        return g

    @staticmethod
    def _slew_ema(prev: float | None, cur: float, alpha_new: float, max_step: float, lo: float, hi: float) -> float:
        cur_c = float(np.clip(cur, lo, hi))
        if prev is None:
            return cur_c
        target = (1.0 - alpha_new) * prev + alpha_new * cur_c
        delta = float(np.clip(target - prev, -max_step, max_step))
        return float(np.clip(prev + delta, lo, hi))

    def paste(
        self,
        image: np.ndarray,
        prediction: np.ndarray,
        bbox: tuple[int, int, int, int],
        landmarks: np.ndarray | None,
        *,
        pred_is_full_box: bool = False,
        pred_landmarks: np.ndarray | None = None,
    ) -> None:
        if image is None or image.size == 0 or prediction is None:
            return
        if not self._is_extreme_enabled() or landmarks is None or len(landmarks) < 110:
            if pred_is_full_box and prediction.ndim == 3:
                xmin0, ymin0, xmax0, ymax0 = _clip_bbox(image.shape, bbox)
                cw0, ch0 = xmax0 - xmin0, ymax0 - ymin0
                if cw0 >= 8 and ch0 >= 8:
                    p_box = (
                        prediction
                        if prediction.shape[:2] == (ch0, cw0)
                        else cv2.resize(prediction, (cw0, ch0), interpolation=cv2.INTER_LINEAR)
                    )
                    mask0 = mouth_blend_mask(image.shape, landmarks, (xmin0, ymin0, xmax0, ymax0))
                    a0 = mask0[ymin0:ymax0, xmin0:xmax0][..., None]
                    orig0 = image[ymin0:ymax0, xmin0:xmax0]
                    pm0 = match_prediction_color_to_frame(p_box, orig0, a0[..., 0])
                    bl0 = pm0.astype(np.float32) * a0 + orig0.astype(np.float32) * (1.0 - a0)
                    image[ymin0:ymax0, xmin0:xmax0] = np.clip(bl0, 0, 255).astype(np.uint8)
                    return
            paste_mouth_legacy(image, prediction, bbox, landmarks)
            return

        pts = np.asarray(landmarks, dtype=np.float32)
        if not np.isfinite(pts).all():
            self.fallback_count += 1
            paste_mouth_legacy(image, prediction, bbox, landmarks)
            return

        pts_pred: np.ndarray | None = None
        if pred_landmarks is not None and len(pred_landmarks) >= 110:
            cand = np.asarray(pred_landmarks, dtype=np.float32)
            if np.isfinite(cand).all():
                pts_pred = cand

        xmin, ymin, xmax, ymax = _clip_bbox(image.shape, bbox)
        crop_w = xmax - xmin
        crop_h = ymax - ymin
        if crop_w < 24 or crop_h < 24:
            self.fallback_count += 1
            paste_mouth_legacy(image, prediction, bbox, landmarks)
            return

        try:
            if pred_is_full_box:
                if prediction.shape[0] == crop_h and prediction.shape[1] == crop_w:
                    pred_box_u8 = np.clip(prediction, 0, 255).astype(np.uint8)
                else:
                    pred_box_u8 = cv2.resize(
                        np.clip(prediction, 0, 255).astype(np.uint8),
                        (crop_w, crop_h),
                        interpolation=cv2.INTER_LANCZOS4,
                    )
            else:
                pred_144 = prediction
                if pred_144.shape[0] != FACE_INNER_SIZE or pred_144.shape[1] != FACE_INNER_SIZE:
                    pred_144 = cv2.resize(pred_144, (FACE_INNER_SIZE, FACE_INNER_SIZE), interpolation=cv2.INTER_LINEAR)
                canvas = cv2.copyMakeBorder(
                    pred_144, FACE_BORDER, FACE_BORDER, FACE_BORDER, FACE_BORDER, cv2.BORDER_REPLICATE
                )
                pred_box_u8 = cv2.resize(canvas, (crop_w, crop_h), interpolation=cv2.INTER_LANCZOS4)

            orig_u8 = image[ymin:ymax, xmin:xmax]
            orig_lab = cv2.cvtColor(orig_u8, cv2.COLOR_BGR2LAB).astype(np.float32)
            pred_lab = cv2.cvtColor(pred_box_u8, cv2.COLOR_BGR2LAB).astype(np.float32)

            offset_xy = np.array([float(xmin), float(ymin)], dtype=np.float32)
            pts_local = pts - offset_xy
            outer_lip = pts_local[90:102]
            subnasale_y = float(pts_local[60, 1])
            chin_y_orig = float(pts_local[:, 1].max())
            chin_y = chin_y_orig

            outer_lip_pred: np.ndarray | None = None
            if pts_pred is not None:
                pts_pred_local = pts_pred - offset_xy
                outer_lip_pred = pts_pred_local[90:102]
                chin_y_pred = float(pts_pred_local[:, 1].max())
                jaw_drop = max(0.0, chin_y_pred - chin_y_orig)
                chin_y = chin_y_orig + min(jaw_drop * 0.65, crop_w * 0.038)

            union_lips = outer_lip if outer_lip_pred is None else np.vstack([outer_lip, outer_lip_pred])
            lx1, ly1 = union_lips.min(axis=0)
            lx2, ly2 = union_lips.max(axis=0)
            mw = max(8.0, float(lx2 - lx1))
            mh = max(6.0, float(ly2 - ly1))
            cx = 0.5 * float(lx1 + lx2)

            xb0 = max(0, int(round(cx - 0.28 * mw)))
            xb1 = min(crop_w, int(round(cx + 0.28 * mw)))
            yb0 = max(0, int(round(ly1 + 0.30 * mh)))
            yb1 = min(crop_h, int(round(min(chin_y - 5.0, ly2 + 0.16 * crop_w))))

            raw_extra = 0.0
            if xb1 > xb0 + 2 and yb1 > yb0 + 4:
                sub_lab = pred_lab[yb0:yb1, xb0:xb1]
                rb0 = max(0, int(round(min(chin_y - 7.0, ly2 + 0.12 * crop_w))))
                rb1 = min(crop_h, int(round(min(chin_y - 2.0, ly2 + 0.17 * crop_w))))
                ref_sub = pred_lab[rb0:rb1, xb0:xb1] if rb1 > rb0 + 1 else sub_lab[-min(4, sub_lab.shape[0]):, :]
                L_ref_med = float(np.median(ref_sub[:, :, 0]))
                a_ref_med = float(np.median(ref_sub[:, :, 1]))

                score_map = (sub_lab[:, :, 1] - a_ref_med) * 1.15 + np.maximum(0.0, 0.78 * L_ref_med - sub_lab[:, :, 0]) * 0.55
                ref_map = (ref_sub[:, :, 1] - a_ref_med) * 1.15 + np.maximum(0.0, 0.78 * L_ref_med - ref_sub[:, :, 0]) * 0.55
                ref_score = float(np.median(ref_map))
                ref_mad = float(np.median(np.abs(ref_map - ref_score)))
                row_score = score_map.mean(axis=1)

                hit_idx = np.where(row_score > ref_score + max(4.5, 2.2 * ref_mad))[0]
                if hit_idx.size > 0:
                    raw_extra = float(np.clip(float(yb0 + int(hit_idx.max())) - ly2, 0.0, crop_w * 0.105))

            if self.extra_down is None:
                self.extra_down = raw_extra
            elif raw_extra > self.extra_down:
                self.extra_down = 0.60 * raw_extra + 0.40 * self.extra_down
            else:
                self.extra_down = 0.25 * raw_extra + 0.75 * self.extra_down

            pad_x = max(3.5, crop_w * 0.020)
            pad_top = max(3.0, crop_w * 0.018)
            pad_bot = max(4.5, crop_w * 0.024) + float(self.extra_down)
            chin_guard = max(4.5, crop_w * 0.024) if outer_lip_pred is not None else max(7.5, crop_w * 0.040)

            def _expand_lip12(lip12: np.ndarray) -> np.ndarray:
                ep = lip12.copy()
                ep[0, 0] -= pad_x
                ep[[1, 11], 0] -= 0.75 * pad_x
                ep[6, 0] += pad_x
                ep[[5, 7], 0] += 0.75 * pad_x
                ep[[1, 2, 3, 4, 5], 1] = np.maximum(
                    subnasale_y + max(5.0, crop_w * 0.028),
                    ep[[1, 2, 3, 4, 5], 1] - pad_top,
                )
                ep[[7, 8, 9, 10, 11], 1] = np.minimum(
                    chin_y - chin_guard,
                    ep[[7, 8, 9, 10, 11], 1] + pad_bot,
                )
                return ep

            exp_pts = _expand_lip12(outer_lip)
            if outer_lip_pred is not None:
                exp_pts = np.vstack([exp_pts, _expand_lip12(outer_lip_pred)])

            hull = cv2.convexHull(np.round(exp_pts).astype(np.int32))
            core_mask = np.zeros((crop_h, crop_w), np.uint8)
            cv2.fillConvexPoly(core_mask, hull, 255)
            dist_out = cv2.distanceTransform(255 - core_mask, cv2.DIST_L2, 5)

            yy, _ = np.mgrid[0:crop_h, 0:crop_w].astype(np.float32)
            fw_top = max(6.0, crop_w * 0.032)
            fw_bot = max(8.0, crop_w * 0.042)
            fw_map = fw_top + (fw_bot - fw_top) * np.clip((yy - ly1) / max(8.0, mh), 0.0, 1.0)
            t = np.clip(1.0 - dist_out / fw_map, 0.0, 1.0)
            alpha = t * t * (3.0 - 2.0 * t)

            alpha *= np.clip((yy - (subnasale_y + 1.5)) / max(3.5, crop_w * 0.020), 0.0, 1.0)
            alpha *= np.clip((chin_y - 2.0 - yy) / max(5.0, crop_w * 0.028), 0.0, 1.0)
            if not pred_is_full_box:
                alpha *= self._get_inner_guard(crop_w, crop_h)
            np.clip(alpha, 0.0, 1.0, out=alpha)

            raw_lip_mask = np.zeros((crop_h, crop_w), np.uint8)
            raw_hull = cv2.convexHull(np.round(union_lips).astype(np.int32))
            cv2.fillConvexPoly(raw_lip_mask, raw_hull, 255)
            dist_from_raw_lip = cv2.distanceTransform(255 - raw_lip_mask, cv2.DIST_L2, 5)

            skin_ring = (
                (dist_out > 0.5)
                & (dist_out < fw_map * 1.35)
                & (dist_from_raw_lip > 3.0)
                & (orig_lab[:, :, 0] > 38.0)
                & (orig_lab[:, :, 0] < 240.0)
                & (pred_lab[:, :, 0] > 38.0)
            )
            if int(skin_ring.sum()) < 24:
                if self.L_skin is None:
                    self.fallback_count += 1
                    paste_mouth_legacy(image, prediction, bbox, landmarks)
                    return
            else:
                cur_L_skin = float(np.median(orig_lab[:, :, 0][skin_ring]))
                cur_a_skin = float(np.median(orig_lab[:, :, 1][skin_ring]))
                if cur_L_skin < 35.0 or cur_L_skin > 242.0:
                    self.fallback_count += 1
                    paste_mouth_legacy(image, prediction, bbox, landmarks)
                    return
                self.L_skin = self._slew_ema(self.L_skin, cur_L_skin, 0.10, 1.2, 35.0, 242.0)
                self.a_skin = self._slew_ema(self.a_skin, cur_a_skin, 0.10, 1.2, 110.0, 175.0)

                dL = float(np.clip(np.median(orig_lab[:, :, 0][skin_ring] - pred_lab[:, :, 0][skin_ring]), -9.0, 9.0))
                da = float(np.clip(np.median(orig_lab[:, :, 1][skin_ring] - pred_lab[:, :, 1][skin_ring]), -8.0, 8.0))
                db = float(np.clip(np.median(orig_lab[:, :, 2][skin_ring] - pred_lab[:, :, 2][skin_ring]), -10.0, 10.0))
                cur_bias = np.array([dL, da, db], dtype=np.float32)
                if self.color_bias is None:
                    self.color_bias = cur_bias
                else:
                    target_bias = 0.80 * self.color_bias + 0.20 * cur_bias
                    step = np.clip(target_bias - self.color_bias, -0.8, 0.8)
                    self.color_bias = self.color_bias + step

            assert self.L_skin is not None and self.a_skin is not None
            cavity_thr = float(np.clip(0.58 * self.L_skin, 42.0, 96.0))

            if self.color_bias is not None:
                l_gate = np.clip((pred_lab[:, :, 0] - (cavity_thr - 18.0)) / 28.0, 0.0, 1.0)
                teeth_bright = np.clip(
                    (pred_lab[:, :, 0] - 0.86 * self.L_skin) / max(15.0, 0.22 * self.L_skin), 0.0, 1.0
                )
                teeth_neutral = np.clip(((self.a_skin + 4.0) - pred_lab[:, :, 1]) / 8.0, 0.0, 1.0)
                teeth_damp = 1.0 - 0.65 * teeth_bright * teeth_neutral
                pred_lab[:, :, 0] += float(self.color_bias[0]) * l_gate
                pred_lab[:, :, 1] += float(self.color_bias[1]) * teeth_damp
                pred_lab[:, :, 2] += float(self.color_bias[2]) * teeth_damp

            pL = pred_lab[:, :, 0]
            if int(skin_ring.sum()) >= 24:
                orig_det_ring = (orig_lab[:, :, 0] - cv2.GaussianBlur(orig_lab[:, :, 0], (0, 0), 1.05))[skin_ring]
                pred_det_ring = (pL - cv2.GaussianBlur(pL, (0, 0), 1.05))[skin_ring]
                hf_orig = float(np.std(orig_det_ring))
                hf_pred = float(np.std(pred_det_ring)) + 1e-3
                raw_gain = float(np.clip((hf_orig / hf_pred - 1.0) * 0.32, 0.0, 0.44))
                self.clarity_gain = self._slew_ema(self.clarity_gain, raw_gain, 0.08, 0.015, 0.0, 0.44)

                orig_fine_ring = (orig_lab[:, :, 0] - cv2.GaussianBlur(orig_lab[:, :, 0], (0, 0), 0.75))[skin_ring]
                raw_grain = float(np.clip(np.median(np.abs(orig_fine_ring)) * 0.45, 0.0, 1.35))
                self.grain_amp = self._slew_ema(self.grain_amp, raw_grain, 0.08, 0.05, 0.0, 1.35)

            clarity_g = 0.25 if self.clarity_gain is None else self.clarity_gain
            grain_a = 0.0 if self.grain_amp is None else self.grain_amp

            orig_hf = np.clip(orig_lab[:, :, 0] - cv2.GaussianBlur(orig_lab[:, :, 0], (0, 0), 1.45), -8.0, 8.0)
            a_skin_gate = np.clip((dist_from_raw_lip - 3.5) / 4.5, 0.0, 1.0)
            pred_skin_gate = np.clip((pL - (cavity_thr + 6.0)) / 24.0, 0.0, 1.0) * np.clip(
                ((self.a_skin + 9.0) - pred_lab[:, :, 1]) / 9.0, 0.0, 1.0
            )
            pore_w = 0.80 * a_skin_gate * pred_skin_gate

            mouth_core_w = (1.0 - a_skin_gate * pred_skin_gate) * np.clip(alpha * 1.25, 0.0, 1.0)
            pred_detail = pL - cv2.GaussianBlur(pL, (0, 0), 1.05)
            clarity_boost = np.clip(clarity_g * pred_detail, -7.5, 7.5) * mouth_core_w
            cavity_amp = float(np.clip(3.2 + 3.0 * (clarity_g / 0.44), 3.0, 6.2))
            if pred_is_full_box:
                cavity_amp *= 0.35
            cavity_t = np.clip((cavity_thr - pL) / max(20.0, cavity_thr), 0.0, 1.0)
            cavity_pull = -cavity_amp * (cavity_t ** 1.45) * mouth_core_w

            grain_delta = 0.0
            if os.environ.get("FT_MOUTH_GRAIN", "1").strip().lower() not in ("0", "false", "off", "no") and grain_a > 0.01:
                grain_delta = self._get_canonical_grain(crop_w, crop_h) * (grain_a * mouth_core_w)

            pred_lab[:, :, 0] = np.clip(pL + pore_w * orig_hf + clarity_boost + cavity_pull + grain_delta, 0.0, 255.0)

            pred_bgr = cv2.cvtColor(np.clip(pred_lab, 0.0, 255.0).astype(np.uint8), cv2.COLOR_LAB2BGR)
            a3 = alpha[..., None]
            blended = pred_bgr.astype(np.float32) * a3 + orig_u8.astype(np.float32) * (1.0 - a3)
            image[ymin:ymax, xmin:xmax] = np.clip(blended, 0, 255).astype(np.uint8)
        except Exception:
            self.fallback_count += 1
            paste_mouth_legacy(image, prediction, bbox, landmarks)


def create_mouth_paster(extreme: bool | None = None) -> MouthPasteUniversalV2:
    """為單次影片推論建立獨立狀態的嘴貼合器（避免跨片 EMA 殘留）。"""
    return MouthPasteUniversalV2(force_extreme=extreme)


def paste_mouth_only(
    image: np.ndarray,
    prediction: np.ndarray,
    bbox: tuple[int, int, int, int],
    landmarks: np.ndarray | None,
) -> None:
    """就地合成入口（依 FT_EXTREME_B 預設 1 使用普適 v2；0 退回舊版）。"""
    create_mouth_paster().paste(image, prediction, bbox, landmarks)
