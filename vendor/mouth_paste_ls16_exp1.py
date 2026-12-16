# -*- coding: utf-8 -*-
"""LS1.6 Exp-1 isolated paste (does NOT replace mouth_paste_ls16.py / mainline).

Exp-1a (mode=geom): asymmetric top-mask tighten + stop vermilion reverse brighten.
Exp-1b (mode=lipstat): Exp-1a + carrier-A vermilion Soft-Knee color stats.
"""
from __future__ import annotations

import os
import cv2
import numpy as np

FACE_CROP_SIZE = 152
FACE_INNER_SIZE = 144
FACE_BORDER = 4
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
    if prediction_bgr is None or frame_bgr is None:
        return prediction_bgr
    if prediction_bgr.shape[:2] != frame_bgr.shape[:2]:
        return prediction_bgr
    a = alpha[..., 0] if alpha.ndim == 3 else alpha
    if a.shape[:2] != prediction_bgr.shape[:2]:
        return prediction_bgr
    pred_u8 = np.clip(prediction_bgr, 0, 255).astype(np.uint8)
    ref_u8 = np.clip(frame_bgr, 0, 255).astype(np.uint8)
    pred_lab = cv2.cvtColor(pred_u8, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref_u8, cv2.COLOR_BGR2LAB).astype(np.float32)
    skin = (a > 0.18) & (ref_lab[:, :, 0] > 55.0) & (ref_lab[:, :, 0] < 230.0)
    skin &= pred_lab[:, :, 0] > 45.0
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
            mapped = (src - s_mean) * (0.55 * (r_std / s_std) + 0.45) + (0.40 * r_mean + 0.60 * s_mean)
        else:
            mapped = (src - s_mean) * (r_std / s_std) + r_mean
        out[:, :, c] = mapped
    matched = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    a3 = a.astype(np.float32)[..., None]
    blended = matched.astype(np.float32) * a3 + prediction_bgr.astype(np.float32) * (1.0 - a3)
    return np.clip(blended, 0, 255).astype(np.uint8)


def mouth_blend_mask(
    image_shape: tuple[int, ...],
    landmarks: np.ndarray | None,
    bbox: tuple[int, int, int, int],
) -> np.ndarray:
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
            mw = max(float(x2 - x1) * 1.35, box_w * 0.36, 12.0)
            chin_y = float(pts[:, 1].max())
            top = float(y1) - max(5.0, float(y2 - y1) * 0.40)
            bottom = min(chin_y - 2.0, float(y2) + max(box_w * 0.12, float(y2 - y1) * 0.90))
            bottom = max(bottom, float(y2) + 3.0)
            bottom = min(bottom, chin_y - 1.0)
            mh = max(bottom - top, 8.0)
            cy = top + mh * 0.5
            ellipse = (int(round(cx)), int(round(cy)), int(round(mw * 0.5)), int(round(mh * 0.5)))
    if ellipse is None:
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
        fade0 = int(round(chin_y - max(4.0, box_w * 0.04)))
        fade1 = int(round(chin_y - 0.5))
        if fade1 <= fade0:
            fade1 = fade0 + 1
        ramp = np.ones((height, 1), np.float32)
        if fade1 < height:
            ramp[max(0, fade1) :, 0] = 0.0
        if fade0 < height and fade1 > fade0:
            a0 = max(0, fade0)
            b0 = min(height, fade1)
            if b0 > a0:
                ramp[a0:b0, 0] = np.linspace(1.0, 0.0, b0 - a0, dtype=np.float32)
        mask *= ramp
    np.clip(mask, 0.0, 1.0, out=mask)
    return mask


def paste_mouth_legacy(
    image: np.ndarray,
    prediction: np.ndarray,
    bbox: tuple[int, int, int, int],
    landmarks: np.ndarray | None,
) -> None:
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
    canvas[FACE_BORDER : FACE_BORDER + FACE_INNER_SIZE, FACE_BORDER : FACE_BORDER + FACE_INNER_SIZE] = pred
    pred_box = cv2.resize(canvas, (crop_w, crop_h), interpolation=cv2.INTER_LINEAR)
    mask = mouth_blend_mask(image.shape, landmarks, (xmin, ymin, xmax, ymax))
    alpha = mask[ymin:ymax, xmin:xmax][..., None]
    orig = image[ymin:ymax, xmin:xmax]
    pred_matched = match_prediction_color_to_frame(pred_box, orig, alpha[..., 0])
    blended = pred_matched.astype(np.float32) * alpha + orig.astype(np.float32) * (1.0 - alpha)
    image[ymin:ymax, xmin:xmax] = np.clip(blended, 0, 255).astype(np.uint8)


def _fill_lip12(mask: np.ndarray, lip12: np.ndarray) -> None:
    if lip12 is None or lip12.shape[0] < 3:
        return
    hull = cv2.convexHull(np.round(lip12).astype(np.int32))
    cv2.fillConvexPoly(mask, hull, 255)


def _soft_knee_compress(L: np.ndarray, knee: float, ceil: float) -> np.ndarray:
    """Smooth Soft-Knee: keep L<=knee, compress (knee, +inf) toward [knee, ceil]."""
    out = L.copy()
    over = L > knee
    if not np.any(over):
        return out
    span = max(1.0, float(ceil - knee))
    # soft ratio: asymptotically approach ceil
    x = (L[over] - knee) / span
    out[over] = knee + span * (x / (1.0 + x))
    return out


class MouthPasteLS16Exp1:
    """Isolated Exp-1 paste. mode='geom' (1a) or 'lipstat' (1b)."""

    def __init__(self, mode: str = "geom") -> None:
        m = str(mode).strip().lower()
        if m not in ("geom", "lipstat", "1a", "1b", "exp1a", "exp1b"):
            raise ValueError(f"unknown mode: {mode}")
        if m in ("1a", "exp1a"):
            m = "geom"
        if m in ("1b", "exp1b"):
            m = "lipstat"
        self.mode = m
        self.fallback_count = 0
        self._inner_cache: dict[tuple[int, int], np.ndarray] = {}
        self._grain_152: np.ndarray | None = None
        self._grain_cache: dict[tuple[int, int], np.ndarray] = {}
        self.lip_stats: dict[str, float] | None = None
        self.reset()

    def reset(self) -> None:
        self.extra_down: float | None = None
        self.L_skin: float | None = None
        self.a_skin: float | None = None
        self.color_bias: np.ndarray | None = None
        self.clarity_gain: float | None = None
        self.grain_amp: float | None = None

    def set_lip_stats(self, stats: dict[str, float] | None) -> None:
        self.lip_stats = stats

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
        if landmarks is None or len(landmarks) < 110:
            self.fallback_count += 1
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
            inner_lip = pts_local[102:110]
            subnasale_y = float(pts_local[60, 1])
            chin_y_orig = float(pts_local[:, 1].max())
            chin_y = chin_y_orig

            outer_lip_pred: np.ndarray | None = None
            inner_lip_pred: np.ndarray | None = None
            if pts_pred is not None:
                pts_pred_local = pts_pred - offset_xy
                outer_lip_pred = pts_pred_local[90:102]
                inner_lip_pred = pts_pred_local[102:110]
                chin_y_pred = float(pts_pred_local[:, 1].max())
                jaw_drop = max(0.0, chin_y_pred - chin_y_orig)
                chin_y = chin_y_orig + min(jaw_drop * 0.65, crop_w * 0.038)

            lip_for_bounds = outer_lip_pred if outer_lip_pred is not None else outer_lip
            lx1, ly1 = lip_for_bounds.min(axis=0)
            lx2, ly2 = lip_for_bounds.max(axis=0)
            mw = max(8.0, float(lx2 - lx1))
            mh = max(6.0, float(ly2 - ly1))
            cx = 0.5 * float(lx1 + lx2)

            # skin probe for L_skin (needed before cavity-only orig expansion)
            probe = np.zeros((crop_h, crop_w), np.uint8)
            _fill_lip12(probe, outer_lip)
            if outer_lip_pred is not None:
                _fill_lip12(probe, outer_lip_pred)
            dist_probe = cv2.distanceTransform(255 - probe, cv2.DIST_L2, 5)
            skin_probe = (dist_probe > 2.0) & (dist_probe < max(8.0, crop_w * 0.045)) & (orig_lab[:, :, 0] > 38.0) & (
                orig_lab[:, :, 0] < 240.0
            )
            if int(skin_probe.sum()) >= 24:
                cur_L_skin = float(np.median(orig_lab[:, :, 0][skin_probe]))
                cur_a_skin = float(np.median(orig_lab[:, :, 1][skin_probe]))
                self.L_skin = self._slew_ema(self.L_skin, cur_L_skin, 0.10, 1.2, 35.0, 242.0)
                self.a_skin = self._slew_ema(self.a_skin, cur_a_skin, 0.10, 1.2, 110.0, 175.0)
            if self.L_skin is None:
                self.fallback_count += 1
                paste_mouth_legacy(image, prediction, bbox, landmarks)
                return

            # Exp-1a: pad_top=0, tight fw_top; core from pred only
            pad_x = max(3.5, crop_w * 0.020)
            pad_top = 0.0
            pad_bot = max(4.5, crop_w * 0.024)
            chin_guard = max(4.5, crop_w * 0.024)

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

            core_src = outer_lip_pred if outer_lip_pred is not None else outer_lip
            exp_pred = _expand_lip12(core_src)
            core_mask = np.zeros((crop_h, crop_w), np.uint8)
            cv2.fillConvexPoly(core_mask, cv2.convexHull(np.round(exp_pred).astype(np.int32)), 255)

            # orig \ pred: only keep dark cavity / teeth pixels from orig mouth
            orig_only = np.zeros((crop_h, crop_w), np.uint8)
            _fill_lip12(orig_only, outer_lip)
            pred_only = np.zeros((crop_h, crop_w), np.uint8)
            _fill_lip12(pred_only, core_src)
            diff = (orig_only > 0) & (pred_only == 0)
            dark_thr = 0.72 * float(self.L_skin)
            dark_ok = diff & (orig_lab[:, :, 0] < dark_thr)
            core_mask[dark_ok] = 255

            dist_out = cv2.distanceTransform(255 - core_mask, cv2.DIST_L2, 5)
            yy, xx = np.mgrid[0:crop_h, 0:crop_w].astype(np.float32)
            fw_top = max(3.0, crop_w * 0.014)  # ~3.5px on typical face crop
            fw_bot = max(8.0, crop_w * 0.042)
            fw_map = fw_top + (fw_bot - fw_top) * np.clip((yy - ly1) / max(8.0, mh), 0.0, 1.0)
            t = np.clip(1.0 - dist_out / fw_map, 0.0, 1.0)
            alpha = t * t * (3.0 - 2.0 * t)

            # Hard lock philtrum / white-line band: >3.5px above upper vermilion edge -> alpha=0
            upper_y = float(np.min(core_src[[1, 2, 3, 4, 5], 1]))
            philtrum_lock = upper_y - 3.5
            alpha *= np.clip((yy - philtrum_lock) / max(1.0, 3.5), 0.0, 1.0)
            alpha *= np.clip((yy - (subnasale_y + 1.5)) / max(3.5, crop_w * 0.020), 0.0, 1.0)
            alpha *= np.clip((chin_y - 2.0 - yy) / max(5.0, crop_w * 0.028), 0.0, 1.0)
            if not pred_is_full_box:
                alpha *= self._get_inner_guard(crop_w, crop_h)
            np.clip(alpha, 0.0, 1.0, out=alpha)

            # vermilion / cavity masks on PRED
            outer_m = np.zeros((crop_h, crop_w), np.uint8)
            inner_m = np.zeros((crop_h, crop_w), np.uint8)
            _fill_lip12(outer_m, core_src)
            if inner_lip_pred is not None:
                hull_in = cv2.convexHull(np.round(inner_lip_pred).astype(np.int32))
                cv2.fillConvexPoly(inner_m, hull_in, 255)
            elif inner_lip is not None:
                hull_in = cv2.convexHull(np.round(inner_lip).astype(np.int32))
                cv2.fillConvexPoly(inner_m, hull_in, 255)
            verm = (outer_m > 0) & (inner_m == 0)
            # teeth exclusive: bright + low a stay out of vermilion color ops
            teeth = (pred_lab[:, :, 0] > 0.86 * float(self.L_skin)) & (pred_lab[:, :, 1] < float(self.a_skin) + 2.0)
            verm = verm & (~teeth)

            raw_lip_mask = np.zeros((crop_h, crop_w), np.uint8)
            union = outer_lip if outer_lip_pred is None else np.vstack([outer_lip, outer_lip_pred])
            cv2.fillConvexPoly(raw_lip_mask, cv2.convexHull(np.round(union).astype(np.int32)), 255)
            dist_from_raw_lip = cv2.distanceTransform(255 - raw_lip_mask, cv2.DIST_L2, 5)

            skin_ring = (
                (dist_out > 0.5)
                & (dist_out < fw_map * 1.35)
                & (dist_from_raw_lip > 3.0)
                & (orig_lab[:, :, 0] > 38.0)
                & (orig_lab[:, :, 0] < 240.0)
                & (pred_lab[:, :, 0] > 38.0)
                & (~verm)  # never treat vermilion as skin_ring
            )

            cavity_thr = float(np.clip(0.58 * float(self.L_skin), 42.0, 96.0))

            # color bias from skin_ring, but DO NOT apply +dL / -da onto vermilion
            if int(skin_ring.sum()) >= 24:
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

            if self.color_bias is not None:
                non_verm = ~verm
                l_gate = np.clip((pred_lab[:, :, 0] - (cavity_thr - 18.0)) / 28.0, 0.0, 1.0) * non_verm.astype(np.float32)
                # block positive +dL on any remaining mouth-adjacent pixels that are verm-ish
                dL_apply = float(self.color_bias[0])
                if dL_apply > 0:
                    dL_apply = 0.0  # Exp-1a: no reverse brighten
                da_apply = float(self.color_bias[1])
                if da_apply < 0:
                    da_apply = 0.0  # Exp-1a: no negative -da (whitening / de-red)
                teeth_bright = np.clip(
                    (pred_lab[:, :, 0] - 0.86 * float(self.L_skin)) / max(15.0, 0.22 * float(self.L_skin)), 0.0, 1.0
                )
                teeth_neutral = np.clip(((float(self.a_skin) + 4.0) - pred_lab[:, :, 1]) / 8.0, 0.0, 1.0)
                teeth_damp = 1.0 - 0.65 * teeth_bright * teeth_neutral
                pred_lab[:, :, 0] += dL_apply * l_gate
                pred_lab[:, :, 1] += da_apply * teeth_damp * non_verm.astype(np.float32)
                pred_lab[:, :, 2] += float(self.color_bias[2]) * teeth_damp * non_verm.astype(np.float32)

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
                ((float(self.a_skin) + 9.0) - pred_lab[:, :, 1]) / 9.0, 0.0, 1.0
            )
            pore_w = 0.80 * a_skin_gate * pred_skin_gate

            mouth_core_w = (1.0 - a_skin_gate * pred_skin_gate) * np.clip(alpha * 1.25, 0.0, 1.0)
            pred_detail = pL - cv2.GaussianBlur(pL, (0, 0), 1.05)
            # Exp-1a: no positive-peak clarity_boost on vermilion
            clarity_boost = np.clip(clarity_g * pred_detail, -7.5, 7.5) * mouth_core_w
            clarity_boost = np.where(verm, np.minimum(clarity_boost, 0.0), clarity_boost)

            cavity_amp = float(np.clip(3.2 + 3.0 * (clarity_g / 0.44), 3.0, 6.2))
            if pred_is_full_box:
                cavity_amp *= 0.35
            cavity_t = np.clip((cavity_thr - pL) / max(20.0, cavity_thr), 0.0, 1.0)
            cavity_pull = -cavity_amp * (cavity_t ** 1.45) * mouth_core_w

            grain_delta = 0.0
            if os.environ.get("FT_MOUTH_GRAIN", "1").strip().lower() not in ("0", "false", "off", "no") and grain_a > 0.01:
                grain_delta = self._get_canonical_grain(crop_w, crop_h) * (grain_a * mouth_core_w)

            pred_lab[:, :, 0] = np.clip(pL + pore_w * orig_hf + clarity_boost + cavity_pull + grain_delta, 0.0, 255.0)

            # Exp-1b: Soft-Knee vermilion stats toward carrier-A intrinsic lip color
            if self.mode == "lipstat" and self.lip_stats is not None and int(verm.sum()) >= 16:
                L50 = float(self.lip_stats["L_A_p50"])
                L85 = float(self.lip_stats["L_A_p85"])
                a50 = float(self.lip_stats["a_A_p50"])
                b50 = float(self.lip_stats["b_A_p50"])
                vL = pred_lab[:, :, 0][verm]
                pred_lab[:, :, 0][verm] = _soft_knee_compress(vL, L50, max(L50 + 1.0, L85))
                # soft median pull on a/b
                va = pred_lab[:, :, 1][verm]
                vb = pred_lab[:, :, 2][verm]
                med_a = float(np.median(va))
                med_b = float(np.median(vb))
                pull_a = 0.55 * (a50 - med_a)
                pull_b = 0.55 * (b50 - med_b)
                pred_lab[:, :, 1][verm] = np.clip(va + pull_a, 0.0, 255.0)
                pred_lab[:, :, 2][verm] = np.clip(vb + pull_b, 0.0, 255.0)

            pred_bgr = cv2.cvtColor(np.clip(pred_lab, 0.0, 255.0).astype(np.uint8), cv2.COLOR_LAB2BGR)
            a3 = alpha[..., None]
            blended = pred_bgr.astype(np.float32) * a3 + orig_u8.astype(np.float32) * (1.0 - a3)
            image[ymin:ymax, xmin:xmax] = np.clip(blended, 0, 255).astype(np.uint8)
        except Exception:
            self.fallback_count += 1
            paste_mouth_legacy(image, prediction, bbox, landmarks)


def create_mouth_paster_exp1(mode: str = "geom") -> MouthPasteLS16Exp1:
    return MouthPasteLS16Exp1(mode=mode)


def sample_carrier_vermilion_stats(
    carrier_path: str,
    pfld_detect_fn,
    max_frames: int = 120,
    stride: int = 2,
) -> dict[str, float]:
    """Sample pure vermilion pixels from carrier A across frames (auto adaptive)."""
    cap = cv2.VideoCapture(carrier_path)
    Ls: list[float] = []
    As: list[float] = []
    Bs: list[float] = []
    idx = 0
    used = 0
    while used < max_frames:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if idx % stride != 0:
            idx += 1
            continue
        idx += 1
        bbox, lms, _ = pfld_detect_fn(frame, frame)
        if bbox is None or lms is None or len(lms) < 110:
            continue
        xmin, ymin, xmax, ymax = _clip_bbox(frame.shape, bbox)
        crop = frame[ymin:ymax, xmin:xmax]
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
        pts = np.asarray(lms, dtype=np.float32) - np.array([float(xmin), float(ymin)], dtype=np.float32)
        outer = pts[90:102]
        inner = pts[102:110]
        om = np.zeros(crop.shape[:2], np.uint8)
        im = np.zeros(crop.shape[:2], np.uint8)
        _fill_lip12(om, outer)
        cv2.fillConvexPoly(im, cv2.convexHull(np.round(inner).astype(np.int32)), 255)
        verm = (om > 0) & (im == 0)
        # exclude dark cavity L<75 and low-a teeth
        verm &= lab[:, :, 0] >= 75.0
        verm &= lab[:, :, 1] > 135.0
        if int(verm.sum()) < 20:
            continue
        Ls.extend(lab[:, :, 0][verm].tolist())
        As.extend(lab[:, :, 1][verm].tolist())
        Bs.extend(lab[:, :, 2][verm].tolist())
        used += 1
    cap.release()
    if len(Ls) < 200:
        raise RuntimeError(f"not enough vermilion samples from carrier: n={len(Ls)}")
    arrL = np.asarray(Ls, dtype=np.float64)
    arrA = np.asarray(As, dtype=np.float64)
    arrB = np.asarray(Bs, dtype=np.float64)
    return {
        "L_A_p50": float(np.percentile(arrL, 50)),
        "L_A_p85": float(np.percentile(arrL, 85)),
        "a_A_p50": float(np.percentile(arrA, 50)),
        "a_A_p25": float(np.percentile(arrA, 25)),
        "b_A_p50": float(np.percentile(arrB, 50)),
        "n_samples": float(len(Ls)),
        "n_frames": float(used),
    }
