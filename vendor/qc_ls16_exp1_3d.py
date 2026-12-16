# -*- coding: utf-8 -*-
"""3D calibrated QC for LS16 Exp-1 (carrier-A intrinsic baseline, not same-frame hard subtract)."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import soundfile as sf


STAMPS = [1.44, 1.60, 3.80, 5.68, 5.76, 5.84, 5.92, 9.68, 10.48, 11.40, 11.52, 13.68]


def audio_rms_25fps(wav_path: str, n_frames_25: int) -> np.ndarray:
    y, sr = sf.read(wav_path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    hop = sr / 25.0
    win = int(round(hop))
    env = np.zeros(n_frames_25, dtype=np.float64)
    for i in range(n_frames_25):
        s0 = int(round(i * hop))
        s1 = min(len(y), s0 + win)
        if s1 > s0:
            seg = y[s0:s1]
            env[i] = float(np.sqrt(np.mean(seg * seg) + 1e-12))
    return env


def _mouth_open(lms, w, h) -> float:
    p13 = np.array([lms[13].x * w, lms[13].y * h])
    p14 = np.array([lms[14].x * w, lms[14].y * h])
    p10 = np.array([lms[10].x * w, lms[10].y * h])
    p152 = np.array([lms[152].x * w, lms[152].y * h])
    fh = float(np.linalg.norm(p152 - p10)) + 1e-6
    return float(np.linalg.norm(p14 - p13)) / fh


def _vermilion_band_mask(lms, w, h) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Approx vermilion / upper narrow band / philtrum upper from FaceMesh lips."""
    # outer lips approx indices
    outer_idx = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
    inner_idx = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]
    pts_o = np.array([[lms[i].x * w, lms[i].y * h] for i in outer_idx], dtype=np.float32)
    pts_i = np.array([[lms[i].x * w, lms[i].y * h] for i in inner_idx], dtype=np.float32)
    verm = np.zeros((h, w), np.uint8)
    inn = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(verm, cv2.convexHull(np.round(pts_o).astype(np.int32)), 255)
    cv2.fillConvexPoly(inn, cv2.convexHull(np.round(pts_i).astype(np.int32)), 255)
    verm_m = (verm > 0) & (inn == 0)
    # upper lip edge y
    upper = pts_o[pts_o[:, 1].argsort()[:8]]
    uy = float(np.median(upper[:, 1]))
    yy, xx = np.mgrid[0:h, 0:w]
    # narrow band 2-8px above upper vermilion, within mouth x span
    x0, x1 = float(pts_o[:, 0].min()), float(pts_o[:, 0].max())
    narrow = (yy >= uy - 8) & (yy <= uy - 2) & (xx >= x0) & (xx <= x1) & (verm == 0)
    phil = (yy >= uy - 22) & (yy <= uy - 10) & (xx >= x0 + 0.2 * (x1 - x0)) & (xx <= x1 - 0.2 * (x1 - x0))
    return verm_m, narrow, phil


def analyze_video(path: str, wav: str, a_stats: dict) -> dict:
    cap = cv2.VideoCapture(path)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok or f is None:
            break
        frames.append(f)
    cap.release()
    n = len(frames)
    if n < 5:
        raise RuntimeError(f"too few frames: {path}")
    h, w = frames[0].shape[:2]
    opens = np.full(n, np.nan)
    dL85 = []
    da25 = []
    narrow_dL = []
    flash_dLmed = []
    flash_dLp90 = []
    batch_boundary = []
    prev_Lmed = None
    prev_Lp90 = None

    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False, max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.4, min_tracking_confidence=0.4,
    ) as fm:
        for i, bgr in enumerate(frames):
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            res = fm.process(rgb)
            if not res.multi_face_landmarks:
                continue
            lms = res.multi_face_landmarks[0].landmark
            opens[i] = _mouth_open(lms, w, h)
            verm, narrow, phil = _vermilion_band_mask(lms, w, h)
            lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
            # exclude dark cavity / teeth-ish
            verm2 = verm & (lab[:, :, 0] >= 75) & (lab[:, :, 1] > 130)
            if int(verm2.sum()) >= 20:
                Lp85 = float(np.percentile(lab[:, :, 0][verm2], 85))
                ap25 = float(np.percentile(lab[:, :, 1][verm2], 25))
                Lmed = float(np.median(lab[:, :, 0][verm2]))
                Lp90 = float(np.percentile(lab[:, :, 0][verm2], 90))
                dL85.append(Lp85 - float(a_stats["L_A_p85"]))
                da25.append(ap25 - float(a_stats["a_A_p25"]))
                if prev_Lmed is not None:
                    flash_dLmed.append(abs(Lmed - prev_Lmed))
                    flash_dLp90.append(abs(Lp90 - prev_Lp90))
                    if i % 8 == 0:
                        batch_boundary.append(abs(Lmed - prev_Lmed))
                prev_Lmed, prev_Lp90 = Lmed, Lp90
            if int(narrow.sum()) >= 10 and int(phil.sum()) >= 10:
                nL = float(np.percentile(lab[:, :, 0][narrow], 85))
                # relative to A narrow baseline stored as optional; else vs philtrum
                pL = float(np.percentile(lab[:, :, 0][phil], 85))
                narrow_dL.append(nL - pL)

    valid = np.isfinite(opens)
    if valid.any() and not valid.all():
        idx = np.arange(n)
        opens[~valid] = np.interp(idx[~valid], idx[valid], opens[valid])
    elif not valid.any():
        opens[:] = 0.0

    dur = n / fps
    n25 = int(round(dur * 25.0))
    t_native = np.arange(n) / fps
    t25 = np.arange(n25) / 25.0
    opens25 = np.interp(t25, t_native, opens)
    env = audio_rms_25fps(wav, n25)

    def corr(a, b):
        if len(a) < 5 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])

    zero = corr(opens25, env)
    best_lag, best_c = 0, zero
    for lag in range(-12, 13):
        if lag < 0:
            c = corr(opens25[-lag:], env[: n25 + lag])
        elif lag > 0:
            c = corr(opens25[: n25 - lag], env[lag:])
        else:
            c = zero
        if c > best_c:
            best_c, best_lag = c, lag

    # stamp opens
    stamps = {}
    for s in STAMPS:
        fi = int(round(s * fps))
        if 0 <= fi < n:
            stamps[str(s)] = float(opens[fi]) if np.isfinite(opens[fi]) else None

    return {
        "path": path,
        "frames": n,
        "fps": fps,
        "corr_zero": zero,
        "corr_best": best_c,
        "best_lag_frames": best_lag,
        "open_range": float(np.nanmax(opens25) - np.nanmin(opens25)) if n25 else 0.0,
        "dL_p85_mean": float(np.mean(dL85)) if dL85 else None,
        "dL_p85_p95": float(np.percentile(dL85, 95)) if dL85 else None,
        "da_p25_mean": float(np.mean(da25)) if da25 else None,
        "narrow_vs_phil_mean": float(np.mean(narrow_dL)) if narrow_dL else None,
        "flash_dLmed_mean": float(np.mean(flash_dLmed)) if flash_dLmed else None,
        "flash_dLp90_mean": float(np.mean(flash_dLp90)) if flash_dLp90 else None,
        "batch8_flash_mean": float(np.mean(batch_boundary)) if batch_boundary else None,
        "white_lip_frames_dL85_gt8": int(np.sum(np.asarray(dL85) > 8.0)) if dL85 else 0,
        "stamps_open": stamps,
    }


def sample_a_stats(carrier: str) -> dict:
    """FaceMesh-based A vermilion percentiles (matches QC space)."""
    cap = cv2.VideoCapture(carrier)
    Ls, As = [], []
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False, max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.4, min_tracking_confidence=0.4,
    ) as fm:
        i = 0
        while len(Ls) < 5000:
            ok, f = cap.read()
            if not ok or f is None:
                break
            if i % 2 != 0:
                i += 1
                continue
            i += 1
            h, w = f.shape[:2]
            res = fm.process(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            if not res.multi_face_landmarks:
                continue
            verm, _, _ = _vermilion_band_mask(res.multi_face_landmarks[0].landmark, w, h)
            lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB).astype(np.float32)
            verm2 = verm & (lab[:, :, 0] >= 75) & (lab[:, :, 1] > 135)
            if int(verm2.sum()) < 20:
                continue
            Ls.extend(lab[:, :, 0][verm2].tolist())
            As.extend(lab[:, :, 1][verm2].tolist())
    cap.release()
    arrL = np.asarray(Ls, dtype=np.float64)
    arrA = np.asarray(As, dtype=np.float64)
    return {
        "L_A_p50": float(np.percentile(arrL, 50)),
        "L_A_p85": float(np.percentile(arrL, 85)),
        "a_A_p50": float(np.percentile(arrA, 50)),
        "a_A_p25": float(np.percentile(arrA, 25)),
        "n": float(len(Ls)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--carrier", required=True)
    ap.add_argument("--wav", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--videos", nargs="+", required=True, help="name=path pairs")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    a_stats = sample_a_stats(args.carrier)
    (out / "a_lip_stats.json").write_text(json.dumps(a_stats, indent=2), encoding="utf-8")
    rows = []
    for item in args.videos:
        if "=" not in item:
            raise SystemExit(f"bad video arg: {item}")
        name, path = item.split("=", 1)
        print(f"[qc] {name} -> {path}", flush=True)
        m = analyze_video(path, args.wav, a_stats)
        m["name"] = name
        rows.append(m)
        (out / f"qc_{name}.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    # CSV
    keys = [
        "name", "corr_zero", "corr_best", "best_lag_frames", "open_range",
        "dL_p85_mean", "dL_p85_p95", "da_p25_mean", "narrow_vs_phil_mean",
        "flash_dLmed_mean", "flash_dLp90_mean", "batch8_flash_mean", "white_lip_frames_dL85_gt8",
    ]
    with open(out / "qc_summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    (out / "qc_summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[qc] DONE", out / "qc_summary.csv", flush=True)


if __name__ == "__main__":
    main()
