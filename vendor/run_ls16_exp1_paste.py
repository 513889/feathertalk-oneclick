# -*- coding: utf-8 -*-
"""Paste-only Exp-1a/1b runner: reuse raw_15s_g30.mp4, no diffusion re-run."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from mouth_paste_ls16_exp1 import (  # noqa: E402
    create_mouth_paster_exp1,
    sample_carrier_vermilion_stats,
)


def _find_ffmpeg() -> str:
    known = [
        r"C:\Program Files\ffmpeg-20260112-full_build\bin\ffmpeg.exe",
        r"C:\ffmpeg\bin\ffmpeg.exe",
    ]
    for p in known:
        if os.path.isfile(p):
            return p
    return shutil.which("ffmpeg") or "ffmpeg"


class FastPFLD110:
    def __init__(self, ft_dir: str) -> None:
        du_dir = os.path.join(ft_dir, "data_utils")
        if du_dir not in sys.path:
            sys.path.insert(0, du_dir)
        if ft_dir not in sys.path:
            sys.path.insert(0, ft_dir)
        from face_utils import compute_face_bbox
        from get_landmark import Landmark, face_det

        self._compute_face_bbox = compute_face_bbox
        self._face_det = face_det
        prev = os.getcwd()
        os.chdir(du_dir)
        try:
            self._lm = Landmark()
        finally:
            os.chdir(prev)

    def _pfld_on_crop(self, cropped_bgr: np.ndarray, x1: int, y1: int) -> np.ndarray:
        h, w = cropped_bgr.shape[:2]
        inp = cv2.resize(cropped_bgr, (192, 192)).astype(np.float32) / 255.0
        inp_t = torch.from_numpy(inp.transpose(2, 0, 1))[None].to(self._lm.device)
        with torch.no_grad():
            pre = self._lm.pfld_backbone(inp_t)[0].detach().cpu().numpy() + self._lm.mean_face
        pre = pre.reshape(-1, 2).astype(np.float32)
        pre[:, 0] = pre[:, 0] * float(w) + float(x1)
        pre[:, 1] = pre[:, 1] * float(h) + float(y1)
        return pre

    @staticmethod
    def _crop_with_pad(img_bgr: np.ndarray, box, size: int) -> np.ndarray:
        h, w = img_bgr.shape[:2]
        x1, y1, _, _ = (int(v) for v in box)
        x2 = x1 + size
        y2 = y1 + size
        dx = max(0, -x1)
        dy = max(0, -y1)
        cx1 = max(0, x1)
        cy1 = max(0, y1)
        edx = max(0, x2 - w)
        edy = max(0, y2 - h)
        cx2 = min(w, x2)
        cy2 = min(h, y2)
        cropped = img_bgr[cy1:cy2, cx1:cx2]
        if dx > 0 or dy > 0 or edx > 0 or edy > 0:
            cropped = cv2.copyMakeBorder(cropped, dy, edy, dx, edx, cv2.BORDER_CONSTANT, value=0)
        return cropped

    def detect_pair(self, orig_bgr: np.ndarray, pred_bgr: np.ndarray):
        cropped_imgs, boxes_list, _, _ = self._face_det(orig_bgr, self._lm.det_net)
        if not cropped_imgs or not boxes_list:
            return None, None, None
        cropped_orig = cropped_imgs[0]
        x1, y1, _, _ = boxes_list[0]
        size = int(cropped_orig.shape[0])
        lms_orig = self._pfld_on_crop(cropped_orig, int(x1), int(y1))
        cropped_pred = self._crop_with_pad(pred_bgr, boxes_list[0], size)
        lms_pred = self._pfld_on_crop(cropped_pred, int(x1), int(y1))
        bbox = self._compute_face_bbox(np.round(lms_orig).astype(np.int32))
        return bbox, lms_orig, lms_pred


def run(args: argparse.Namespace) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(args.save_path)) or ".", exist_ok=True)
    pfld = FastPFLD110(args.feathertalk_dir)
    paster = create_mouth_paster_exp1(mode=args.mode)

    if args.mode in ("lipstat", "1b", "exp1b"):
        print("[exp1] sampling carrier vermilion stats...", flush=True)
        stats = sample_carrier_vermilion_stats(
            args.carrier_video,
            pfld.detect_pair,
            max_frames=int(args.stat_frames),
            stride=2,
        )
        paster.set_lip_stats(stats)
        with open(args.save_path + ".lip_stats.json", "w", encoding="utf-8") as fh:
            json.dump(stats, fh, ensure_ascii=False, indent=2)
        print("[exp1] lip_stats=" + json.dumps(stats), flush=True)

    cap_a = cv2.VideoCapture(args.carrier_video)
    cap_r = cv2.VideoCapture(args.raw_video)
    if not cap_a.isOpened() or not cap_r.isOpened():
        raise RuntimeError("cannot open carrier/raw")
    fps = float(cap_r.get(cv2.CAP_PROP_FPS) or 25.0)
    w = int(cap_r.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap_r.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_raw = int(cap_r.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    print(f"[exp1] raw={w}x{h}@{fps} frames~{n_raw} mode={paster.mode}", flush=True)

    ffmpeg = _find_ffmpeg()
    tmp_raw = args.save_path + ".raw.mp4"
    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-i",
        args.audio_wav,
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_range",
        "tv",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "44100",
        "-shortest",
        "-movflags",
        "+faststart",
        args.save_path,
    ]
    ff_err_path = args.save_path + ".ffmpeg.log"
    ff_err = open(ff_err_path, "wb")
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=ff_err)

    t0 = time.time()
    pasted = 0
    done = 0
    hb_path = args.save_path + ".progress.txt"

    def _hb(msg: str) -> None:
        print(msg, flush=True)
        try:
            with open(hb_path, "w", encoding="utf-8") as fh:
                fh.write(msg + "\n")
                fh.flush()
        except Exception:
            pass

    _hb(f"[exp1] enter_loop n_raw={n_raw}")
    while True:
        ok_r, raw_bgr = cap_r.read()
        if not ok_r or raw_bgr is None:
            break
        ok_a, a_bgr = cap_a.read()
        if not ok_a or a_bgr is None:
            # loop/hold last if carrier shorter — should not happen for 16s carrier
            cap_a.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(cap_a.get(cv2.CAP_PROP_FRAME_COUNT)) - 1))
            ok_a, a_bgr = cap_a.read()
            if not ok_a or a_bgr is None:
                break
        if a_bgr.shape[:2] != raw_bgr.shape[:2]:
            a_bgr = cv2.resize(a_bgr, (raw_bgr.shape[1], raw_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
        out = a_bgr.copy()
        if done < 3 or done % 10 == 0:
            _hb(f"[exp1] before_detect frame={done+1}")
        bbox, lms_o, lms_p = pfld.detect_pair(a_bgr, raw_bgr)
        if done < 3 or done % 10 == 0:
            _hb(f"[exp1] after_detect frame={done+1} bbox={bbox is not None}")
        if bbox is not None and lms_o is not None:
            xmin, ymin, xmax, ymax = bbox
            xmin = max(0, min(w - 1, int(xmin)))
            xmax = max(xmin + 1, min(w, int(xmax)))
            ymin = max(0, min(h - 1, int(ymin)))
            ymax = max(ymin + 1, min(h, int(ymax)))
            pred_crop = raw_bgr[ymin:ymax, xmin:xmax]
            paster.paste(
                out,
                pred_crop,
                (xmin, ymin, xmax, ymax),
                lms_o,
                pred_is_full_box=True,
                pred_landmarks=lms_p,
            )
            pasted += 1
        assert enc.stdin is not None
        enc.stdin.write(out.tobytes())
        if done < 3:
            _hb(f"[exp1] after_write frame={done+1}")
        done += 1
        if done == 1 or done % 10 == 0:
            _hb(
                f"[exp1] {done}/{n_raw} pasted={pasted} fallback={paster.fallback_count} "
                f"{done / max(0.01, time.time() - t0):.1f}fps"
            )

    cap_a.release()
    cap_r.release()
    if enc.stdin is not None:
        enc.stdin.close()
    rc = enc.wait()
    try:
        ff_err.close()
    except Exception:
        pass
    err = ""
    try:
        with open(ff_err_path, "r", encoding="utf-8", errors="ignore") as fh:
            err = fh.read()
    except Exception:
        pass
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed rc={rc}\n{err[-2000:]}")
    meta = {
        "mode": paster.mode,
        "frames": done,
        "pasted": pasted,
        "fallback": int(paster.fallback_count),
        "seconds": float(time.time() - t0),
        "save_path": args.save_path,
        "L_skin": paster.L_skin,
        "clarity_gain": paster.clarity_gain,
        "lip_stats": paster.lip_stats,
    }
    with open(args.save_path + ".meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    print("[exp1] DONE " + json.dumps(meta), flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--carrier_video", required=True)
    p.add_argument("--raw_video", required=True)
    p.add_argument("--audio_wav", required=True)
    p.add_argument("--save_path", required=True)
    p.add_argument("--mode", default="geom", choices=("geom", "lipstat", "1a", "1b", "exp1a", "exp1b"))
    p.add_argument("--feathertalk_dir", default=r"D:\AI_Experiments\FeatherTalk")
    p.add_argument("--stat_frames", type=int, default=80)
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
