# -*- coding: utf-8 -*-
"""cun Catalog-B 全片量產（靜態底圖快取）。"""
from __future__ import annotations

import importlib
import json
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

import catalog_b_longform as lb

importlib.reload(lb)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "_batch_catalog_b_longform"
SRC = ROOT / "teachers" / "cun" / "A_carrier.mp4"


def _mux_h264_keep_audio(src_mp4: Path, silent_mp4: Path, out_mp4: Path) -> dict:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        silent_mp4.replace(out_mp4)
        return {"encoder": "mp4v_fallback_no_ffmpeg", "has_audio": None}
    cmd = [
        ffmpeg, "-y",
        "-i", str(silent_mp4), "-i", str(src_mp4),
        "-map", "0:v:0", "-map", "1:a?",
        "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p",
        "-c:a", "copy", "-shortest", str(out_mp4),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or (not out_mp4.exists()):
        cmd2 = [
            ffmpeg, "-y",
            "-i", str(silent_mp4), "-i", str(src_mp4),
            "-map", "0:v:0", "-map", "1:a?",
            "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-shortest", str(out_mp4),
        ]
        r2 = subprocess.run(cmd2, capture_output=True, text=True)
        if r2.returncode != 0 or (not out_mp4.exists()):
            silent_mp4.replace(out_mp4)
            return {"encoder": "mp4v_fallback", "has_audio": False}
        # 來源多半無音軌
        return {"encoder": "libx264+aac", "has_audio": False}
    return {"encoder": "libx264+copy", "has_audio": False}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / "cun"
    dest.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    bg, mask, ref_orig, info = lb.build_bg_clean_and_mask_b(SRC, log_cb=print)
    cv2.imwrite(str(dest / "bg_clean.jpg"), bg)
    cv2.imwrite(str(dest / "mask.png"), mask)
    (dest / "bg_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    cap = cv2.VideoCapture(str(SRC))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or bg.shape[1])
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or bg.shape[0])
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    out_mp4 = dest / "cun_catalog_b_longform.mp4"
    silent_mp4 = dest / "cun_silent_tmp.mp4"
    wr = cv2.VideoWriter(str(silent_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    n_ok = n_cache = n_pass = 0
    qc = []
    for i in range(n):
        ok, fr = cap.read()
        if not ok:
            break
        er, st = lb.apply_bg_cache_b(fr, bg, mask, ref_orig=ref_orig)
        wr.write(er)
        n_ok += 1
        if st.get("mode") == "bg_cache":
            n_cache += 1
        else:
            n_pass += 1
        if i % 250 == 0 or i == n - 1 or i in (0, n // 2, max(0, n - 1)):
            x1 = min(w, max(280, int(0.30 * w)))
            ba = np.hstack([fr[:, :x1], er[:, :x1]])
            cv2.imwrite(str(dest / f"qc_f{i:05d}_ba.jpg"), ba)
            qc.append({"frame": i, **{k: st.get(k) for k in ("mode", "mask_px", "used_px", "route")}})
        if (i + 1) % 100 == 0:
            print(f"[cun] {i+1}/{n} mode={st.get('mode')}", flush=True)
    cap.release()
    wr.release()
    enc = _mux_h264_keep_audio(SRC, silent_mp4, out_mp4)
    try:
        if silent_mp4.exists() and silent_mp4.resolve() != out_mp4.resolve():
            silent_mp4.unlink()
    except OSError:
        pass
    row = {
        "teacher": "cun",
        "src": str(SRC),
        "out": str(out_mp4),
        "frames": n_ok,
        "cache_frames": n_cache,
        "passthrough_frames": n_pass,
        "cache_ratio": round(n_cache / max(1, n_ok), 4),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "mask_px": info.get("mask_px"),
        "encode": enc,
        "qc": qc,
        "bg_info": info,
    }
    summary = {"rule": "CATALOG_B_CUN_LONGFORM", "stamp": time.strftime("%Y%m%d_%H%M%S"), "row": row}
    (dest / "run.json").write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
