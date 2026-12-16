# -*- coding: utf-8 -*-
"""Catalog-A 四師長片批次：建 bg_clean → 全片快取貼圖（跳過 cun）。"""
from __future__ import annotations

import importlib
import json
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

import catalog_a_longform as lf

importlib.reload(lf)


def _mux_h264_keep_audio(src_mp4: Path, silent_mp4: Path, out_mp4: Path) -> dict:
    """libx264 重編碼影軌並盡量 copy 原片音軌。"""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        silent_mp4.replace(out_mp4)
        return {"encoder": "mp4v_fallback_no_ffmpeg", "has_audio": None}
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(silent_mp4),
        "-i",
        str(src_mp4),
        "-map",
        "0:v:0",
        "-map",
        "1:a?",
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-preset",
        "medium",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "copy",
        "-shortest",
        str(out_mp4),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or (not out_mp4.exists()):
        # 無音軌或 copy 失敗時改 AAC
        cmd2 = [
            ffmpeg,
            "-y",
            "-i",
            str(silent_mp4),
            "-i",
            str(src_mp4),
            "-map",
            "0:v:0",
            "-map",
            "1:a?",
            "-c:v",
            "libx264",
            "-crf",
            "17",
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(out_mp4),
        ]
        r2 = subprocess.run(cmd2, capture_output=True, text=True)
        if r2.returncode != 0 or (not out_mp4.exists()):
            silent_mp4.replace(out_mp4)
            return {
                "encoder": "mp4v_fallback",
                "ffmpeg_err": (r.stderr or "")[-400:],
            }
        return {"encoder": "libx264+aac", "has_audio": True}
    return {"encoder": "libx264+copy", "has_audio": True}

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "_batch_catalog_a_longform"

CASES = [
    ("gao", ROOT / "teachers" / "gao" / "A_carrier.mp4"),
    ("wei", ROOT / "teachers" / "wei" / "A_carrier.mp4"),
    ("zhengdun", ROOT / "teachers" / "正墩老師" / "A_carrier.mp4"),
    ("zhengyuan", ROOT / "teachers" / "正源老師" / "A_carrier.mp4"),
]


def render_full(
    tag: str,
    src: Path,
    *,
    max_frames: int | None = None,
    sample_qc_every: int = 250,
) -> dict:
    dest = OUT / tag
    dest.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    bg, mask, ref_orig, info = lf.build_bg_clean_and_mask(src, log_cb=print)
    cv2.imwrite(str(dest / "bg_clean.jpg"), bg)
    cv2.imwrite(str(dest / "mask.png"), mask)
    (dest / "bg_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    cap = cv2.VideoCapture(str(src))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or bg.shape[1])
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or bg.shape[0])
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    limit = n if max_frames is None else min(n, int(max_frames))
    out_mp4 = dest / f"{tag}_catalog_a_longform.mp4"
    silent_mp4 = dest / f"{tag}_silent_tmp.mp4"
    wr = cv2.VideoWriter(str(silent_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    prev = None
    n_ok = n_pass = n_cache = 0
    qc_rows = []
    for i in range(limit):
        ok, fr = cap.read()
        if not ok:
            break
        er, st = lf.apply_bg_cache(fr, bg, mask, ref_orig=ref_orig, prev_frame=prev)
        wr.write(er)
        n_ok += 1
        mode = st.get("mode")
        if mode == "bg_cache":
            n_cache += 1
        else:
            n_pass += 1
        if sample_qc_every > 0 and (i % sample_qc_every == 0 or i == limit - 1):
            # 左側帶抽幀 BA
            x1 = min(w, max(220, int(0.22 * w)))
            ba = np.hstack([fr[:, :x1], er[:, :x1]])
            cv2.imwrite(str(dest / f"qc_f{i:05d}_ba.jpg"), ba)
            qc_rows.append({"frame": i, **{k: st.get(k) for k in (
                "mode", "mask_px", "used_px", "is_cat_a"
            )}})
        prev = fr
        if (i + 1) % 100 == 0:
            print(f"[{tag}] {i+1}/{limit} mode={mode}", flush=True)
    cap.release()
    wr.release()
    enc = _mux_h264_keep_audio(src, silent_mp4, out_mp4)
    try:
        if silent_mp4.exists() and silent_mp4.resolve() != out_mp4.resolve():
            silent_mp4.unlink()
    except OSError:
        pass
    row = {
        "teacher": tag,
        "src": str(src),
        "out": str(out_mp4),
        "frames": n_ok,
        "nframes_src": n,
        "cache_frames": n_cache,
        "passthrough_frames": n_pass,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "bg_refs": info.get("refs"),
        "mask_px": info.get("mask_px"),
        "encode": enc,
        "qc": qc_rows,
    }
    (dest / "run.json").write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(row, ensure_ascii=False), flush=True)
    return row


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--max-frames", type=int, default=0, help="0=全片；>0 截斷煙測")
    ap.add_argument("--only", type=str, default="", help="只跑單一講師 tag")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for tag, src in CASES:
        if args.only and tag != args.only:
            continue
        if not src.exists():
            rows.append({"teacher": tag, "ok": False, "error": "missing", "src": str(src)})
            continue
        print(f"=== BATCH {tag} ===", flush=True)
        mf = None if args.max_frames <= 0 else args.max_frames
        rows.append(render_full(tag, src, max_frames=mf))
    summary = {
        "rule": "CATALOG_A_BATCH_LONGFORM",
        "stamp": time.strftime("%Y%m%d_%H%M%S"),
        "rows": rows,
    }
    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("SUMMARY", OUT / "summary.json")


if __name__ == "__main__":
    main()
