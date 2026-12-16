# -*- coding: utf-8 -*-
"""Extreme tune with CORRECT composite-BG mother A (not greenscreen)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(r"D:\AI_Experiments\feathertalk_oneclick")
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ["FT_MATCH_LOOK_TO_B"] = "0"
os.environ.setdefault("FT_ASCII_WORK", str(ROOT / "_ft_work"))

from media_utils import check_sync_gate, normalize_video_1080p25, resync_av_by_lag  # noqa: E402
from pipeline import run_lipsync_job  # noqa: E402

JOB_ID = "extreme_tune_composer_15s_correctA_20261214"
TEACHER = "gao_green_raw_90s_20261213"
LIB_VER = "v_20261213_220835_raw_green_90s_experiment"
# CORRECT mother plate: same composite BG as main demo (NOT raw green)
A_MOTHER = ROOT / "jobs" / "gao_green_raw_custom25_10m_20261214" / "infer_carrier_source.mp4"
B_15 = ROOT / "jobs" / "_prep_15s_preview" / "B_clip_15s.mp4"
BASE_C10 = ROOT / "jobs" / "gao_green_raw_custom25_10m_20261214" / "C_1080p25.mp4"


def log(msg: str) -> None:
    line = "[" + time.strftime("%H:%M:%S") + "] " + msg
    print(line.encode("ascii", "replace").decode("ascii"), flush=True)


def ff(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout or "")[-800:])


def main() -> None:
    jdir = ROOT / "jobs" / JOB_ID
    jdir.mkdir(parents=True, exist_ok=True)
    if not A_MOTHER.exists():
        raise FileNotFoundError("missing composite A mother: " + str(A_MOTHER))
    if not B_15.exists():
        raise FileNotFoundError(B_15)

    a_cut = jdir / "A_mother_30s.mp4"
    log("cut 30s from COMPOSITE mother A (infer_carrier_source)")
    ff(
        [
            "ffmpeg",
            "-y",
            "-ss",
            "0",
            "-i",
            str(A_MOTHER),
            "-t",
            "30",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-an",
            "-movflags",
            "+faststart",
            str(a_cut),
        ]
    )
    a_norm = jdir / "A_mother_30s_1080p25.mp4"
    normalize_video_1080p25(a_cut, a_norm, keep_audio=False)

    log("run_lipsync_job 15s on correct A")
    try:
        result = run_lipsync_job(
            teacher_id=TEACHER,
            b_input_path=B_15,
            job_id=JOB_ID,
            log_cb=log,
            b_ref_video_path=B_15,
            carrier_mp4=a_norm,
            library_version=LIB_VER,
            mode="trial",
            carrier_source="upload",
            transplant_b_overlays=False,
        )
    except Exception as e:
        log("run_lipsync_job raised (may still have C): " + str(e)[:200])
        result = {}

    bare = jdir / "C_1080p25.mp4"
    if not bare.exists() or bare.stat().st_size < 1000:
        raise FileNotFoundError("no bare C after infer")

    sweep_dir = jdir / "lag_sweep"
    sweep_dir.mkdir(exist_ok=True)
    best = None
    rows = []
    for lag in range(-12, 13):
        trial = sweep_dir / ("C_lag%+d.mp4" % lag)
        try:
            if lag == 0:
                shutil.copy2(bare, trial)
            else:
                resync_av_by_lag(bare, lag, trial)
            gate = check_sync_gate(trial)
            row = {
                "lag_applied": lag,
                "best_corr": gate.get("best_corr"),
                "best_lag_frames": gate.get("best_lag_frames"),
                "passed": bool(gate.get("passed")),
                "path": str(trial),
            }
            rows.append(row)
            score = (
                1 if row["passed"] else 0,
                float(row["best_corr"] or -1),
                -abs(int(row["best_lag_frames"] or 99)),
            )
            if best is None or score > best[0]:
                best = (score, row)
            log("lag %+d corr=%s resid=%s" % (lag, row["best_corr"], row["best_lag_frames"]))
        except Exception as e:
            rows.append({"lag_applied": lag, "error": str(e)})
            log("lag %+d FAIL" % lag)

    final_c = jdir / "C_extreme_best_lag.mp4"
    shutil.copy2(best[1]["path"], final_c)
    baseline = jdir / "C_baseline_15s.mp4"
    ff(
        [
            "ffmpeg",
            "-y",
            "-ss",
            "0",
            "-i",
            str(BASE_C10),
            "-t",
            "15",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            str(baseline),
        ]
    )
    side = jdir / "COMPARE_LEFT_extreme_RIGHT_baseline15s.mp4"
    ff(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(final_c),
            "-i",
            str(baseline),
            "-filter_complex",
            "[0:v]scale=960:540:flags=lanczos,setsar=1[v0];[1:v]scale=960:540:flags=lanczos,setsar=1[v1];[v0][v1]hstack=inputs=2[v]",
            "-map",
            "[v]",
            "-map",
            "0:a?",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-c:a",
            "aac",
            "-shortest",
            "-movflags",
            "+faststart",
            str(side),
        ]
    )
    summary = {
        "job_id": JOB_ID,
        "A_source": str(A_MOTHER),
        "A_note": "composite BG mother (NOT greenscreen)",
        "strategy": [
            "correct composite A mother",
            "FT_MATCH_LOOK_TO_B=0",
            "audio lag sweep -12..+12",
            "bare C",
        ],
        "best_lag": best[1],
        "output_extreme_c": str(final_c),
        "output_side": str(side),
        "lipsync_keys": list(result.keys()) if isinstance(result, dict) else [],
    }
    (jdir / "extreme_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (jdir / "lag_sweep.json").write_text(
        json.dumps({"best": best[1], "all": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    log("DONE best_lag=%s corr=%s" % (best[1].get("lag_applied"), best[1].get("best_corr")))


if __name__ == "__main__":
    main()
