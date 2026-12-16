# -*- coding: utf-8 -*-
"""Resume extreme tune: lag sweep + compare from existing bare C."""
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

from media_utils import check_sync_gate, resync_av_by_lag  # noqa: E402

JOB = ROOT / "jobs" / "extreme_tune_composer_15s_20261214"
C = JOB / "C_1080p25.mp4"
SRC10 = ROOT / "jobs" / "gao_green_raw_custom25_10m_20261214" / "C_1080p25.mp4"


def log(msg: str) -> None:
    line = "[" + time.strftime("%H:%M:%S") + "] " + msg
    safe = line.encode("ascii", "replace").decode("ascii")
    print(safe, flush=True)


def ff(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout or "")[-800:])


def main():
    if not C.exists():
        raise FileNotFoundError(C)
    sweep_dir = JOB / "lag_sweep"
    sweep_dir.mkdir(exist_ok=True)
    best = None
    rows = []
    for lag in range(-12, 13):
        trial = sweep_dir / ("C_lag%+d.mp4" % lag)
        try:
            if lag == 0:
                shutil.copy2(C, trial)
            else:
                resync_av_by_lag(C, lag, trial)
            gate = check_sync_gate(trial)
            row = {
                "lag_applied": lag,
                "best_corr": gate.get("best_corr"),
                "best_lag_frames": gate.get("best_lag_frames"),
                "lag0_corr": gate.get("lag0_corr"),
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
            log(
                "lag %+d corr=%s resid=%s pass=%s"
                % (lag, row["best_corr"], row["best_lag_frames"], row["passed"])
            )
        except Exception as e:
            rows.append({"lag_applied": lag, "error": str(e)})
            log("lag %+d FAIL %s" % (lag, e))
    assert best is not None
    final_c = JOB / "C_extreme_best_lag.mp4"
    shutil.copy2(best[1]["path"], final_c)
    baseline = JOB / "C_baseline_15s.mp4"
    if SRC10.exists():
        ff(
            [
                "ffmpeg",
                "-y",
                "-ss",
                "0",
                "-i",
                str(SRC10),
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
        side = JOB / "COMPARE_LEFT_extreme_RIGHT_baseline15s.mp4"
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
    else:
        side = None
    summary = {
        "job_id": JOB.name,
        "strategy": [
            "A from 181s continuous (30s cut)",
            "FT_MATCH_LOOK_TO_B=0",
            "post-infer audio lag sweep -12..+12",
            "bare mouth focus",
        ],
        "best_lag": best[1],
        "output_extreme_c": str(final_c),
        "output_side": str(side) if side else None,
        "qc_note": "lipsync finished earlier; this resume only lag-sweep",
    }
    (JOB / "extreme_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (JOB / "lag_sweep.json").write_text(
        json.dumps({"best": best[1], "all": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    log("DONE best_lag=%s corr=%s -> %s" % (best[1].get("lag_applied"), best[1].get("best_corr"), final_c))


if __name__ == "__main__":
    main()
