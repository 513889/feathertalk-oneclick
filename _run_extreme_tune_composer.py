# -*- coding: utf-8 -*-
"""Composer 極致短試：15s 對嘴 + 音畫延遲掃描取最佳。

策略（與其他 agent 分工用）：
1) A 用 ≥180s 連續母片切前段（避免短 A 往回格）
2) FT_MATCH_LOOK_TO_B=0（防雪花／假銳利）
3) 推論後對成片做音訊延遲掃描（-12～+12 格），以嘴↔聲相關最大且 |lag| 最小為準
4) 產出裸 C、最佳延遲版、與舊 15s 基線並排
"""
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
os.environ.setdefault("FT_HOST", "0.0.0.0")

from media_utils import check_sync_gate, normalize_video_1080p25, resync_av_by_lag  # noqa: E402
from pipeline import run_lipsync_job  # noqa: E402

FFMPEG = "ffmpeg"
JOB_ID = "extreme_tune_composer_15s_20261214"
TEACHER = "gao_green_raw_90s_20261213"
LIB_VER = "v_20261213_220835_raw_green_90s_experiment"
A_LONG = ROOT / "jobs" / "_prep_15s_preview" / "A_raw_green_aligned_181s.mp4"
B_15 = ROOT / "jobs" / "_prep_15s_preview" / "B_clip_15s.mp4"
BASELINE_C = Path(r"E:\FeatherTalk_簡報包_20261214\21_FeatherTalk_裸對嘴_15秒.mp4")
# baseline may only exist on johnson; also try sync folder / prior job
BASELINE_CANDIDATES = [
    ROOT / "jobs" / "gao_green_raw_custom25_10m_20261214" / "C_1080p25.mp4",  # too long; skip for side
]


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    try:
        print(line, flush=True)
    except UnicodeEncodeError:
        print(line.encode("utf-8", "replace").decode("utf-8"), flush=True)


def ff(cmd: list[str]) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout or "")[-800:])


def cut_a(src: Path, dst: Path, sec: float = 30.0) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    ff(
        [
            FFMPEG,
            "-y",
            "-ss",
            "0",
            "-i",
            str(src),
            "-t",
            str(sec),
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
            str(dst),
        ]
    )


def side_by_side(left: Path, right: Path, out: Path) -> None:
    ff(
        [
            FFMPEG,
            "-y",
            "-i",
            str(left),
            "-i",
            str(right),
            "-filter_complex",
            "[0:v]scale=960:540:flags=lanczos,setsar=1,drawtext=text='EXTREME':x=12:y=12:fontsize=28:fontcolor=white:box=1:boxcolor=black@0.5[v0];"
            "[1:v]scale=960:540:flags=lanczos,setsar=1,drawtext=text='BASELINE':x=12:y=12:fontsize=28:fontcolor=white:box=1:boxcolor=black@0.5[v1];"
            "[v0][v1]hstack=inputs=2[v]",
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
            str(out),
        ]
    )


def sweep_audio_lag(c_mp4: Path, out_dir: Path) -> dict:
    """掃描音訊延遲，回傳最佳結果。"""
    best = None
    rows = []
    for lag in range(-12, 13):
        trial = out_dir / f"C_lag{lag:+d}.mp4"
        try:
            if lag == 0:
                shutil.copy2(c_mp4, trial)
            else:
                resync_av_by_lag(c_mp4, lag, trial)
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
            # 分數：通過優先；再比相關；再比殘餘 |lag|
            score = (
                1 if row["passed"] else 0,
                float(row["best_corr"] or -1),
                -abs(int(row["best_lag_frames"] or 99)),
            )
            if best is None or score > best[0]:
                best = (score, row)
            log(
                f"lag_scan {lag:+d} corr={row['best_corr']} resid={row['best_lag_frames']} pass={row['passed']}"
            )
        except Exception as e:
            rows.append({"lag_applied": lag, "error": str(e)})
            log(f"lag_scan {lag:+d} FAIL {e}")
    assert best is not None, "延遲掃描無任何成功樣本"
    return {"best": best[1], "all": rows}


def main() -> None:
    jdir = ROOT / "jobs" / JOB_ID
    jdir.mkdir(parents=True, exist_ok=True)
    a_cut = jdir / "A_30s_from_181s.mp4"
    if not A_LONG.exists():
        raise FileNotFoundError(A_LONG)
    if not B_15.exists():
        raise FileNotFoundError(B_15)

    log(f"cut A 30s from {A_LONG.name}")
    cut_a(A_LONG, a_cut, 30.0)
    a_norm = jdir / "A_30s_1080p25.mp4"
    normalize_video_1080p25(a_cut, a_norm, keep_audio=False)

    log("run_lipsync_job trial 15s extreme")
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
    c_path = Path(result.get("output_video") or (jdir / "C_1080p25.mp4"))
    # prefer bare C if titled was returned
    bare = jdir / "C_1080p25.mp4"
    if bare.exists() and bare.stat().st_size > 1000:
        c_path = bare

    log(f"bare C = {c_path}")
    sweep_dir = jdir / "lag_sweep"
    sweep_dir.mkdir(exist_ok=True)
    sweep = sweep_audio_lag(c_path, sweep_dir)
    best = sweep["best"]
    best_c = Path(best["path"])
    final_c = jdir / "C_extreme_best_lag.mp4"
    shutil.copy2(best_c, final_c)

    # baseline: trim first 15s from old 10m C if local 15s missing on 5060
    baseline = jdir / "C_baseline_15s.mp4"
    src10 = ROOT / "jobs" / "gao_green_raw_custom25_10m_20261214" / "C_1080p25.mp4"
    if src10.exists():
        ff(
            [
                FFMPEG,
                "-y",
                "-ss",
                "0",
                "-i",
                str(src10),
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
        side_by_side(final_c, baseline, side)
        log(f"side = {side}")
    else:
        side = None

    summary = {
        "job_id": JOB_ID,
        "strategy": [
            "A from 181s continuous (30s cut)",
            "FT_MATCH_LOOK_TO_B=0",
            "post-infer audio lag sweep -12..+12",
            "no B subtitle transplant (bare mouth focus)",
        ],
        "best_lag": best,
        "output_extreme_c": str(final_c),
        "output_side": str(side) if side else None,
        "lipsync_result_keys": list(result.keys()) if isinstance(result, dict) else [],
        "metrics": result.get("metrics") if isinstance(result, dict) else None,
    }
    (jdir / "extreme_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (jdir / "lag_sweep.json").write_text(
        json.dumps(sweep, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log(f"DONE best_lag={best.get('lag_applied')} corr={best.get('best_corr')} -> {final_c}")


if __name__ == "__main__":
    main()
