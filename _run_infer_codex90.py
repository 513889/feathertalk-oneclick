# -*- coding: utf-8 -*-
"""5060：Codex 90s 色修綠幕載體 → gao C 推論（標題／字幕跟 B，不去字移植）。"""
import os, sys, time, json, subprocess
from pathlib import Path

root = Path(r"D:\AI_Experiments\feathertalk_oneclick")
sys.path.insert(0, str(root))
os.environ["FEATHERTALK_DIR"] = r"D:\AI_Experiments\FeatherTalk"
os.environ["FT_ASCII_WORK"] = r"D:\AI_Experiments\feathertalk_oneclick\_ft_work"
os.environ["FT_BACKEND"] = "local"
os.environ["FT_TRANSPLANT_REGIONS"] = "bottom"
os.environ["FT_TRANSPLANT_BLACK_PLATE"] = "1"
os.environ["FT_MATCH_LOOK_TO_B"] = "1"
os.environ["PYTHONUTF8"] = "1"
os.environ["PYTHONIOENCODING"] = "utf-8"
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from pipeline import run_lipsync_job


def log(m):
    try:
        print("[%s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)
    except Exception:
        print("[%s] %s" % (time.strftime("%H:%M:%S"), str(m).encode("ascii", "replace").decode("ascii")), flush=True)


job = root / "jobs" / "gao_board_10m_codex90"
job.mkdir(parents=True, exist_ok=True)
b = job / "B_clip_10m.mp4"
if not b.exists():
    src_b = root / "jobs" / "gao_board_10m_gs0130" / "B_clip_10m.mp4"
    if not src_b.exists():
        src_b = root / "B_clip_10m.mp4"
    import shutil
    shutil.copy2(src_b, b)
    log("copied B -> %s" % b)

carrier = Path(r"D:\AI_Experiments\feathertalk_oneclick\_codex_chroma_pack\A_codex_chroma_full_90s_colorfix.mp4")
if not carrier.exists() or carrier.stat().st_size < 1_000_000:
    raise SystemExit("missing carrier: %s" % carrier)

tr = root / "_stage_gs0130" / "B_transcript.srt"
if not tr.exists():
    tr2 = root / "jobs" / "gao_board_10m_gs0130" / "B_transcript.srt"
    if tr2.exists():
        tr = tr2

title_main = "三乘菩提之法華經講義(四)"
title_sub = "莊嚴王三昧與淨光明三昧"

kwargs = dict(
    teacher_id="gao",
    b_input_path=b,
    job_id="gao_board_10m_codex90",
    log_cb=log,
    b_ref_video_path=b,
    mode="trial",
    clean_overlays=False,
    # 目錄標題／字幕，不移植 B 畫面字
    transplant_b_overlays=False,
    title_left_main=title_main,
    title_left_sub=title_sub,
    title_right="67",
    title_right_start_sec=0.0,
    title_right_interval_sec=0.0,
    transcript_path=tr if tr.exists() else None,
    transcript_burn=True,
    transcript_help_timing=True,
    transcript_archive=True,
    carrier_source="upload",
    carrier_mp4=carrier,
)

log("A=%s (%.1f MB)" % (carrier, carrier.stat().st_size / 1e6))
log("B=%s" % b)
log("SRT=%s" % (tr if tr.exists() else None))
res = run_lipsync_job(**kwargs)

aside = job / "A_vs_B_side.mp4"
a = job / "A_carrier_extended_1080p25.mp4"
bnorm = job / "B_ref_1080p25.mp4"
if a.exists() and bnorm.exists():
    log("make A vs B side")
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-i", str(a), "-i", str(bnorm),
            "-filter_complex",
            "[0:v]scale=1280:720:flags=lanczos,setsar=1[v0];[1:v]scale=1280:720:flags=lanczos,setsar=1[v1];[v0][v1]hstack=inputs=2[v]",
            "-map", "[v]", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            str(aside),
        ],
        check=False,
    )

print(
    "RESULT",
    json.dumps(
        {
            "C": res.get("output_video"),
            "C_plus": res.get("output_video_plus"),
            "C_plus_vs_B": res.get("side_video"),
            "C_vs_A": res.get("side_video_a"),
            "A_vs_B": str(aside) if aside.exists() else None,
            "job": str(job),
        },
        ensure_ascii=False,
    ),
)
