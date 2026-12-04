# -*- coding: utf-8 -*-
"""5060Ti 16GB 本機 GPU 端對端試跑：新老師（a28_001 當 A，a28_002 當 B），全本機執行免開 AutoDL。"""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

from media_utils import detect_speaker_segments, download_video_1080p, normalize_video_1080p25
from pipeline import APP_ROOT, create_teacher_from_source, run_lipsync_job

URL_A = "https://video.enlighten.org.tw/zh-tw/a/a28/6933-a28_001"
URL_B = "https://video.enlighten.org.tw/zh-tw/a/a28/6934-a28_002"
LOG_FILE = APP_ROOT / "test_5060_new_teacher.log"


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def main() -> None:
    LOG_FILE.write_text("", encoding="utf-8")
    log("=== 5060Ti 16GB 本機 GPU 開始試跑新老師（a28_001 / a28_002）===")
    prof = create_teacher_from_source(
        name="正光老師_a28",
        log_cb=log,
        page_urls=[URL_A, URL_B],
        target_train_sec=180.0,
        auto_train=True,
    )
    tid = prof["id"]
    used_a = prof.get("source", {}).get("page_url", URL_A)
    b_url = URL_B if used_a == URL_A else URL_A
    log(f"本機建庫與訓練完成：id={tid}")

    b_dir = APP_ROOT / "uploads" / "new_teacher_5060_B"
    b_dir.mkdir(parents=True, exist_ok=True)
    b_raw = b_dir / "b_raw.mp4"
    log(f"下載 B 來源影片（{b_url}）...")
    download_video_1080p(b_url, b_raw)
    b_runs = detect_speaker_segments(b_raw)
    longest_b = max(b_runs, key=lambda r: r[1] - r[0])
    b_start = longest_b[0] + 1
    b_dur = min(60.0, longest_b[1] - longest_b[0] - 2)
    b_60s = b_dir / "B_60s_1080p25.mp4"
    normalize_video_1080p25(b_raw, b_60s, keep_audio=True, start_sec=b_start, duration_sec=b_dur)

    res = run_lipsync_job(
        teacher_id=tid,
        b_input_path=b_60s,
        job_id="e2e_5060_new_teacher_1080p25",
        log_cb=log,
        b_ref_video_path=b_60s,
    )
    c_mp4 = Path(res["output_video"])
    side_mp4 = c_mp4.parent / "C_vs_B_side.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-i", str(c_mp4), "-i", str(b_60s),
            "-filter_complex", "[0:v]scale=960:540,setsar=1[l];[1:v]scale=960:540,setsar=1[r];[l][r]hstack=inputs=2[v]",
            "-map", "[v]", "-map", "0:a?",
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
            str(side_mp4),
        ],
        check=True,
    )
    log(f"左右並排驗收片已產出：{side_mp4}")
    log(res["report_text"])
    log("=== ALL DONE ===")


if __name__ == "__main__":
    main()
