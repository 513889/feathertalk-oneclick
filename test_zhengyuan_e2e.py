# -*- coding: utf-8 -*-
"""端對端實測：從弘法視頻網抓取正源老師（a28_035 當 A，a28_034 當 B）建庫＋訓練＋1080p25 推論＋自動關機。"""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

from media_utils import (
    detect_speaker_segments,
    download_video_1080p,
    normalize_video_1080p25,
)
from pipeline import APP_ROOT, create_teacher_from_source, run_lipsync_job

URL_A = "https://video.enlighten.org.tw/zh-tw/a/a28/7017-a28_035"
URL_B = "https://video.enlighten.org.tw/zh-tw/a/a28/7006-a28_034"
LOG_FILE = APP_ROOT / "test_zhengyuan_e2e.log"


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def main() -> None:
    LOG_FILE.write_text("", encoding="utf-8")
    log("=== 開始正源老師端對端管線建庫與實測 ===")

    # 1) 從網頁鏈接自動建庫 + 同步閘門 + AutoDL 訓練（跑完自動關機）
    prof = create_teacher_from_source(
        name="正源老師",
        log_cb=log,
        page_url=URL_A,
        target_train_sec=180.0,
        auto_train=True,
    )
    tid = prof["id"]
    log(f"建庫完成：id={tid}, A_train={prof['a_train_path']}, A_carrier={prof['a_carrier_path']}")

    # 2) 下載 B（a28_034）並切出 60 秒純講者片段（模型只讀音訊，原片僅做 C vs B 對照）
    b_dir = APP_ROOT / "uploads" / "zhengyuan_B_test"
    b_dir.mkdir(parents=True, exist_ok=True)
    b_raw = b_dir / "b_raw.mp4"
    log("下載 B 來源影片（a28_034）...")
    download_video_1080p(URL_B, b_raw)
    b_runs = detect_speaker_segments(b_raw)
    longest_b = max(b_runs, key=lambda r: r[1] - r[0])
    b_start = longest_b[0] + 1
    b_dur = min(60.0, longest_b[1] - longest_b[0] - 2)
    b_60s = b_dir / "B_60s_1080p25.mp4"
    log(f"切出 B 60 秒純講者片段（{b_start}s 起 {b_dur:.1f}s）...")
    normalize_video_1080p25(b_raw, b_60s, keep_audio=True, start_sec=b_start, duration_sec=b_dur)

    # 3) 執行一鍵對嘴推論生成 1080p 25格 C + 自動計算指標與文字報告 + 自動關機
    job_id = "e2e_zhengyuan_1080p25"
    res = run_lipsync_job(
        teacher_id=tid,
        b_input_path=b_60s,
        job_id=job_id,
        log_cb=log,
        b_ref_video_path=b_60s,
    )

    # 4) 產出左右並排 C_vs_B_side.mp4 方便人眼驗收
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
    log("=== 報告內容 ===")
    log(res["report_text"])
    log("=== ALL DONE ===")


if __name__ == "__main__":
    main()
