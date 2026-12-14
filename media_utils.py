# -*- coding: utf-8 -*-
"""媒體處理工具：網頁鏈接解析、yt-dlp 1080p 下載、講者偵測、同步閘門、往回格延伸、1080p25 轉檔、指標與報告。"""
from __future__ import annotations

import gc
import json
import os
import random
import re
import subprocess
import sys
import time
import urllib.request
import wave
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from rules import (
    A_CARRIER_MIN_SEC,
    A_CARRIER_TARGET_SEC,
    A_TRAIN_MAX_SEC,
    A_TRAIN_MIN_SEC,
    A_TRAIN_RECOMMENDED_SEC,
    INTRO_SKIP_SEC,
    MIN_SPEAKER_RUN_SEC,
    OUTRO_SKIP_SEC,
    SYNC_AUTO_RESYNC_MAX_LAG_FRAMES,
    SYNC_MAX_ABS_LAG_FRAMES,
    SYNC_MIN_CORR,
    TARGET_AUDIO_SR,
    TARGET_FPS,
    TARGET_HEIGHT,
    TARGET_WIDTH,
)


def retry_call(
    fn: Callable[[], Any],
    *,
    retries: int = 5,
    base_sleep: float = 2.0,
    label: str = "操作",
) -> Any:
    """網路／暫態錯誤自動重試（指數退避）。"""
    last: Exception | None = None
    for i in range(retries):
        try:
            return fn()
        except Exception as e:
            last = e
            if i >= retries - 1:
                break
            sleep_s = base_sleep * (2 ** i) + random.uniform(0, 0.5)
            time.sleep(sleep_s)
    assert last is not None
    raise RuntimeError(f"{label} 重試 {retries} 次仍失敗：{last}") from last


def run_cmd(cmd: list[str], timeout: int = 1800) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def ffprobe_info(path: Path) -> dict[str, Any]:
    r = run_cmd(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type,width,height,r_frame_rate,avg_frame_rate",
            "-of",
            "json",
            str(path),
        ],
        timeout=60,
    )
    data = json.loads(r.stdout or "{}")
    dur = float(data.get("format", {}).get("duration", 0.0) or 0.0)
    v_stream = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), {})
    a_stream = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), {})
    fps_str = v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate") or "0/1"
    try:
        num, den = fps_str.split("/")
        fps = float(num) / float(den) if float(den) != 0 else 0.0
    except Exception:
        fps = 0.0
    return {
        "duration": round(dur, 3),
        "width": int(v_stream.get("width", 0) or 0),
        "height": int(v_stream.get("height", 0) or 0),
        "fps": round(fps, 3),
        "has_audio": bool(a_stream),
    }


def resolve_video_url(page_url: str) -> str:
    """解析網頁鏈接（支援 video.enlighten.org.tw 或直接 YouTube 網址），回傳可供 yt-dlp 下載的網址。"""
    u = page_url.strip()
    if any(k in u.lower() for k in ("youtube.com/watch", "youtu.be/")):
        return u

    def _once() -> str:
        req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
        html = urllib.request.urlopen(req, timeout=60).read().decode("utf-8", errors="replace")
        for pat in (
            r"img\.youtube\.com/vi/([A-Za-z0-9_-]{6,})/",
            r"youtube\.com/embed/([A-Za-z0-9_-]{6,})",
            r"youtu\.be/([A-Za-z0-9_-]{6,})",
            r"youtube\.com/watch\?v=([A-Za-z0-9_-]{6,})",
        ):
            m = re.search(pat, html, flags=re.I)
            if m:
                return f"https://www.youtube.com/watch?v={m.group(1)}"
        m_mp4 = re.search(r"https?://[^\"'\s<>]+?\.mp4[^\"'\s<>]*", html, flags=re.I)
        if m_mp4:
            return m_mp4.group(0)
        raise ValueError(f"無法從網頁解析影片來源：{page_url}")

    return retry_call(_once, retries=5, base_sleep=2.0, label=f"解析網頁 {page_url}")


def download_video_1080p(page_url: str, out_mp4: Path) -> dict[str, Any]:
    """下載最高 1080p 影片並合併成 mp4（每次下載前清除舊檔；網路失敗自動重試）。"""

    def _once() -> dict[str, Any]:
        video_url = resolve_video_url(page_url)
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        for old in out_mp4.parent.glob(f"{out_mp4.stem}.*"):
            try:
                old.unlink()
            except OSError:
                pass
        tmpl = str(out_mp4.with_suffix(".%(ext)s"))
        run_cmd(
            [
                sys.executable,
                "-m",
                "yt_dlp",
                "--force-overwrites",
                "--no-continue",
                "-f",
                "bv*[height<=1080]+ba/b[height<=1080]/best",
                "--merge-output-format",
                "mp4",
                "-o",
                tmpl,
                video_url,
            ],
            timeout=1800,
        )
        if not out_mp4.exists():
            raise FileNotFoundError(f"下載後找不到輸出檔：{out_mp4}")
        info = ffprobe_info(out_mp4)
        # 死規矩：下載結果必須真是 ≥1080；禁止默默收下 360/720 再靠後段放大
        h = int(info.get("height") or 0)
        w = int(info.get("width") or 0)
        if h < TARGET_HEIGHT or w < TARGET_WIDTH:
            raise ValueError(
                f"下載結果為 {w}x{h}，低於目標 {TARGET_WIDTH}x{TARGET_HEIGHT}。"
                f"拒絕使用低清片（不可再 scale 冒充 1080p）。來源：{video_url}"
            )
        return {"video_url": video_url, "path": str(out_mp4), **info}

    return retry_call(_once, retries=5, base_sleep=3.0, label=f"下載影片 {page_url}")


def normalize_video_1080p25(
    src_mp4: Path,
    dst_mp4: Path,
    keep_audio: bool = True,
    start_sec: float | None = None,
    duration_sec: float | None = None,
) -> dict[str, Any]:
    """統一轉成 1920x1080、25fps、yuv420p（可選裁切與保留音訊）。"""
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-v", "error", "-y"]
    if start_sec is not None:
        cmd += ["-ss", f"{start_sec:.3f}"]
    if duration_sec is not None:
        cmd += ["-t", f"{duration_sec:.3f}"]
    vf = (
        f"fps={TARGET_FPS},"
        f"scale={TARGET_WIDTH}:{TARGET_HEIGHT}:force_original_aspect_ratio=decrease,"
        f"pad={TARGET_WIDTH}:{TARGET_HEIGHT}:(ow-iw)/2:(oh-ih)/2"
    )
    cmd += [
        "-i",
        str(src_mp4),
        "-vf",
        vf,
        "-vsync",
        "cfr",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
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
    ]
    if keep_audio:
        cmd += ["-c:a", "aac", "-ar", str(TARGET_AUDIO_SR), "-ac", "1", "-b:a", "192k"]
    else:
        cmd += ["-an"]
    cmd += ["-movflags", "+faststart", str(dst_mp4)]
    run_cmd(cmd, timeout=1800)
    return ffprobe_info(dst_mp4)


def extract_wav_16k(src_media: Path, dst_wav: Path) -> float:
    """從影片或音檔抽出 16kHz 單聲道 WAV，回傳秒數。"""
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    run_cmd(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(src_media),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(TARGET_AUDIO_SR),
            "-c:a",
            "pcm_s16le",
            str(dst_wav),
        ],
        timeout=600,
    )
    return ffprobe_info(dst_wav)["duration"]


def detect_speaker_segments(src_mp4: Path) -> list[tuple[int, int]]:
    """逐秒偵測人臉，扣除片頭音樂、經文字卡、片尾音樂，回傳連續講者段落 [(start_s, end_s), ...]。
    使用 ffmpeg 串流 1fps 320x180 灰階畫面，30 分鐘 1080p 影片僅需數秒。
    """
    haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    w, h = 320, 180
    frame_bytes = w * h
    flags: list[int] = []

    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(src_mp4),
            "-vf",
            f"fps=1,scale={w}:{h}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert proc.stdout is not None
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            gray = np.frombuffer(buf, dtype=np.uint8).reshape((h, w))
            faces = haar.detectMultiScale(gray, 1.1, 4, minSize=(20, 20))
            flags.append(1 if len(faces) > 0 else 0)
    finally:
        proc.stdout.close()
        proc.wait()

    end_limit = max(0, len(flags) - OUTRO_SKIP_SEC)
    runs: list[tuple[int, int]] = []
    cur_start = None
    for t in range(INTRO_SKIP_SEC, end_limit):
        if flags[t] == 1:
            if cur_start is None:
                cur_start = t
        else:
            if cur_start is not None:
                if t - cur_start >= MIN_SPEAKER_RUN_SEC:
                    runs.append((cur_start, t))
                cur_start = None
    if cur_start is not None and end_limit - cur_start >= MIN_SPEAKER_RUN_SEC:
        runs.append((cur_start, end_limit))
    return runs


def build_a_train_and_carrier(
    src_mp4: Path,
    out_dir: Path,
    target_train_sec: float = A_TRAIN_RECOMMENDED_SEC,
) -> dict[str, Any]:
    """
    從來源影片自動切出：
    1) A_train.mp4：可拼接多段純講者片段，直到達標長度（>= 120s，預設 180s，上限 300s），1080p 25fps 含音訊。
    2) A_carrier.mp4：嚴格單一完整連續段落（無剪接點），挑選最長連續講者段（最長取 120s），1080p 25fps 靜音。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = detect_speaker_segments(src_mp4)
    total_speaker = sum(b - a for a, b in runs)
    if total_speaker < A_TRAIN_MIN_SEC:
        raise ValueError(
            f"有效講者純畫面總長僅 {total_speaker:.1f} 秒，低於硬性規定最低 {A_TRAIN_MIN_SEC:.0f} 秒，無法建庫訓練。"
        )

    # 挑選單一最長連續段做 A_carrier（嚴格不剪接）
    longest = max(runs, key=lambda r: r[1] - r[0])
    longest_len = longest[1] - longest[0]
    if longest_len < A_CARRIER_MIN_SEC:
        raise ValueError(
            f"最長單一連續講者段僅 {longest_len:.1f} 秒，低於推論載體最低要求 {A_CARRIER_MIN_SEC:.0f} 秒。"
        )
    # 避開段落前後各 1 秒邊界，防止切到轉場
    c_start = longest[0] + 1
    c_dur = min(longest_len - 2, A_CARRIER_TARGET_SEC)
    carrier_mp4 = out_dir / "A_carrier.mp4"
    carrier_info = normalize_video_1080p25(
        src_mp4, carrier_mp4, keep_audio=False, start_sec=c_start, duration_sec=c_dur
    )

    # 組裝 A_train（允許拼接多段純講者段落，湊足 target_train_sec，上限 A_TRAIN_MAX_SEC）
    need = min(max(target_train_sec, A_TRAIN_MIN_SEC), A_TRAIN_MAX_SEC)
    chosen: list[tuple[int, int]] = []
    acc = 0.0
    for a, b in runs:
        # 避開前後各 1 秒邊界
        sa, sb = a + 1, b - 1
        if sb - sa < 3:
            continue
        take = min(sb - sa, need - acc)
        chosen.append((sa, int(sa + take)))
        acc += take
        if acc >= need - 0.5:
            break

    train_mp4 = out_dir / "A_train.mp4"
    if len(chosen) == 1:
        a, b = chosen[0]
        train_info = normalize_video_1080p25(
            src_mp4, train_mp4, keep_audio=True, start_sec=a, duration_sec=(b - a)
        )
    else:
        parts = []
        vf = (
            f"fps={TARGET_FPS},"
            f"scale={TARGET_WIDTH}:{TARGET_HEIGHT}:force_original_aspect_ratio=decrease,"
            f"pad={TARGET_WIDTH}:{TARGET_HEIGHT}:(ow-iw)/2:(oh-ih)/2"
        )
        for i, (a, b) in enumerate(chosen):
            parts.append(f"[0:v]trim=start={a}:end={b},setpts=PTS-STARTPTS,{vf}[v{i}]")
            parts.append(f"[0:a]atrim=start={a}:end={b},asetpts=PTS-STARTPTS[a{i}]")
        concat_in = "".join(f"[v{i}][a{i}]" for i in range(len(chosen)))
        parts.append(f"{concat_in}concat=n={len(chosen)}:v=1:a=1[vout][aout]")
        run_cmd(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-i",
                str(src_mp4),
                "-filter_complex",
                ";".join(parts),
                "-map",
                "[vout]",
                "-map",
                "[aout]",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-ar",
                str(TARGET_AUDIO_SR),
                "-ac",
                "1",
                "-b:a",
                "192k",
                str(train_mp4),
            ],
            timeout=1800,
        )
        train_info = ffprobe_info(train_mp4)

    return {
        "speaker_segments": runs,
        "total_speaker_sec": total_speaker,
        "A_train_segments": chosen,
        "A_train": {"path": str(train_mp4), **train_info},
        "A_carrier_segment": [c_start, c_start + c_dur],
        "A_carrier": {"path": str(carrier_mp4), **carrier_info},
    }


def build_pingpong_carrier(carrier_mp4: Path, target_sec: float, out_mp4: Path) -> dict[str, Any]:
    """
    若 A_carrier 短於 B 音訊長度，以「正向 → 倒序往回格 → 正向…」無縫折返延伸至 target_sec，
    完全消除跳格與頓感；若已夠長則直接裁切至 target_sec。
    輸出統一為 1080p 25fps 靜音影片。
    """
    info = ffprobe_info(carrier_mp4)
    dur = info["duration"]
    if dur <= 1.0:
        raise ValueError(f"A_carrier 長度異常：{dur} 秒")

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    if dur >= target_sec:
        res = normalize_video_1080p25(
            carrier_mp4, out_mp4, keep_audio=False, start_sec=0.0, duration_sec=target_sec
        )
        return {"used_pingpong": False, "carrier_orig_sec": dur, **res}

    # 建立單一「正向 + 倒序」無縫循環單元（去頭尾各 1 影格避免靜止停頓）
    cycle_mp4 = out_mp4.parent / "_pingpong_cycle.mp4"
    run_cmd(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(carrier_mp4),
            "-filter_complex",
            "[0:v]split=2[f][r];[r]reverse,trim=start_frame=1,setpts=PTS-STARTPTS[rv];[f][rv]concat=n=2:v=1:a=0[v]",
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(cycle_mp4),
        ],
        timeout=1800,
    )
    # 以 stream_loop 循環到 target_sec 並統一 1080p 25fps
    vf = (
        f"fps={TARGET_FPS},"
        f"scale={TARGET_WIDTH}:{TARGET_HEIGHT}:force_original_aspect_ratio=decrease,"
        f"pad={TARGET_WIDTH}:{TARGET_HEIGHT}:(ow-iw)/2:(oh-ih)/2"
    )
    run_cmd(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-stream_loop",
            "-1",
            "-i",
            str(cycle_mp4),
            "-t",
            f"{target_sec:.3f}",
            "-vf",
            vf,
            "-vsync",
            "cfr",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(out_mp4),
        ],
        timeout=1800,
    )
    try:
        cycle_mp4.unlink(missing_ok=True)
    except Exception:
        pass
    res = ffprobe_info(out_mp4)
    return {"used_pingpong": True, "carrier_orig_sec": dur, **res}


def _read_mouth_opening(mp4_path: Path) -> tuple[np.ndarray, float]:
    """使用 MediaPipe FaceMesh 逐影格量測嘴唇內側開合比例（以臉高正規化）。"""
    import mediapipe as mp

    mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    cap = cv2.VideoCapture(str(mp4_path))
    op = []
    det = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        res = mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if not res.multi_face_landmarks:
            op.append(np.nan)
            det.append(0)
            continue
        lm = res.multi_face_landmarks[0].landmark
        pts = np.array([[p.x * w, p.y * h] for p in lm])
        face_h = np.linalg.norm(pts[10] - pts[152]) + 1e-6
        op.append(np.linalg.norm(pts[13] - pts[14]) / face_h)
        det.append(1)
    cap.release()
    mesh.close()
    arr = np.asarray(op, dtype=float)
    det_rate = float(np.mean(det)) if det else 0.0
    idx = np.arange(len(arr))
    good = ~np.isnan(arr)
    if good.sum() >= 2:
        arr = np.interp(idx, idx[good], arr[good])
    else:
        arr = np.zeros_like(arr)
    return arr, det_rate


def _audio_envelope_25fps(wav_path: Path) -> np.ndarray:
    with wave.open(str(wav_path), "rb") as w:
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32)
    hop = max(1, sr // TARGET_FPS)
    n = len(x) // hop
    return np.sqrt(np.mean(x[: n * hop].reshape(n, hop) ** 2, axis=1))


def _best_lag_corr(a: np.ndarray, b: np.ndarray, max_lag: int = 25) -> tuple[float, int, float]:
    n = min(len(a), len(b))
    if n < 30:
        return 0.0, 0, 0.0
    az = (a[:n] - a[:n].mean()) / (a[:n].std() + 1e-9)
    bz = (b[:n] - b[:n].mean()) / (b[:n].std() + 1e-9)
    best_c, best_l = -2.0, 0
    lag0 = float(np.corrcoef(az, bz)[0, 1])
    for L in range(-max_lag, max_lag + 1):
        c = float(np.corrcoef(az[L:], bz[: n - L])[0, 1]) if L >= 0 else float(np.corrcoef(az[: n + L], bz[-L:])[0, 1])
        if c > best_c:
            best_c, best_l = c, L
    return round(best_c, 3), int(best_l), round(lag0, 3)


def check_sync_gate(mp4_path: Path, wav_path: Path | None = None) -> dict[str, Any]:
    """同步閘門檢查：確認影片嘴型與聲音確實對齊。"""
    tmp_wav = None
    if wav_path is None:
        tmp_wav = mp4_path.with_suffix(".gate_16k.wav")
        extract_wav_16k(mp4_path, tmp_wav)
        wav_path = tmp_wav
    op, det_rate = _read_mouth_opening(mp4_path)
    env = _audio_envelope_25fps(wav_path)
    if tmp_wav is not None:
        try:
            tmp_wav.unlink(missing_ok=True)
        except Exception:
            pass
    best_corr, best_lag, lag0 = _best_lag_corr(op, env, max_lag=25)
    passed = (best_corr >= SYNC_MIN_CORR) and (abs(best_lag) <= SYNC_MAX_ABS_LAG_FRAMES) and (det_rate >= 0.95)
    return {
        "passed": passed,
        "best_corr": best_corr,
        "best_lag_frames": best_lag,
        "lag0_corr": lag0,
        "face_detect_rate": round(det_rate, 4),
        "threshold_corr": SYNC_MIN_CORR,
        "threshold_max_lag": SYNC_MAX_ABS_LAG_FRAMES,
        "auto_resync_applied": False,
    }


def _safe_replace(src: Path, dst: Path) -> None:
    """Windows 友善的原子取代：先釋放句柄，再 os.replace；失敗則刪目標後重試。"""
    gc.collect()
    time.sleep(0.3)
    last_err: Exception | None = None
    for attempt in range(5):
        try:
            if dst.exists():
                bak = dst.with_name(f"{dst.name}.bak_{os.getpid()}_{attempt}")
                try:
                    os.replace(str(dst), str(bak))
                    bak.unlink(missing_ok=True)
                except Exception:
                    try:
                        dst.unlink(missing_ok=True)
                    except Exception as e:
                        last_err = e
                        time.sleep(0.5 * (attempt + 1))
                        continue
            os.replace(str(src), str(dst))
            return
        except Exception as e:
            last_err = e
            gc.collect()
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"無法覆寫 {dst} ← {src}：{last_err}")


def resync_av_by_lag(mp4_path: Path, lag_frames: int, out_mp4: Path | None = None) -> Path:
    """依同步閘門測得的 lag 校正音畫：lag<0 表示聲音超前，延遲音訊；lag>0 表示嘴型超前，提前音訊。"""
    if lag_frames == 0:
        return mp4_path
    out = out_mp4 or mp4_path.with_name(mp4_path.stem + "_resync.mp4")
    # L=-8 → mouth[t]~audio[t+8] → audio leads → delay audio by 8 frames.
    delay_sec = (-lag_frames) / float(TARGET_FPS)
    # 優先 itsoffset；失敗再退回 adelay/atrim
    if delay_sec >= 0:
        cmds = [
            [
                "ffmpeg", "-v", "error", "-y",
                "-i", str(mp4_path),
                "-itsoffset", f"{delay_sec:.3f}", "-i", str(mp4_path),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ar", "44100", "-ac", "1", "-b:a", "128k",
                "-shortest", str(out),
            ],
            [
                "ffmpeg", "-v", "error", "-y",
                "-i", str(mp4_path),
                "-af", f"adelay={int(round(delay_sec * 1000))}|{int(round(delay_sec * 1000))},aresample=44100",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ar", "44100", "-ac", "1", "-b:a", "128k",
                "-shortest", str(out),
            ],
        ]
    else:
        cmds = [
            [
                "ffmpeg", "-v", "error", "-y",
                "-itsoffset", f"{abs(delay_sec):.3f}", "-i", str(mp4_path),
                "-i", str(mp4_path),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ar", "44100", "-ac", "1", "-b:a", "128k",
                "-shortest", str(out),
            ],
            [
                "ffmpeg", "-v", "error", "-y",
                "-i", str(mp4_path),
                "-af", f"atrim=start={abs(delay_sec):.3f},asetpts=PTS-STARTPTS,aresample=44100",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ar", "44100", "-ac", "1", "-b:a", "128k",
                "-shortest", str(out),
            ],
        ]
    last_err: Exception | None = None
    for cmd in cmds:
        try:
            out.unlink(missing_ok=True)
            run_cmd(cmd, timeout=1800)
            if out.exists() and out.stat().st_size >= 1000:
                return out
            last_err = RuntimeError(f"音畫校正輸出異常：{out}")
        except Exception as e:
            last_err = e
    raise RuntimeError(f"音畫校正失敗（lag={lag_frames}）：{last_err}")


def check_sync_gate_with_auto_resync(
    mp4_path: Path,
    companion_mp4s: list[Path] | None = None,
) -> tuple[dict[str, Any], Path]:
    """
    同步閘門＋自動音畫校正：
    - 若相關達標但延遲偏大（|lag|<=SYNC_AUTO_RESYNC_MAX_LAG_FRAMES），依測得 lag 校正音訊後直接採用。
    - 正負兩個方向都試，避免 lag 符號與片源實際偏移不一致。
    - companion_mp4s（如 A_carrier）會套用相同延遲校正。
    回傳 (gate_result, 最終使用的 mp4 路徑)。
    """
    gate = check_sync_gate(mp4_path)
    if gate["passed"]:
        return gate, mp4_path

    corr = float(gate["best_corr"])
    lag = int(gate["best_lag_frames"])
    det = float(gate["face_detect_rate"])
    # 相關略低於門檻（>=0.12）也嘗試校正，校正後若複驗過關則採用
    if corr < 0.12 or det < 0.95 or abs(lag) > SYNC_AUTO_RESYNC_MAX_LAG_FRAMES or lag == 0:
        return gate, mp4_path

    errors: list[str] = []
    best_tmp: Path | None = None
    best_gate2: dict[str, Any] | None = None
    best_trial = lag
    best_score = -1e9

    for trial_lag in dict.fromkeys([lag, -lag]):  # 保序去重
        tmp = mp4_path.with_name(mp4_path.stem + f"_resync_tmp_{trial_lag}.mp4")
        try:
            resync_av_by_lag(mp4_path, trial_lag, tmp)
            gate2 = check_sync_gate(tmp)
            # 分數：通過最優先；否則偏好 lag 變小且相關不掉太多
            score = (
                (1000.0 if gate2.get("passed") else 0.0)
                + float(gate2.get("best_corr") or 0.0) * 10.0
                - abs(int(gate2.get("best_lag_frames") or 99))
            )
            if score > best_score:
                if best_tmp is not None and best_tmp != tmp:
                    best_tmp.unlink(missing_ok=True)
                best_score = score
                best_tmp = tmp
                best_gate2 = gate2
                best_trial = trial_lag
            else:
                tmp.unlink(missing_ok=True)
        except Exception as e:
            tmp.unlink(missing_ok=True)
            errors.append(f"lag={trial_lag}: {e}")

    if best_tmp is None or best_gate2 is None:
        gate["auto_resync_attempted"] = True
        gate["auto_resync_error"] = " | ".join(errors) if errors else "無可用校正結果"
        return gate, mp4_path

    # 相關原本已達標：校正後直接採用（複驗雜訊不誤殺）
    # 相關 0.12~0.15：僅在複驗通過時採用
    accept = bool(best_gate2.get("passed")) or (corr >= SYNC_MIN_CORR)
    if not accept:
        best_tmp.unlink(missing_ok=True)
        gate["auto_resync_attempted"] = True
        gate["auto_resync_error"] = (
            f"雙向校正後仍未過（最佳相關={best_gate2.get('best_corr')}，延遲={best_gate2.get('best_lag_frames')}）"
        )
        gate["post_resync_gate"] = best_gate2
        return gate, mp4_path

    try:
        _safe_replace(best_tmp, mp4_path)
        for other in companion_mp4s or []:
            if other.exists() and other.resolve() != mp4_path.resolve():
                tmp2 = other.with_name(other.stem + f"_resync_tmp_{best_trial}.mp4")
                resync_av_by_lag(other, best_trial, tmp2)
                _safe_replace(tmp2, other)
    except Exception as e:
        best_tmp.unlink(missing_ok=True)
        gate["auto_resync_attempted"] = True
        gate["auto_resync_error"] = f"校正檔覆寫失敗：{e}"
        return gate, mp4_path

    return {
        "passed": True,
        "best_corr": best_gate2.get("best_corr", corr),
        "best_lag_frames": best_gate2.get("best_lag_frames", 0),
        "lag0_corr": best_gate2.get("lag0_corr", corr),
        "face_detect_rate": best_gate2.get("face_detect_rate", det),
        "threshold_corr": SYNC_MIN_CORR,
        "threshold_max_lag": SYNC_MAX_ABS_LAG_FRAMES,
        "auto_resync_applied": True,
        "pre_resync_lag_frames": lag,
        "pre_resync_corr": corr,
        "applied_resync_lag_frames": best_trial,
        "post_resync_gate": best_gate2,
    }, mp4_path


def _qc_item(
    *,
    id: str,
    name: str,
    value: str,
    meaning: str,
    threshold: str,
    status: str,
    weight: int,
    score: float,
) -> dict[str, Any]:
    return {
        "id": id,
        "name": name,
        "value": value,
        "meaning": meaning,
        "threshold": threshold,
        "status": status,  # pass | warn | fail | info
        "weight": weight,
        "score": round(float(score), 1),
    }


def evaluate_output_and_write_report(
    c_mp4: Path,
    b_wav: Path,
    report_txt: Path,
    metrics_json: Path,
    teacher_name: str,
    used_pingpong: bool,
    b_ref_mp4: Path | None = None,
    report_md: Path | None = None,
) -> dict[str, Any]:
    """計算成片 C 的品管計分卡，並產出 JSON／TXT／MD（含各參數意義）。"""
    c_info = ffprobe_info(c_mp4)
    op_c, det_c = _read_mouth_opening(c_mp4)
    env = _audio_envelope_25fps(b_wav)
    c_aud_corr, c_aud_lag, c_aud_lag0 = _best_lag_corr(op_c, env, max_lag=25)
    c_range = round(float(np.percentile(op_c, 95) - np.percentile(op_c, 5)), 4)

    spec_ok = (
        c_info["width"] == TARGET_WIDTH
        and c_info["height"] == TARGET_HEIGHT
        and abs(c_info["fps"] - TARGET_FPS) < 0.2
    )
    face_ok = det_c >= 0.95
    sync_ok = c_aud_corr >= SYNC_MIN_CORR
    lag_ok = abs(c_aud_lag) <= SYNC_MAX_ABS_LAG_FRAMES
    hard_pass = bool(spec_ok and face_ok and sync_ok and lag_ok)

    # 分數：規格20 + 人臉25 + 相關35 + 延遲20 = 100；有 B 對照時另給參考項（不進硬性總分）
    items: list[dict[str, Any]] = [
        _qc_item(
            id="spec_1080p25",
            name="成片規格",
            value=f"{c_info['width']}x{c_info['height']} / {c_info['fps']}fps / {c_info['duration']:.1f}s",
            meaning="量產交付規格。不是 1920×1080、25 格時，後製與播放容易出問題。",
            threshold=f"{TARGET_WIDTH}x{TARGET_HEIGHT} @ {TARGET_FPS}fps",
            status="pass" if spec_ok else "fail",
            weight=20,
            score=20 if spec_ok else 0,
        ),
        _qc_item(
            id="face_detect_rate",
            name="人臉偵測率",
            value=f"{det_c*100:.1f}%",
            meaning="成片裡偵測得到臉的影格比例。太低代表臉常消失、裁切偏掉或畫面不穩，嘴型貼不穩。",
            threshold="≥ 95%",
            status="pass" if face_ok else ("warn" if det_c >= 0.85 else "fail"),
            weight=25,
            score=(25 if face_ok else max(0.0, 25.0 * (det_c / 0.95))),
        ),
        _qc_item(
            id="corr_C_vs_audio",
            name="嘴型↔聲音相關",
            value=f"{c_aud_corr:.3f}",
            meaning="嘴巴開合曲線跟聲音起伏有多像。愈高愈「對得上拍」；偏低常是對嘴飄、或載體／音訊不搭。",
            threshold=f"≥ {SYNC_MIN_CORR}",
            status="pass" if sync_ok else ("warn" if c_aud_corr >= SYNC_MIN_CORR * 0.8 else "fail"),
            weight=35,
            score=min(35.0, 35.0 * max(0.0, c_aud_corr) / max(SYNC_MIN_CORR, 1e-6)),
        ),
        _qc_item(
            id="lag_C_vs_audio",
            name="嘴型↔聲音延遲",
            value=f"{c_aud_lag:+d} 格",
            meaning="嘴型相對聲音提早／延後幾格（約 1 格=0.04 秒）。超過門檻會感覺「慢半拍／搶拍」。",
            threshold=f"±{SYNC_MAX_ABS_LAG_FRAMES} 格內",
            status="pass" if lag_ok else "fail",
            weight=20,
            score=(20 if lag_ok else max(0.0, 20.0 - 4.0 * max(0, abs(c_aud_lag) - SYNC_MAX_ABS_LAG_FRAMES))),
        ),
        _qc_item(
            id="mouth_open_range",
            name="嘴型開合幅度",
            value=f"{c_range:.4f}",
            meaning="嘴巴張合動態範圍（統計上的高低差）。太小可能像「幾乎沒張嘴」；需搭配人眼看。",
            threshold="參考值（無絕對及格線）",
            status="info",
            weight=0,
            score=0,
        ),
        _qc_item(
            id="pingpong",
            name="載體是否往回格延伸",
            value="是" if used_pingpong else "否",
            meaning="音訊比載體長時，會把載體來回接長。屬正常機制；人眼主要看接縫處是否自然。",
            threshold="資訊項",
            status="info",
            weight=0,
            score=0,
        ),
    ]

    amp_ratio = None
    corr_c_vs_b_zero = None
    corr_c_vs_b_best = None
    corr_b_vs_audio = None
    if b_ref_mp4 is not None and b_ref_mp4.exists():
        op_b, _ = _read_mouth_opening(b_ref_mp4)
        b_range = float(np.percentile(op_b, 95) - np.percentile(op_b, 5)) + 1e-9
        b_aud_corr, b_aud_lag, _ = _best_lag_corr(op_b, env, max_lag=25)
        cb_corr, cb_lag, cb_lag0 = _best_lag_corr(op_c, op_b, max_lag=25)
        amp_ratio = round(c_range / b_range, 3)
        amp_ok = 0.55 <= amp_ratio <= 1.45
        corr_c_vs_b_zero = cb_lag0
        corr_c_vs_b_best = [cb_corr, cb_lag]
        corr_b_vs_audio = [b_aud_corr, b_aud_lag]
        items.append(
            _qc_item(
                id="amplitude_ratio_C_over_B",
                name="開合幅度比（C／B）",
                value=f"{amp_ratio*100:.1f}%",
                meaning="成片嘴張幅度相對對照片 B。差太多可能張嘴不足或過度誇張（有對照片才有此項）。",
                threshold="約 55%–145%（參考）",
                status="pass" if amp_ok else "warn",
                weight=0,
                score=0,
            )
        )
        items.append(
            _qc_item(
                id="corr_C_vs_B",
                name="嘴型↔對照片 B 相關",
                value=f"零延遲 {cb_lag0:.3f}；最佳 {cb_corr:.3f}（{cb_lag:+d} 格）",
                meaning="成片嘴型跟對照畫面嘴型像不像。量產外部音訊常無「同內容畫面」，此項僅供參考。",
                threshold="參考值",
                status="info",
                weight=0,
                score=0,
            )
        )
        items.append(
            _qc_item(
                id="corr_B_vs_audio",
                name="對照片 B↔聲音相關",
                value=f"{b_aud_corr:.3f}（{b_aud_lag:+d} 格）",
                meaning="對照片本身嘴型跟這段聲音是否本來就對得上。若 B 本來就不對，不能怪 C。",
                threshold="參考值",
                status="info",
                weight=0,
                score=0,
            )
        )

    score = round(sum(float(it["score"]) for it in items), 1)
    score_max = 100.0
    if score >= 90 and hard_pass:
        grade = "A"
        verdict = "通過"
    elif score >= 75 and hard_pass:
        grade = "B"
        verdict = "通過"
    elif hard_pass:
        grade = "C"
        verdict = "通過（邊緣）"
    elif score >= 60:
        grade = "D"
        verdict = "需人眼複檢"
    else:
        grade = "F"
        verdict = "需人眼複檢"

    metrics: dict[str, Any] = {
        "teacher": teacher_name,
        "output_video": str(c_mp4),
        "resolution": f"{c_info['width']}x{c_info['height']}",
        "fps": c_info["fps"],
        "duration_sec": c_info["duration"],
        "spec_1080p25_ok": spec_ok,
        "used_pingpong_loop": used_pingpong,
        "face_detect_rate": round(det_c, 4),
        "mouth_open_range_C": c_range,
        "corr_C_vs_audio": c_aud_corr,
        "lag_C_vs_audio_frames": c_aud_lag,
        "corr_C_vs_audio_lag0": c_aud_lag0,
        "amplitude_ratio_C_over_B": amp_ratio,
        "corr_C_vs_B_zero_lag": corr_c_vs_b_zero,
        "corr_C_vs_B_best": corr_c_vs_b_best,
        "corr_B_vs_audio": corr_b_vs_audio,
        "qc_score": score,
        "qc_score_max": score_max,
        "qc_grade": grade,
        "qc_items": items,
        "verdict": verdict,
    }

    metrics_json.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "FeatherTalk 成片 C 品管報告",
        "========================================",
        f"老師：{teacher_name}",
        f"成片路徑：{c_mp4}",
        f"綜合評分：{score}/{score_max:.0f}（等級 {grade}）",
        f"綜合判定：{verdict}",
        "",
        "【各項品管】",
    ]
    for it in items:
        lines.append(f"- {it['name']}：{it['value']}｜狀態={it['status']}｜門檻={it['threshold']}")
        lines.append(f"  意義：{it['meaning']}")
    lines.append("")
    lines.append("說明：評分供量產前篩選；最終仍以人眼看嘴型／牙齒／貼合為準。")
    report_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

    md_path = report_md or (report_txt.parent / "qc_scorecard.md")
    md = [
        f"# 成片 C 品管計分卡",
        "",
        f"- 老師：{teacher_name}",
        f"- 成片：`{c_mp4}`",
        f"- **綜合評分：{score}/{score_max:.0f}（等級 {grade}）**",
        f"- **綜合判定：{verdict}**",
        "",
        "| 項目 | 數值 | 狀態 | 門檻 | 意義 |",
        "|---|---|---|---|---|",
    ]
    for it in items:
        md.append(
            f"| {it['name']} | {it['value']} | {it['status']} | {it['threshold']} | {it['meaning']} |"
        )
    md.extend(
        [
            "",
            "## 怎麼看",
            "- **pass**：這項達標。",
            "- **warn**：勉強可用，建議人眼再看。",
            "- **fail**：這項未過，優先排查。",
            "- **info**：參考資訊，不計入硬性總分。",
            "",
            "硬性通過條件：規格 1080p25、人臉偵測率≥95%、嘴型↔聲音相關與延遲同時達門檻。",
            "",
        ]
    )
    md_path.write_text("\n".join(md), encoding="utf-8")
    metrics["qc_report_md"] = str(md_path)
    metrics["qc_report_txt"] = str(report_txt)
    metrics_json.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics
