# -*- coding: utf-8 -*-
"""B 逐字稿／字幕：收檔、可選燒進成片、可選留給對時。"""
from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

LogCb = Callable[[str], None]


@dataclass
class Cue:
    start: float
    end: float
    text: str


@dataclass
class TranscriptOptions:
    path: Path | None = None
    burn_to_c: bool = False          # A
    help_timing: bool = False        # B
    archive_only: bool = False       # C（只收檔也算 True；與 A/B 可並存）


def parse_transcript(path: Path) -> list[Cue]:
    """支援 .srt / .vtt / 純文字（無時間軸 → 整段一條）。"""
    raw = path.read_text(encoding="utf-8", errors="ignore")
    suf = path.suffix.lower()
    if suf == ".srt":
        return _parse_srt(raw)
    if suf in (".vtt", ".webvtt"):
        return _parse_vtt(raw)
    # 純文字：無時間軸
    text = "\n".join(ln.strip() for ln in raw.splitlines() if ln.strip())
    if not text:
        return []
    return [Cue(0.0, 1e9, text)]


def _ts_to_sec(ts: str) -> float:
    ts = ts.strip().replace(",", ".")
    parts = ts.split(":")
    if len(parts) == 3:
        h, m, s = parts
        return int(h) * 3600 + int(m) * 60 + float(s)
    if len(parts) == 2:
        m, s = parts
        return int(m) * 60 + float(s)
    return float(parts[0])


def _parse_srt(raw: str) -> list[Cue]:
    cues: list[Cue] = []
    blocks = re.split(r"\n\s*\n", raw.strip())
    for b in blocks:
        lines = [ln for ln in b.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        # 可能第一行是序號
        idx = 0
        if re.match(r"^\d+$", lines[0].strip()):
            idx = 1
        if idx >= len(lines):
            continue
        m = re.match(
            r"(\d{1,2}:\d{2}:\d{2}[,.]\d{1,3})\s*-->\s*(\d{1,2}:\d{2}:\d{2}[,.]\d{1,3})",
            lines[idx],
        )
        if not m:
            continue
        text = " ".join(lines[idx + 1 :]).strip()
        cues.append(Cue(_ts_to_sec(m.group(1)), _ts_to_sec(m.group(2)), text))
    return cues


def _parse_vtt(raw: str) -> list[Cue]:
    lines = raw.splitlines()
    cues: list[Cue] = []
    i = 0
    while i < len(lines):
        ln = lines[i].strip()
        m = re.match(
            r"(\d{1,2}:\d{2}:\d{2}[.,]\d{1,3}|\d{1,2}:\d{2}[.,]\d{1,3})\s*-->\s*"
            r"(\d{1,2}:\d{2}:\d{2}[.,]\d{1,3}|\d{1,2}:\d{2}[.,]\d{1,3})",
            ln,
        )
        if m:
            text_lines = []
            i += 1
            while i < len(lines) and lines[i].strip():
                text_lines.append(lines[i].strip())
                i += 1
            cues.append(Cue(_ts_to_sec(m.group(1)), _ts_to_sec(m.group(2)), " ".join(text_lines)))
        i += 1
    return cues


def save_timing_sidecar(cues: list[Cue], out_json: Path) -> Path:
    import json

    out_json.write_text(
        json.dumps(
            [{"start": c.start, "end": c.end, "text": c.text} for c in cues],
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return out_json


def _find_ffmpeg_with_subtitles() -> str:
    """回傳支援 libass subtitles 濾鏡的 ffmpeg 執行檔路徑。"""
    cands = [w for w in [shutil.which("ffmpeg")] if w]
    for k in (
        r"C:\Program Files\ffmpeg-20260112-full_build\bin\ffmpeg.exe",
        r"D:\ffmpeg-2025-09-10-git-c1dc2e2b7c-essentials_build\bin\ffmpeg.exe",
    ):
        if Path(k).is_file() and k not in cands:
            cands.append(k)
    for c in cands:
        try:
            r = subprocess.run([c, "-hide_banner", "-filters"], capture_output=True, text=True, timeout=10)
            if " subtitles " in (r.stdout or ""):
                return c
        except Exception:
            pass
    return cands[0] if cands else "ffmpeg"


def burn_subtitles_ffmpeg(
    video_mp4: Path,
    transcript_path: Path,
    out_mp4: Path,
    *,
    log_cb: LogCb | None = None,
) -> Path:
    """用 ffmpeg subtitles 濾鏡燒字幕（需 srt/vtt；純文字會先轉簡易 srt）。"""
    log = log_cb or (lambda m: None)
    video_mp4 = Path(video_mp4)
    transcript_path = Path(transcript_path)
    out_mp4 = Path(out_mp4)
    work_dir = out_mp4.resolve().parent
    work_dir.mkdir(parents=True, exist_ok=True)
    suf = transcript_path.suffix.lower()
    if suf in (".srt", ".vtt", ".webvtt"):
        local_name = f"burn_input{suf}"
        local_sub = work_dir / local_name
        if transcript_path.resolve() != local_sub.resolve():
            shutil.copy2(transcript_path, local_sub)
    else:
        cues = parse_transcript(transcript_path)
        local_name = "burn_input.srt"
        local_sub = work_dir / local_name
        _write_simple_srt(cues, local_sub)
    log(f"燒字幕進成片：{transcript_path.name}（工作目錄相對路徑 {local_name}）")
    subprocess.run(
        [
            _find_ffmpeg_with_subtitles(), "-v", "error", "-y",
            "-i", str(video_mp4.resolve()),
            "-vf", f"subtitles=filename={local_name}",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-color_range", "tv",
            "-c:a", "copy", "-movflags", "+faststart",
            str(out_mp4.resolve()),
        ],
        cwd=str(work_dir),
        check=True,
        timeout=1800,
    )
    return out_mp4

def _write_simple_srt(cues: list[Cue], path: Path) -> None:
    def fmt(t: float) -> str:
        if t > 1e8:
            t = 3600.0
        h = int(t // 3600)
        m = int((t % 3600) // 60)
        s = t % 60
        return f"{h:02d}:{m:02d}:{s:06.3f}".replace(".", ",")

    chunks = []
    for i, c in enumerate(cues, 1):
        end = c.end if c.end < 1e8 else c.start + 5.0
        chunks.append(f"{i}\n{fmt(c.start)} --> {fmt(end)}\n{c.text}\n")
    path.write_text("\n".join(chunks), encoding="utf-8")
