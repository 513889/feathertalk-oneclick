# -*- coding: utf-8 -*-
"""片頭／開場白／結尾語／片尾：依序接到 C 前後，段間交叉淡化。"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence

from media_utils import ffprobe_info, normalize_video_1080p25, run_cmd
from rules import BOOKEND_XFADE_SEC, OUTPUT_AUDIO_SR, TARGET_FPS, TARGET_HEIGHT, TARGET_WIDTH

LogCb = Callable[[str], None]


def _dur(path: Path) -> float:
    return float(ffprobe_info(path).get("duration") or 0.0)


def concat_clips_with_xfade(
    clips: Sequence[Path | None],
    out_mp4: Path,
    *,
    xfade_sec: float | None = None,
    log_cb: LogCb | None = None,
) -> Path:
    """依序拼接；略過空／不存在。僅一段則直接正規化輸出。段間 xfade+acrossfade。"""
    existing = [Path(c) for c in clips if c and Path(c).exists()]
    if not existing:
        raise ValueError("沒有可拼接的片段")
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    x = float(BOOKEND_XFADE_SEC if xfade_sec is None else xfade_sec)
    x = max(0.05, x)

    if len(existing) == 1:
        normalize_video_1080p25(existing[0], out_mp4, keep_audio=True)
        return out_mp4

    norm_dir = out_mp4.parent / "_bookend_norm"
    norm_dir.mkdir(parents=True, exist_ok=True)
    norms: list[Path] = []
    durs: list[float] = []
    for i, src in enumerate(existing):
        n = norm_dir / f"n{i:02d}.mp4"
        normalize_video_1080p25(src, n, keep_audio=True)
        norms.append(n)
        durs.append(max(_dur(n), 0.1))

    inputs: list[str] = []
    for n in norms:
        inputs.extend(["-i", str(n)])

    fc_parts: list[str] = []
    cur_v = "[0:v]"
    cur_a = "[0:a]"
    offset = 0.0
    for i in range(1, len(norms)):
        offset += durs[i - 1] - x
        if offset < 0:
            offset = 0.0
        out_v = f"[vx{i}]"
        out_a = f"[ax{i}]"
        fc_parts.append(
            f"{cur_v}[{i}:v]xfade=transition=fade:duration={x:.3f}:offset={offset:.3f}{out_v}"
        )
        fc_parts.append(f"{cur_a}[{i}:a]acrossfade=d={x:.3f}{out_a}")
        cur_v, cur_a = out_v, out_a

    if log_cb:
        log_cb(f"段間交叉淡化拼接 {len(norms)} 段（xfade={x:.2f}s）…")
    run_cmd(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            *inputs,
            "-filter_complex",
            ";".join(fc_parts),
            "-map",
            cur_v,
            "-map",
            cur_a,
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(TARGET_FPS),
            "-s",
            f"{TARGET_WIDTH}x{TARGET_HEIGHT}",
            "-c:a",
            "aac",
            "-ar",
            str(OUTPUT_AUDIO_SR),
            "-ac",
            "1",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ],
        timeout=3600,
    )
    return out_mp4


def apply_bookends_to_c(
    body_c: Path,
    out_mp4: Path,
    *,
    intro: Path | None = None,
    opening: Path | None = None,
    closing: Path | None = None,
    outro: Path | None = None,
    xfade_sec: float | None = None,
    log_cb: LogCb | None = None,
) -> Path:
    """片頭→開場白→本體C→結尾語→片尾；缺檔就跳過該槽。"""
    sequence = [intro, opening, body_c, closing, outro]
    labeled = [
        ("片頭", intro),
        ("開場白", opening),
        ("本體C", body_c),
        ("結尾語", closing),
        ("片尾", outro),
    ]
    used = [name for name, p in labeled if p and Path(p).exists()]
    if log_cb:
        log_cb("前後綴順序：" + " → ".join(used))
    if len(used) <= 1:
        if Path(body_c).resolve() != Path(out_mp4).resolve():
            normalize_video_1080p25(body_c, out_mp4, keep_audio=True)
            return out_mp4
        return Path(body_c)
    return concat_clips_with_xfade(sequence, out_mp4, xfade_sec=xfade_sec, log_cb=log_cb)
