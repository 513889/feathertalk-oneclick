# -*- coding: utf-8 -*-
"""訓練用 A 的「新／舊」判定：日期優先，否則系列；畫面清晰度／飽和度為品質閘門。"""
from __future__ import annotations

import re
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rules import (
    A_MIN_SERIES,
    A_VISUAL_SHARP_MIN,
    A_VISUAL_SAT_MIN,
)


def series_sort_key(series: str) -> tuple[str, int]:
    s = (series or "").strip().lower()
    m = re.match(r"^([a-z]+)(\d+)$", s)
    if not m:
        return (s, 0)
    return (m.group(1), int(m.group(2)))


def extract_youtube_id_from_html(html: str) -> str | None:
    for pat in (
        r"img\.youtube\.com/vi/([A-Za-z0-9_-]{6,})/",
        r"youtube\.com/embed/([A-Za-z0-9_-]{6,})",
        r"youtu\.be/([A-Za-z0-9_-]{6,})",
        r"youtube\.com/watch\?v=([A-Za-z0-9_-]{6,})",
    ):
        m = re.search(pat, html, flags=re.I)
        if m:
            return m.group(1)
    return None


def fetch_page_html(page_url: str, timeout: int = 30) -> str:
    req = urllib.request.Request(page_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def fetch_youtube_upload_date(video_url_or_id: str) -> str | None:
    """回傳 YYYYMMDD；失敗則 None。優先 yt-dlp metadata，不下載影片。"""
    url = video_url_or_id
    if re.fullmatch(r"[A-Za-z0-9_-]{6,}", video_url_or_id or ""):
        url = f"https://www.youtube.com/watch?v={video_url_or_id}"
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "yt_dlp",
                "--skip-download",
                "--no-warnings",
                "--print",
                "%(upload_date)s",
                url,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=90,
        )
        if proc.returncode != 0:
            return None
        line = (proc.stdout or "").strip().splitlines()
        if not line:
            return None
        date = line[0].strip()
        if re.fullmatch(r"\d{8}", date):
            return date
    except Exception:
        return None
    return None


def enrich_episode_meta(ep: dict[str, Any]) -> dict[str, Any]:
    """盡力補 youtube_id / upload_date；失敗不拋錯。"""
    out = dict(ep)
    if out.get("upload_date") and out.get("youtube_id"):
        return out
    url = out.get("url") or ""
    if not url:
        return out
    try:
        html = fetch_page_html(url)
        yid = extract_youtube_id_from_html(html)
        if yid:
            out["youtube_id"] = yid
            out.setdefault("video_url", f"https://www.youtube.com/watch?v={yid}")
            ud = fetch_youtube_upload_date(yid)
            if ud:
                out["upload_date"] = ud
    except Exception as e:
        out["meta_enrich_error"] = str(e)
    return out


def assess_visual_quality(mp4: Path, sample_frames: int = 12) -> dict[str, Any]:
    """用清晰度（Laplacian 變異）與色彩飽和度判定畫面是否偏舊／偏糊。"""
    cap = cv2.VideoCapture(str(mp4))
    if not cap.isOpened():
        raise ValueError(f"無法開啟影片做品質評估：{mp4}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0) or 25.0
    duration = total / fps if total > 0 else 0.0
    # 跳過片頭，取中段均勻取樣
    start = min(max(int(fps * 25), 0), max(total - sample_frames * 5, 0))
    end = max(total - 1, start + 1)
    idxs = np.linspace(start, end, num=max(sample_frames, 1), dtype=int)

    sharps: list[float] = []
    sats: list[float] = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        # 縮小加速
        h, w = frame.shape[:2]
        scale = 640.0 / max(w, 1)
        if scale < 1.0:
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sharps.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        sats.append(float(hsv[:, :, 1].mean()))
    cap.release()

    if not sharps:
        raise ValueError(f"品質評估取不到影格：{mp4}")

    sharp_mean = float(np.mean(sharps))
    sat_mean = float(np.mean(sats))
    visual_old = sharp_mean < A_VISUAL_SHARP_MIN or sat_mean < A_VISUAL_SAT_MIN
    reasons = []
    if sharp_mean < A_VISUAL_SHARP_MIN:
        reasons.append(f"清晰度偏低({sharp_mean:.1f}<{A_VISUAL_SHARP_MIN})")
    if sat_mean < A_VISUAL_SAT_MIN:
        reasons.append(f"飽和度偏低({sat_mean:.1f}<{A_VISUAL_SAT_MIN})")

    return {
        "sharpness_mean": round(sharp_mean, 2),
        "saturation_mean": round(sat_mean, 2),
        "visual_old": visual_old,
        "visual_reasons": reasons,
        "sample_frames": len(sharps),
        "duration_sec": round(duration, 2),
        "thresholds": {"sharp_min": A_VISUAL_SHARP_MIN, "sat_min": A_VISUAL_SAT_MIN},
    }


def classify_episode_age(
    ep: dict[str, Any] | None,
    visual: dict[str, Any] | None = None,
    min_series: str = A_MIN_SERIES,
) -> dict[str, Any]:
    """綜合日期／系列／畫面，產出 is_old 與說明文字。"""
    ep = ep or {}
    upload_date = ep.get("upload_date")
    series = (ep.get("series") or "").strip().lower()
    series_old = bool(series) and series_sort_key(series) < series_sort_key(min_series)
    visual_old = bool(visual and visual.get("visual_old"))

    # 日期：早於 2018 視為舊世代（可再調）；有日期時優於系列
    dated_old = False
    if upload_date and re.fullmatch(r"\d{8}", str(upload_date)):
        dated_old = str(upload_date) < "20180101"

    is_old = visual_old or dated_old or (series_old and not upload_date)
    parts = []
    if upload_date:
        parts.append(f"上架日={upload_date}")
    if series:
        parts.append(f"系列={series}")
    if visual:
        parts.append(
            f"清晰={visual.get('sharpness_mean')} 飽和={visual.get('saturation_mean')}"
        )
    if visual and visual.get("visual_reasons"):
        parts.extend(visual["visual_reasons"])
    if dated_old:
        parts.append("日期判定偏舊")
    if series_old and not upload_date:
        parts.append(f"系列低於門檻 {min_series}")

    return {
        "is_old": is_old,
        "upload_date": upload_date,
        "series": series,
        "series_old": series_old,
        "dated_old": dated_old,
        "visual_old": visual_old,
        "summary": "；".join(parts) if parts else "無足夠新舊資訊",
    }


def episode_rank_key(ep: dict[str, Any]) -> tuple:
    """排序鍵：有日期用日期，否則系列+集數。越大越新。"""
    ud = ep.get("upload_date") or ""
    if re.fullmatch(r"\d{8}", str(ud)):
        return (1, str(ud), series_sort_key(ep.get("series", "")), str(ep.get("episode", "")).zfill(4))
    return (0, "00000000", series_sort_key(ep.get("series", "")), str(ep.get("episode", "")).zfill(4))
