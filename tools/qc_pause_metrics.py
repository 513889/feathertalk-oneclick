# -*- coding: utf-8 -*-
"""Two acceptance rulers for the pause-tail early-open prototype.

1. Pause-end early-open amplitude on the 46 review pauses, frames -8..-4
   before loudness resumes (inner-lip distance / face length).
2. Short ㄅㄆㄇ closures during continuous speech, timed from Whisper word
   stamps refined to the initial consonant. Neighbours that fall in a pause
   are dropped.

Also reports 68-vs-B opening lag and opening-velocity vs RMS-velocity lag.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pause_gate import (  # noqa: E402
    FPS,
    Pause,
    alpha_for_target,
    detect_pauses,
    frame_rms,
    read_wav_mono,
    split_tune_val,
)

BILABIAL = {"b", "p", "m"}
OPEN_THRESHOLD = 0.02


def log(message: str) -> None:
    print(message, flush=True)


def load_pauses_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def resume_frame(row: dict, fps: int = FPS) -> int:
    return int(round(float(row["quiet_end_s"]) * fps))


def start_frame(row: dict, fps: int = FPS) -> int:
    return int(round(float(row["quiet_start_s"]) * fps))


def face_open(frame_bgr, mesh) -> float:
    height, width = frame_bgr.shape[:2]
    result = mesh.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    if not result.multi_face_landmarks:
        return float("nan")
    landmark = result.multi_face_landmarks[0].landmark
    upper = np.array([landmark[13].x * width, landmark[13].y * height])
    lower = np.array([landmark[14].x * width, landmark[14].y * height])
    brow = np.array([landmark[10].x * width, landmark[10].y * height])
    chin = np.array([landmark[152].x * width, landmark[152].y * height])
    face = float(np.linalg.norm(chin - brow)) + 1e-6
    return float(np.linalg.norm(lower - upper)) / face


def grab_frame(cap: cv2.VideoCapture, index: int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
    ok, frame = cap.read()
    if not ok:
        return None
    return frame


def new_mesh(static: bool):
    import mediapipe as mp

    return mp.solutions.face_mesh.FaceMesh(
        static_image_mode=static,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.4,
        min_tracking_confidence=0.4,
    )


def pause_window_stats(video: Path, rows: list[dict], static: bool = True) -> list[dict]:
    cap = cv2.VideoCapture(str(video))
    mesh = new_mesh(static)
    out = []
    with mesh:
        for row_index, row in enumerate(rows):
            resume = resume_frame(row)
            start = start_frame(row)
            before = []
            early = []
            for delta in range(8, 3, -1):
                frame = grab_frame(cap, resume - delta)
                before.append(face_open(frame, mesh) if frame is not None else float("nan"))
            for offset in range(2, 7):
                frame = grab_frame(cap, start + offset)
                early.append(face_open(frame, mesh) if frame is not None else float("nan"))
            after = []
            for offset in range(0, 8):
                frame = grab_frame(cap, resume + offset)
                after.append(face_open(frame, mesh) if frame is not None else float("nan"))
            out.append(
                {
                    "i": row_index,
                    "start": start,
                    "resume": resume,
                    "before": before,
                    "early": early,
                    "after": after,
                    "before_mean": _nanmean(before),
                    "early_mean": _nanmean(early),
                }
            )
            if row_index and row_index % 10 == 0:
                log(f"pause windows {video.name} {row_index}/{len(rows)}")
    cap.release()
    return out


def _nanmean(values) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if not np.isfinite(arr).any():
        return float("nan")
    return float(np.nanmean(arr))


def _finite_pair(left: float, right: float) -> bool:
    return bool(np.isfinite(left) and np.isfinite(right))


def summarize_pair(c_rows: list[dict], b_rows: list[dict], csv_rows: list[dict]) -> dict:
    c_means = []
    b_means = []
    larger = 0
    used = 0
    per = []
    for c_row, b_row, src in zip(c_rows, b_rows, csv_rows):
        if not _finite_pair(c_row["before_mean"], b_row["before_mean"]):
            continue
        used += 1
        c_means.append(c_row["before_mean"])
        b_means.append(b_row["before_mean"])
        if c_row["before_mean"] > b_row["before_mean"]:
            larger += 1
        per.append(
            {
                "start_s": float(src["quiet_start_s"]),
                "end_s": float(src["quiet_end_s"]),
                "C": c_row["before_mean"],
                "B": b_row["before_mean"],
                "C_early": c_row["early_mean"],
                "tune": Pause(c_row["start"], c_row["resume"]).overlaps_training(),
            }
        )
    return {
        "n_used": used,
        "n_larger": larger,
        "mean_c": float(np.mean(c_means)) if c_means else None,
        "mean_b": float(np.mean(b_means)) if b_means else None,
        "rows": per,
    }


def onset_delay(after: list[float], threshold: float = OPEN_THRESHOLD) -> int | None:
    for offset, value in enumerate(after):
        if np.isfinite(value) and value > threshold:
            return int(offset)
    return None


def central_diff(values: np.ndarray) -> np.ndarray:
    out = np.full_like(values, np.nan, dtype=np.float64)
    if len(values) < 3:
        return out
    out[1:-1] = (values[2:] - values[:-2]) * 0.5
    return out


def best_lag(a: np.ndarray, b: np.ndarray, lagmax: int = 20) -> dict:
    """Positive lag means series a leads series b. Both may contain NaN."""

    def _corr(x, y) -> float:
        mask = np.isfinite(x) & np.isfinite(y)
        if int(mask.sum()) < 8:
            return float("nan")
        xs, ys = x[mask], y[mask]
        if float(xs.std()) < 1e-8 or float(ys.std()) < 1e-8:
            return float("nan")
        return float(np.corrcoef(xs, ys)[0, 1])

    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    best_c, best = float("-inf"), 0
    table = {}
    for lag in range(-lagmax, lagmax + 1):
        if lag < 0:
            score = _corr(a[-lag:], b[: n + lag])
        elif lag > 0:
            score = _corr(a[: n - lag], b[lag:])
        else:
            score = _corr(a, b)
        table[str(lag)] = None if not np.isfinite(score) else round(score, 4)
        if np.isfinite(score) and score > best_c:
            best_c, best = score, lag
    return {
        "best_lag_frames": best,
        "corr_best": None if not np.isfinite(best_c) else round(float(best_c), 4),
        "corr_zero": table.get("0"),
        "corr_at": {k: table[k] for k in ("-2", "0", "2") if k in table},
    }


def mouth_series(video: Path, stride: int = 1) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    opens = np.full(count, np.nan, dtype=np.float64)
    mesh = new_mesh(static=False)
    index = 0
    with mesh:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index >= count:
                break
            if stride <= 1 or index % stride == 0:
                opens[index] = face_open(frame, mesh)
            if index and index % 1000 == 0:
                log(f"series {video.name} {index}/{count}")
            index += 1
    cap.release()
    return opens[:index]


def match_detector(wav: Path, n_frames: int, rows: list[dict]) -> dict:
    samples, sample_rate = read_wav_mono(str(wav))
    rms = frame_rms(samples, sample_rate, n_frames)
    pauses, threshold, _smooth = detect_pauses(rms)
    expected = [(start_frame(row), resume_frame(row)) for row in rows]
    found = {(p.start, p.end) for p in pauses}
    exact = sum(1 for item in expected if item in found)
    near = 0
    for start, end in expected:
        if any(abs(start - s) <= 1 and abs(end - e) <= 1 for s, e in found):
            near += 1
    tune, val = split_tune_val([Pause(s, e) for s, e in expected])
    alphas = []
    for row, pause in zip(rows, (Pause(start_frame(r), resume_frame(r)) for r in rows)):
        if not pause.overlaps_training():
            continue
        try:
            alphas.append(
                alpha_for_target(float(row["C_before_resumption"]), float(row["C_early"]))
            )
        except (KeyError, ValueError):
            continue
    return {
        "n_detected": len(pauses),
        "n_csv": len(rows),
        "exact_in_csv": exact,
        "within_1_frame": near,
        "rms_quartile": threshold,
        "tune_n": len(tune),
        "val_n": len(val),
        "tune_alpha_median": float(np.median(alphas)) if alphas else None,
        "definition": {
            "rms": "left-aligned frame RMS, hop = sr/fps",
            "smooth": "gaussian sigma 1.5 frames, reflect pad",
            "low": "smoothed RMS <= 25th percentile of the clip",
            "min_frames": 20,
            "edge": "6 louder frames on both sides",
            "breaths": "bottom-quartile runs >= 20 frames, including breaths and soft speech",
            "soft_speech": "a rise above the quartile ends the run; dips under 20 frames are not gated",
        },
    }


def refine_bilabial(words: list[dict], rms: np.ndarray, pauses: list[Pause]) -> list[dict]:
    """Whisper word times -> ㄅㄆㄇ initial spans whose neighbours are not pauses."""
    from pypinyin import Style, lazy_pinyin

    spans = []
    for word in words:
        text = (word.get("word") or "").strip()
        chars = [ch for ch in text if "\u4e00" <= ch <= "\u9fff"]
        if not chars:
            continue
        start_s = float(word.get("start") or 0)
        end_s = float(word.get("end") or start_s)
        if end_s <= start_s:
            end_s = start_s + 0.08 * len(chars)
        step = (end_s - start_s) / len(chars)
        for char_index, char in enumerate(chars):
            initial = lazy_pinyin(char, style=Style.INITIALS, strict=False)
            ini = initial[0] if initial else ""
            if ini not in BILABIAL:
                continue
            char_start = start_s + char_index * step
            char_end = char_start + step
            # Initial consonant: from the local RMS minimum near the char start
            # to the rise, clipped to 2–4 frames (80–160 ms).
            center = int(round(char_start * FPS))
            lo = max(0, center - 1)
            hi = min(len(rms) - 1, center + 4)
            if hi <= lo:
                continue
            window = rms[lo : hi + 1]
            rel = int(np.argmin(window))
            close_at = lo + rel
            span_end = min(len(rms), close_at + 3)
            if _near_pause(close_at, span_end, pauses):
                continue
            spans.append(
                {
                    "text": char,
                    "initial": ini,
                    "frame": close_at,
                    "end": span_end,
                    "t": round(close_at / FPS, 3),
                }
            )
    return spans


def _near_pause(start: int, end: int, pauses: list[Pause], pad: int = 2) -> bool:
    for pause in pauses:
        if end + pad > pause.start and start - pad < pause.end:
            return True
    return False


def score_closures(spans: list[dict], c_open: np.ndarray, b_open: np.ndarray) -> dict:
    mins_c = []
    mins_b = []
    both = 0
    c_closed = 0
    b_closed = 0
    for span in spans:
        c_slice = c_open[span["frame"] : span["end"]]
        b_slice = b_open[span["frame"] : span["end"]]
        if not (np.isfinite(c_slice).any() and np.isfinite(b_slice).any()):
            continue
        c_min = float(np.nanmin(c_slice))
        b_min = float(np.nanmin(b_slice))
        mins_c.append(c_min)
        mins_b.append(b_min)
        both += 1
        if c_min < OPEN_THRESHOLD:
            c_closed += 1
        if b_min < OPEN_THRESHOLD:
            b_closed += 1
    return {
        "n": both,
        "mean_min_c": float(np.mean(mins_c)) if mins_c else None,
        "mean_min_b": float(np.mean(mins_b)) if mins_b else None,
        "c_closed": c_closed,
        "b_closed": b_closed,
        "threshold": OPEN_THRESHOLD,
    }


def transcribe_words(wav: Path, out_json: Path) -> list[dict]:
    if out_json.exists():
        return json.loads(out_json.read_text(encoding="utf-8")).get("words") or []
    import whisper

    log("whisper small word timestamps")
    model = whisper.load_model("small")
    result = model.transcribe(str(wav), language="zh", word_timestamps=True, fp16=True)
    words = []
    for segment in result.get("segments") or []:
        for word in segment.get("words") or []:
            words.append(
                {
                    "word": (word.get("word") or "").strip(),
                    "start": float(word.get("start") or 0),
                    "end": float(word.get("end") or 0),
                }
            )
    out_json.write_text(json.dumps({"words": words}, ensure_ascii=False), encoding="utf-8")
    log(f"whisper words {len(words)}")
    return words


def cmd_probe(args: argparse.Namespace) -> None:
    rows = load_pauses_csv(Path(args.csv))
    log(f"csv pauses {len(rows)}")
    c_stats = pause_window_stats(Path(args.video_c), rows, static=True)
    b_stats = pause_window_stats(Path(args.video_b), rows, static=True)
    summary = summarize_pair(c_stats, b_stats, rows)
    detector = match_detector(Path(args.wav), int(args.n_frames), rows)
    onsets = [onset_delay(row["after"]) for row in c_stats]
    onsets = [item for item in onsets if item is not None]
    payload = {
        "metric1_static": {
            "mean_c": summary["mean_c"],
            "mean_b": summary["mean_b"],
            "larger": summary["n_larger"],
            "used": summary["n_used"],
            "target_mean_c": 0.0307,
            "target_mean_b": 0.0142,
            "target_larger": "42/46",
        },
        "onset_after_resume_c": {
            "threshold": OPEN_THRESHOLD,
            "n": len(onsets),
            "mean_frames": float(np.mean(onsets)) if onsets else None,
            "median_frames": float(np.median(onsets)) if onsets else None,
        },
        "detector": detector,
        "rows": summary["rows"],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log(json.dumps({k: payload[k] for k in ("metric1_static", "onset_after_resume_c", "detector")}, indent=2))


def cmd_series(args: argparse.Namespace) -> None:
    opens = mouth_series(Path(args.video))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, opens)
    finite = float(np.isfinite(opens).mean()) if len(opens) else 0
    log(f"saved {out} n={len(opens)} finite={finite:.3f}")


def cmd_lag(args: argparse.Namespace) -> None:
    c_open = np.load(args.c_npy)
    b_open = np.load(args.b_npy)
    samples, sample_rate = read_wav_mono(args.wav)
    n = min(len(c_open), len(b_open))
    rms = frame_rms(samples, sample_rate, n)
    vs_b = best_lag(c_open[:n], b_open[:n])
    vel = best_lag(central_diff(c_open[:n]), central_diff(rms))
    payload = {
        "vs_b": vs_b,
        "velocity_c_vs_rms": vel,
        "note": "negative vs_b lag means 68 is late relative to B; not an A/V offset",
    }
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log(json.dumps(payload, indent=2))


def cmd_phoneme(args: argparse.Namespace) -> None:
    words = transcribe_words(Path(args.wav), Path(args.words))
    samples, sample_rate = read_wav_mono(args.wav)
    c_open = np.load(args.c_npy)
    b_open = np.load(args.b_npy)
    n = min(len(c_open), len(b_open))
    rms = frame_rms(samples, sample_rate, n)
    pauses, _thr, _smooth = detect_pauses(rms)
    spans = refine_bilabial(words, rms, pauses)
    score = score_closures(spans, c_open[:n], b_open[:n])
    payload = {"n_spans": len(spans), "score": score, "spans_head": spans[:30]}
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    log(json.dumps({"n_spans": len(spans), "score": score}, ensure_ascii=False))


def cmd_summarize(args: argparse.Namespace) -> None:
    """Metric 1 from sequential FaceMesh series. Window is frames -8..-4 inclusive."""
    rows = load_pauses_csv(Path(args.csv))
    c_open = np.load(args.c_npy)
    b_open = np.load(args.b_npy)
    c_means, b_means = [], []
    larger = 0
    onsets = []
    for row in rows:
        resume = resume_frame(row)
        c_slice = c_open[resume - 8 : resume - 3]
        b_slice = b_open[resume - 8 : resume - 3]
        if not (np.isfinite(c_slice).any() and np.isfinite(b_slice).any()):
            continue
        c_mean = float(np.nanmean(c_slice))
        b_mean = float(np.nanmean(b_slice))
        c_means.append(c_mean)
        b_means.append(b_mean)
        if c_mean > b_mean:
            larger += 1
        after = c_open[resume : resume + 8]
        delay = onset_delay(list(after))
        if delay is not None:
            onsets.append(delay)
    payload = {
        "n": len(c_means),
        "larger": larger,
        "mean_c": float(np.mean(c_means)) if c_means else None,
        "mean_b": float(np.mean(b_means)) if b_means else None,
        "onset_median": float(np.median(onsets)) if onsets else None,
        "onset_mean": float(np.mean(onsets)) if onsets else None,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log(json.dumps(payload))


def cmd_compare(args: argparse.Namespace) -> None:
    """Paired static FaceMesh on the same frame lists for OFF (existing) and ON (rendered)."""
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    off_cap = cv2.VideoCapture(args.video_off)
    on_cap = cv2.VideoCapture(args.video_on) if args.video_on else None
    b_cap = cv2.VideoCapture(args.video_b)
    frames = manifest["frames"]
    mesh = new_mesh(static=True)
    rows = []
    with mesh:
        for item in frames:
            index = int(item["frame"])
            off = grab_frame(off_cap, index)
            if item.get("on_index") is not None and on_cap is not None:
                on = grab_frame(on_cap, int(item["on_index"]))
            else:
                on = off
            b_frame = grab_frame(b_cap, index)
            rows.append(
                {
                    "frame": index,
                    "kind": item.get("kind"),
                    "pause": item.get("pause"),
                    "off": face_open(off, mesh) if off is not None else float("nan"),
                    "on": face_open(on, mesh) if on is not None else float("nan"),
                    "b": face_open(b_frame, mesh) if b_frame is not None else float("nan"),
                }
            )
    off_cap.release()
    b_cap.release()
    if on_cap is not None:
        on_cap.release()
    Path(args.out).write_text(json.dumps(rows), encoding="utf-8")
    log(f"compared {len(rows)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pause early-open acceptance metrics")
    sub = parser.add_subparsers(dest="cmd", required=True)

    probe = sub.add_parser("probe")
    probe.add_argument("--video-c", required=True)
    probe.add_argument("--video-b", required=True)
    probe.add_argument("--wav", required=True)
    probe.add_argument("--csv", required=True)
    probe.add_argument("--n-frames", type=int, required=True)
    probe.add_argument("--out", required=True)
    probe.set_defaults(func=cmd_probe)

    series = sub.add_parser("series")
    series.add_argument("--video", required=True)
    series.add_argument("--out", required=True)
    series.set_defaults(func=cmd_series)

    lag = sub.add_parser("lag")
    lag.add_argument("--c-npy", required=True)
    lag.add_argument("--b-npy", required=True)
    lag.add_argument("--wav", required=True)
    lag.add_argument("--out", required=True)
    lag.set_defaults(func=cmd_lag)

    phoneme = sub.add_parser("phoneme")
    phoneme.add_argument("--wav", required=True)
    phoneme.add_argument("--words", required=True)
    phoneme.add_argument("--c-npy", required=True)
    phoneme.add_argument("--b-npy", required=True)
    phoneme.add_argument("--out", required=True)
    phoneme.set_defaults(func=cmd_phoneme)

    summary = sub.add_parser("summarize")
    summary.add_argument("--c-npy", required=True)
    summary.add_argument("--b-npy", required=True)
    summary.add_argument("--csv", required=True)
    summary.add_argument("--out", required=True)
    summary.set_defaults(func=cmd_summarize)

    compare = sub.add_parser("compare")
    compare.add_argument("--manifest", required=True)
    compare.add_argument("--video-off", required=True)
    compare.add_argument("--video-on", default="")
    compare.add_argument("--video-b", required=True)
    compare.add_argument("--out", required=True)
    compare.set_defaults(func=cmd_compare)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
