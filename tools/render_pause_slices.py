# -*- coding: utf-8 -*-
"""Render selected FeatherTalk frames with the pause gate on or off.

The carrier picker is advanced to the same index the full 68 render used,
so a slice stays on the production timeline. FT_PAUSE_GATE defaults off.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("FEATHERTALK_DIR", r"D:\AI_Experiments\FeatherTalk")
os.environ.setdefault("FT_EXTREME_B", "1")
ft_dir = os.environ["FEATHERTALK_DIR"]
# Repo root must stay ahead of FeatherTalk so mouth_paste is the one-click paster.
for _path in (ft_dir, str(ROOT / "vendor"), str(ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)
    else:
        sys.path.remove(_path)
        sys.path.insert(0, _path)

from face_utils import gather_audio_window, reshape_audio_feat  # noqa: E402
from inference_mouth_only import FramePicker, _find_ffmpeg, load_model, prepare_model_input  # noqa: E402
from mouth_paste import create_mouth_paster  # noqa: E402
from pause_gate import (  # noqa: E402
    FPS,
    LookaheadMask,
    PauseGate,
    configured_alpha,
    detect_pauses,
    frame_rms,
    read_wav_mono,
)
from tools.qc_pause_metrics import load_pauses_csv, resume_frame, start_frame  # noqa: E402

SEGMENTS = (
    (44.0, 6.0),
    (4 * 60 + 55.0, 6.0),
    (6 * 60 + 29.0, 6.0),
    (9 * 60 + 36.0, 6.0),
)


def log(message: str) -> None:
    print(message, flush=True)


def count_images(image_dir: Path) -> int:
    return sum(1 for name in os.listdir(image_dir) if name.endswith(".jpg"))


def render_ranges(  # noqa: C901
    dataset: Path,
    features: np.ndarray,
    checkpoint: Path,
    wav: Path,
    ranges: list[tuple[int, int]],
    out_mp4: Path,
    gate: bool,
    lookahead: bool,
    dump_dir: Path | None = None,
) -> list[dict]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_dir = dataset / "full_body_img"
    landmark_dir = dataset / "landmarks"
    frame_count = count_images(image_dir)
    model = load_model(str(checkpoint), device, "feathertalk")
    paster = create_mouth_paster(extreme=True)
    pause_gate = None
    look = None
    if gate:
        pause_gate = PauseGate.from_wav(str(wav), int(features.shape[0]), alpha=configured_alpha())
        log(f"gate pauses={len(pause_gate.pauses)} alpha={pause_gate.alpha:.3f}")
    if lookahead:
        look = LookaheadMask.from_wav(str(wav), features, half_window=int(model.audio_half_window))
        log(f"lookahead pauses={len(look.pauses)}")
    sample = cv2.imread(str(image_dir / "1.jpg"))
    if sample is None:
        sample = cv2.imread(str(image_dir / "0.jpg"))
    if sample is None:
        raise FileNotFoundError(f"no resource frames in {image_dir}")
    height, width = sample.shape[:2]
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    encoder = subprocess.Popen(
        [
            _find_ffmpeg(), "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(FPS), "-i", "pipe:0",
            "-vf",
            "scale=1920:1080:force_original_aspect_ratio=decrease,"
            "pad=1920:1080:(ow-iw)/2:(oh-ih)/2,"
            "scale=in_range=pc:out_range=tv:out_color_matrix=bt709,format=yuv420p",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
            "-an", str(out_mp4),
        ],
        stdin=subprocess.PIPE,
    )
    assert encoder.stdin is not None

    def infer_frame(frame_index: int) -> np.ndarray:
        picker = FramePicker(frame_count)
        for _ in range(frame_index):
            picker.next()
        resource_index = picker.next()
        image = cv2.imread(str(image_dir / f"{resource_index}.jpg"))
        if image is None:
            raise FileNotFoundError(f"missing resource {resource_index}")
        model_input, _face, bbox, _size, landmarks = prepare_model_input(
            image, str(landmark_dir / f"{resource_index}.lms"), device
        )
        audio_features = features
        if look is not None:
            audio_features = look.maybe_mask(features, frame_index, int(model.audio_half_window))
        audio = reshape_audio_feat(
            gather_audio_window(audio_features, frame_index, half_window=model.audio_half_window),
            raw_hubert=model.raw_hubert_audio,
        ).unsqueeze(0).to(device)
        prediction = model(model_input, audio)[0]
        prediction = (
            prediction.cpu().numpy().transpose(1, 2, 0) * 255.0
        ).clip(0, 255).astype(np.uint8)
        if pause_gate is not None:
            prediction = pause_gate.apply(frame_index, prediction)
        paster.paste(image, prediction, bbox, landmarks)
        return image

    manifest: list[dict] = []
    on_index = 0
    with torch.no_grad():
        if pause_gate is not None:
            written = {frame for start, stop in ranges for frame in range(start, stop)}
            ref_frames = sorted(
                frame for frame, action in pause_gate.actions.items() if action[0] == "ref" and frame not in written
            )
            for frame_index in ref_frames:
                infer_frame(frame_index)
            if ref_frames:
                log(f"prefilled closed-lip refs {len(ref_frames)}")
        try:
            for start, stop in ranges:
                for frame_index in range(start, stop):
                    image = infer_frame(frame_index)
                    if dump_dir is not None:
                        cv2.imwrite(str(dump_dir / f"{frame_index:06d}.jpg"), image)
                    encoder.stdin.write(image.tobytes())
                    manifest.append({"frame": frame_index, "on_index": on_index})
                    on_index += 1
                log(f"rendered {start}-{stop}")
        finally:
            encoder.stdin.close()
            code = encoder.wait()
            if code != 0:
                raise RuntimeError(f"ffmpeg encode failed: {code}")
    return manifest


def pause_ranges(csv_path: Path, pad_after: int = 8) -> list[tuple[int, int]]:
    ranges = []
    for row in load_pauses_csv(csv_path):
        start = start_frame(row) + 2
        stop = resume_frame(row) + pad_after
        ranges.append((start, stop))
    return ranges


def segment_ranges() -> list[tuple[int, int]]:
    ranges = []
    for start_s, dur in SEGMENTS:
        start = int(round(start_s * FPS))
        ranges.append((start, start + int(round(dur * FPS))))
    return ranges


def pixel_delta(video: Path, manifest: list[dict], rendered: Path) -> dict:
    cap_off = cv2.VideoCapture(str(video))
    cap_on = cv2.VideoCapture(str(rendered))
    deltas = []
    for item in manifest[:40]:
        cap_off.set(cv2.CAP_PROP_POS_FRAMES, int(item["frame"]))
        cap_on.set(cv2.CAP_PROP_POS_FRAMES, int(item["on_index"]))
        ok_a, frame_a = cap_off.read()
        ok_b, frame_b = cap_on.read()
        if not (ok_a and ok_b):
            continue
        if frame_a.shape != frame_b.shape:
            frame_b = cv2.resize(frame_b, (frame_a.shape[1], frame_a.shape[0]))
        deltas.append(float(np.mean(np.abs(frame_a.astype(np.float32) - frame_b.astype(np.float32)))))
    cap_off.release()
    cap_on.release()
    return {
        "n": len(deltas),
        "mean_abs": float(np.mean(deltas)) if deltas else None,
        "max_abs": float(np.max(deltas)) if deltas else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--audio-feat", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--wav", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--mode", choices=("pauses", "segments", "pixel"), required=True)
    parser.add_argument("--gate", type=int, default=0)
    parser.add_argument("--lookahead", type=int, default=0)
    parser.add_argument("--tag", default="run")
    parser.add_argument("--video-c", default="")
    parser.add_argument("--dump-dir", default="")
    args = parser.parse_args()

    if args.gate:
        os.environ["FT_PAUSE_GATE"] = "1"
    else:
        os.environ["FT_PAUSE_GATE"] = "0"
    os.environ["FT_PAUSE_LOOKAHEAD"] = "1" if args.lookahead else "0"
    if args.gate and not os.environ.get("FT_PAUSE_GATE_ALPHA"):
        os.environ["FT_PAUSE_GATE_ALPHA"] = str(configured_alpha())

    features = np.load(args.audio_feat).astype(np.float32)
    if args.mode == "pauses":
        ranges = pause_ranges(Path(args.csv))
    elif args.mode == "segments":
        ranges = segment_ranges()
    else:
        ranges = [(1100, 1112)]
    out_dir = Path(args.out_dir)
    dump_dir = Path(args.dump_dir) if args.dump_dir else None
    if dump_dir is not None:
        dump_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = out_dir / f"{args.tag}.mp4"
    log(f"ranges={len(ranges)} frames={sum(b - a for a, b in ranges)} gate={args.gate}")
    manifest = render_ranges(
        Path(args.dataset),
        features,
        Path(args.checkpoint),
        Path(args.wav),
        ranges,
        out_mp4,
        gate=bool(args.gate),
        lookahead=bool(args.lookahead),
        dump_dir=dump_dir,
    )
    payload = {"tag": args.tag, "gate": args.gate, "lookahead": args.lookahead, "frames": manifest}
    if args.mode == "pixel" and args.video_c:
        payload["pixel"] = pixel_delta(Path(args.video_c), manifest, out_mp4)
        log("pixel " + json.dumps(payload["pixel"]))
    (out_dir / f"{args.tag}.json").write_text(json.dumps(payload), encoding="utf-8")
    samples, sample_rate = read_wav_mono(args.wav)
    rms = frame_rms(samples, sample_rate, int(features.shape[0]))
    pauses, threshold, _smooth = detect_pauses(rms)
    log(f"done {out_mp4} detector_pauses={len(pauses)} thr={threshold:.6f}")


if __name__ == "__main__":
    main()
