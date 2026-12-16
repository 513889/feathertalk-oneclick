"""Offline Python inference for FeatherTalk, mouth-only composite.

Stock paste_prediction resizes the whole face square (chin, neck, collar,
lapel mic) through 152px and hard-replaces it. High-contrast edges blur and
drift. Model input geometry is unchanged; only the mouth is feather-blended
back onto the original frame.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

_FT = os.environ.get("FEATHERTALK_DIR", r"D:\AI_Experiments\FeatherTalk")
if _FT and _FT not in sys.path:
    sys.path.insert(0, _FT)
_HERE = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_HERE)
for _p in (_PARENT, _HERE):
    if _p and _p not in sys.path:
        sys.path.insert(0, _p)

import cv2
import numpy as np
import torch

from face_utils import (
    FACE_CROP_SIZE,
    compute_face_bbox,
    crop_face,
    extract_inner,
    gather_audio_window,
    hwc_to_chw_tensor,
    mask_mouth,
    read_landmarks,
    reshape_audio_feat,
)
from model import IMAGE_SIZE, MODEL_TYPES, load_visual_model
from mouth_paste import create_mouth_paster
from pause_gate import LookaheadMask, PauseGate, configured_alpha, gate_enabled, lookahead_enabled


OUTPUT_FPS = 25


def _find_ffmpeg() -> str:
    known = r"C:\Program Files\ffmpeg-20260112-full_build\bin\ffmpeg.exe"
    if os.path.isfile(known):
        return known
    return shutil.which("ffmpeg") or "ffmpeg"


def apply_50hz_offset(features: np.ndarray, offset_50hz: int) -> np.ndarray:
    """Shift 50Hz HuBERT features along time (1 unit = 20ms). +k advances, -k delays."""
    if not offset_50hz:
        return features
    flat = features.reshape(-1, features.shape[-1])
    total = flat.shape[0]
    out = np.zeros_like(flat)
    if offset_50hz > 0:
        if offset_50hz < total:
            out[: total - offset_50hz] = flat[offset_50hz:]
    else:
        shift = -offset_50hz
        if shift < total:
            out[shift:] = flat[: total - shift]
    return out.reshape(features.shape)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FeatherTalk offline inference (mouth-only paste)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--audio_feat", required=True, help="aud_hu.npy")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model", choices=("auto", *MODEL_TYPES), default="auto")
    parser.add_argument("--save_path", required=True)
    parser.add_argument(
        "--audio_wav", default="", help="optional WAV merged into the output video"
    )
    parser.add_argument(
        "--extreme_mouth_paste",
        choices=("auto", "0", "1"),
        default="auto",
        help="universal v2 adaptive mouth paste (auto=FT_EXTREME_B env, default 1)",
    )
    parser.add_argument(
        "--audio_offset_50hz",
        type=int,
        default=0,
        help="50Hz HuBERT token shift (1 unit = 20ms; + advances mouth, - delays mouth)",
    )
    parser.add_argument(
        "--direct_bt709_wav",
        default="",
        help="if set, pipe raw bgr24 frames directly to ffmpeg BT.709 1080p25 MP4 muxed with this WAV",
    )
    return parser.parse_args()


def load_model(
    checkpoint_path: str, device: torch.device, model_type: str = "auto"
) -> torch.nn.Module:
    model = load_visual_model(checkpoint_path, device, model_type, reparameterize=True)
    if model.image_size != IMAGE_SIZE:
        raise ValueError(f"The inference pipeline requires {IMAGE_SIZE}x{IMAGE_SIZE} images")
    return model


def select_fourcc(path: str) -> int:
    if os.path.splitext(path)[1].lower() == ".avi":
        return cv2.VideoWriter_fourcc("M", "J", "P", "G")
    return cv2.VideoWriter_fourcc(*"mp4v")


def merge_audio(video_path: str, audio_path: str, output_path: str) -> None:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is required to merge audio")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            video_path,
            "-i",
            audio_path,
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            "-shortest",
            output_path,
        ],
        check=True,
    )


class FramePicker:
    """Pick resource frames in a forward/backward loop."""

    def __init__(self, frame_count: int):
        if frame_count < 2:
            raise ValueError("at least two resource frames are required")
        self.frame_count = frame_count
        self.index = 0
        self.step = 0

    def next(self) -> int:
        if self.index >= self.frame_count - 1:
            self.step = -1
        if self.index <= 0:
            self.step = 1
        self.index += self.step
        return self.index


def prepare_model_input(
    image: np.ndarray, landmark_path: str, device: torch.device
) -> tuple[torch.Tensor, np.ndarray, tuple[int, int, int, int], tuple[int, int], np.ndarray]:
    landmarks = read_landmarks(landmark_path)
    bbox = compute_face_bbox(landmarks)
    xmin, ymin, xmax, ymax = bbox
    crop_height, crop_width = image[ymin:ymax, xmin:xmax].shape[:2]
    face_crop = crop_face(image, bbox, crop_size=FACE_CROP_SIZE)
    inner = extract_inner(face_crop)

    reference = hwc_to_chw_tensor(inner.copy()).to(device)
    masked = hwc_to_chw_tensor(mask_mouth(inner.copy())).to(device)
    model_input = torch.cat([reference, masked], dim=0).unsqueeze(0)
    return model_input, face_crop, bbox, (crop_width, crop_height), landmarks


def run(args: argparse.Namespace, device: torch.device | None = None) -> None:
    device = device or torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    features = np.load(args.audio_feat).astype(np.float32)
    off_50hz = int(getattr(args, "audio_offset_50hz", 0) or 0)
    if off_50hz:
        features = apply_50hz_offset(features, off_50hz)
        print(f"[SYNC] applied 50Hz feature offset = {off_50hz:+d} ({off_50hz * 20:+d} ms)", flush=True)
    image_dir = os.path.join(args.dataset, "full_body_img")
    landmark_dir = os.path.join(args.dataset, "landmarks")
    frame_count = sum(name.endswith(".jpg") for name in os.listdir(image_dir))
    first_image = cv2.imread(os.path.join(image_dir, "0.jpg"))
    if first_image is None:
        raise FileNotFoundError("resource frame 0.jpg was not found")
    height, width = first_image.shape[:2]

    direct_wav = str(getattr(args, "direct_bt709_wav", "") or "").strip()
    enc_proc: subprocess.Popen | None = None
    writer = None
    temporary_video = args.save_path
    if direct_wav:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_path)), exist_ok=True)
        ff = _find_ffmpeg()
        vf = (
            "scale=1920:1080:force_original_aspect_ratio=decrease,"
            "pad=1920:1080:(ow-iw)/2:(oh-ih)/2,"
            "scale=in_range=pc:out_range=tv:out_color_matrix=bt709,"
            "format=yuv420p"
        )
        enc_proc = subprocess.Popen(
            [
                ff, "-v", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(OUTPUT_FPS), "-i", "pipe:0",
                "-i", direct_wav,
                "-map", "0:v:0", "-map", "1:a:0",
                "-vf", vf,
                "-c:v", "libx264", "-preset", "fast", "-crf", "16",
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                "-c:a", "aac", "-ar", "44100", "-ac", "1", "-b:a", "192k",
                "-shortest", "-movflags", "+faststart",
                args.save_path,
            ],
            stdin=subprocess.PIPE,
        )
    else:
        if args.audio_wav:
            root, extension = os.path.splitext(args.save_path)
            temporary_video = f"{root}.silent{extension or '.mp4'}"
        writer = cv2.VideoWriter(
            temporary_video, select_fourcc(temporary_video), OUTPUT_FPS, (width, height)
        )

    ext_choice = getattr(args, "extreme_mouth_paste", "auto")
    ext_flag: bool | None = True if ext_choice == "1" else (False if ext_choice == "0" else None)
    paster = create_mouth_paster(extreme=ext_flag)
    model = load_model(args.checkpoint, device, getattr(args, "model", "auto"))
    picker = FramePicker(frame_count)
    gate = None
    lookahead = None
    drive_wav = str(getattr(args, "direct_bt709_wav", "") or getattr(args, "audio_wav", "") or "").strip()
    if gate_enabled() or lookahead_enabled():
        if not drive_wav:
            raise RuntimeError("FT_PAUSE_GATE / FT_PAUSE_LOOKAHEAD need --direct_bt709_wav or --audio_wav")
        if gate_enabled():
            gate = PauseGate.from_wav(drive_wav, int(features.shape[0]), alpha=configured_alpha())
            print(
                f"[PAUSE_GATE] pauses={len(gate.pauses)} alpha={gate.alpha:.3f} tail=8 release=3",
                flush=True,
            )
        if lookahead_enabled():
            lookahead = LookaheadMask.from_wav(drive_wav, features, half_window=int(model.audio_half_window))
            print(f"[PAUSE_LOOKAHEAD] pauses={len(lookahead.pauses)} half={model.audio_half_window}", flush=True)
    print(f"mouth-only composite (extreme={ext_choice}, offset_50hz={off_50hz:+d}): collar, lapel mic, neck and cheeks stay original", flush=True)
    with torch.no_grad():
        for frame_index in range(features.shape[0]):
            resource_index = picker.next()
            image = cv2.imread(os.path.join(image_dir, f"{resource_index}.jpg"))
            landmark_path = os.path.join(landmark_dir, f"{resource_index}.lms")
            model_input, _face_crop, bbox, _original_size, landmarks = prepare_model_input(
                image, landmark_path, device
            )
            audio_features = features
            if lookahead is not None:
                audio_features = lookahead.maybe_mask(features, frame_index, int(model.audio_half_window))
            audio = reshape_audio_feat(
                gather_audio_window(audio_features, frame_index, half_window=model.audio_half_window),
                raw_hubert=model.raw_hubert_audio,
            ).unsqueeze(0).to(device)
            prediction = model(model_input, audio)[0]
            prediction = (
                prediction.cpu().numpy().transpose(1, 2, 0) * 255.0
            ).clip(0, 255).astype(np.uint8)
            if gate is not None:
                prediction = gate.apply(frame_index, prediction)
            paster.paste(image, prediction, bbox, landmarks)
            if enc_proc is not None:
                assert enc_proc.stdin is not None
                enc_proc.stdin.write(image.tobytes())
            else:
                assert writer is not None
                writer.write(image)

    if enc_proc is not None:
        assert enc_proc.stdin is not None
        enc_proc.stdin.close()
        rc = enc_proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg direct encode failed with exit code {rc}")
    else:
        assert writer is not None
        writer.release()
        if args.audio_wav:
            merge_audio(temporary_video, args.audio_wav, args.save_path)
            os.remove(temporary_video)


if __name__ == "__main__":
    run(parse_args())
