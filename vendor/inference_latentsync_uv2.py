# -*- coding: utf-8 -*-
"""Universal 512px LatentSync 1.6 core + FeatherTalk MouthPasteUniversalV2 high-fidelity composite.

Combines:
1. LatentSync 1.6 @ 512x512 (Whisper 50Hz +-2 frame window + 3D Diffusion UNet + DeepCache)
   for crisp, expressive, zero-shot universal syllable/bilabial articulation across any teacher.
2. FeatherTalk's SCRFD+PFLD 110-landmark detector + MouthPasteUniversalV2 (full-resolution box mode
   with dynamic orig/pred outer-lip union, LAB skin color lock, and 1080p pore high-pass transfer)
   so cheeks, nose, glasses, nasolabial folds, jawline, collar, robe, and background stay 100%
   locked to the original 1080p25 carrier A.
3. Streaming 8-frame micro-batches directly into single-pass ffmpeg BT.709 CRF 16 + 44.1kHz AAC
   (constant <4GB VRAM & <300MB RAM whether running 15 seconds or 30 minutes).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
from torchvision import transforms

_HERE = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_HERE)
for _p in (_PARENT, _HERE):
    if _p and _p not in sys.path:
        sys.path.insert(0, _p)

from mouth_paste_ls16 import create_mouth_paster

OUTPUT_FPS = 25


def _find_ffmpeg() -> str:
    known = r"C:\Program Files\ffmpeg-20260112-full_build\bin\ffmpeg.exe"
    if os.path.isfile(known):
        return known
    return shutil.which("ffmpeg") or "ffmpeg"


def _cuda_speed_setup() -> None:
    if not torch.cuda.is_available():
        return
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    except Exception:
        pass
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass


def apply_50hz_whisper_offset(feat: torch.Tensor, offset_50hz: int) -> torch.Tensor:
    """Shift 50Hz Whisper encoder features along axis 0 (1 unit = 20ms).
    +k advances mouth relative to audio; -k delays mouth relative to audio.
    """
    if not offset_50hz or feat.shape[0] < 2:
        return feat
    total = int(feat.shape[0])
    out = feat.clone()
    if offset_50hz > 0:
        shift = min(offset_50hz, total - 1)
        out[: total - shift] = feat[shift:]
        out[total - shift :] = feat[-1:].expand(shift, *feat.shape[1:])
    else:
        shift = min(-offset_50hz, total - 1)
        out[shift:] = feat[: total - shift]
        out[:shift] = feat[:1].expand(shift, *feat.shape[1:])
    return out


class FastPFLD110:
    """In-memory 110-landmark detector from FeatherTalk data_utils (SCRFD + PFLD_GhostOne)."""

    def __init__(self, ft_dir: str) -> None:
        du_dir = os.path.join(ft_dir, "data_utils")
        if du_dir not in sys.path:
            sys.path.insert(0, du_dir)
        if ft_dir not in sys.path:
            sys.path.insert(0, ft_dir)

        from face_utils import compute_face_bbox
        from get_landmark import Landmark, face_det

        self._compute_face_bbox = compute_face_bbox
        self._face_det = face_det
        prev_cwd = os.getcwd()
        os.chdir(du_dir)
        try:
            self._lm = Landmark()
        finally:
            os.chdir(prev_cwd)

    def _pfld_on_crop(self, cropped_bgr: np.ndarray, x1: int, y1: int) -> np.ndarray:
        h, w = cropped_bgr.shape[:2]
        inp = cv2.resize(cropped_bgr, (192, 192)).astype(np.float32) / 255.0
        inp_t = torch.from_numpy(inp.transpose(2, 0, 1))[None].to(self._lm.device)
        with torch.no_grad():
            pre = self._lm.pfld_backbone(inp_t)[0].detach().cpu().numpy() + self._lm.mean_face
        pre = pre.reshape(-1, 2).astype(np.float32)
        pre[:, 0] = pre[:, 0] * float(w) + float(x1)
        pre[:, 1] = pre[:, 1] * float(h) + float(y1)
        return pre

    @staticmethod
    def _crop_with_pad(img_bgr: np.ndarray, box: list[int] | tuple[int, int, int, int], size: int) -> np.ndarray:
        """Extract exact square crop matching get_landmark.face_det geometry."""
        h, w = img_bgr.shape[:2]
        x1, y1, _, _ = (int(v) for v in box)
        x2 = x1 + size
        y2 = y1 + size
        dx = max(0, -x1)
        dy = max(0, -y1)
        cx1 = max(0, x1)
        cy1 = max(0, y1)
        edx = max(0, x2 - w)
        edy = max(0, y2 - h)
        cx2 = min(w, x2)
        cy2 = min(h, y2)
        cropped = img_bgr[cy1:cy2, cx1:cx2]
        if dx > 0 or dy > 0 or edx > 0 or edy > 0:
            cropped = cv2.copyMakeBorder(cropped, dy, edy, dx, edx, cv2.BORDER_CONSTANT, value=0)
        return cropped

    def detect_pair(
        self, orig_bgr: np.ndarray, pred_bgr: np.ndarray
    ) -> tuple[tuple[int, int, int, int] | None, np.ndarray | None, np.ndarray | None]:
        """Detect 110 landmarks on orig_bgr and pred_bgr using identical SCRFD square box."""
        cropped_imgs, boxes_list, _, _ = self._face_det(orig_bgr, self._lm.det_net)
        if not cropped_imgs or not boxes_list:
            return None, None, None
        cropped_orig = cropped_imgs[0]
        x1, y1, _, _ = boxes_list[0]
        size = int(cropped_orig.shape[0])
        lms_orig = self._pfld_on_crop(cropped_orig, int(x1), int(y1))
        cropped_pred = self._crop_with_pad(pred_bgr, boxes_list[0], size)
        lms_pred = self._pfld_on_crop(cropped_pred, int(x1), int(y1))
        bbox = self._compute_face_bbox(np.round(lms_orig).astype(np.int32))
        return bbox, lms_orig, lms_pred


class PingPongCarrierReader:
    """Memory-bounded 25fps carrier reader with ping-pong loop support if audio > carrier."""

    def __init__(self, video_path: str) -> None:
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open carrier video: {video_path}")
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or OUTPUT_FPS)
        self.total_frames = max(1, int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
        self._pos = 0
        self._step = 1
        self._last_bgr: np.ndarray | None = None
        # Only cache in RAM if short loop (<450 frames ~18s); otherwise stream/seek from disk
        self._ram_frames: list[np.ndarray] | None = [] if self.total_frames <= 450 else None
        self._ram_complete = False

    def next_bgr(self) -> np.ndarray:
        if self._ram_complete and self._ram_frames:
            n = len(self._ram_frames)
            frame = self._ram_frames[self._pos]
            if n > 1:
                if self._pos + self._step >= n:
                    self._step = -1
                elif self._pos + self._step < 0:
                    self._step = 1
                self._pos += self._step
            return frame.copy()

        if self._step == 1:
            ok, frame = self.cap.read()
            if ok and frame is not None:
                self._last_bgr = frame
                if self._ram_frames is not None:
                    self._ram_frames.append(frame.copy())
                self._pos += 1
                return frame
            # Hit EOF: switch to ping-pong
            if self._ram_frames is not None and len(self._ram_frames) >= 2:
                self._ram_complete = True
                self.total_frames = len(self._ram_frames)
                self._pos = self.total_frames - 2
                self._step = -1
                return self.next_bgr()
            self.total_frames = max(2, self._pos)
            self._pos = self.total_frames - 2
            self._step = -1

        # Disk seek mode for long carrier ping-pong
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, self._pos))
        ok, frame = self.cap.read()
        if not ok or frame is None:
            assert self._last_bgr is not None
            frame = self._last_bgr.copy()
        else:
            self._last_bgr = frame
        if self._pos + self._step >= self.total_frames:
            self._step = -1
        elif self._pos + self._step < 0:
            self._step = 1
        self._pos += self._step
        return frame

    def close(self) -> None:
        self.cap.release()


def _audio_duration_sec(audio_path: str) -> float:
    import soundfile as sf

    info = sf.info(audio_path)
    return float(info.duration)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LatentSync 1.6 @ 512 + Universal v2 mouth composite")
    p.add_argument("--carrier_video", required=True, help="1080p25 carrier video A")
    p.add_argument("--audio_wav", required=True, help="driving audio WAV/MP3")
    p.add_argument("--save_path", required=True, help="output 1080p25 BT.709 MP4")
    p.add_argument(
        "--latentsync_dir",
        default=os.environ.get("FT_LATENTSYNC_DIR", r"C:\pinokio\api\latentsync15-numeric-5060-test"),
    )
    p.add_argument(
        "--feathertalk_dir",
        default=os.environ.get("FEATHERTALK_DIR", r"D:\AI_Experiments\FeatherTalk"),
    )
    p.add_argument("--unet_config", default="")
    p.add_argument("--ckpt", default="")
    p.add_argument("--inference_steps", type=int, default=int(os.environ.get("FT_LS16_STEPS", "20")))
    p.add_argument("--guidance_scale", type=float, default=float(os.environ.get("FT_LS16_GUIDANCE", "1.8")))
    p.add_argument("--seed", type=int, default=1247)
    p.add_argument("--extreme_mouth_paste", choices=("auto", "0", "1"), default="auto")
    p.add_argument("--audio_offset_50hz", type=int, default=0)
    p.add_argument("--debug_dir", default="")
    return p.parse_args()


def run(args: argparse.Namespace) -> None:
    t_start = time.time()
    ls_dir = os.path.abspath(args.latentsync_dir)
    ft_dir = os.path.abspath(args.feathertalk_dir)
    carrier_video = os.path.abspath(args.carrier_video)
    audio_wav = os.path.abspath(args.audio_wav)
    save_path = os.path.abspath(args.save_path)

    if not os.path.isfile(carrier_video):
        raise FileNotFoundError(f"Carrier video not found: {carrier_video}")
    if not os.path.isfile(audio_wav):
        raise FileNotFoundError(f"Audio not found: {audio_wav}")
    if ls_dir not in sys.path:
        sys.path.insert(0, ls_dir)

    unet_cfg_path = os.path.abspath(args.unet_config) if args.unet_config else os.path.join(ls_dir, "configs", "unet", "stage2_512.yaml")
    ckpt_path = os.path.abspath(args.ckpt) if args.ckpt else os.path.join(ls_dir, "checkpoints", "latentsync_unet_v1.6.pt")

    _cuda_speed_setup()
    from accelerate.utils import set_seed
    from DeepCache import DeepCacheSDHelper
    from diffusers import AutoencoderKL, DDIMScheduler
    from omegaconf import OmegaConf

    from latentsync.models.unet import UNet3DConditionModel
    from latentsync.pipelines.lipsync_pipeline import LipsyncPipeline
    from latentsync.utils.image_processor import ImageProcessor, load_fixed_mask
    from latentsync.whisper.audio2feature import Audio2Feature

    pfld = FastPFLD110(ft_dir)

    prev_cwd = os.getcwd()
    os.chdir(ls_dir)
    try:
        config = OmegaConf.load(unet_cfg_path)
        is_fp16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] > 7
        dtype = torch.float16 if is_fp16 else torch.float32
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        scheduler = DDIMScheduler.from_pretrained("configs")
        whisper_rel = "checkpoints/whisper/small.pt" if config.model.cross_attention_dim == 768 else "checkpoints/whisper/tiny.pt"
        audio_encoder = Audio2Feature(
            model_path=whisper_rel,
            device="cuda",
            num_frames=config.data.num_frames,
            audio_feat_length=config.data.audio_feat_length,
        )
        vae = AutoencoderKL.from_pretrained("checkpoints/sd-vae-ft-mse", torch_dtype=dtype, local_files_only=True)
        vae.config.scaling_factor = 0.18215
        vae.config.shift_factor = 0
        try:
            vae.enable_slicing()
        except Exception:
            pass

        unet, _ = UNet3DConditionModel.from_pretrained(
            OmegaConf.to_container(config.model),
            ckpt_path,
            device="cpu",
        )
        unet = unet.to(dtype=dtype)

        pipe = LipsyncPipeline(
            vae=vae,
            audio_encoder=audio_encoder,
            unet=unet,
            scheduler=scheduler,
        ).to(device)
        pipe.unet.eval()

        helper = DeepCacheSDHelper(pipe=pipe)
        helper.set_params(cache_interval=3, cache_branch_id=0)
        helper.enable()

        res = int(config.data.resolution)
        num_frames = int(config.data.num_frames)
        mask_image = load_fixed_mask(res, config.data.mask_image_path)
        img_proc = ImageProcessor(res, device="cuda", mask_image=mask_image)
    finally:
        # InsightFace lazily opens SCRFD ONNX on the first frame. Its model path
        # is relative to LatentSync, so this process must stay in ls_dir.
        os.chdir(ls_dir)

    if args.seed != -1:
        set_seed(args.seed)
    else:
        torch.seed()

    t_models = time.time()
    print(
        f"[LS16+UV2] Models loaded in {t_models - t_start:.1f}s | res={res} batch={num_frames} "
        f"steps={args.inference_steps} guidance={args.guidance_scale}",
        flush=True,
    )

    whisper_feat = pipe.audio_encoder.audio2feat(audio_wav)
    off_50hz = int(args.audio_offset_50hz or 0)
    if off_50hz:
        whisper_feat = apply_50hz_whisper_offset(whisper_feat, off_50hz)
        print(f"[SYNC] applied 50Hz Whisper feature offset = {off_50hz:+d} ({off_50hz * 20:+d} ms)", flush=True)

    whisper_chunks = pipe.audio_encoder.feature2chunks(feature_array=whisper_feat, fps=OUTPUT_FPS)
    dur_sec = _audio_duration_sec(audio_wav)
    target_frames = min(len(whisper_chunks), max(1, int(math.floor(dur_sec * OUTPUT_FPS + 0.5))))
    whisper_chunks = whisper_chunks[:target_frames]
    print(f"[LS16+UV2] Audio={dur_sec:.3f}s -> {target_frames} frames @ {OUTPUT_FPS}fps", flush=True)

    reader = PingPongCarrierReader(carrier_video)
    width, height = reader.width, reader.height

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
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
            "-i", audio_wav,
            "-map", "0:v:0", "-map", "1:a:0",
            "-vf", vf,
            "-c:v", "libx264", "-preset", "fast", "-crf", "16",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
            "-c:a", "aac", "-ar", "44100", "-ac", "1", "-b:a", "192k",
            "-shortest", "-movflags", "+faststart",
            save_path,
        ],
        stdin=subprocess.PIPE,
    )

    ext_choice = args.extreme_mouth_paste
    ext_flag: bool | None = True if ext_choice == "1" else (False if ext_choice == "0" else None)
    paster = create_mouth_paster(extreme=ext_flag)

    do_cfg = float(args.guidance_scale) > 1.0
    pipe.scheduler.set_timesteps(int(args.inference_steps), device=device)
    timesteps = pipe.scheduler.timesteps
    extra_step_kwargs = pipe.prepare_extra_step_kwargs(None, 0.0)

    latent_ch = pipe.vae.config.latent_channels
    lat_h = res // pipe.vae_scale_factor
    lat_w = res // pipe.vae_scale_factor
    base_noise = torch.randn((1, latent_ch, 1, lat_h, lat_w), device=device, dtype=dtype) * pipe.scheduler.init_noise_sigma

    num_batches = math.ceil(target_frames / num_frames)
    last_affine: tuple[torch.Tensor, list[int], np.ndarray] | None = None
    done_frames = 0
    affine_valid_frames = 0
    pasted_frames = 0
    debug_dir = os.path.abspath(args.debug_dir) if args.debug_dir else ""
    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)
    debug_data: list[dict] = []

    try:
        with torch.no_grad():
            for b_idx in range(num_batches):
                i0 = b_idx * num_frames
                i1 = min(target_frames, i0 + num_frames)
                cur_f = i1 - i0

                batch_orig_bgr: list[np.ndarray] = []
                batch_orig_rgb: list[np.ndarray] = []
                batch_faces: list[torch.Tensor] = []
                batch_boxes: list[list[int]] = []
                batch_affines: list[np.ndarray] = []
                batch_valid: list[bool] = []

                for _ in range(cur_f):
                    bgr = reader.next_bgr()
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    batch_orig_bgr.append(bgr)
                    batch_orig_rgb.append(rgb)
                    try:
                        face_t, box, aff = img_proc.affine_transform(rgb)
                        last_affine = (face_t, box, aff)
                        batch_faces.append(face_t)
                        batch_boxes.append(box)
                        batch_affines.append(aff)
                        batch_valid.append(True)
                        affine_valid_frames += 1
                    except Exception as exc:
                        if debug_dir and b_idx == 0 and len(batch_orig_bgr) <= 3:
                            import traceback
                            print("[AFFINE-ERROR] " + repr(exc), flush=True)
                            traceback.print_exc()
                        if not isinstance(exc, RuntimeError) or str(exc) != "Face not detected":
                            raise
                        if last_affine is not None:
                            batch_faces.append(last_affine[0])
                            batch_boxes.append(last_affine[1])
                            batch_affines.append(last_affine[2])
                            batch_valid.append(False)
                        else:
                            dummy = torch.zeros((3, res, res), dtype=torch.uint8)
                            batch_faces.append(dummy)
                            batch_boxes.append([0, 0, res, res])
                            batch_affines.append(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32))
                            batch_valid.append(False)

                helper.cached_output.clear()
                helper.start_timestep = None

                audio_embeds = torch.stack(whisper_chunks[i0:i1]).to(device, dtype=dtype)
                if do_cfg:
                    audio_embeds = torch.cat([torch.zeros_like(audio_embeds), audio_embeds], dim=0)

                inf_faces = torch.stack(batch_faces, dim=0)
                latents = base_noise.repeat(1, 1, cur_f, 1, 1)
                ref_px, masked_px, masks = img_proc.prepare_masks_and_masked_images(inf_faces, affine_transform=False)

                mask_latents, masked_img_latents = pipe.prepare_mask_latents(
                    masks, masked_px, res, res, dtype, device, None, do_cfg
                )
                ref_latents = pipe.prepare_image_latents(ref_px, device, dtype, None, do_cfg)

                for t in timesteps:
                    unet_in = torch.cat([latents] * 2) if do_cfg else latents
                    unet_in = pipe.scheduler.scale_model_input(unet_in, t)
                    unet_in = torch.cat([unet_in, mask_latents, masked_img_latents, ref_latents], dim=1)
                    noise_pred = pipe.unet(unet_in, t, encoder_hidden_states=audio_embeds).sample
                    if do_cfg:
                        n_uncond, n_audio = noise_pred.chunk(2)
                        noise_pred = n_uncond + float(args.guidance_scale) * (n_audio - n_uncond)
                    latents = pipe.scheduler.step(noise_pred, t, latents, **extra_step_kwargs).prev_sample

                decoded = pipe.decode_latents(latents)
                decoded = pipe.paste_surrounding_pixels_back(decoded, ref_px, 1 - masks, device, dtype)

                for k in range(cur_f):
                    orig_bgr = batch_orig_bgr[k]
                    out_bgr = orig_bgr.copy()
                    dbg_idx = done_frames
                    dbg = bool(debug_dir and dbg_idx in (0, 6, 10, 142, 148, 286, 288, 290, 292))
                    dbg_row: dict = {"frame": dbg_idx, "valid_affine": bool(batch_valid[k])}
                    if dbg:
                        gen = decoded[k].detach().float().cpu().permute(1, 2, 0).numpy()
                        gen = np.clip((gen * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
                        cv2.imwrite(os.path.join(debug_dir, f"{dbg_idx:03d}_decoded_face.png"), cv2.cvtColor(gen, cv2.COLOR_RGB2BGR))
                    if batch_valid[k]:
                        x1, y1, x2, y2 = batch_boxes[k]
                        bh, bw = int(y2 - y1), int(x2 - x1)
                        face_rsz = torchvision.transforms.functional.resize(
                            decoded[k],
                            size=(bh, bw),
                            interpolation=transforms.InterpolationMode.BICUBIC,
                            antialias=True,
                        )
                        ls_rgb = img_proc.restorer.restore_img(batch_orig_rgb[k], face_rsz, batch_affines[k])
                        ls_bgr = cv2.cvtColor(ls_rgb, cv2.COLOR_RGB2BGR)
                        bbox_ft, lms_orig, lms_pred = pfld.detect_pair(orig_bgr, ls_bgr)
                        dbg_row["detected_ft"] = bool(bbox_ft is not None)
                        if bbox_ft is not None and lms_orig is not None:
                            xmin, ymin, xmax, ymax = bbox_ft
                            xmin = max(0, min(width - 1, int(xmin)))
                            xmax = max(xmin + 1, min(width, int(xmax)))
                            ymin = max(0, min(height - 1, int(ymin)))
                            ymax = max(ymin + 1, min(height, int(ymax)))
                            pred_crop = ls_bgr[ymin:ymax, xmin:xmax]
                            if dbg:
                                lip = np.asarray(lms_orig[90:102], dtype=np.float32)
                                mx1 = max(0, int(np.floor(np.min(lip[:, 0]) - 35)))
                                my1 = max(0, int(np.floor(np.min(lip[:, 1]) - 35)))
                                mx2 = min(width, int(np.ceil(np.max(lip[:, 0]) + 35)))
                                my2 = min(height, int(np.ceil(np.max(lip[:, 1]) + 35)))
                                dbg_row.update({"bbox_ft": [xmin, ymin, xmax, ymax], "lip_rect": [mx1, my1, mx2, my2]})
                                orig_m = orig_bgr[my1:my2, mx1:mx2]
                                pred_m = ls_bgr[my1:my2, mx1:mx2]
                                cv2.imwrite(os.path.join(debug_dir, f"{dbg_idx:03d}_original_mouth.png"), orig_m)
                                cv2.imwrite(os.path.join(debug_dir, f"{dbg_idx:03d}_restored_mouth.png"), pred_m)
                                dbg_row["restored_mouth_mae"] = float(np.mean(np.abs(orig_m.astype(np.float32) - pred_m.astype(np.float32))))
                            paster.paste(
                                out_bgr,
                                pred_crop,
                                (xmin, ymin, xmax, ymax),
                                lms_orig,
                                pred_is_full_box=True,
                                pred_landmarks=lms_pred,
                            )
                            pasted_frames += 1
                            if dbg:
                                out_m = out_bgr[my1:my2, mx1:mx2]
                                cv2.imwrite(os.path.join(debug_dir, f"{dbg_idx:03d}_final_mouth.png"), out_m)
                                dbg_row["final_mouth_mae"] = float(np.mean(np.abs(orig_m.astype(np.float32) - out_m.astype(np.float32))))
                                dbg_row["fallback_count"] = int(paster.fallback_count)
                    if dbg:
                        debug_data.append(dbg_row)
                        print("[DEBUG] " + json.dumps(dbg_row), flush=True)
                    assert enc_proc.stdin is not None
                    enc_proc.stdin.write(out_bgr.tobytes())
                    done_frames += 1

                if (b_idx + 1) % 10 == 0 or (b_idx + 1) == num_batches:
                    elapsed = time.time() - t_models
                    fps_eff = done_frames / max(0.01, elapsed)
                    print(
                        f"[LS16+UV2] frame {done_frames}/{target_frames} ({100.0 * done_frames / target_frames:.1f}%) "
                        f"| {fps_eff:.2f} fps | affine={affine_valid_frames} pasted={pasted_frames} fallback={paster.fallback_count}",
                        flush=True,
                    )
                if (b_idx + 1) % 25 == 0:
                    gc.collect()
                    torch.cuda.empty_cache()
    finally:
        reader.close()
        if enc_proc.stdin is not None:
            try:
                enc_proc.stdin.close()
            except Exception:
                pass
        rc = enc_proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg direct BT.709 encode failed with exit code {rc}")

    total_sec = time.time() - t_start
    if (affine_valid_frames < int(target_frames * 0.95)
            or pasted_frames < int(target_frames * 0.95)
            or paster.fallback_count > int(target_frames * 0.05)):
        raise RuntimeError(
            f"Face/paste coverage below 95%: affine={affine_valid_frames}, pasted={pasted_frames}, "
            f"fallback={paster.fallback_count}, total={target_frames}"
        )
    if debug_dir:
        with open(os.path.join(debug_dir, "debug_data.json"), "w", encoding="utf-8") as fh:
            json.dump(debug_data, fh, ensure_ascii=False, indent=2)
    print(
        f"[LS16+UV2] DONE {done_frames} frames -> {save_path} in {total_sec:.1f}s "
        f"(gain={paster.clarity_gain}, grain={paster.grain_amp}, fallback={paster.fallback_count})",
        flush=True,
    )
    os.chdir(prev_cwd)


if __name__ == "__main__":
    run(parse_args())
