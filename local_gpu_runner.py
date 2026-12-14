# -*- coding: utf-8 -*-
"""本機 NVIDIA GPU（如 RTX 5060 Ti 16GB）直接執行 FeatherTalk 訓練與推論，免開 AutoDL。"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable

from rules import (
    FT_BATCH_SIZE,
    FT_EPOCHS,
    FT_MOUTH_WEIGHT,
    FT_SAVE_EVERY,
    FT_TEMPORAL_MOUTH_WEIGHT,
    OUTPUT_AUDIO_SR,
    TARGET_FPS,
    TARGET_HEIGHT,
    TARGET_WIDTH,
)

DEFAULT_FT_DIR = Path(os.environ.get("FEATHERTALK_DIR", r"D:\AI_Experiments\FeatherTalk"))
ASCII_WORK_ROOT = Path(os.environ.get("FT_ASCII_WORK", r"D:\AI_Experiments\feathertalk_oneclick\_ft_work"))


def _ascii_work_for(teacher_id: str) -> Path:
    """Windows + OpenCV 對中文路徑不友善：訓練／推論工作目錄一律改 ASCII。"""
    digest = hashlib.sha1(teacher_id.encode("utf-8")).hexdigest()[:16]
    safe = re.sub(r"[^0-9A-Za-z]+", "_", teacher_id).strip("_")[:24] or "teacher"
    return ASCII_WORK_ROOT / f"{safe}_{digest}"


def _run(
    cmd: list[str],
    cwd: Path,
    log_cb: Callable[[str], None],
    timeout: int = 21600,
    env: dict | None = None,
) -> list[str]:
    """串流 stdout/stderr 到 log，避免長時間訓練黑箱、也避免緩衝區塞滿。回傳全部輸出行。"""
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert proc.stdout is not None
    lines: list[str] = []
    try:
        for line in proc.stdout:
            s = line.rstrip()
            if not s:
                continue
            lines.append(s)
            if any(k in s for k in ("Epoch", "epoch", "loss", "Loss", "Error", "error", "Traceback", "saved", "Saving", "frame", "Face", "extract")):
                log_cb(s[-300:])
        rc = proc.wait(timeout=timeout)
    except Exception:
        proc.kill()
        raise
    if rc != 0:
        tail = "\n".join(lines[-40:])
        raise RuntimeError(f"本機 GPU 指令失敗 ({' '.join(cmd[:3])})：{tail[-1000:]}")
    return lines


def train_teacher_local(
    teacher_id: str,
    a_train_mp4: Path,
    local_ckpt_dst: Path,
    log_cb: Callable[[str], None],
    ft_dir: Path = DEFAULT_FT_DIR,
) -> Path:
    """使用本機 GPU（如 5060 Ti 16GB）執行 FeatherTalk 專人訓練。"""
    py = sys.executable
    # 權重仍寫回老師資料夾（可含中文）；實際 process/train 在 ASCII 目錄
    work = _ascii_work_for(teacher_id) / "train_A"
    ckpt_dir = local_ckpt_dst.parent
    train_dir = work
    train_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_cb(f"本機 GPU：ASCII 工作目錄 {train_dir}")

    train_mp4 = train_dir / "train.mp4"
    img_dir = train_dir / "full_body_img"
    n_imgs = len(list(img_dir.glob("*.jpg"))) if img_dir.exists() else 0
    need_process = (not (train_dir / "aud_hu.npy").exists()) or n_imgs < 100

    if need_process:
        for name in ("full_body_img", "landmarks", "aud.wav", "aud_hu.npy", "train.mp4"):
            p = train_dir / name
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            elif p.exists():
                p.unlink(missing_ok=True)
        train_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(a_train_mp4, train_mp4)
        # 確認 OpenCV 在 ASCII 路徑可開檔
        try:
            import cv2

            cap = cv2.VideoCapture(str(train_mp4))
            ok, _ = cap.read()
            nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            cap.release()
            log_cb(f"本機 GPU：OpenCV 開檔 ok={ok} frames~{nframes} path={train_mp4}")
            if not ok:
                raise RuntimeError("OpenCV 無法讀取 train.mp4（即使已放在 ASCII 路徑）")
        except ImportError:
            pass

        log_cb("本機 GPU：執行訓練素材前處理（抽影格、人臉關鍵點、語音特徵）...")
        lines = _run(
            [py, "data_utils/process.py", str(train_mp4), "--feather_hubert_checkpoint", str(ft_dir / "feather_hubert.pth")],
            cwd=ft_dir,
            log_cb=log_cb,
            timeout=3600,
        )
        n_imgs = len(list((train_dir / "full_body_img").glob("*.jpg"))) if (train_dir / "full_body_img").exists() else 0
        if n_imgs < 100:
            dump = train_dir / "process_last_log.txt"
            dump.write_text("\n".join(lines[-80:]), encoding="utf-8")
            raise RuntimeError(
                f"前處理後影格數異常（{n_imgs}），無法訓練。請更換來源影片重試。"
                f" process 尾端已寫入 {dump}"
            )
        log_cb(f"本機 GPU：前處理完成，共 {n_imgs} 影格。")
    else:
        log_cb(f"本機 GPU：沿用既有前處理結果（{n_imgs} 影格）。")

    def _ckpt_epoch(path: Path) -> int | None:
        try:
            import torch

            try:
                d = torch.load(str(path), map_location="cpu", weights_only=False)
            except TypeError:
                d = torch.load(str(path), map_location="cpu")
            if isinstance(d, dict) and "epoch" in d:
                return int(d["epoch"])
        except Exception:
            return None
        return None

    need_train = True
    resume_path = ""
    if local_ckpt_dst.exists():
        ep = _ckpt_epoch(local_ckpt_dst)
        # train.py 存的 epoch 為 0-based；完成 200 輪時最後寫入 epoch=199
        if ep is not None and ep >= FT_EPOCHS - 1:
            need_train = False
            log_cb(f"本機 GPU：既有權重已達標（checkpoint epoch={ep}，目標 {FT_EPOCHS} 輪），略過訓練。")
        elif ep is not None:
            need_train = True
            resume_path = str(local_ckpt_dst)
            log_cb(f"本機 GPU：從 checkpoint epoch={ep} 接續訓練至 {FT_EPOCHS} 輪...")
        else:
            # 無法讀 epoch：視為未完成，接續訓練
            need_train = True
            resume_path = str(local_ckpt_dst)
            log_cb("本機 GPU：既有 last.pth 無 epoch 資訊，嘗試 --resume 接續訓練...")

    if need_train:
        cmd = [
            py,
            "train.py",
            "--dataset_dir", str(train_dir),
            "--save_dir", str(ckpt_dir),
            "--model", "feathertalk",
            "--epochs", str(FT_EPOCHS),
            "--batchsize", str(FT_BATCH_SIZE),
            "--save_every", str(FT_SAVE_EVERY),
            "--mouth_weight", str(FT_MOUTH_WEIGHT),
            "--temporal_mouth_weight", str(FT_TEMPORAL_MOUTH_WEIGHT),
        ]
        if resume_path:
            cmd.extend(["--resume", resume_path])
        else:
            log_cb(f"本機 GPU：開始 FeatherTalk 訓練（{FT_EPOCHS} 輪，batch={FT_BATCH_SIZE}，mouth_w={FT_MOUTH_WEIGHT}）...")
        _run(cmd, cwd=ft_dir, log_cb=log_cb, timeout=28800)
        for p in ckpt_dir.glob("*.pth"):
            if p.name != "last.pth":
                p.unlink(missing_ok=True)
    if not local_ckpt_dst.exists():
        raise FileNotFoundError(f"本機訓練完成但找不到 {local_ckpt_dst}")
    log_cb(f"本機 GPU 訓練完成：{local_ckpt_dst}")
    return local_ckpt_dst


def infer_local(
    carrier_ext_mp4: Path,
    b_wav: Path,
    local_ckpt: Path,
    local_out_c_mp4: Path,
    log_cb: Callable[[str], None],
    ft_dir: Path = DEFAULT_FT_DIR,
    teacher_id: str | None = None,
) -> Path:
    """使用本機 GPU 執行 FeatherTalk 推論並輸出 1080p 25格成片 C。"""
    py = sys.executable
    jdir = local_out_c_mp4.parent
    # 推論中間檔也走 ASCII，避免 OpenCV 踩中文路徑（job_id 常含中文老師名）
    key = teacher_id or jdir.name
    job_ascii = hashlib.sha1(jdir.name.encode("utf-8")).hexdigest()[:16]
    infer_dir = _ascii_work_for(key) / "infer" / job_ascii
    if infer_dir.exists():
        shutil.rmtree(infer_dir, ignore_errors=True)
    infer_dir.mkdir(parents=True, exist_ok=True)
    log_cb(f"本機 GPU：推論 ASCII 目錄 {infer_dir}")

    a_mux = infer_dir / "A.mp4"
    log_cb("本機 GPU：準備推論畫布與語音特徵...")
    _run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(carrier_ext_mp4), "-i", str(b_wav),
            "-filter:v", f"fps={TARGET_FPS}", "-vsync", "cfr",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", "16000", "-ac", "1", "-shortest",
            str(a_mux),
        ],
        cwd=ft_dir,
        log_cb=log_cb,
        timeout=1800,
    )
    _run(
        [py, "data_utils/process.py", str(a_mux), "--feather_hubert_checkpoint", str(ft_dir / "feather_hubert.pth")],
        cwd=ft_dir,
        log_cb=log_cb,
        timeout=3600,
    )
    b_feat = jdir / "B_hu.npy"
    _run(
        [
            py, "data_utils/feather_hubert/feather_hubert.py",
            "--wav", str(b_wav),
            "--checkpoint", str(ft_dir / "feather_hubert.pth"),
            "--out", str(b_feat),
        ],
        cwd=ft_dir,
        log_cb=log_cb,
        timeout=1800,
    )

    raw_c = jdir / "C_raw.mp4"
    infer_py = Path(__file__).resolve().parent / "vendor" / "inference_mouth_only.py"
    log_cb("本機 GPU：執行 FeatherTalk 對嘴推論（只貼嘴巴，領夾與脖子維持原片）...")
    infer_env = os.environ.copy()
    infer_env["FEATHERTALK_DIR"] = str(ft_dir)
    _run(
        [
            py, str(infer_py),
            "--dataset", str(infer_dir),
            "--audio_feat", str(b_feat),
            "--audio_wav", str(b_wav),
            "--checkpoint", str(local_ckpt),
            "--model", "feathertalk",
            "--save_path", str(raw_c),
        ],
        cwd=ft_dir,
        log_cb=log_cb,
        timeout=7200,
        env=infer_env,
    )

    vf = (
        f"fps={TARGET_FPS},"
        f"scale={TARGET_WIDTH}:{TARGET_HEIGHT}:force_original_aspect_ratio=decrease,"
        f"pad={TARGET_WIDTH}:{TARGET_HEIGHT}:(ow-iw)/2:(oh-ih)/2"
    )
    log_cb("本機 GPU：封裝 1080p 25格成片 C...")
    _run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(raw_c), "-i", str(b_wav),
            "-vf", vf, "-vsync", "cfr",
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-colorspace", "bt709", "-color_primaries", "bt709",
            "-color_trc", "bt709", "-color_range", "tv",
            "-c:a", "aac", "-ar", str(OUTPUT_AUDIO_SR), "-ac", "1", "-b:a", "192k",
            "-shortest", "-movflags", "+faststart",
            str(local_out_c_mp4),
        ],
        cwd=ft_dir,
        log_cb=log_cb,
        timeout=1800,
    )
    shutil.rmtree(infer_dir, ignore_errors=True)
    raw_c.unlink(missing_ok=True)
    return local_out_c_mp4
