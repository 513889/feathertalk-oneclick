# -*- coding: utf-8 -*-
"""AutoDL 遠端 GPU 調度器：自動開機 → 上傳 → FeatherTalk 訓練/推論 → 拉回 → 自動關機。"""
from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.request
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

RELAY_DIR = Path(os.environ["AUTODL_RELAY_DIR"]) if os.environ.get("AUTODL_RELAY_DIR") else None


def _require_autodl() -> Path:
    if RELAY_DIR is None or not RELAY_DIR.exists():
        raise RuntimeError(
            "未設定 AutoDL：請設定環境變數 AUTODL_RELAY_DIR（內含 autodl_auth.json、last_instance.json、sshcfg），"
            "並設定 FT_BACKEND=autodl 才會使用雲端顯卡。預設為本機 GPU。"
        )
    return RELAY_DIR

AUTH_JSON = RELAY_DIR / "autodl_auth.json" if RELAY_DIR else None
INST_JSON = RELAY_DIR / "last_instance.json" if RELAY_DIR else None
SSH_CFG = RELAY_DIR / "sshcfg" if RELAY_DIR else None
SSH_BASE = ["ssh", "-F", str(SSH_CFG), "adl"] if SSH_CFG else ["ssh", "adl"]
SCP_BASE = ["scp", "-F", str(SSH_CFG)] if SSH_CFG else ["scp"]

REMOTE_FT = "/root/autodl-tmp/FeatherTalk"
REMOTE_PY = "/root/envs/latentsync/bin/python"
REMOTE_PIPE = "/root/autodl-tmp/feathertalk_oneclick"


def _post_api(path: str, payload: dict) -> dict:
    auth = json.loads(AUTH_JSON.read_text(encoding="utf-8"))
    req = urllib.request.Request(
        "https://www.autodl.com" + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": auth["token"],
            "Content-Type": "application/json;charset=UTF-8",
            "User-Agent": "Mozilla/5.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def _get_uuid() -> str:
    return json.loads(INST_JSON.read_text(encoding="utf-8"))["uuid"]


def _sh(cmd: list[str], timeout: int = 1800) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def power_on_and_wait(log_cb: Callable[[str], None], max_attempts: int = 30) -> None:
    _require_autodl()
    uuid = _get_uuid()
    # 先測試是否已經開機
    r = _sh(SSH_BASE + ["echo READY"], timeout=20)
    if r.returncode == 0 and "READY" in (r.stdout or ""):
        log_cb("AutoDL GPU 已在線，直接使用。")
        return

    log_cb("正在啟動 AutoDL GPU 實例...")
    for i in range(max_attempts):
        try:
            res = _post_api("/api/v1/instance/power_on", {"instance_uuid": uuid, "payload": "gpu"})
            code = res.get("code")
            if code in ("Success", "SUCCESS", None):
                log_cb("AutoDL 開機指令已送出，等待 SSH 就緒...")
                break
            log_cb(f"AutoDL 開機重試 ({i+1}/{max_attempts})：{res.get('msg') or code}")
        except Exception as e:
            log_cb(f"AutoDL 開機請求異常 ({i+1}/{max_attempts})：{e}")
        time.sleep(60)
    else:
        raise RuntimeError("AutoDL GPU 開機超時，請確認餘額或該區算力庫存。")

    for _ in range(40):
        time.sleep(15)
        r = _sh(SSH_BASE + ["echo READY && nvidia-smi --query-gpu=name --format=csv,noheader"], timeout=30)
        if r.returncode == 0 and "READY" in (r.stdout or ""):
            log_cb(f"AutoDL SSH 就緒：{r.stdout.strip().splitlines()[-1]}")
            return
    raise RuntimeError("AutoDL 開機後 SSH 連線超時。")


def power_off_safe(log_cb: Callable[[str], None]) -> None:
    try:
        uuid = _get_uuid()
        res = _post_api("/api/v1/instance/power_off", {"instance_uuid": uuid})
        log_cb(f"AutoDL 已送出關機指令：{res.get('code')}")
    except Exception as e:
        log_cb(f"AutoDL 關機回應（可能已關機）：{e}")


def train_teacher_on_autodl(
    teacher_id: str,
    a_train_mp4: Path,
    local_ckpt_dst: Path,
    log_cb: Callable[[str], None],
    auto_poweroff: bool = True,
) -> Path:
    """在 AutoDL 上執行 FeatherTalk 單人訓練，完成後拉回 last.pth 並自動關機。"""
    _require_autodl()
    power_on_and_wait(log_cb)
    try:
        r_dir = f"{REMOTE_PIPE}/teachers/{teacher_id}"
        log_cb(f"上傳訓練素材 A_train.mp4 至 AutoDL ({r_dir})...")
        _sh(SSH_BASE + [f"mkdir -p {r_dir}/train_A {r_dir}/ckpt"], timeout=60)
        r = _sh(SCP_BASE + [str(a_train_mp4), f"adl:{r_dir}/train_A/train.mp4"], timeout=1800)
        if r.returncode != 0:
            raise RuntimeError(f"上傳 A_train.mp4 失敗：{r.stderr}")

        script = f"""cat <<'EOF' > {r_dir}/run_train.sh
#!/usr/bin/env bash
set -euo pipefail
export PATH="/root/envs/latentsync/bin:$PATH"
cd {REMOTE_FT}
if [ ! -f {r_dir}/ckpt/last.pth ]; then
  if [ ! -f {r_dir}/train_A/aud_hu.npy ]; then
    rm -rf {r_dir}/train_A/full_body_img {r_dir}/train_A/landmarks
    {REMOTE_PY} data_utils/process.py {r_dir}/train_A/train.mp4 --feather_hubert_checkpoint {REMOTE_FT}/feather_hubert.pth
  fi
  {REMOTE_PY} train.py \\
    --dataset_dir {r_dir}/train_A \\
    --save_dir {r_dir}/ckpt \\
    --model feathertalk \\
    --epochs {FT_EPOCHS} \\
    --batchsize {FT_BATCH_SIZE} \\
    --save_every {FT_SAVE_EVERY} \\
    --mouth_weight {FT_MOUTH_WEIGHT} \\
    --temporal_mouth_weight {FT_TEMPORAL_MOUTH_WEIGHT}
  find {r_dir}/ckpt -name '*.pth' ! -name 'last.pth' -delete || true
fi
test -f {r_dir}/ckpt/last.pth
date -Iseconds > {r_dir}/TRAIN_DONE.txt
EOF
chmod +x {r_dir}/run_train.sh
rm -f {r_dir}/TRAIN_DONE.txt
nohup bash {r_dir}/run_train.sh > {r_dir}/train.log 2>&1 &
echo LAUNCHED
"""
        log_cb(f"背景啟動遠端 FeatherTalk 訓練（{FT_EPOCHS} 輪，mouth_w={FT_MOUTH_WEIGHT}，永不超時）...")
        r = _sh(SSH_BASE + [script], timeout=120)
        if r.returncode != 0 or "LAUNCHED" not in (r.stdout or ""):
            raise RuntimeError(f"啟動遠端訓練失敗：{r.stderr[-500:]}")

        # 輪詢遠端進度直到完成（不依賴長連線，斷線自動重連）
        while True:
            time.sleep(60)
            st = _sh(
                SSH_BASE
                + [
                    f"test -f {r_dir}/TRAIN_DONE.txt && echo DONE; "
                    f"pgrep -f '[r]un_train.sh' >/dev/null && echo RUNNING || echo STOPPED; "
                    f"tr '\\r' '\\n' < {r_dir}/train.log 2>/dev/null | grep -o 'Epoch [0-9]*/{FT_EPOCHS}' | tail -n 1"
                ],
                timeout=60,
            )
            out = (st.stdout or "").strip()
            if "DONE" in out:
                log_cb("遠端訓練完成！")
                break
            if "STOPPED" in out and "DONE" not in out:
                err_tail = _sh(SSH_BASE + [f"tail -n 15 {r_dir}/train.log 2>/dev/null"], timeout=60).stdout
                raise RuntimeError(f"遠端訓練異常中止：{err_tail}")
            ep = [line for line in out.splitlines() if "Epoch" in line]
            if ep:
                log_cb(f"遠端訓練進度：{ep[-1]}")

        local_ckpt_dst.parent.mkdir(parents=True, exist_ok=True)
        log_cb("訓練完成，拉回模型權重 last.pth...")
        r = _sh(SCP_BASE + [f"adl:{r_dir}/ckpt/last.pth", str(local_ckpt_dst)], timeout=600)
        if r.returncode != 0:
            raise RuntimeError(f"拉回 last.pth 失敗：{r.stderr}")
        return local_ckpt_dst
    finally:
        if auto_poweroff:
            power_off_safe(log_cb)


def infer_on_autodl(
    teacher_id: str,
    job_id: str,
    carrier_ext_mp4: Path,
    b_wav: Path,
    local_ckpt: Path | None,
    remote_ckpt_fallback: str | None,
    local_out_c_mp4: Path,
    log_cb: Callable[[str], None],
    auto_poweroff: bool = True,
) -> Path:
    """在 AutoDL 上執行 FeatherTalk 推論，輸出 1080p 25fps 成片 C 並拉回本機，結束自動關機。"""
    _require_autodl()
    power_on_and_wait(log_cb)
    try:
        r_job = f"{REMOTE_PIPE}/jobs/{job_id}"
        r_ckpt = f"{REMOTE_PIPE}/teachers/{teacher_id}/ckpt/last.pth"
        _sh(SSH_BASE + [f"mkdir -p {r_job}/infer_A {REMOTE_PIPE}/teachers/{teacher_id}/ckpt"], timeout=60)

        # 確保遠端有模型權重
        chk = _sh(SSH_BASE + [f"test -f {r_ckpt} && echo HAS"], timeout=30)
        if "HAS" not in (chk.stdout or ""):
            if local_ckpt and local_ckpt.exists():
                log_cb("上傳老師模型權重 last.pth 至 AutoDL...")
                r = _sh(SCP_BASE + [str(local_ckpt), f"adl:{r_ckpt}"], timeout=600)
                if r.returncode != 0:
                    raise RuntimeError(f"上傳模型權重失敗：{r.stderr}")
            elif remote_ckpt_fallback:
                r_ckpt = remote_ckpt_fallback
            else:
                raise FileNotFoundError(f"找不到老師 {teacher_id} 的訓練模型 last.pth")

        log_cb("上傳推論載體（已往回格延伸）與 B 音訊至 AutoDL...")
        app_dir = Path(__file__).resolve().parent
        uploads = (
            (carrier_ext_mp4, f"{r_job}/carrier.mp4"),
            (b_wav, f"{r_job}/B.wav"),
            (app_dir / "mouth_paste.py", f"{r_job}/mouth_paste.py"),
            (app_dir / "vendor" / "inference_mouth_only.py", f"{r_job}/inference_mouth_only.py"),
        )
        for src, dst in uploads:
            r = _sh(SCP_BASE + [str(src), f"adl:{dst}"], timeout=1800)
            if r.returncode != 0:
                raise RuntimeError(f"上傳 {src.name} 失敗：{r.stderr}")

        vf = (
            f"fps={TARGET_FPS},"
            f"scale={TARGET_WIDTH}:{TARGET_HEIGHT}:force_original_aspect_ratio=decrease,"
            f"pad={TARGET_WIDTH}:{TARGET_HEIGHT}:(ow-iw)/2:(oh-ih)/2"
        )
        script = f"""set -euo pipefail
export PATH="/root/envs/latentsync/bin:$PATH"
cd {REMOTE_FT}
ffmpeg -y -loglevel error -i {r_job}/carrier.mp4 -i {r_job}/B.wav \\
  -filter:v fps={TARGET_FPS} -vsync cfr -c:v libx264 -pix_fmt yuv420p \\
  -c:a aac -ar 16000 -ac 1 -shortest {r_job}/infer_A/A.mp4
{REMOTE_PY} data_utils/process.py {r_job}/infer_A/A.mp4 --feather_hubert_checkpoint {REMOTE_FT}/feather_hubert.pth
{REMOTE_PY} data_utils/feather_hubert/feather_hubert.py \\
  --wav {r_job}/B.wav \\
  --checkpoint {REMOTE_FT}/feather_hubert.pth \\
  --out {r_job}/B_hu.npy
export FEATHERTALK_DIR={REMOTE_FT}
{REMOTE_PY} {r_job}/inference_mouth_only.py \\
  --dataset {r_job}/infer_A \\
  --audio_feat {r_job}/B_hu.npy \\
  --audio_wav {r_job}/B.wav \\
  --checkpoint {r_ckpt} \\
  --model feathertalk \\
  --save_path {r_job}/C_raw.mp4
ffmpeg -y -loglevel error -i {r_job}/C_raw.mp4 -i {r_job}/B.wav \\
  -vf "{vf}" -vsync cfr -map 0:v:0 -map 1:a:0 \\
  -c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p \\
  -c:a aac -ar {OUTPUT_AUDIO_SR} -ac 1 -b:a 192k -shortest {r_job}/C_1080p25.mp4
rm -rf {r_job}/infer_A {r_job}/C_raw.mp4
test -f {r_job}/C_1080p25.mp4
"""
        log_cb("正在 AutoDL 執行 FeatherTalk 對嘴推論與 1080p 25格封裝...")
        r = _sh(SSH_BASE + [script], timeout=7200)
        if r.returncode != 0:
            raise RuntimeError(f"遠端推論失敗：{r.stderr[-800:]}")

        local_out_c_mp4.parent.mkdir(parents=True, exist_ok=True)
        log_cb("推論完成，拉回成片 C（1080p 25格）...")
        r = _sh(SCP_BASE + [f"adl:{r_job}/C_1080p25.mp4", str(local_out_c_mp4)], timeout=1800)
        if r.returncode != 0:
            raise RuntimeError(f"拉回成片 C 失敗：{r.stderr}")
        return local_out_c_mp4
    finally:
        if auto_poweroff:
            power_off_safe(log_cb)

