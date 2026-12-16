$ErrorActionPreference = 'Continue'
$root = 'D:\AI_Experiments\feathertalk_oneclick'
$ft = 'D:\AI_Experiments\FeatherTalk'
$py = 'C:\pinokio\api\latentsync15-numeric-5060-test\env\Scripts\python.exe'
$dep = Join-Path $root '_deps_lama'
$job = Join-Path $root 'jobs\gao_board_10m_neon'
$gaoDir = Join-Path $root 'teachers\gao'
$ckpt = Join-Path $gaoDir 'ckpt\last.pth'
$bPath = Join-Path $job 'B_clip_10m.mp4'
$aClean = Join-Path $job 'A_clean_200s_neon.mp4'
$log = Join-Path $job 'infer_transplant.log'
$err = Join-Path $job 'infer_transplant.err'
$runner = Join-Path $job '_run_infer_transplant.py'
$bat = Join-Path $job '_launch_infer_transplant.bat'
$task = 'FT_InferTransplant_GaoBoard'
$lock = Join-Path $job 'infer_transplant.lock'

if (-not (Test-Path $aClean) -or (Get-Item $aClean).Length -lt 5000000) { throw "NO_A_CLEAN" }
if (-not (Test-Path $bPath)) { throw "NO_B" }
if (-not (Test-Path $ckpt)) { throw "NO_CKPT" }

$alive = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
  Where-Object { $_.CommandLine -and $_.CommandLine -like '*_run_infer_transplant*' })
if ($alive.Count -gt 0) {
  Write-Output ('ALREADY_RUNNING ' + (($alive | ForEach-Object { $_.ProcessId }) -join ','))
  Get-Content $log -Tail 15 -ErrorAction SilentlyContinue
  Write-Output 'SKIP_START'
  exit 0
}

# refresh profile to point at neon clean carrier
$profilePath = Join-Path $gaoDir 'profile.json'
$profileObj = [ordered]@{
  id = 'gao'
  name = '正國老師'
  status = 'READY'
  source_type = 'v4_validated'
  a_train_path = (Join-Path $gaoDir 'A_train.mp4')
  a_carrier_path = $aClean
  a_carrier_clean_path = $aClean
  local_ckpt_path = $ckpt
  remote_ckpt_path = $null
  sync_gate = @{ passed = $true; note = 'board 10m Neon sealed clean; no retrain' }
  created_at = (Get-Date -Format 'yyyy-MM-dd HH:mm:ss')
}
$utf8NoBom = New-Object System.Text.UTF8Encoding $false
[System.IO.File]::WriteAllText($profilePath, ($profileObj | ConvertTo-Json -Depth 5), $utf8NoBom)

$pyCode = @'
# -*- coding: utf-8 -*-
import os, sys, time, json
from pathlib import Path
os.environ["PYTHONUTF8"] = "1"
os.environ["PYTHONIOENCODING"] = "utf-8"
root = Path(r"D:\AI_Experiments\feathertalk_oneclick")
dep = root / "_deps_lama"
sys.path.insert(0, str(dep))
sys.path.insert(0, str(root))
os.environ["FEATHERTALK_DIR"] = r"D:\AI_Experiments\FeatherTalk"
os.environ["FT_ASCII_WORK"] = r"D:\AI_Experiments\feathertalk_oneclick\_ft_work"
os.environ["FT_BACKEND"] = "local"
lock = Path(r"D:\AI_Experiments\feathertalk_oneclick\jobs\gao_board_10m_neon\infer_transplant.lock")
try:
    fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_RDWR)
    os.write(fd, ("pid=%d\n" % os.getpid()).encode("ascii"))
except FileExistsError:
    print("ALREADY_LOCKED_EXIT", flush=True)
    sys.exit(0)

from pipeline import run_lipsync_job

def log(m):
    s = "[%s] %s" % (time.strftime("%H:%M:%S"), m)
    try:
        print(s, flush=True)
    except Exception:
        print(s.encode("ascii", "replace").decode("ascii"), flush=True)

try:
    log("START infer+transplant board 10m")
    res = run_lipsync_job(
        teacher_id="gao",
        b_input_path=Path(r"D:\AI_Experiments\feathertalk_oneclick\jobs\gao_board_10m_neon\B_clip_10m.mp4"),
        job_id="gao_board_10m_neon",
        log_cb=log,
        b_ref_video_path=Path(r"D:\AI_Experiments\feathertalk_oneclick\jobs\gao_board_10m_neon\B_clip_10m.mp4"),
        carrier_mp4=Path(r"D:\AI_Experiments\feathertalk_oneclick\jobs\gao_board_10m_neon\A_clean_200s_neon.mp4"),
        mode="trial",
        carrier_source="upload",
        clean_overlays=False,
        transplant_b_overlays=True,
    )
    keys = ("output_video", "side_video", "side_video_a", "report_txt", "metrics")
    print("RESULT", json.dumps({k: str(res.get(k)) for k in keys}, ensure_ascii=False)[:4000], flush=True)
    log("INFER_TRANSPLANT_DONE")
finally:
    try: os.close(fd)
    except Exception: pass
    try: lock.unlink()
    except Exception: pass
'@
[System.IO.File]::WriteAllText($runner, $pyCode, $utf8NoBom)
if (Test-Path $log) { Remove-Item $log -Force }
if (Test-Path $err) { Remove-Item $err -Force }
if (Test-Path $lock) { Remove-Item $lock -Force }

$batBody = @"
@echo off
set TORCH_HOME=D:\ml\cache\torch
set PYTHONPATH=$dep;$root
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set FEATHERTALK_DIR=$ft
set FT_ASCII_WORK=D:\AI_Experiments\feathertalk_oneclick\_ft_work
set FT_BACKEND=local
cd /d "$root"
"$py" -u "$runner" >> "$log" 2>> "$err"
"@
[System.IO.File]::WriteAllText($bat, $batBody, $utf8NoBom)

# detached launch (no schtasks delete noise under ErrorAction Stop)
Start-Process -FilePath 'cmd.exe' -ArgumentList "/c `"$bat`"" -WorkingDirectory $job -WindowStyle Hidden
Write-Output 'START_PROCESS_OK'

Start-Sleep 30
Write-Output '---LOG---'
Get-Content $log -Tail 30 -ErrorAction SilentlyContinue
Write-Output '---ERR---'
Get-Content $err -Tail 30 -ErrorAction SilentlyContinue
Write-Output '---GPU---'
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
Write-Output '---PROCS---'
Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
  Where-Object { $_.CommandLine -like '*_run_infer_transplant*' } |
  ForEach-Object { Write-Output ("P=" + $_.ProcessId) }
Write-Output ("A_CLEAN=" + (Get-Item $aClean).Length)
Write-Output 'INFER_STARTED'
