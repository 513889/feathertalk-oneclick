# 在 5060 本機執行（不依賴 johnson:8765 pull）：未抹字 A 對嘴 → C；黑底+B字幕 → C+；C+↔B
$ErrorActionPreference = "Stop"
$env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")

$root = "D:\AI_Experiments\feathertalk_oneclick"
$job = Join-Path $root "jobs\gao_board_10m_rawA_mosaic"
$gaoDir = Join-Path $root "teachers\gao"
$ckpt = Join-Path $gaoDir "ckpt\last.pth"
$py = "C:\pinokio\api\latentsync15-numeric-5060-test\env\Scripts\python.exe"
$ft = "D:\AI_Experiments\FeatherTalk"
$log = Join-Path $job "run.log"
$err = Join-Path $job "run.err"
$stage = Join-Path $root "_stage_rawA_mosaic"

New-Item -ItemType Directory -Force -Path $job | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $gaoDir "ckpt") | Out-Null

Write-Output "=== GPU ==="
& nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader

# Prefer staged uploads copied next to this script / under _stage_rawA_mosaic
function Copy-IfPresent([string]$src, [string]$dst) {
  if (Test-Path $src) {
    New-Item -ItemType Directory -Force -Path (Split-Path $dst) | Out-Null
    Copy-Item -Force $src $dst
    Write-Output ("STAGE_OK " + (Split-Path $dst -Leaf) + " from " + $src)
    return $true
  }
  return $false
}

# Sync code from stage into root if present
foreach ($n in @(
  "pipeline.py","overlay_transplant.py","local_gpu_runner.py","media_utils.py","rules.py",
  "delivery_store.py","qc_report.py","pingpong_carrier.py","autodl_runner.py",
  "bookend_util.py","catalog_overlay.py","transcript_util.py","library_versions.py"
)) {
  $cand = @(
    (Join-Path $stage $n),
    (Join-Path $PSScriptRoot $n),
    (Join-Path $root $n)
  ) | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
  if ($cand -and $cand -ne (Join-Path $root $n)) {
    Copy-Item -Force $cand (Join-Path $root $n)
    Write-Output "CODE_OK $n"
  } elseif (Test-Path (Join-Path $root $n)) {
    Write-Output "CODE_KEEP $n"
  } else {
    Write-Output "CODE_MISS $n"
  }
}

$a = Join-Path $job "A_same_ep_raw_200s.mp4"
$b = Join-Path $job "B_clip_10m.mp4"
if (-not (Test-Path $a) -or (Get-Item $a).Length -lt 5MB) {
  $ok = $false
  foreach ($src in @(
    (Join-Path $stage "A_same_ep_raw_200s.mp4"),
    (Join-Path $PSScriptRoot "A_same_ep_raw_200s.mp4"),
    (Join-Path $root "A_same_ep_raw_200s.mp4")
  )) { if (Copy-IfPresent $src $a) { $ok = $true; break } }
  if (-not $ok) { throw "NO_A $a" }
}
if (-not (Test-Path $b) -or (Get-Item $b).Length -lt 5MB) {
  $ok = $false
  foreach ($src in @(
    (Join-Path $stage "B_clip_10m.mp4"),
    (Join-Path $PSScriptRoot "B_clip_10m.mp4"),
    (Join-Path $root "B_clip_10m.mp4")
  )) { if (Copy-IfPresent $src $b) { $ok = $true; break } }
  if (-not $ok) { throw "NO_B $b" }
}
Write-Output ("A=" + (Get-Item $a).Length)
Write-Output ("B=" + (Get-Item $b).Length)

if (-not (Test-Path $ckpt)) {
  $hit = Get-ChildItem (Join-Path $gaoDir "versions") -Recurse -Filter "last.pth" -ErrorAction SilentlyContinue |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
  if ($hit) {
    Copy-Item -Force $hit.FullName $ckpt
    Write-Output ("CKPT_FROM_VERSION " + $hit.FullName)
  }
}
if (-not (Test-Path $ckpt)) { throw "NO_CKPT $ckpt" }
if (-not (Test-Path $py)) { throw "NO_PY $py" }
if (-not (Test-Path (Join-Path $ft "inference.py"))) {
  $alt = Get-ChildItem "D:\AI_Experiments" -Directory -ErrorAction SilentlyContinue |
    Where-Object { Test-Path (Join-Path $_.FullName "inference.py") } |
    Select-Object -First 1
  if ($alt) { $ft = $alt.FullName }
}
if (-not (Test-Path (Join-Path $ft "inference.py"))) { throw "NO_FEATHERTALK $ft" }
Write-Output ("CKPT=" + (Get-Item $ckpt).Length)
Write-Output "FT=$ft"

$profile = [ordered]@{
  id = "gao"; name = "正國老師"; status = "READY"; source_type = "v4_validated"
  a_train_path = (Join-Path $gaoDir "A_train.mp4")
  a_carrier_path = $a
  a_carrier_raw_path = $a
  a_carrier_clean_path = $a
  local_ckpt_path = $ckpt
  remote_ckpt_path = $null
  sync_gate = @{ passed = $true; note = "rawA mosaic 10m; no erase; staged upload" }
  created_at = (Get-Date -Format "yyyy-MM-dd HH:mm:ss")
}
$utf8 = New-Object System.Text.UTF8Encoding $false
[System.IO.File]::WriteAllText((Join-Path $gaoDir "profile.json"), ($profile | ConvertTo-Json -Depth 5), $utf8)

$runner = Join-Path $job "_run_infer.py"
$code = @"
# -*- coding: utf-8 -*-
import os, sys, time, json
from pathlib import Path
root = Path(r"$root")
sys.path.insert(0, str(root))
os.environ["FEATHERTALK_DIR"] = r"$ft"
os.environ["FT_ASCII_WORK"] = r"D:\AI_Experiments\feathertalk_oneclick\_ft_work"
os.environ["FT_BACKEND"] = "local"
os.environ["FT_TRANSPLANT_REGIONS"] = "bottom"
os.environ["FT_TRANSPLANT_BLACK_PLATE"] = "1"
os.environ["PYTHONUTF8"] = "1"
from pipeline import run_lipsync_job

def log(m):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)

res = run_lipsync_job(
    teacher_id="gao",
    b_input_path=Path(r"$b"),
    job_id="gao_board_10m_rawA_mosaic",
    log_cb=log,
    b_ref_video_path=Path(r"$b"),
    carrier_mp4=Path(r"$a"),
    mode="trial",
    carrier_source="upload",
    clean_overlays=False,
    transplant_b_overlays=True,
)
print("RESULT", json.dumps({
    "C": res.get("output_video"),
    "C_plus": res.get("output_video_plus"),
    "C_plus_vs_B": res.get("side_video"),
}, ensure_ascii=False), flush=True)
log("DONE")
"@
[System.IO.File]::WriteAllText($runner, $code, $utf8)

$env:FEATHERTALK_DIR = $ft
$env:FT_ASCII_WORK = "D:\AI_Experiments\feathertalk_oneclick\_ft_work"
$env:FT_BACKEND = "local"
$env:FT_TRANSPLANT_BLACK_PLATE = "1"
$env:FT_TRANSPLANT_REGIONS = "bottom"
$env:PYTHONPATH = $root
$env:PYTHONUTF8 = "1"
$env:TORCH_HOME = "D:\ml\cache\torch"

Write-Output "=== START INFER ==="
& $py -u $runner 2> $err | Tee-Object -FilePath $log
Write-Output ("EXIT=" + $LASTEXITCODE)
Get-ChildItem $job -Filter "C*.mp4" | Select-Object Name, Length, LastWriteTime | Format-Table | Out-String | Write-Output
Write-Output "REMOTE_RUN_DONE"
