# 5060：真 1080p A 重跑（未抹字）→ C；黑底+B字幕 → C+；C+↔B
$ErrorActionPreference = "Stop"
$env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")

$root = "D:\AI_Experiments\feathertalk_oneclick"
$job = Join-Path $root "jobs\gao_board_10m_rawA_1080"
$gaoDir = Join-Path $root "teachers\gao"
$ckpt = Join-Path $gaoDir "ckpt\last.pth"
$py = "C:\pinokio\api\latentsync15-numeric-5060-test\env\Scripts\python.exe"
$ft = "D:\AI_Experiments\FeatherTalk"
$log = Join-Path $job "run.log"
$err = Join-Path $job "run.err"
$stage = Join-Path $root "_stage_rawA_1080"

New-Item -ItemType Directory -Force -Path $job | Out-Null
New-Item -ItemType Directory -Force -Path $stage | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $gaoDir "ckpt") | Out-Null

Write-Output "=== GPU ==="
& nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader

foreach ($n in @(
  "pipeline.py","overlay_transplant.py","look_match.py","local_gpu_runner.py","media_utils.py","rules.py",
  "delivery_store.py","qc_report.py","pingpong_carrier.py","autodl_runner.py",
  "bookend_util.py","catalog_overlay.py","transcript_util.py","library_versions.py"
)) {
  $dst = Join-Path $root $n
  $copied = $false
  foreach ($c in @((Join-Path $stage $n), (Join-Path $PSScriptRoot $n))) {
    if (-not (Test-Path $c)) { continue }
    $srcFull = (Get-Item $c).FullName
    $dstFull = if (Test-Path $dst) { (Get-Item $dst).FullName } else { $dst }
    if ($srcFull -eq $dstFull) { Write-Output "CODE_SAME $n"; $copied = $true; break }
    Copy-Item -Force $c $dst
    Write-Output "CODE_OK $n from $srcFull"
    $copied = $true
    break
  }
  if (-not $copied -and (Test-Path $dst)) { Write-Output "CODE_KEEP $n" }
}

$a = Join-Path $job "A_same_ep_raw_200s.mp4"
$b = Join-Path $job "B_clip_10m.mp4"
foreach ($pair in @(
  @{ s = (Join-Path $stage "A_same_ep_raw_200s.mp4"); d = $a },
  @{ s = (Join-Path $stage "B_clip_10m.mp4"); d = $b }
)) {
  if ((-not (Test-Path $pair.d)) -or ((Get-Item $pair.d).Length -lt 5MB)) {
    if (Test-Path $pair.s) { Copy-Item -Force $pair.s $pair.d; Write-Output ("STAGE_OK " + (Split-Path $pair.d -Leaf)) }
  }
}
if (-not (Test-Path $a)) { throw "NO_A $a" }
if (-not (Test-Path $b)) { throw "NO_B $b" }
Write-Output ("A=" + (Get-Item $a).Length)
Write-Output ("B=" + (Get-Item $b).Length)

if (-not (Test-Path $ckpt)) {
  $hit = Get-ChildItem (Join-Path $gaoDir "versions") -Recurse -Filter "last.pth" -ErrorAction SilentlyContinue |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
  if ($hit) { Copy-Item -Force $hit.FullName $ckpt; Write-Output ("CKPT_FROM " + $hit.FullName) }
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
  a_carrier_path = $a; a_carrier_raw_path = $a; a_carrier_clean_path = $a
  local_ckpt_path = $ckpt
  sync_gate = @{ passed = $true; note = "rawA true 1080p same-ep; no erase" }
  created_at = (Get-Date -Format "yyyy-MM-dd HH:mm:ss")
}
$utf8 = New-Object System.Text.UTF8Encoding $false
[System.IO.File]::WriteAllText((Join-Path $gaoDir "profile.json"), ($profile | ConvertTo-Json -Depth 5), $utf8)

$runner = Join-Path $job "_run_infer.py"
$pyCode = @"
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
os.environ["FT_MATCH_LOOK_TO_B"] = "1"
os.environ["PYTHONUTF8"] = "1"
from pipeline import run_lipsync_job

def log(m):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)

res = run_lipsync_job(
    teacher_id="gao",
    b_input_path=Path(r"$b"),
    job_id="gao_board_10m_rawA_1080",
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
}, ensure_ascii=False))
"@
[System.IO.File]::WriteAllText($runner, $pyCode, $utf8)

Write-Output "START_INFER"
& $py $runner *>&1 | Tee-Object -FilePath $log
Write-Output ("EXIT=" + $LASTEXITCODE)
if (Test-Path $err) { Write-Output "--- err ---"; Get-Content $err -Tail 40 }
