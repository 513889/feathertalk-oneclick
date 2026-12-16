# 用既有 rawA mosaic 的 C／B_ref 套用 look_match → 重做 C+／並排（不必重跑 GPU 推論）
$ErrorActionPreference = 'Continue'
$env:Path = [System.Environment]::GetEnvironmentVariable('Path','Machine') + ';' + [System.Environment]::GetEnvironmentVariable('Path','User')
$root = 'D:\AI_Experiments\feathertalk_oneclick'
$job = Join-Path $root 'jobs\gao_board_10m_rawA_mosaic'
$py = 'C:\pinokio\api\latentsync15-numeric-5060-test\env\Scripts\python.exe'
$log = Join-Path $job 'lookmatch_remake.log'
$err = Join-Path $job 'lookmatch_remake.err'
$env:PYTHONPATH = $root
$env:PYTHONUTF8 = '1'
$env:FT_MATCH_LOOK_TO_B = '1'
$env:FT_TRANSPLANT_BLACK_PLATE = '1'
$env:FT_TRANSPLANT_REGIONS = 'bottom'

$c = Join-Path $job 'C_1080p25.mp4'
$b = Join-Path $job 'B_ref_1080p25.mp4'
if (-not (Test-Path $c)) { throw "NO_C $c" }
if (-not (Test-Path $b)) { throw "NO_B $b" }

$runner = Join-Path $job '_lookmatch_remake.py'
@'
# -*- coding: utf-8 -*-
import os, sys, json, time, shutil
from pathlib import Path
root = Path(r"D:\AI_Experiments\feathertalk_oneclick")
sys.path.insert(0, str(root))
os.environ["FT_MATCH_LOOK_TO_B"] = "1"
os.environ["FT_TRANSPLANT_BLACK_PLATE"] = "1"
os.environ["FT_TRANSPLANT_REGIONS"] = "bottom"
from look_match import match_look_to_ref
from overlay_transplant import transplant_b_overlays_onto_c
from pipeline import _make_side_by_side

def log(m):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)

job = Path(r"D:\AI_Experiments\feathertalk_oneclick\jobs\gao_board_10m_rawA_mosaic")
c = job / "C_1080p25.mp4"
b = job / "B_ref_1080p25.mp4"
pre = job / "C_1080p25_prelook.mp4"
matched = job / "C_1080p25_lookmatched.mp4"
cplus = job / "C_1080p25_b_overlays.mp4"
side = job / "C_plus_vs_B_side.mp4"

if not pre.exists():
    shutil.copy2(c, pre)
    log("backup prelook")
match_look_to_ref(pre, b, matched, log_cb=log, force=True)
shutil.copy2(matched, c)
log("C overwritten with lookmatched")
transplant_b_overlays_onto_c(
    c, b, cplus,
    regions="bottom",
    match_brightness=False,
    black_plate=True,
    log_cb=log,
)
_make_side_by_side(cplus, b, side, log, "C+↔B side...")
print("RESULT", json.dumps({
    "C": str(c),
    "C_plus": str(cplus),
    "C_plus_vs_B": str(side),
    "prelook": str(pre),
}, ensure_ascii=False), flush=True)
log("LOOKMATCH_REMAKE_DONE")
'@ | Set-Content -Path $runner -Encoding UTF8

Write-Output "=== LOOKMATCH REMAKE START ==="
& $py -u $runner 2> $err | Tee-Object -FilePath $log
Write-Output ("EXIT=" + $LASTEXITCODE)
Get-ChildItem $job -Filter 'C*.mp4' | Select-Object Name,Length,LastWriteTime | Format-Table | Out-String | Write-Output
Write-Output 'REMOTE_LOOKMATCH_DONE'
