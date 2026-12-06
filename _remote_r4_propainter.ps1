$ErrorActionPreference = 'Continue'
$root = 'D:\AI_Experiments\feathertalk_oneclick'
$pp = 'D:\AI_Experiments\ProPainter'
$py = 'C:\pinokio\api\latentsync15-numeric-5060-test\env\Scripts\python.exe'
Set-Location $root
git pull --ff-only origin main | Out-Null

$env:FT_PROPAINTER_ROOT = $pp
$env:FT_PROPAINTER_PYTHON = $py
$env:FT_INPAINT_BACKEND = 'propainter'
$env:PYTHONPATH = ((Join-Path $root '_deps_lama') + ';' + $pp)

$out = Join-Path $root '_qc_erase_round4c'
$qc = Join-Path $root '_qc_frames'
New-Item -ItemType Directory -Force -Path $out | Out-Null
$src = Join-Path $root '_qc_erase_round2\src_3s.mp4'
if (-not (Test-Path $src)) { throw "missing src $src" }

Write-Output '=== round4 ProPainter ==='
& $py -u _demo_erase_round4_propainter.py --src $src --out $out
Copy-Item (Join-Path $out 'r4_*.jpg') $qc -Force
Get-Content (Join-Path $out 'README.txt') -Raw -Encoding UTF8
Get-ChildItem $out -Filter 'r4_*.jpg' | ForEach-Object { Write-Output ($_.Name + ' ' + $_.Length) }
Write-Output ('cleaned=' + (Get-Item (Join-Path $out 'cleaned_3s.mp4')).Length)
Write-Output 'R4_DONE'
