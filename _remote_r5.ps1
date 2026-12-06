$ErrorActionPreference = 'Continue'
$root = 'D:\AI_Experiments\feathertalk_oneclick'
$py = 'C:\pinokio\api\latentsync15-numeric-5060-test\env\Scripts\python.exe'
Set-Location $root
git pull --ff-only origin main | Out-Null

$env:FT_INPAINT_BACKEND = 'lama'
$env:PYTHONPATH = (Join-Path $root '_deps_lama')

$out = Join-Path $root '_qc_erase_round5b'
$qc = Join-Path $root '_qc_frames'
New-Item -ItemType Directory -Force -Path $out | Out-Null
$src = Join-Path $root '_qc_erase_round2\src_3s.mp4'
if (-not (Test-Path $src)) { throw "missing src $src" }

Write-Output '=== round5 LaMa force-redraw L/R + clean robe ==='
& $py -u _demo_erase_round5.py --src $src --out $out
Copy-Item (Join-Path $out 'r5_*.jpg') $qc -Force
Get-Content (Join-Path $out 'README.txt') -Raw -Encoding UTF8
Get-ChildItem $out -Filter 'r5_*.jpg' | ForEach-Object { Write-Output ($_.Name + ' ' + $_.Length) }
Write-Output ('cleaned=' + (Get-Item (Join-Path $out 'cleaned_3s.mp4')).Length)
Write-Output 'R5_DONE'
