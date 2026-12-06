$ErrorActionPreference = 'Continue'
$root = 'D:\AI_Experiments\feathertalk_oneclick'
$py = 'C:\pinokio\api\latentsync15-numeric-5060-test\env\Scripts\python.exe'
Set-Location $root
git fetch origin
git pull --ff-only origin main
git rev-parse --short HEAD
$env:FT_INPAINT_BACKEND = 'lama'
$env:PYTHONPATH = (Join-Path $root '_deps_lama')
$out = Join-Path $root '_qc_erase_round7'
$qc = Join-Path $root '_qc_frames'
New-Item -ItemType Directory -Force -Path $out | Out-Null
New-Item -ItemType Directory -Force -Path $qc | Out-Null
$src = Join-Path $root '_qc_erase_round2\src_3s.mp4'
Write-Output ('SRC=' + $src + ' exists=' + (Test-Path $src))
Write-Output '=== round7 slanted restore + robe upper match ==='
& $py -u _demo_erase_round7.py --src $src --out $out --sec 3.0
Copy-Item (Join-Path $out 'r7_*.jpg') $qc -Force -ErrorAction SilentlyContinue
Copy-Item (Join-Path $out '0*.png') $qc -Force -ErrorAction SilentlyContinue
if (Test-Path (Join-Path $out 'README.txt')) {
  Get-Content (Join-Path $out 'README.txt') -Raw -Encoding UTF8
}
if (Test-Path (Join-Path $out 'metrics.json')) {
  Write-Output '=== METRICS ==='
  Get-Content (Join-Path $out 'metrics.json') -Raw -Encoding UTF8
}
Get-ChildItem $out | ForEach-Object { Write-Output ($_.Name + ' ' + $_.Length) }
Write-Output 'R7_DONE'
