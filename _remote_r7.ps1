$ErrorActionPreference = 'Continue'
$root = 'D:\AI_Experiments\feathertalk_oneclick'
$py = 'C:\pinokio\api\latentsync15-numeric-5060-test\env\Scripts\python.exe'
Set-Location $root
git fetch origin
git pull --ff-only origin main
git rev-parse --short HEAD
$env:FT_INPAINT_BACKEND = 'lama'
$env:PYTHONPATH = (Join-Path $root '_deps_lama')
$out = Join-Path $root '_qc_erase_round7b'
$qc = Join-Path $root '_qc_frames'
New-Item -ItemType Directory -Force -Path $out | Out-Null
New-Item -ItemType Directory -Force -Path $qc | Out-Null
$src = Join-Path $root '_qc_erase_round2\src_3s.mp4'
Write-Output ('SRC=' + $src + ' exists=' + (Test-Path $src))
Write-Output '=== round7b slant neighbor restore + darker robe ==='
& $py -u _demo_erase_round7.py --src $src --out $out --sec 3.0
# rename stills with 7b prefix for http server
Get-ChildItem $out -Filter 'r7_*.jpg' | ForEach-Object {
  $dest = Join-Path $qc ($_.Name -replace '^r7_','r7b_')
  Copy-Item $_.FullName $dest -Force
  Copy-Item $_.FullName (Join-Path $qc $_.Name) -Force
}
if (Test-Path (Join-Path $out 'metrics.json')) {
  Write-Output '=== METRICS ==='
  Get-Content (Join-Path $out 'metrics.json') -Raw -Encoding UTF8
}
Get-ChildItem $out | ForEach-Object { Write-Output ($_.Name + ' ' + $_.Length) }
Write-Output 'R7B_DONE'
