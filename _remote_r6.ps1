$ErrorActionPreference = 'Continue'
$root = 'D:\AI_Experiments\feathertalk_oneclick'
$py = 'C:\pinokio\api\latentsync15-numeric-5060-test\env\Scripts\python.exe'
Set-Location $root
git pull --ff-only origin main | Out-Null
$env:FT_INPAINT_BACKEND = 'lama'
$env:PYTHONPATH = (Join-Path $root '_deps_lama')
$out = Join-Path $root '_qc_erase_round6c'
$qc = Join-Path $root '_qc_frames'
New-Item -ItemType Directory -Force -Path $out | Out-Null
$src = Join-Path $root '_qc_erase_round2\src_3s.mp4'
Write-Output '=== round6 sharp redraw L/R + robe lighting ==='
& $py -u _demo_erase_round6.py --src $src --out $out
Copy-Item (Join-Path $out 'r6_*.jpg') $qc -Force
Get-Content (Join-Path $out 'README.txt') -Raw -Encoding UTF8
Get-ChildItem $out -Filter 'r6_*.jpg' | ForEach-Object { Write-Output ($_.Name + ' ' + $_.Length) }
Write-Output ('cleaned=' + (Get-Item (Join-Path $out 'cleaned_3s.mp4')).Length)
Write-Output 'R6_DONE'
