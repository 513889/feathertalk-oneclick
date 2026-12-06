$ErrorActionPreference = 'Continue'
$root = 'D:\AI_Experiments\feathertalk_oneclick'
Set-Location $root
git fetch origin
git pull --ff-only origin main
git rev-parse --short HEAD
$py = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path $py)) { $py = 'C:\pinokio\api\latentsync15-numeric-5060-test\env\Scripts\python.exe' }
& $py -u _demo_erase_round7.py
Write-Output '=== METRICS ==='
if (Test-Path '_qc_erase_round7_5060\metrics.json') {
  Get-Content '_qc_erase_round7_5060\metrics.json' -Raw -Encoding UTF8
}
Write-Output '=== FILES ==='
Get-ChildItem '_qc_erase_round7_5060' | ForEach-Object { Write-Output ($_.Name + ' ' + $_.Length) }
Write-Output 'R7_REMOTE_DONE'
