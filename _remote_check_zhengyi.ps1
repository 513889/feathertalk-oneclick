$ErrorActionPreference = 'Continue'
$root = 'D:\AI_Experiments\feathertalk_oneclick'
Set-Location $root
Write-Output '=== state ==='
if (Test-Path overnight_state.json) { Get-Content overnight_state.json -Raw -Encoding UTF8 } else { 'no state' }
Write-Output '=== DONE/FAIL ==='
if (Test-Path overnight_DONE.txt) { Get-Content overnight_DONE.txt -Raw -Encoding UTF8 }
if (Test-Path overnight_QC_FAIL.txt) { Get-Content overnight_QC_FAIL.txt -Raw -Encoding UTF8 }
Write-Output '=== 正益 ckpt ==='
Get-ChildItem 'teachers\正益老師' -Recurse -Filter 'last.pth' -ErrorAction SilentlyContinue |
  ForEach-Object { Write-Output ($_.FullName + ' ' + $_.Length + ' ' + $_.LastWriteTime) }
Write-Output '=== log tail ==='
if (Test-Path overnight_log.txt) { Get-Content overnight_log.txt -Tail 30 -Encoding UTF8 }
Write-Output 'CHECK_DONE'
