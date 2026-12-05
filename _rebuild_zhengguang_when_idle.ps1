# 等 GPU 空閒後：正光強制重建新世代參數庫（舊版並存），再跑驗證推論。
$ErrorActionPreference = "Stop"
$root = "D:\AI_Experiments\feathertalk_oneclick"
$py = "C:\pinokio\api\latentsync15-numeric-5060-test\env\Scripts\python.exe"
$log = Join-Path $root "rebuild_zhengguang.log"
function Test-GpuBusy {
  $raw = & nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits
  if (-not $raw) { return $true }
  $parts = "$raw".Split(",")
  $mem = [int]($parts[0].Trim())
  $util = [int]($parts[1].Trim())
  return ($mem -gt 2500 -or $util -gt 15)
}
"wait-start $(Get-Date -Format o)" | Out-File -FilePath $log -Encoding utf8
while ($true) {
  if (-not (Test-GpuBusy)) {
    Start-Sleep -Seconds 90
    if (-not (Test-GpuBusy)) { break }
  }
  Start-Sleep -Seconds 120
}
"rebuild-start $(Get-Date -Format o)" | Add-Content -Path $log -Encoding utf8
Set-Location $root
& $py -u run_teacher.py "正光老師" 180 60 --force-rebuild *>> $log
"rebuild-exit $LASTEXITCODE $(Get-Date -Format o)" | Add-Content -Path $log -Encoding utf8
