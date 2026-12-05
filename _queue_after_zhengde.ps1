$ErrorActionPreference = "Continue"
$root = "D:\AI_Experiments\feathertalk_oneclick"
$py = "C:\pinokio\api\latentsync15-numeric-5060-test\env\Scripts\python.exe"
$log = Join-Path $root "queue_after_zhengde.log"
function Test-GpuBusy {
  $raw = & nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits
  if (-not $raw) { return $true }
  $parts = "$raw".Split(",")
  $mem = [int]($parts[0].Trim())
  $util = [int]($parts[1].Trim())
  return ($mem -gt 2500 -or $util -gt 15)
}
function Test-TrainBusy {
  $p = Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match "train\.py|run_teacher\.py|rebuild_zhengguang" }
  return [bool]$p
}
"queue-start $(Get-Date -Format o)" | Out-File -FilePath $log -Encoding utf8
# Phase A: wait current 正德 + 正光 rebuild waiter to finish
while ($true) {
  if (-not (Test-GpuBusy) -and -not (Test-TrainBusy)) {
    Start-Sleep -Seconds 60
    if (-not (Test-GpuBusy) -and -not (Test-TrainBusy)) { break }
  }
  Start-Sleep -Seconds 90
}
"phase-rebuild-zhengde-start $(Get-Date -Format o)" | Add-Content -Path $log -Encoding utf8
Set-Location $root
& $py -u run_teacher.py "正德老師" 180 60 --force-rebuild *>> $log
"phase-rebuild-zhengde-exit $LASTEXITCODE $(Get-Date -Format o)" | Add-Content -Path $log -Encoding utf8
"phase-train-zhengyi-start $(Get-Date -Format o)" | Add-Content -Path $log -Encoding utf8
& $py -u run_teacher.py "正益老師" 180 60 *>> $log
"phase-train-zhengyi-exit $LASTEXITCODE $(Get-Date -Format o)" | Add-Content -Path $log -Encoding utf8
"queue-done $(Get-Date -Format o)" | Add-Content -Path $log -Encoding utf8