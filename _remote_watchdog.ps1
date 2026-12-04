# 過夜 watchdog：批次掛掉且尚未全部完成時自動重啟
$ErrorActionPreference = "Continue"
Set-Location D:\AI_Experiments\feathertalk_oneclick
$log = "watchdog.log"
function W($m) { $s = "[$(Get-Date -Format 'HH:mm:ss')] $m"; Add-Content $log $s -Encoding utf8; Write-Host $s }

W "watchdog start"
while ($true) {
  Start-Sleep -Seconds 300
  $alive = $false
  Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $_.Name -match 'python' -and $_.CommandLine -match 'run_teacher' } | ForEach-Object { $alive = $true }
  if (-not $alive) {
    # fallback：任何 python 都算？寧可只認 run_teacher
    Get-Process python* -ErrorAction SilentlyContinue | ForEach-Object {
      try {
        $cmd = (Get-CimInstance Win32_Process -Filter ("ProcessId=" + $_.Id) -ErrorAction SilentlyContinue).CommandLine
        if ($cmd -and ($cmd -match 'run_teacher')) { $alive = $true }
      } catch {}
    }
  }

  $done = $false
  if (Test-Path run_batch_summary.json) {
    try {
      $j = Get-Content run_batch_summary.json -Raw -Encoding utf8 | ConvertFrom-Json
      if ($j.Count -ge 3 -and ($j | Where-Object { $_.status -eq 'DONE' }).Count -ge 1) {
        # 至少有一人完成且已寫滿三人紀錄（含 ERROR）可視為本輪結束；若全 ERROR 也重試一次
        $ok = ($j | Where-Object { $_.status -eq 'DONE' }).Count
        $err = ($j | Where-Object { $_.status -eq 'ERROR' }).Count
        if ($ok -ge 3) { $done = $true; W "all 3 DONE - watchdog exit"; break }
        if (($ok + $err) -ge 3 -and $ok -eq 0) {
          W "all 3 ERROR - will restart batch"
        } elseif (($ok + $err) -ge 3) {
          $done = $true; W "batch finished ok=$ok err=$err - watchdog exit"; break
        }
      }
    } catch {}
  }

  if ($done) { break }

  if (-not $alive) {
    W "run_teacher not alive - restarting"
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File D:\AI_Experiments\feathertalk_oneclick\_remote_restart_batch.ps1
  } else {
    W "ok alive"
  }
}
