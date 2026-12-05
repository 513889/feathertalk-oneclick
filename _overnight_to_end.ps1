$ErrorActionPreference = "Continue"
$root = "D:\AI_Experiments\feathertalk_oneclick"
$py = "C:\pinokio\api\latentsync15-numeric-5060-test\env\Scripts\python.exe"
$log = Join-Path $root "overnight_to_end.log"
$done = Join-Path $root "overnight_DONE.txt"
function Log([string]$m) {
  $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $m
  Add-Content -Path $log -Value $line -Encoding utf8
  Write-Output $line
}
function GpuBusy {
  try {
    $raw = & nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits
    $parts = "$raw".Split(",")
    $mem = [int]($parts[0].Trim()); $util = [int]($parts[1].Trim())
    return ($mem -gt 2500 -or $util -gt 15)
  } catch { return $true }
}
function WorkBusy {
  $hits = Get-CimInstance Win32_Process | Where-Object {
    $_.CommandLine -and (
      $_.CommandLine -match "train\.py" -or
      $_.CommandLine -match "run_teacher\.py"
    ) -and ($_.CommandLine -notmatch "overnight_to_end")
  }
  return [bool]$hits
}
"overnight-start $(Get-Date -Format o)" | Out-File -FilePath $log -Encoding utf8
Log "wait for current 正德 batch / train to finish..."
while ($true) {
  if (-not (GpuBusy) -and -not (WorkBusy)) {
    Start-Sleep -Seconds 90
    if (-not (GpuBusy) -and -not (WorkBusy)) { break }
  }
  Start-Sleep -Seconds 60
}
Log "GPU idle. Phase1 正光 --force-rebuild"
Set-Location $root
& $py -u run_teacher.py "正光老師" 180 60 --force-rebuild *>> $log
Log "phase1 exit=$LASTEXITCODE"
Log "Phase2 正德 --force-rebuild"
& $py -u run_teacher.py "正德老師" 180 60 --force-rebuild *>> $log
Log "phase2 exit=$LASTEXITCODE"
Log "Phase3 正益 full"
& $py -u run_teacher.py "正益老師" 180 60 *>> $log
Log "phase3 exit=$LASTEXITCODE"
$msg = "OVERNIGHT DONE $(Get-Date -Format o) HEAD=$(git -C $root rev-parse --short HEAD)"
$msg | Out-File -FilePath $done -Encoding utf8
Log $msg