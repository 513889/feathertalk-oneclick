$ErrorActionPreference = "Continue"
Set-Location D:\AI_Experiments\feathertalk_oneclick
Write-Host "HOST=$(hostname)"
Write-Host "HEAD=$((git rev-parse --short HEAD).Trim())"
Write-Host "GPU=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"
Write-Host "===PROCS==="
Get-Process python* -ErrorAction SilentlyContinue | Format-Table Id, CPU, WorkingSet -AutoSize
Write-Host "===SUMMARY==="
if (Test-Path run_batch_summary.json) { Get-Content run_batch_summary.json -Encoding UTF8 } else { Write-Host "no_summary" }
Write-Host "===LOG_TAIL==="
Get-Content run_batch.log -Tail 30 -Encoding UTF8
Write-Host "===CKPT==="
Get-ChildItem teachers -Recurse -Filter last.pth -ErrorAction SilentlyContinue | ForEach-Object {
  Write-Host ("{0} size={1} mtime={2}" -f $_.FullName, $_.Length, $_.LastWriteTime)
}
Write-Host "===OUTPUTS==="
Get-ChildItem jobs, teachers -Recurse -ErrorAction SilentlyContinue |
  Where-Object { $_.Name -in @("C_1080p25.mp4", "C_vs_B_side.mp4", "report.txt") } |
  ForEach-Object { Write-Host ("{0} size={1} mtime={2}" -f $_.FullName, $_.Length, $_.LastWriteTime) }
Write-Host "===PROFILES==="
Get-ChildItem teachers -Directory -ErrorAction SilentlyContinue | ForEach-Object {
  $p = Join-Path $_.FullName "profile.json"
  if (Test-Path $p) {
    try {
      $j = Get-Content $p -Raw -Encoding UTF8 | ConvertFrom-Json
      Write-Host ("{0} status={1}" -f $_.Name, $j.status)
    } catch { Write-Host ("{0} profile_unreadable" -f $_.Name) }
  }
}
