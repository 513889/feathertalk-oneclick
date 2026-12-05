$ErrorActionPreference = "Continue"
Set-Location D:\AI_Experiments\feathertalk_oneclick
Write-Host "GPU=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"
$epochs = Select-String -Path run_batch.log -Pattern "Epoch \d+/200" -ErrorAction SilentlyContinue
if ($epochs) {
  $last = $epochs | Select-Object -Last 1
  Write-Host ("LAST_EPOCH_LINE=" + $last.Line.Substring(0, [Math]::Min(140, $last.Line.Length)))
  Write-Host ("EPOCH_LOG_LINES=" + $epochs.Count)
}
Write-Host "===TAIL==="
Get-Content run_batch.log -Tail 6 -Encoding UTF8
$ckpt = "teachers\正墩老師\ckpt\last.pth"
if (Test-Path $ckpt) { Write-Host ("CKPT=" + (Get-Item $ckpt).Length) } else { Write-Host "CKPT=missing" }
if (Test-Path run_batch_summary.json) {
  Write-Host "===SUMMARY==="
  Get-Content run_batch_summary.json -Encoding UTF8
}
Get-Process python* -ErrorAction SilentlyContinue | Format-Table Id, CPU -AutoSize
