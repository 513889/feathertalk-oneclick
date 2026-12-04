$ErrorActionPreference = "Continue"
Set-Location D:\AI_Experiments\feathertalk_oneclick
Write-Host "GPU=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"
Write-Host "===PROCS==="
Get-Process python* -ErrorAction SilentlyContinue | Format-Table Id,CPU,WorkingSet -AutoSize
Write-Host "===LOG==="
Get-Content run_batch.log -Tail 35 -Encoding UTF8
Write-Host "===FT_WORK==="
if (Test-Path _ft_work) {
  Get-ChildItem _ft_work -Recurse -Filter *.jpg -ErrorAction SilentlyContinue | Measure-Object | ForEach-Object { Write-Host ("jpg_total=" + $_.Count) }
  Get-ChildItem _ft_work -Directory -ErrorAction SilentlyContinue | ForEach-Object {
    $img = Join-Path $_.FullName "train_A\full_body_img"
    if (Test-Path $img) {
      $n = @(Get-ChildItem $img -Filter *.jpg).Count
      Write-Host ($_.Name + " jpg=" + $n)
    }
  }
}
Write-Host "===SUMMARY==="
if (Test-Path run_batch_summary.json) { Get-Content run_batch_summary.json -Encoding UTF8 }
