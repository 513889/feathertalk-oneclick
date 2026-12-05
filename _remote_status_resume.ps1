$ErrorActionPreference = "Continue"
Set-Location D:\AI_Experiments\feathertalk_oneclick
Write-Host "HOST=$(hostname)"
Write-Host "HEAD=$((git rev-parse --short HEAD).Trim())"
Write-Host "GPU=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"
Write-Host "===PROCS==="
Get-Process python* -ErrorAction SilentlyContinue | Format-Table Id, CPU, WorkingSet -AutoSize
Write-Host "===LOG_TAIL==="
Get-Content run_batch.log -Tail 30 -Encoding UTF8
Write-Host "===SUMMARY==="
if (Test-Path run_batch_summary.json) {
  Get-Content run_batch_summary.json -Encoding UTF8
} else {
  Write-Host "no_summary"
}
Write-Host "===CKPT==="
Get-ChildItem teachers -Recurse -Filter last.pth -ErrorAction SilentlyContinue | ForEach-Object {
  Write-Host ("{0} size={1} mtime={2}" -f $_.FullName, $_.Length, $_.LastWriteTime)
}
Write-Host "===FT_WORK==="
if (Test-Path _ft_work) {
  Get-ChildItem _ft_work -Directory | ForEach-Object {
    $img = Join-Path $_.FullName "train_A\full_body_img"
    $n = 0
    if (Test-Path $img) { $n = @(Get-ChildItem $img -Filter *.jpg).Count }
    $aud = Test-Path (Join-Path $_.FullName "train_A\aud_hu.npy")
    Write-Host ("{0} jpg={1} aud_hu={2}" -f $_.Name, $n, $aud)
  }
} else {
  Write-Host "no_ft_work"
}
Write-Host "===EPOCH==="
$epochs = Select-String -Path run_batch.log -Pattern "Epoch \d+/200" -ErrorAction SilentlyContinue
if ($epochs) {
  $last = $epochs | Select-Object -Last 1
  Write-Host $last.Line.Substring(0, [Math]::Min(160, $last.Line.Length))
}
Write-Host "===TRAIN_PY==="
Select-String -Path D:\AI_Experiments\FeatherTalk\train.py -Pattern "resume|add_argument|checkpoint" |
  Select-Object -First 30 |
  ForEach-Object { Write-Host $_.Line.Trim() }
