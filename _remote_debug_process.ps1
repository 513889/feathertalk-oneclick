$ErrorActionPreference = "Continue"
Set-Location D:\AI_Experiments\feathertalk_oneclick
Write-Host "===LOG_TAIL==="
Get-Content run_batch.log -Tail 50 -Encoding UTF8
Write-Host "===SUMMARY==="
if (Test-Path run_batch_summary.json) { Get-Content run_batch_summary.json -Encoding UTF8 }
Write-Host "===PROCS==="
Get-Process python* -ErrorAction SilentlyContinue | Format-Table Id,CPU -AutoSize
Write-Host "===TRAIN_DIRS==="
foreach ($t in @("正墩老師","正光老師","正德老師")) {
  $td = "teachers\$t\local_work\train_A"
  Write-Host "-- $t --"
  if (Test-Path $td) {
    Get-ChildItem $td -Force | Format-Table Name,Length,LastWriteTime -AutoSize
    $img = Join-Path $td "full_body_img"
    if (Test-Path $img) { Write-Host ("jpg_count=" + (Get-ChildItem $img -Filter *.jpg).Count) }
  } else { Write-Host "missing" }
}
Write-Host "===PROCESS_PY_HEAD==="
Get-Content D:\AI_Experiments\FeatherTalk\data_utils\process.py -TotalCount 80 -Encoding UTF8
Write-Host "===FFPROBE_A==="
$a = "teachers\正光老師\A_train.mp4"
if (Test-Path $a) { ffprobe -v error -show_entries format=duration -show_entries stream=width,height,codec_type -of default=nw=1 $a }
