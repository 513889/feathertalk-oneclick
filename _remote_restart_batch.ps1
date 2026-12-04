$ErrorActionPreference = "Continue"
Get-Process python* -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep 2
Set-Location D:\AI_Experiments\feathertalk_oneclick
Remove-Item Env:PYTHONUTF8 -ErrorAction SilentlyContinue
# Pinokio 環境常有 PNPM_HOME/pnpm_home 大小寫重複，會讓 Start-Process 爆掉
try {
  $envDrive = Get-Item "Env:\pnpm_home" -ErrorAction SilentlyContinue
  if ($envDrive) { Remove-Item "Env:\pnpm_home" -ErrorAction SilentlyContinue }
} catch {}
git fetch origin main
git reset --hard origin/main
$head = (git rev-parse --short HEAD).Trim()
Write-Host "HEAD=$head"
foreach ($t in @("正墩老師", "正光老師", "正德老師")) {
  $td = Join-Path "teachers" $t
  if (Test-Path $td) {
    Remove-Item -Recurse -Force (Join-Path $td "local_work") -ErrorAction SilentlyContinue
    Remove-Item -Recurse -Force (Join-Path $td "ckpt") -ErrorAction SilentlyContinue
    Get-ChildItem $td -Filter "*_resync*" -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
  }
}
# 清掉 ASCII 工作目錄殘渣，強制重新 process
if (Test-Path "_ft_work") {
  Remove-Item -Recurse -Force "_ft_work" -ErrorAction SilentlyContinue
}
if (Test-Path run_batch_summary.json) {
  $stamp = Get-Date -Format "yyyyMMdd_HHmmss"
  Move-Item run_batch_summary.json "run_batch_summary_killed_$stamp.json" -Force -ErrorAction SilentlyContinue
}
$py = "C:\pinokio\api\latentsync15-numeric-5060-test\env\Scripts\python.exe"
$marker = "======= RESTART $(Get-Date -Format o) HEAD=$head ======="
Set-Content -Path run_batch.log -Value $marker -Encoding utf8
Set-Content -Path run_batch_stdout.log -Value $marker -Encoding utf8
Set-Content -Path run_batch_stderr.log -Value $marker -Encoding utf8
# 確認 local_gpu_runner 已無非法字元
Select-String -Path local_gpu_runner.py -Pattern "frames" | ForEach-Object { Write-Host $_.Line.Trim() }
# 用 cmd start 避開 Start-Process 環境變數重複鍵問題；強制 UTF-8 IO 避免 cp950 炸日誌
$inner = "cd /d D:\AI_Experiments\feathertalk_oneclick && set PYTHONIOENCODING=utf-8 && chcp 65001 >nul && `"$py`" -u run_teacher.py 正墩老師,正光老師,正德老師 180 60 1>>run_batch_stdout.log 2>>run_batch_stderr.log"
cmd.exe /c "start `"FT_BATCH`" /min cmd.exe /c `"$inner`""
Start-Sleep 10
Write-Host "===PROCS==="
Get-Process python* -ErrorAction SilentlyContinue | Format-Table Id, CPU, WorkingSet -AutoSize
Write-Host "===BATCH_LOG==="
if (Test-Path run_batch.log) { Get-Content run_batch.log -Tail 20 -Encoding UTF8 }
Write-Host "===STDERR==="
if (Test-Path run_batch_stderr.log) { Get-Content run_batch_stderr.log -Tail 20 -Encoding UTF8 }
