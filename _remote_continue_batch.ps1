$ErrorActionPreference = "Continue"
Get-Process python* -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep 2
Set-Location D:\AI_Experiments\feathertalk_oneclick
Remove-Item Env:PYTHONUTF8 -ErrorAction SilentlyContinue
try {
  if (Get-Item "Env:\pnpm_home" -ErrorAction SilentlyContinue) {
    Remove-Item "Env:\pnpm_home" -ErrorAction SilentlyContinue
  }
} catch {}
git fetch origin main
git reset --hard origin/main
$head = (git rev-parse --short HEAD).Trim()
Write-Host "HEAD=$head"
# 續跑：保留 _ft_work、ckpt、A_train/A_carrier；只清 resync 殘檔
foreach ($t in @("正墩老師", "正光老師", "正德老師")) {
  $td = Join-Path "teachers" $t
  if (Test-Path $td) {
    Get-ChildItem $td -Filter "*_resync*" -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
  }
}
$py = "C:\pinokio\api\latentsync15-numeric-5060-test\env\Scripts\python.exe"
$marker = "======= CONTINUE $(Get-Date -Format o) HEAD=$head ======="
Add-Content -Path run_batch.log -Value $marker -Encoding utf8
Set-Content -Path run_batch_stdout.log -Value $marker -Encoding utf8
Set-Content -Path run_batch_stderr.log -Value $marker -Encoding utf8
# 正墩會走 resume；正光/正德完整跑
$inner = "cd /d D:\AI_Experiments\feathertalk_oneclick && set PYTHONIOENCODING=utf-8 && chcp 65001 >nul && `"$py`" -u run_teacher.py 正墩老師,正光老師,正德老師 180 60 1>>run_batch_stdout.log 2>>run_batch_stderr.log"
cmd.exe /c "start `"FT_BATCH`" /min cmd.exe /c `"$inner`""
Start-Sleep 10
Write-Host "===PROCS==="
Get-Process python* -ErrorAction SilentlyContinue | Format-Table Id, CPU, WorkingSet -AutoSize
Write-Host "===LOG==="
Get-Content run_batch.log -Tail 25 -Encoding UTF8
