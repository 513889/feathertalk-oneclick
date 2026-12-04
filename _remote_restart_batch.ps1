$ErrorActionPreference = "Continue"
Get-Process python* -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep 2
Set-Location D:\AI_Experiments\feathertalk_oneclick
Remove-Item Env:PYTHONUTF8 -ErrorAction SilentlyContinue
$env:PYTHONIOENCODING = "utf-8"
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
if (Test-Path run_batch_summary.json) {
  $stamp = Get-Date -Format "yyyyMMdd_HHmmss"
  Move-Item run_batch_summary.json "run_batch_summary_killed_$stamp.json" -Force -ErrorAction SilentlyContinue
}
$py = "C:\pinokio\api\latentsync15-numeric-5060-test\env\Scripts\python.exe"
$marker = "======= RESTART $(Get-Date -Format o) HEAD=$head ======="
Set-Content -Path run_batch.log -Value $marker -Encoding utf8
$arg = "-u run_teacher.py 正墩老師,正光老師,正德老師 180 60"
$p = Start-Process -FilePath $py -ArgumentList $arg -WorkingDirectory "D:\AI_Experiments\feathertalk_oneclick" -RedirectStandardOutput "D:\AI_Experiments\feathertalk_oneclick\run_batch_stdout.log" -RedirectStandardError "D:\AI_Experiments\feathertalk_oneclick\run_batch_stderr.log" -PassThru -WindowStyle Hidden
Start-Sleep 8
Write-Host "STARTED_PID=$($p.Id) HAS_EXITED=$($p.HasExited)"
Write-Host "===PROCS==="
Get-Process python* -ErrorAction SilentlyContinue | Format-Table Id, CPU, WorkingSet -AutoSize
Write-Host "===STDOUT==="
if (Test-Path run_batch_stdout.log) { Get-Content run_batch_stdout.log -Tail 25 -Encoding UTF8 }
Write-Host "===STDERR==="
if (Test-Path run_batch_stderr.log) { Get-Content run_batch_stderr.log -Tail 25 -Encoding UTF8 }
