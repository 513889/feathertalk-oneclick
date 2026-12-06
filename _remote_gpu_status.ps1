$ErrorActionPreference = 'Continue'
Write-Output '=== nvidia-smi ==='
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader
Write-Output '=== python procs ==='
Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
  Select-Object ProcessId, @{n='Cmd';e={$_.CommandLine.Substring(0,[Math]::Min(180,$_.CommandLine.Length))}} |
  Format-Table -AutoSize -Wrap | Out-String -Width 220
Write-Output '=== overnight / train / infer hints ==='
Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |
  Where-Object { $_.Name -match 'python|powershell' -and $_.CommandLine -match 'overnight|train|infer|feathertalk|正益|正德|正光|正墩' } |
  ForEach-Object { Write-Output ($_.ProcessId.ToString() + ' ' + $_.CommandLine.Substring(0,[Math]::Min(220,$_.CommandLine.Length))) }
Write-Output '=== teachers dirs ==='
Get-ChildItem 'D:\AI_Experiments\feathertalk_oneclick\teachers' -Directory -ErrorAction SilentlyContinue | ForEach-Object { $_.Name }
Write-Output '=== recent delivery ==='
Get-ChildItem 'D:\AI_Experiments\feathertalk_oneclick\delivery' -Directory -ErrorAction SilentlyContinue |
  Sort-Object LastWriteTime -Descending | Select-Object -First 8 |
  ForEach-Object { Write-Output ($_.LastWriteTime.ToString('s') + ' ' + $_.Name) }
Write-Output 'STATUS_DONE'
