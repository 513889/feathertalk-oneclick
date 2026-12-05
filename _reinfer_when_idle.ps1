# 等 GPU 連續空閒後，只重跑一位老師的推論。不結束正在進行的訓練。
$ErrorActionPreference = "Stop"
$root = "D:\AI_Experiments\feathertalk_oneclick"
$py = "C:\pinokio\api\latentsync15-numeric-5060-test\env\Scripts\python.exe"
$teacher = "正墩老師"
$log = Join-Path $root "reinfer_when_idle.log"
function Test-GpuBusy {
    $raw = & nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits
    if (-not $raw) { return $true }
    $parts = "$raw".Split(",")
    $mem = [int]($parts[0].Trim())
    $util = [int]($parts[1].Trim())
    return ($mem -gt 2500 -or $util -gt 15)
}
"wait-start $(Get-Date -Format o)" | Out-File -FilePath $log -Encoding utf8
while ($true) {
    if (-not (Test-GpuBusy)) {
        Start-Sleep -Seconds 90
        if (-not (Test-GpuBusy)) { break }
    }
    Start-Sleep -Seconds 120
}
"reinfer-start $(Get-Date -Format o)" | Add-Content -Path $log -Encoding utf8
Set-Location $root
& $py reinfer_one.py $teacher *>> $log
"reinfer-exit $LASTEXITCODE $(Get-Date -Format o)" | Add-Content -Path $log -Encoding utf8
