# 把「只貼嘴巴」推論蓋到本機 FeatherTalk，讓已經在跑的批次
# （它呼叫的是 FeatherTalk\inference.py）下一輪推論就吃到修正。
# 不結束訓練行程。
$ErrorActionPreference = "Stop"
$src = "D:\AI_Experiments\feathertalk_oneclick"
$ft = "D:\AI_Experiments\FeatherTalk"
if (-not (Test-Path "$ft\inference.py")) { throw "missing $ft\inference.py" }
if (-not (Test-Path "$ft\inference.py.bak_fullpaste")) {
    Copy-Item "$ft\inference.py" "$ft\inference.py.bak_fullpaste"
}
Copy-Item "$src\vendor\inference_mouth_only.py" "$ft\inference.py" -Force
Copy-Item "$src\mouth_paste.py" "$ft\mouth_paste.py" -Force
Select-String -Path "$ft\inference.py" -Pattern "mouth-only composite" | Select-Object -First 1
Write-Output "APPLIED mouth-only paste"
