$ErrorActionPreference = "Continue"
Set-Location D:\AI_Experiments\feathertalk_oneclick
$out = "D:\AI_Experiments\feathertalk_oneclick\_dbg_out.txt"
Remove-Item $out -ErrorAction SilentlyContinue
function W([string]$s) { Add-Content -Path $out -Value $s -Encoding utf8 }

W "===PROCS==="
Get-Process python* -ErrorAction SilentlyContinue | ForEach-Object { W ("pid=" + $_.Id + " cpu=" + $_.CPU) }

W "===SUMMARY==="
if (Test-Path run_batch_summary.json) {
  Get-Content run_batch_summary.json -Encoding utf8 | ForEach-Object { W $_ }
} else {
  W "no_summary"
}

W "===LOG_LAST==="
Get-Content run_batch.log -Tail 40 -Encoding utf8 | ForEach-Object { W $_ }

W "===DIRS==="
Get-ChildItem teachers -Directory -ErrorAction SilentlyContinue | ForEach-Object {
  W ("teacher=" + $_.Name)
  $td = Join-Path $_.FullName "local_work\train_A"
  if (Test-Path $td) {
    Get-ChildItem $td -Force | ForEach-Object { W ("  " + $_.Name + " len=" + $_.Length) }
    $img = Join-Path $td "full_body_img"
    if (Test-Path $img) {
      $n = @(Get-ChildItem $img -Filter *.jpg -ErrorAction SilentlyContinue).Count
      W ("  jpg_count=" + $n)
    } else {
      W "  no_full_body_img"
    }
  } else {
    W "  no_train_A"
  }
  $a = Join-Path $_.FullName "A_train.mp4"
  if (Test-Path $a) {
    W ("  A_train_bytes=" + (Get-Item $a).Length)
  }
}

W "===PROCESS_PY==="
Get-Content D:\AI_Experiments\FeatherTalk\data_utils\process.py -TotalCount 120 -Encoding utf8 | ForEach-Object { W $_ }

W "===MANUAL_PROCESS_TEST==="
$py = "C:\pinokio\api\latentsync15-numeric-5060-test\env\Scripts\python.exe"
$asciiWork = "D:\AI_Experiments\feathertalk_oneclick\_ascii_work\train_A"
New-Item -ItemType Directory -Force -Path $asciiWork | Out-Null
$src = Get-ChildItem "teachers\*\A_train.mp4" -ErrorAction SilentlyContinue | Select-Object -First 1
if ($src) {
  W ("src=" + $src.FullName)
  Copy-Item $src.FullName (Join-Path $asciiWork "train.mp4") -Force
  Set-Location D:\AI_Experiments\FeatherTalk
  & $py data_utils\process.py (Join-Path $asciiWork "train.mp4") --feather_hubert_checkpoint D:\AI_Experiments\FeatherTalk\feather_hubert.pth *> D:\AI_Experiments\feathertalk_oneclick\_process_manual.log
  W ("manual_exit=" + $LASTEXITCODE)
  $img2 = Join-Path $asciiWork "full_body_img"
  if (Test-Path $img2) {
    W ("ascii_jpg=" + @(Get-ChildItem $img2 -Filter *.jpg).Count)
  } else {
    W "ascii_no_img_dir"
  }
  Get-Content D:\AI_Experiments\feathertalk_oneclick\_process_manual.log -Tail 40 -Encoding utf8 | ForEach-Object { W $_ }
} else {
  W "no A_train found"
}

Write-Host "WROTE_DBG"
Get-Content $out -Encoding utf8 | Select-Object -Last 80
