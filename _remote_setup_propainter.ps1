$ErrorActionPreference = 'Continue'
$pp = 'D:\AI_Experiments\ProPainter'
$py = 'C:\pinokio\api\latentsync15-numeric-5060-test\env\Scripts\python.exe'
New-Item -ItemType Directory -Force -Path 'D:\AI_Experiments' | Out-Null

if (-not (Test-Path (Join-Path $pp 'inference_propainter.py'))) {
  Write-Output '=== clone ProPainter ==='
  if (Test-Path $pp) { Remove-Item $pp -Recurse -Force }
  git clone --depth 1 https://github.com/sczhou/ProPainter.git $pp
} else {
  Write-Output '=== ProPainter already present ==='
}

Write-Output '=== pip deps (lightweight) ==='
& $py -m pip install -q av addict einops future scipy matplotlib scikit-image imageio-ffmpeg pyyaml requests timm yapf imageio 2>&1 | Select-Object -Last 20

Write-Output '=== torch check ==='
& $py -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, torch.__version__)"

Write-Output '=== preload weights ==='
$w = Join-Path $pp 'weights'
New-Item -ItemType Directory -Force -Path $w | Out-Null
$base = 'https://github.com/sczhou/ProPainter/releases/download/v0.1.0'
foreach ($f in @('ProPainter.pth','raft-things.pth','recurrent_flow_completion.pth')) {
  $dst = Join-Path $w $f
  if (-not (Test-Path $dst) -or (Get-Item $dst).Length -lt 1000000) {
    Write-Output ("download " + $f)
    curl.exe -L --retry 3 -o $dst "$base/$f"
  } else {
    Write-Output ("have " + $f + ' ' + (Get-Item $dst).Length)
  }
}
Get-ChildItem $w | ForEach-Object { Write-Output ($_.Name + ' ' + $_.Length) }
Write-Output 'SETUP_OK'
