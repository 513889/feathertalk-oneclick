$ErrorActionPreference = 'Stop'
# 正國首長 10 分：Neon 封板去字（非 fast_plate）＋推論＋B 字幕移植
$pull = 'http://100.83.249.7:8765'
$root = 'D:\AI_Experiments\feathertalk_oneclick'
$ft = 'D:\AI_Experiments\FeatherTalk'
$py = 'C:\pinokio\api\latentsync15-numeric-5060-test\env\Scripts\python.exe'
$job = Join-Path $root 'jobs\gao_board_10m_neon'
$gaoDir = Join-Path $root 'teachers\gao'
$ckpt = Join-Path $gaoDir 'ckpt\last.pth'
$syncDir = Join-Path $root '_sync_board'
New-Item -ItemType Directory -Force -Path $job, $syncDir | Out-Null
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$OutputEncoding = [Console]::OutputEncoding

Write-Output '=== GPU ==='
& nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader
if (-not (Test-Path $ckpt)) { throw "NO_CKPT $ckpt" }
Write-Output ("CKPT=" + (Get-Item $ckpt).Length)

Write-Output '=== sync Neon board zip ==='
$zip = Join-Path $env:TEMP 'ft_sync_board.zip'
Invoke-WebRequest "$pull/sync_board.zip" -OutFile $zip -UseBasicParsing
Expand-Archive -Path $zip -DestinationPath $root -Force
foreach ($f in @(
  'pipeline.py','rules.py','bookend_util.py','overlay_transplant.py','carrier_clean.py',
  'media_utils.py','server.py','subtitle_robe_rule.py','universal_erase_rule.py',
  'cutout_bg_rebuild.py','catalog_overlay.py','bake_clean_carrier.py','active_roi_gate.py'
)) {
  $src = Join-Path $root $f
  if (-not (Test-Path $src)) {
    # also try from extracted sync_board folder name variance
    $alt = Join-Path $root "sync_board\$f"
    if (Test-Path $alt) { Copy-Item $alt $src -Force }
  }
  if (Test-Path $src) { Write-Output ("SYNC_OK $f") } else { Write-Output ("SYNC_MISS $f") }
}
$staticDir = Join-Path $root 'static'
New-Item -ItemType Directory -Force -Path $staticDir | Out-Null
if (Test-Path (Join-Path $root 'index.html')) {
  Copy-Item (Join-Path $root 'index.html') (Join-Path $staticDir 'index.html') -Force
}

Write-Output '=== ensure B 10m ==='
$bPath = Join-Path $job 'B_clip_10m.mp4'
if (-not (Test-Path $bPath) -or (Get-Item $bPath).Length -lt 1000000) {
  Invoke-WebRequest "$pull/B_clip_10m.mp4" -OutFile $bPath -UseBasicParsing
}
Write-Output ("B=" + (Get-Item $bPath).Length)

Write-Output '=== cut A raw >=180s from same B ==='
$aRaw = Join-Path $job 'A_from_B_raw_200s.mp4'
if (-not (Test-Path $aRaw) -or (Get-Item $aRaw).Length -lt 1000000) {
  & ffmpeg -y -v error -ss 40 -t 200 -i $bPath -c:v libx264 -preset fast -crf 18 -pix_fmt yuv420p -an $aRaw
}
Write-Output ("A_RAW=" + (Get-Item $aRaw).Length)

Set-Location $root
$env:FEATHERTALK_DIR = $ft
$env:FT_ASCII_WORK = 'D:\AI_Experiments\feathertalk_oneclick\_ft_work'
$env:FT_BACKEND = 'local'
$depLama = Join-Path $root '_deps_lama'
# GPU LaMa：必須能 import simple_lama_inpainting（裝在 _deps_lama）
$env:PYTHONPATH = ($depLama + ';' + $root)
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:FT_CLEAN_CATALOG_A = '1'
# GPU LaMa inpaint（勿設 FT_CLEAN_MODE=r20，那條是 CPU 摳圖會拖很久）
$env:FT_INPAINT_BACKEND = 'lama'
Remove-Item Env:FT_CLEAN_MODE -ErrorAction SilentlyContinue

Write-Output '=== Neon clean A (LaMa GPU + sealed subtitle_robe path) ==='
$aClean = Join-Path $job 'A_clean_200s_neon.mp4'
if (Test-Path $aClean) { Remove-Item $aClean -Force }
& $py -u -c @"
from pathlib import Path
import sys, os
sys.path.insert(0, r'$depLama')
sys.path.insert(0, r'$root')
from carrier_clean import clean_video_overlays
src = Path(r'$aRaw')
out = Path(r'$aClean')
def log(m):
    try:
        print(m, flush=True)
    except Exception:
        print(str(m).encode('ascii','replace').decode('ascii'), flush=True)
info = clean_video_overlays(src, out, log_cb=log)
print('A_CLEAN_OK', out.exists(), out.stat().st_size if out.exists() else 0, info, flush=True)
"@
if ($LASTEXITCODE -ne 0) { throw "CLEAN_PY_EXIT_$LASTEXITCODE" }
# 200s 去字成品至少數 MB；先前 400KB 是被殺到一半的殘檔
if (-not (Test-Path $aClean) -or (Get-Item $aClean).Length -lt 5000000) { throw ('NO_A_CLEAN_NEON size=' + ($(if(Test-Path $aClean){(Get-Item $aClean).Length}else{0}))) }
Write-Output ("A_CLEAN=" + (Get-Item $aClean).Length)
& ffprobe -v error -show_entries format=duration -of default=nw=1:nk=1 $aClean | ForEach-Object { Write-Output ("A_CLEAN_DUR=" + $_) }

# profile points at neon-clean carrier; keep existing ckpt
$profilePath = Join-Path $gaoDir 'profile.json'
$profileObj = [ordered]@{
  id = 'gao'
  name = '正國老師'
  status = 'READY'
  source_type = 'v4_validated'
  a_train_path = (Join-Path $gaoDir 'A_train.mp4')
  a_carrier_path = $aClean
  a_carrier_clean_path = $aClean
  local_ckpt_path = $ckpt
  remote_ckpt_path = $null
  sync_gate = @{ passed = $true; note = 'board 10m Neon sealed clean; no retrain' }
  created_at = (Get-Date -Format 'yyyy-MM-dd HH:mm:ss')
}
$utf8NoBom = New-Object System.Text.UTF8Encoding $false
[System.IO.File]::WriteAllText($profilePath, ($profileObj | ConvertTo-Json -Depth 5), $utf8NoBom)

Write-Output '=== INFER board 10m + transplant B overlays (clean already done) ==='
& $py -u -c @"
from pathlib import Path
import sys, time, json
sys.path.insert(0, r'$depLama')
sys.path.insert(0, r'$root')
from pipeline import run_lipsync_job
def log(m):
    s = f'[{time.strftime(\"%H:%M:%S\")}] {m}'
    try:
        print(s, flush=True)
    except Exception:
        print(s.encode('ascii','replace').decode('ascii'), flush=True)
res = run_lipsync_job(
    teacher_id='gao',
    b_input_path=Path(r'$bPath'),
    job_id='gao_board_10m_neon',
    log_cb=log,
    b_ref_video_path=Path(r'$bPath'),
    carrier_mp4=Path(r'$aClean'),
    mode='trial',
    carrier_source='upload',
    clean_overlays=False,
    transplant_b_overlays=True,
)
keys = ('output_video','side_video','side_video_a','report_txt','metrics')
print('RESULT', json.dumps({k: str(res.get(k)) for k in keys}, ensure_ascii=False)[:3000], flush=True)
"@

Write-Output '=== outputs ==='
Get-ChildItem $job | Select-Object Name, Length | Format-Table -AutoSize | Out-String | Write-Output

Get-NetTCPConnection -LocalPort 8766 -ErrorAction SilentlyContinue | ForEach-Object {
  try { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue } catch {}
}
Start-Process -FilePath $py -ArgumentList '-m','http.server','8766','--bind','0.0.0.0' -WorkingDirectory $job -WindowStyle Hidden
Write-Output 'GAO_BOARD10M_NEON_DONE'
