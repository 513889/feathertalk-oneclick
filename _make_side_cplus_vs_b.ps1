$ErrorActionPreference='Stop'
$job='D:\AI_Experiments\feathertalk_oneclick\jobs\gao_board_10m_rawA_mosaic'
$cplus=Join-Path $job 'C_1080p25_b_overlays.mp4'
$bref=Join-Path $job 'B_ref_1080p25.mp4'
$out=Join-Path $job 'C_plus_vs_B_side.mp4'
$log=Join-Path $job 'side_make.log'
if (-not (Test-Path $cplus)) { throw "NO_CPLUS $cplus" }
if (-not (Test-Path $bref)) { throw "NO_BREF $bref" }
Write-Output ("CPLUS="+(Get-Item $cplus).Length)
Write-Output ("BREF="+(Get-Item $bref).Length)
if ((Test-Path $out) -and (Get-Item $out).Length -gt 5MB) {
  Write-Output ("SIDE_EXISTS size="+(Get-Item $out).Length)
} else {
  # scale both to 540x960 then hstack -> 1080x960, or scale to half width
  $ff='ffmpeg'
  & $ff -y -i $cplus -i $bref -filter_complex "[0:v]scale=960:1080:force_original_aspect_ratio=decrease,pad=960:1080:(ow-iw)/2:(oh-ih)/2,setsar=1[l];[1:v]scale=960:1080:force_original_aspect_ratio=decrease,pad=960:1080:(ow-iw)/2:(oh-ih)/2,setsar=1[r];[l][r]hstack=inputs=2[v]" -map '[v]' -map 0:a? -c:v libx264 -preset veryfast -crf 18 -c:a aac -shortest $out 2>&1 | Tee-Object -FilePath $log
  Write-Output ("SIDE_SIZE="+(Get-Item $out).Length)
}
Write-Output 'SIDE_DONE'
