$ErrorActionPreference = "Continue"
$job = "D:\AI_Experiments\feathertalk_oneclick\jobs\auto_6169f8645d_20261205_153156"
$out = "D:\AI_Experiments\feathertalk_oneclick\_qc_frames"
if (Test-Path $out) { Remove-Item $out -Recurse -Force }
New-Item -ItemType Directory -Force -Path $out | Out-Null
$c = Join-Path $job "C_1080p25.mp4"
$side = Join-Path $job "C_vs_B_side.mp4"
$a = "D:\AI_Experiments\feathertalk_oneclick\teachers\正墩老師\A_carrier.mp4"
$b = Join-Path $job "B_ref_1080p25.mp4"
Write-Host "C=$(Test-Path $c) SIDE=$(Test-Path $side) A=$(Test-Path $a) B=$(Test-Path $b)"
foreach ($t in @("2.0","8.0","15.0","25.0","40.0","52.0")) {
  $tag = $t.Replace(".","p")
  ffmpeg -y -loglevel error -ss $t -i $c -frames:v 1 (Join-Path $out "C_$tag.jpg")
  if (Test-Path $b) { ffmpeg -y -loglevel error -ss $t -i $b -frames:v 1 (Join-Path $out "B_$tag.jpg") }
  if (Test-Path $a) { ffmpeg -y -loglevel error -ss $t -i $a -frames:v 1 (Join-Path $out "A_$tag.jpg") }
  if (Test-Path $side) { ffmpeg -y -loglevel error -ss $t -i $side -frames:v 1 (Join-Path $out "SIDE_$tag.jpg") }
}
Get-ChildItem $out | ForEach-Object { Write-Host ("{0} {1}" -f $_.Name, $_.Length) }
# crop lower face / collar region from C and A at 15s for close inspection
ffmpeg -y -loglevel error -ss 15 -i $c -frames:v 1 -vf "crop=700:500:610:280" (Join-Path $out "C_crop_collar.jpg")
ffmpeg -y -loglevel error -ss 15 -i $a -frames:v 1 -vf "crop=700:500:610:280" (Join-Path $out "A_crop_collar.jpg")
ffmpeg -y -loglevel error -ss 15 -i $c -frames:v 1 -vf "crop=500:400:500:250" (Join-Path $out "C_crop_cheek.jpg")
ffmpeg -y -loglevel error -ss 15 -i $a -frames:v 1 -vf "crop=500:400:500:250" (Join-Path $out "A_crop_cheek.jpg")
Write-Host "CROPS_OK"
