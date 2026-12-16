$ErrorActionPreference = "Continue"
$p = "D:\AI_Experiments\FeatherTalk\inference.py"
Select-String -Path $p -Pattern "paste|mask|blend|full_body|mouth|cv2.imwrite|roi|composite|warp" |
  Select-Object -First 60 |
  ForEach-Object { Write-Host ("{0}: {1}" -f $_.LineNumber, $_.Line.Trim()) }
Write-Host "==== FILE LIST ===="
Get-ChildItem D:\AI_Experiments\FeatherTalk -Filter *.py -Recurse -ErrorAction SilentlyContinue |
  Where-Object { $_.FullName -notmatch "site-packages|__pycache__" } |
  Select-Object -First 40 |
  ForEach-Object { Write-Host $_.FullName }
