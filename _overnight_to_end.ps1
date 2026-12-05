# Thin launcher — real supervisor is _overnight_to_end.py (Unicode-safe).
$ErrorActionPreference = "Continue"
$root = "D:\AI_Experiments\feathertalk_oneclick"
$py = "C:\pinokio\api\latentsync15-numeric-5060-test\env\Scripts\python.exe"
Set-Location $root
& $py -u (Join-Path $root "_overnight_to_end.py")
exit $LASTEXITCODE
