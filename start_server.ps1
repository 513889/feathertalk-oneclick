$ErrorActionPreference = "Stop"
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $dir
$py = "C:\Users\ye\AppData\Local\Programs\Python\Python310\python.exe"
Write-Host "Starting FeatherTalk OneClick Web on http://127.0.0.1:8792 ..."
& $py server.py
