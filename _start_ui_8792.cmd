@echo off
cd /d D:\AI_Experiments\feathertalk_oneclick
set "PATH=C:\Program Files\ffmpeg-20260112-full_build\bin;%PATH%"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set FEATHERTALK_DIR=D:\AI_Experiments\FeatherTalk
set FT_ASCII_WORK=D:\AI_Experiments\feathertalk_oneclick\_ft_work
set FT_BACKEND=local
set FT_HOST=0.0.0.0
set FT_PORT=8792
set FT_MATCH_LOOK_TO_B=0
set FT_EXTREME_B=1
"C:\pinokio\api\latentsync15-numeric-5060-test\env\Scripts\python.exe" server.py 1>>logs\server_8792.out.log 2>>logs\server_8792.err.log