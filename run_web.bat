@echo off
setlocal
title Cigbutt Vision - Web Launcher
set "ROOT=%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PY=C:\Users\imlgq\.conda\envs\dl_320\python.exe"
if not exist "%PY%" set "PY=python"
if not defined CIGBUTT_OPEN_BROWSER set "CIGBUTT_OPEN_BROWSER=1"
if not exist "%ROOT%backend\app.py" (
    echo [ERROR] backend\app.py not found.
    pause
    exit /b 1
)
cd /d "%ROOT%"
echo Starting Cigbutt Vision web platform...
echo Loading YOLO26 model, please wait about 5-10 seconds...
echo Browser will open automatically when the service is ready.
"%PY%" "%ROOT%backend\app.py"
if errorlevel 1 (
    echo.
    echo [INFO] Web service stopped. If it exited immediately, check the messages above.
)
if not defined CIGBUTT_NO_PAUSE pause
