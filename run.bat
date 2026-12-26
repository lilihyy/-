@echo off
chcp 65001 >nul
setlocal
set "ROOT=%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PY=C:\Users\imlgq\.conda\envs\dl_320\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" "%ROOT%main.py" %*
exit /b %ERRORLEVEL%

