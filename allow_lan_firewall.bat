@echo off
setlocal
set "SCRIPT=%~dp0scripts\allow_lan_firewall.ps1"
if not exist "%SCRIPT%" (
    echo [ERROR] scripts\allow_lan_firewall.ps1 not found.
    pause
    exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -Command "Start-Process powershell -Verb RunAs -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','%SCRIPT%'"
endlocal

