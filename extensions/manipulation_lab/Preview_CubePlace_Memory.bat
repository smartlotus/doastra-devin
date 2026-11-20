@echo off
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\cubeplace_control.ps1" -Action preview
set "TaskExitCode=%ERRORLEVEL%"
pause
exit /b %TaskExitCode%
