@echo off
setlocal
chcp 65001 >nul
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0p2_recovery_entry.ps1" -Action monitor
set "TaskExitCode=%ERRORLEVEL%"
exit /b %TaskExitCode%
