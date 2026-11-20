@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Training.ps1" -Mode monitor
pause
