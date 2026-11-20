@echo off
title PushT MAINLINE timing diagnostic - authorized single CPU only
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Launch_Timing_Diagnostic.ps1"
echo.
pause
