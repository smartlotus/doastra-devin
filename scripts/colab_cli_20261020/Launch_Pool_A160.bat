@echo off
title PushT MAINLINE - amended pool A160 - bounded CPU only
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Launch_Pool_A160.ps1"
echo.
echo Do not click again to create a second VM. Use Status or Monitor.
pause
