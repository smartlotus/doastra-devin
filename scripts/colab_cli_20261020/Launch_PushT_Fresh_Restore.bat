@echo off
title PushT MAINLINE - new T4 checkpoint recovery
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Launch_PushT_Fresh_Restore.ps1"
echo.
echo Command exit code: %errorlevel%
pause
