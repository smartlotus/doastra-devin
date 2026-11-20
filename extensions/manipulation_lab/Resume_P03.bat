@echo off
setlocal
chcp 65001 >nul
title CubePlace P03 - resume
echo P03: single-factor ablation of the bounded terminal correction (xy-only / height-only).
echo Two B optimizer seeds. 40 new episodes / 20 active minutes. P02 arms reused. No training.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\ablation.ps1" -Action resume -Execute %*
set "TaskExitCode=%ERRORLEVEL%"
echo Exit code: %TaskExitCode%
pause
exit /b %TaskExitCode%
