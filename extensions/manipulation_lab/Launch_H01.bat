@echo off
setlocal
chcp 65001 >nul
title CubePlace H01 - launch
echo H01: 4 frozen models, H1 versus H4, no training. Max 180 episodes / 90 active minutes.
echo Action: launch. Closing a monitor does not stop the worker.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\horizon.ps1" -Action launch -Execute %*
set "TaskExitCode=%ERRORLEVEL%"
echo Exit code: %TaskExitCode%
pause
exit /b %TaskExitCode%
