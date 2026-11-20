@echo off
setlocal
chcp 65001 >nul
title CubePlace P02 - resume
echo P02: baseline / release hold / hold plus alignment. 4 frozen models. No training.
echo At most 130 episodes / 60 active minutes. Action: resume.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\placement.ps1" -Action resume -Execute %*
set "TaskExitCode=%ERRORLEVEL%"
echo Exit code: %TaskExitCode%
pause
exit /b %TaskExitCode%
