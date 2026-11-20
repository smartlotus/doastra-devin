@echo off
setlocal
chcp 65001 >nul
title CubePlace P04 - resume
echo P04: rejected-command provenance identity. Attempt capture ON. No training.
echo B_886102 baseline and xy_only with per-attempt evidence. 20 episodes / 12 active minutes.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\provenance.ps1" -Action resume -Execute %*
set "TaskExitCode=%ERRORLEVEL%"
echo Exit code: %TaskExitCode%
pause
exit /b %TaskExitCode%
