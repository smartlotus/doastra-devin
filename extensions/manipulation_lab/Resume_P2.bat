@echo off
setlocal
chcp 65001 >nul
title CubePlace P2 - resume
echo P2: learnable terminal residual head. Head train <=1000 updates / <=600 s, then one unassisted arm.
echo B_886102 head unit then student+head with NO analytical corrector. 10 episodes / 20 active minutes.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\residual.ps1" -Action resume -Execute %*
set "TaskExitCode=%ERRORLEVEL%"
echo Exit code: %TaskExitCode%
pause
exit /b %TaskExitCode%
