@echo off
chcp 65001 >nul
title A2 Placement Arm - Pause Request
if not exist "%~dp0.runtime\a2" mkdir "%~dp0.runtime\a2"
echo {"reason": "operator pause"}> "%~dp0.runtime\a2\STOP"
for /f %%i in ('dir /b /ad "%~dp0runs\training\m1_a2_seed*_20260927_001" 2^>nul') do (
  if exist "%~dp0runs\training\%%i\manifest.json" if not exist "%~dp0runs\training\%%i\STOP" (
    echo pause> "%~dp0runs\training\%%i\STOP"
  )
)
echo [OK] Pause requested (task-scoped). The boundary will pause safely; downstream seeds will not start.
pause
