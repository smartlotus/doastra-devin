@echo off
chcp 65001 >nul
title A1 Placement Arm - Pause Request
if not exist "%~dp0.runtime\a1" mkdir "%~dp0.runtime\a1"
echo {"reason": "operator pause"}> "%~dp0.runtime\a1\STOP"
for /f %%i in ('dir /b /ad "%~dp0runs\training\m1_a1_seed*_20260927_001" 2^>nul') do (
  if exist "%~dp0runs\training\%%i\manifest.json" if not exist "%~dp0runs\training\%%i\STOP" (
    echo pause> "%~dp0runs\training\%%i\STOP"
  )
)
echo [OK] Pause requested. The current episode/checkpoint boundary will pause safely;
echo      downstream seeds will not start. Use 恢复A1.bat to continue.
pause
