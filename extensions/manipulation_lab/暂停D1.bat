@echo off
chcp 65001 >nul
title D1 - Pause Request (task-scoped)
if not exist "%~dp0.runtime\d1" mkdir "%~dp0.runtime\d1"
echo {"reason": "operator pause"}> "%~dp0.runtime\d1\STOP"
for /f %%i in ('dir /b /ad "%~dp0runs\training\d1_*_seed*_20260928_001" 2^>nul') do (
  if exist "%~dp0runs\training\%%i\manifest.json" if not exist "%~dp0runs\training\%%i\STOP" (
    echo pause> "%~dp0runs\training\%%i\STOP"
  )
)
echo [OK] Pause requested at safe boundaries; downstream seeds will not start.
pause
