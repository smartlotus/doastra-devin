@echo off
chcp 65001 >nul
title Strategy Comparison - Pause Request (task-scoped)
if not exist "%~dp0.runtime\strategy" mkdir "%~dp0.runtime\strategy"
echo {"reason": "operator pause"}> "%~dp0.runtime\strategy\STOP"
for /f %%i in ('dir /b /ad "%~dp0runs\training\st_*_seed*_001" 2^>nul') do (
  if exist "%~dp0runs\training\%%i\manifest.json" if not exist "%~dp0runs\training\%%i\STOP" (
    echo pause> "%~dp0runs\training\%%i\STOP"
  )
)
echo [OK] Pause requested at safe boundaries; downstream candidates will not start.
pause
