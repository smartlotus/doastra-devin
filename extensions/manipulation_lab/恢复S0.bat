@echo off
chcp 65001 >nul
title Strategy S0 - Resume
set "PYTHONPATH=%~dp0src"
set "PY=%~dp0.venv-train\Scripts\python.exe"
if not exist "%~dp0runs\training\st_s0_uniform_noscreen_seed879701_001" (
  echo [REFUSED] No S0 runs exist yet. Use 发车S0.bat for a new launch.
  pause
  exit /b 1
)
if exist "%~dp0.runtime\strategy\STOP" del "%~dp0.runtime\strategy\STOP"
"%PY%" -B scripts\run_strategy_arm_20260927.py s0_uniform_noscreen
echo.
echo === Strategy S0 finished. ===
pause
