@echo off
chcp 65001 >nul
title Strategy S1 - Resume
set "PYTHONPATH=%~dp0src"
set "PY=%~dp0.venv-train\Scripts\python.exe"
if not exist "%~dp0runs\training\st_s1_uniform_p038_seed879801_001" (
  echo [REFUSED] No S1 runs exist yet. Use 发车S1.bat for a new launch.
  pause
  exit /b 1
)
if exist "%~dp0.runtime\strategy\STOP" del "%~dp0.runtime\strategy\STOP"
"%PY%" -B scripts\run_strategy_arm_20260927.py s1_uniform_p038
echo.
echo === Strategy S1 finished. ===
pause
