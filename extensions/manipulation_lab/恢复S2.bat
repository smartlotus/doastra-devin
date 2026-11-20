@echo off
chcp 65001 >nul
title Strategy S2 - Resume
set "PYTHONPATH=%~dp0src"
set "PY=%~dp0.venv-train\Scripts\python.exe"
if not exist "%~dp0runs\training\st_s2_phasev2_p038_seed879901_001" (
  echo [REFUSED] No S2 runs exist yet. Use 发车S2.bat for a new launch.
  pause
  exit /b 1
)
if exist "%~dp0.runtime\strategy\STOP" del "%~dp0.runtime\strategy\STOP"
"%PY%" -B scripts\run_strategy_arm_20260927.py s2_phasev2_p038
echo.
echo === Strategy S2 finished. ===
pause
