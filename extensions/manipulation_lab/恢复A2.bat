@echo off
chcp 65001 >nul
title A2 Placement Arm - Resume
set "PYTHONPATH=%~dp0src"
set "PY=%~dp0.venv-train\Scripts\python.exe"
if not exist "%~dp0runs\training\m1_a2_seed879601_20260927_001" (
  echo [REFUSED] No A2 runs exist yet. Use 发车A2.bat for a new launch.
  pause
  exit /b 1
)
if exist "%~dp0.runtime\a2\STOP" del "%~dp0.runtime\a2\STOP"
"%PY%" -B scripts\run_a2_placement_arm_20260927.py
echo.
echo === A2 arm finished. See reports\a2_placement_20260927\DECISION_LOG.json ===
pause
