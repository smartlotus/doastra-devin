@echo off
chcp 65001 >nul
title A1 Placement Arm - Resume
set "PYTHONPATH=%~dp0src"
set "PY=%~dp0.venv-train\Scripts\python.exe"
if not exist "%~dp0runs\training\m1_a1_seed879401_20260927_001" (
  echo [REFUSED] No A1 runs exist yet. Use 发车A1.bat for a new launch.
  pause
  exit /b 1
)
if exist "%~dp0.runtime\a1\STOP" del "%~dp0.runtime\a1\STOP"
"%PY%" -B scripts\run_a1_placement_arm_20260927.py
echo.
echo === A1 arm finished. See reports\a1_placement_20260927\DECISION_LOG.json ===
pause
