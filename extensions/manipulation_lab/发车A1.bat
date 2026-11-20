@echo off
chcp 65001 >nul
title A1 Placement Arm - New Launch
set "PYTHONPATH=%~dp0src"
set "PY=%~dp0.venv-train\Scripts\python.exe"
if exist "%~dp0runs\training\m1_a1_seed879401_20260927_001" (
  echo [REFUSED] A1 runs already exist. Use 恢复A1.bat to continue an existing arm.
  pause
  exit /b 1
)
"%PY%" -B scripts\run_a1_placement_arm_20260927.py
echo.
echo === A1 arm finished. See reports\a1_placement_20260927\DECISION_LOG.json ===
pause
