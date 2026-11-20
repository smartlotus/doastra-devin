@echo off
chcp 65001 >nul
title A2 Placement Arm - New Launch (strategy v2)
set "PYTHONPATH=%~dp0src"
set "PY=%~dp0.venv-train\Scripts\python.exe"
if exist "%~dp0runs\training\m1_a2_seed879601_20260927_001" (
  echo [REFUSED] A2 runs already exist. Use 恢复A2.bat to continue an existing arm.
  pause
  exit /b 1
)
"%PY%" -B scripts\run_a2_placement_arm_20260927.py
echo.
echo === A2 arm finished. See reports\a2_placement_20260927\DECISION_LOG.json ===
pause
