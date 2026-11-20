@echo off
chcp 65001 >nul
title D1 Pool 2 - New Launch (rule v3)
set "PYTHONPATH=%~dp0src"
set "PY=%~dp0.venv-train\Scripts\python.exe"
if exist "%~dp0runs\training\d1_pool2_seed882001_20260928_001" (
  echo [REFUSED] D1 pool 2 runs already exist. Use 恢复D1.bat to continue.
  pause
  exit /b 1
)
"%PY%" -B scripts\run_d1_deepline_arm_20260928.py d1_pool2
echo.
echo === D1 pool 2 finished. See reports\d1_deepline_20260928\d1_pool2\DECISION_LOG.json ===
pause
