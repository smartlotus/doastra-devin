@echo off
chcp 65001 >nul
title Strategy S1 - New Launch
set "PYTHONPATH=%~dp0src"
set "PY=%~dp0.venv-train\Scripts\python.exe"
if exist "%~dp0runs\training\st_s1_uniform_p038_seed879801_001" (
  echo [REFUSED] S1 runs already exist. Use 恢复S1.bat to continue an existing arm.
  pause
  exit /b 1
)
"%PY%" -B scripts\run_strategy_arm_20260927.py s1_uniform_p038
echo.
echo === Strategy S1 finished. Ledger: reports\strategy_comparison_20260927${ARM}\COST_LEDGER.json ===
pause
