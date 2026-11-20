@echo off
chcp 65001 >nul
title Strategy S0 - New Launch
set "PYTHONPATH=%~dp0src"
set "PY=%~dp0.venv-train\Scripts\python.exe"
if exist "%~dp0runs\training\st_s0_uniform_noscreen_seed879701_001" (
  echo [REFUSED] S0 runs already exist. Use 恢复S0.bat to continue an existing arm.
  pause
  exit /b 1
)
"%PY%" -B scripts\run_strategy_arm_20260927.py s0_uniform_noscreen
echo.
echo === Strategy S0 finished. Ledger: reports\strategy_comparison_20260927${ARM}\COST_LEDGER.json ===
pause
