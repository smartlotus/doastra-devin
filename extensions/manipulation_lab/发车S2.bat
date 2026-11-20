@echo off
chcp 65001 >nul
title Strategy S2 - New Launch
set "PYTHONPATH=%~dp0src"
set "PY=%~dp0.venv-train\Scripts\python.exe"
if exist "%~dp0runs\training\st_s2_phasev2_p038_seed879901_001" (
  echo [REFUSED] S2 runs already exist. Use 恢复S2.bat to continue an existing arm.
  pause
  exit /b 1
)
"%PY%" -B scripts\run_strategy_arm_20260927.py s2_phasev2_p038
echo.
echo === Strategy S2 finished. Ledger: reports\strategy_comparison_20260927${ARM}\COST_LEDGER.json ===
pause
