@echo off
setlocal
chcp 65001 >nul
set "LAB=%~dp0"
cd /d "%LAB%"
title D1 resume - revision r2
set "PYTHONPATH=%LAB%src"
set "PY=%LAB%.venv-train\Scripts\python.exe"
if not exist "%LAB%.runtime\d1\STOP" (
  echo [INFO] No pause marker is active; resuming the same identity.
) else (
  echo [INFO] Clearing the D1 pause marker at the operator's resume request.
  del "%LAB%.runtime\d1\STOP"
)
if not exist "%LAB%reports\d1_deepline_20260928_r2\d1_pool1\DECISION_LOG.json" (
  echo [REFUSED] No r2 pool 1 record to resume. Use Launch_D1_Pool1_R2.bat.
  pause
  exit /b 1
)
"%PY%" -B scripts\run_d1_deepline_arm_20260928_r2.py d1_pool1 --resume
echo === r2 resume finished. ===
pause
