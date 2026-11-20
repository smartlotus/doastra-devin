@echo off
setlocal
chcp 65001 >nul
set "LAB=%~dp0"
cd /d "%LAB%"
title D1 Pool 1 launch - revision r2
set "PYTHONPATH=%LAB%src"
set "PY=%LAB%.venv-train\Scripts\python.exe"
if exist "%LAB%.runtime\d1\STOP" (
  echo [REFUSED] A D1 pause marker is active. Clear it with the resume gesture.
  pause
  exit /b 1
)
if exist "%LAB%reports\d1_deepline_20260928_r2\d1_pool1\DECISION_LOG.json" (
  echo [REFUSED] An r2 pool 1 record already exists.
  echo Use Resume_D1_R2.bat to continue that same execution identity.
  pause
  exit /b 1
)
echo D1 execution revision r2 - runs are named _20260928_002 under reports/d1_deepline_20260928_r2.
echo GPU training starts immediately. This is a prepared entry point, not an authorization.
echo Pool 1 only. Pool 2 is NOT started by this file and needs its own user instruction.
"%PY%" -B scripts\run_d1_deepline_arm_20260928_r2.py d1_pool1
echo.
echo === r2 pool 1 driver exited. See reports\d1_deepline_20260928_r2\d1_pool1\DECISION_LOG.json ===
pause
