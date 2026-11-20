@echo off
chcp 65001 >nul
title Manipulation Lab - M1 Exposure E10 (10000 updates, research)
set "PYTHONPATH=%~dp0src"
set "PY=%~dp0.venv-train\Scripts\python.exe"
REM Exposure-ladder extension arm: single factor vs E5 is updates (5000 - 10000).
REM Same seed 877101 / same research dataset = deterministic prefix family.
REM KEEP THIS WINDOW OPEN until the compare JSON prints (closing it kills the
REM evaluation stages; only the training process survives).
REM Preregistration: reports/m1_transport_20260925/experiment_004/PREREGISTRATION.md

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run.ps1" train --config "%~dp0configs\m1_exp10000_train_20260925_001.json" --dataset "%~dp0datasets\m1_research_20260925_001" --run "%~dp0runs\training\m1_exp10000_20260925_001" --execute
if errorlevel 1 pause

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run.ps1" evaluate --run "%~dp0runs\evaluation\m1_exp10000_baseline_20260925_001" --checkpoint "%~dp0runs\training\m1_exp10000_20260925_001\checkpoints\step_000000" --seeds 875300 875301 875302 875303 --purpose research --execute
if errorlevel 1 pause

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run.ps1" evaluate --run "%~dp0runs\evaluation\m1_exp10000_home_20260925_001" --checkpoint "%~dp0runs\training\m1_exp10000_20260925_001\checkpoints\step_010000" --seeds 875300 875301 875302 875303 --purpose research --execute
if errorlevel 1 pause

"%PY%" -B -m manipulation_lab compare --before "%~dp0runs\evaluation\m1_exp10000_baseline_20260925_001" --after "%~dp0runs\evaluation\m1_exp10000_home_20260925_001" --out "%~dp0reports\m1_transport_20260925\experiment_004\PAIRED_HOME.json"
if errorlevel 1 pause

"%PY%" -B scripts\diagnose_policy_20260923.py --checkpoint "%~dp0runs\training\m1_exp10000_20260925_001\checkpoints\step_010000" --dataset "%~dp0datasets\m1_research_20260925_001" --out "%~dp0reports\m1_transport_20260925\experiment_004\TEACHER_DIAG_exp10000.json"
