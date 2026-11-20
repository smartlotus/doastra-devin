@echo off
chcp 65001 >nul
title Manipulation Lab - M1 Exposure Ladder (research, 1000/3000/5000 updates)
set "PYTHONPATH=%~dp0src"
set "PY=%~dp0.venv-train\Scripts\python.exe"
REM Research-purpose exposure ladder on a fresh independent M1-profile queue.
REM PREREQUIRES: user launch authorization (every stage below uses --execute).
REM Preregistration: reports/m1_transport_20260925/experiment_003/PREREGISTRATION.md
REM Single factor across arms: updates (1000/3000/5000); data, recipe, seeds identical.

REM ---- Stage 1: research collection (independent queue, seeds 877000-877019) ----
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run.ps1" collect --config "%~dp0configs\m1_research_collect_20260925_001.json" --execute
if errorlevel 1 pause

REM ---- Stage 2: dataset build (research purpose is inherited from the run) ----
REM prepare-data uses --out, which PowerShell mis-binds when relayed through
REM run.ps1; call the venv-train python directly.
"%PY%" -B -m manipulation_lab prepare-data --runs "%~dp0runs\expert\m1_transport_research_20260925_001" --out "%~dp0datasets\m1_research_20260925_001"
if errorlevel 1 pause

REM ---- Stage 3: E0 arm (1000 updates) ----
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run.ps1" train --config "%~dp0configs\m1_exp1000_train_20260925_001.json" --dataset "%~dp0datasets\m1_research_20260925_001" --run "%~dp0runs\training\m1_exp1000_20260925_001" --execute
if errorlevel 1 pause
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run.ps1" evaluate --run "%~dp0runs\evaluation\m1_exp1000_baseline_20260925_001" --checkpoint "%~dp0runs\training\m1_exp1000_20260925_001\checkpoints\step_000000" --seeds 875300 875301 875302 875303 --purpose research --execute
if errorlevel 1 pause
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run.ps1" evaluate --run "%~dp0runs\evaluation\m1_exp1000_home_20260925_001" --checkpoint "%~dp0runs\training\m1_exp1000_20260925_001\checkpoints\step_001000" --seeds 875300 875301 875302 875303 --purpose research --execute
if errorlevel 1 pause

REM ---- Stage 4: E3 arm (3000 updates) ----
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run.ps1" train --config "%~dp0configs\m1_exp3000_train_20260925_001.json" --dataset "%~dp0datasets\m1_research_20260925_001" --run "%~dp0runs\training\m1_exp3000_20260925_001" --execute
if errorlevel 1 pause
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run.ps1" evaluate --run "%~dp0runs\evaluation\m1_exp3000_baseline_20260925_001" --checkpoint "%~dp0runs\training\m1_exp3000_20260925_001\checkpoints\step_000000" --seeds 875300 875301 875302 875303 --purpose research --execute
if errorlevel 1 pause
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run.ps1" evaluate --run "%~dp0runs\evaluation\m1_exp3000_home_20260925_001" --checkpoint "%~dp0runs\training\m1_exp3000_20260925_001\checkpoints\step_003000" --seeds 875300 875301 875302 875303 --purpose research --execute
if errorlevel 1 pause

REM ---- Stage 5: E5 arm (5000 updates) ----
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run.ps1" train --config "%~dp0configs\m1_exp5000_train_20260925_001.json" --dataset "%~dp0datasets\m1_research_20260925_001" --run "%~dp0runs\training\m1_exp5000_20260925_001" --execute
if errorlevel 1 pause
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run.ps1" evaluate --run "%~dp0runs\evaluation\m1_exp5000_baseline_20260925_001" --checkpoint "%~dp0runs\training\m1_exp5000_20260925_001\checkpoints\step_000000" --seeds 875300 875301 875302 875303 --purpose research --execute
if errorlevel 1 pause
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run.ps1" evaluate --run "%~dp0runs\evaluation\m1_exp5000_home_20260925_001" --checkpoint "%~dp0runs\training\m1_exp5000_20260925_001\checkpoints\step_005000" --seeds 875300 875301 875302 875303 --purpose research --execute
if errorlevel 1 pause

REM ---- Stage 6: paired comparisons (direct python: --out mis-binds via run.ps1) ----
"%PY%" -B -m manipulation_lab compare --before "%~dp0runs\evaluation\m1_exp1000_baseline_20260925_001" --after "%~dp0runs\evaluation\m1_exp1000_home_20260925_001" --out "%~dp0reports\m1_transport_20260925\experiment_003\PAIRED_HOME_exp1000.json"
if errorlevel 1 pause
"%PY%" -B -m manipulation_lab compare --before "%~dp0runs\evaluation\m1_exp3000_baseline_20260925_001" --after "%~dp0runs\evaluation\m1_exp3000_home_20260925_001" --out "%~dp0reports\m1_transport_20260925\experiment_003\PAIRED_HOME_exp3000.json"
if errorlevel 1 pause
"%PY%" -B -m manipulation_lab compare --before "%~dp0runs\evaluation\m1_exp5000_baseline_20260925_001" --after "%~dp0runs\evaluation\m1_exp5000_home_20260925_001" --out "%~dp0reports\m1_transport_20260925\experiment_003\PAIRED_HOME_exp5000.json"
