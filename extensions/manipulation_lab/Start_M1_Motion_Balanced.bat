@echo off
chcp 65001 >nul
title Manipulation Lab - M1 Motion-Balanced Arm (dx enrichment)
set "PYTHONPATH=%~dp0src"
set "PY=%~dp0.venv-train\Scripts\python.exe"
REM Single factor vs M1-V1 (configs/m1_v1_train_20260925_001.json): only
REM sampling_mode uniform -> motion_balanced + the frozen motion subset manifest.
REM Data, recipe, seeds, updates and home evaluation seeds are unchanged.
REM Preregistration: reports/m1_transport_20260925/experiment_002/PREREGISTRATION.md
REM NOTE (2026-09-25): this run identity is already consumed (user launch,
REM complete); re-clicking refuses to overwrite by design. Results: RESULT.md.

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run.ps1" train --config "%~dp0configs\m1_mb_train_20260925_001.json" --dataset "%~dp0datasets\m1_transport_20260925_001" --run "%~dp0.runtime\training\m1_mb_20260925_001"
if errorlevel 1 pause

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run.ps1" evaluate --run "%~dp0.runtime\evaluation\m1_mb_baseline_20260925_001" --checkpoint "%~dp0.runtime\training\m1_mb_20260925_001\checkpoints\step_000000" --seeds 875300 875301 875302 875303 --purpose development_only
if errorlevel 1 pause

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run.ps1" evaluate --run "%~dp0.runtime\evaluation\m1_mb_home_20260925_001" --checkpoint "%~dp0.runtime\training\m1_mb_20260925_001\checkpoints\step_001000" --seeds 875300 875301 875302 875303 --purpose development_only
if errorlevel 1 pause

REM compare/prepare-data use --out, which PowerShell mis-binds when relayed
REM through run.ps1; call the venv-train python directly for those stages.
"%PY%" -B -m manipulation_lab compare --before "%~dp0.runtime\evaluation\m1_mb_baseline_20260925_001" --after "%~dp0.runtime\evaluation\m1_mb_home_20260925_001" --out "%~dp0reports\m1_transport_20260925\experiment_002\PAIRED_HOME.json"
if errorlevel 1 pause

"%PY%" -B scripts\diagnose_policy_20260923.py --checkpoint "%~dp0.runtime\training\m1_mb_20260925_001\checkpoints\step_001000" --dataset "%~dp0datasets\m1_transport_20260925_001" --out "%~dp0reports\m1_transport_20260925\experiment_002\TEACHER_FRAME_DIAGNOSTICS.json"
