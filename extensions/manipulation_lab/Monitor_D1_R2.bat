@echo off
setlocal
chcp 65001 >nul
set "LAB=%~dp0"
cd /d "%LAB%"
title D1 monitor - revision r2 (read-only)
set "PYTHONPATH=%LAB%src"
set "PY=%LAB%.venv-train\Scripts\python.exe"
"%PY%" -B -m manipulation_lab sampling-monitor --spec "%LAB%configs\d1_monitor_spec_20260928_r2_002.json"
echo Monitor closed. Tasks are unaffected.
pause
