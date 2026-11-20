@echo off
chcp 65001 >nul
title D1 Monitor (read-only TUI, 12 arms)
set "PYTHONPATH=%~dp0src"
"%~dp0.venv-train\Scripts\python.exe" -B -m manipulation_lab sampling-monitor --spec "%~dp0configs\d1_monitor_spec_20260928_001.json"
echo Monitor closed. Tasks are unaffected - reopen anytime.
pause
