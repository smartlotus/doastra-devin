@echo off
chcp 65001 >nul
title Strategy Comparison Monitor (read-only TUI, 18 arms)
set "PYTHONPATH=%~dp0src"
"%~dp0.venv-train\Scripts\python.exe" -B -m manipulation_lab sampling-monitor --spec "%~dp0configs\st_monitor_spec_20260927_001.json"
echo Monitor closed. Tasks are unaffected - reopen anytime.
pause
