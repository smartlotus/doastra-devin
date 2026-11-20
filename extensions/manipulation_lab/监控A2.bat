@echo off
chcp 65001 >nul
title A2 Monitor (read-only TUI)
set "PYTHONPATH=%~dp0src"
"%~dp0.venv-train\Scripts\python.exe" -B -m manipulation_lab sampling-monitor --spec "%~dp0configs\a2_monitor_spec_20260927_001.json"
echo.
echo Monitor closed. The A2 arm is unaffected - reopen anytime.
pause
