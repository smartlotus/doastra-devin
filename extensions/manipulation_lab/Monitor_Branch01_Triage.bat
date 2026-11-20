@echo off
setlocal
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
"%~dp0.venv-train\Scripts\python.exe" -B "%~dp0branch1_triage.py" monitor
if errorlevel 1 pause
