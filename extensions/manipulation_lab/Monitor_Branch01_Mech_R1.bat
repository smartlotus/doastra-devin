@echo off
setlocal
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
"%~dp0.venv-train\Scripts\python.exe" -B "%~dp0..\..\reports\branch1_mechanism_r1\status.py" --monitor
pause
