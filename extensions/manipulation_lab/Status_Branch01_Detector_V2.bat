@echo off
setlocal
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
"%~dp0.venv-train\Scripts\python.exe" -B "%~dp0..\..\reports\branch1_legal_cube_detector_v2\status.py"
pause
