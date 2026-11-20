@echo off
cd /d "%~dp0\..\.."
".runtime\kaggle_adapter_20261024\venv\Scripts\python.exe" -B -m research.kaggle_adapter_20261024.account
pause
