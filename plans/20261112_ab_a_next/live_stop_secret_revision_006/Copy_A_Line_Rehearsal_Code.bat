@echo off
"%~dp0..\..\..\..\kaggle_adapter_20261024\venv\Scripts\python.exe" -B "%~dp0copy_rehearsal_code.py"
if errorlevel 1 echo The clipboard was not updated.
pause
