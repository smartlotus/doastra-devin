@echo off
"%~dp0..\..\..\..\kaggle_adapter_20261024\venv\Scripts\python.exe" -B "%~dp0copy_kaggle_drive_secret.py"
if errorlevel 1 echo The clipboard was not updated.
pause
