@echo off
setlocal
cd /d "%~dp0..\..\.."
"%CD%\..\kaggle_adapter_20261024\venv\Scripts\python.exe" -B research\ab_a_next\operate_native_qualification_003.py resume-submissions
echo.
echo Operation finished. See the receipt or error above.
pause
