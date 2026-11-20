@echo off
if "%~1"=="" (echo Usage: Stop_DATA192.bat FULL_BINDING_PATH & exit /b 2)
python -B "%~dp0control.py" --binding "%~1" --stop
pause
