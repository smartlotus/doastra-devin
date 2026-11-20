@echo off
if "%~2"=="" (echo Usage: Launch_DATA192.bat FULL_BINDING_PATH FULL_TICKET_PATH & exit /b 2)
python -B "%~dp0launch.py" --binding "%~1" --ticket "%~2"
pause
