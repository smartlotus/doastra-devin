@echo off
cd /d "%~dp0..\.."
python -B -X utf8 extensions/can_r2/construction_control.py stop
pause
