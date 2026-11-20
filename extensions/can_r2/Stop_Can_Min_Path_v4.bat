@echo off
cd /d "%~dp0..\.."
python -B -X utf8 extensions/can_r2/min_path_control_v4.py stop
pause
