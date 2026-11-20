@echo off
cd /d "%~dp0..\.."
python -B -X utf8 extensions/can_r2/prerequisite_control.py --repair-v2 launch
pause
