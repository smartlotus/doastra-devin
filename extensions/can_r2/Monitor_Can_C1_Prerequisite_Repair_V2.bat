@echo off
cd /d "%~dp0..\.."
python -B -X utf8 extensions/can_r2/prerequisite_status.py --repair-v2 --monitor
pause
