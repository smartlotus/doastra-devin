@echo off
cd /d "%~dp0..\.."
python -B -X utf8 extensions/can_r2/reset_component_status.py --monitor
pause