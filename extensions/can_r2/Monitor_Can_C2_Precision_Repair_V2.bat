@echo off
cd /d "%~dp0..\.."
python -B -X utf8 extensions/can_r2/jit_factorial_status_v2.py --monitor
pause
