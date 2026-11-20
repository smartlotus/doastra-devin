@echo off
cd /d "%~dp0..\.."
python -B -X utf8 extensions/can_r2/jit_factorial_control.py stop
pause
