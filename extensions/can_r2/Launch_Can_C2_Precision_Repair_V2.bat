@echo off
cd /d "%~dp0..\.."
python -B -X utf8 extensions/can_r2/jit_factorial_control_v2.py freeze
if errorlevel 1 goto done
python -B -X utf8 extensions/can_r2/jit_factorial_control_v2.py launch
:done
pause
