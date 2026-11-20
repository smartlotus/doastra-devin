@echo off
cd /d "%~dp0..\.."
python -B -X utf8 extensions/can_r2/c4_local_control_r1.py freeze
if errorlevel 1 goto done
python -B -X utf8 extensions/can_r2/c4_local_control_r1.py launch
:done
pause
