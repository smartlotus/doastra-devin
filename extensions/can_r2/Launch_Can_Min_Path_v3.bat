@echo off
cd /d "%~dp0..\.."
python -B -X utf8 extensions/can_r2/min_path_control_v3.py freeze
if errorlevel 1 goto done
python -B -X utf8 extensions/can_r2/min_path_control_v3.py launch
:done
pause
