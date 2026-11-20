@echo off
cd /d "%~dp0..\.."
python -B -X utf8 extensions/can_r2/reset_component_control.py freeze
if errorlevel 1 goto done
python -B -X utf8 extensions/can_r2/reset_component_control.py launch
:done
pause