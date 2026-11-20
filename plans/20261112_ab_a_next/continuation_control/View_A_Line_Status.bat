@echo off
setlocal
cd /d "%~dp0..\..\.."
python -B research\ab_a_next\continuation_control.py status
pause
