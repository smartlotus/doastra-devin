@echo off
cd /d "%~dp0..\.."
python -B -X utf8 extensions/can_r2/windows_diag_operator.py status
pause
