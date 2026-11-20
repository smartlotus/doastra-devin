@echo off
cd /d "%~dp0..\.."
python -B -X utf8 extensions\can_r2\prerequisite_control.py stop
echo This finite diagnostic closes after STOP. It is not an automatic resume request.
pause
