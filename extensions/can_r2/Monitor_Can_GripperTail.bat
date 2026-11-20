@echo off
cd /d "%~dp0..\.."
python -B -X utf8 extensions\can_r2\gripper_tail_operator.py monitor
pause
