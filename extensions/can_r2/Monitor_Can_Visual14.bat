@echo off
cd /d "%~dp0..\.."
python -B -X utf8 extensions\can_r2\visual_action_operator.py monitor
pause
