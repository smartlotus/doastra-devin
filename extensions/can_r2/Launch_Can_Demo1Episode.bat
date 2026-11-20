@echo off
cd /d "%~dp0..\.."
python -B -X utf8 reports\branch3_can_r2_20261020\can_currentstack_demo1_windows_v1\launch.py --binding reports\branch3_can_r2_20261020\can_currentstack_demo1_windows_v1\HOST_BINDING.json --ticket reports\branch3_can_r2_20261020\can_currentstack_demo1_windows_v1\PUBLIC_TICKET.json
pause
