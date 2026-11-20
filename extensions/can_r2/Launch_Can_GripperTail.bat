@echo off
cd /d "%~dp0..\.."
python -B -X utf8 reports\branch3_can_r2_20261020\can_gripper_tail_windows_v1\launch_direct_v3.py --binding reports\branch3_can_r2_20261020\can_gripper_tail_windows_v1\HOST_BINDING_R6_AUTH_REQUEST_20261023.json --ticket reports\branch3_can_r2_20261020\can_gripper_tail_windows_v1\PUBLIC_TICKET_R6_20261023.json
pause
