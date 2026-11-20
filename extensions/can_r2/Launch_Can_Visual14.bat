@echo off
cd /d "%~dp0..\.."
python -B -X utf8 scripts\colab_maintenance_20261021\execution\b1_windows_v2\can_visual_launch_v1.py --binding reports\branch3_can_r2_20261020\can_visual_action_windows_v1\HOST_BINDING.json --ticket reports\branch3_can_r2_20261020\can_visual_action_windows_v1\PUBLIC_TICKET.json
pause
