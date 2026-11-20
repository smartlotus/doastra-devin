@echo off
cd /d "%~dp0..\.."
python -B -X utf8 scripts\colab_maintenance_20261021\execution\b1_windows_v2\successor_launch_v3.py --binding reports\branch3_can_r2_20261020\can_windows_kernel_v3_20261022\HOST_BINDING.json --ticket reports\branch3_can_r2_20261020\can_windows_kernel_v3_20261022\PUBLIC_TICKET.json
pause
