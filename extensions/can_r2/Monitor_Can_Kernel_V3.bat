@echo off
cd /d "%~dp0..\.."
python -B -X utf8 extensions\can_r2\windows_kernel_v3_operator.py monitor
pause
