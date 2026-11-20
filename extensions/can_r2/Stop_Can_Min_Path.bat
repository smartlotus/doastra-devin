@echo off
cd /d "%~dp0..\.."
if not exist "reports\branch3_can_r2_20261020\can_min_path_diag_v1\CPU_BINDING.json" (
 echo No owned current min-path runtime.
 goto done
)
python -B -X utf8 extensions/can_r2/min_path_control.py stop
:done
pause