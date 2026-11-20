@echo off
cd /d "%~dp0..\.."
if not exist "reports\branch3_can_r2_20261020\can_min_path_diag_v1\RESOURCE_GRANT.json" (
 echo Waiting for exact public source/provider admission; old user time/CU caps do not apply.
 goto done
)
python -B -X utf8 extensions/can_r2/min_path_control.py freeze
if errorlevel 1 goto done
python -B -X utf8 extensions/can_r2/min_path_control.py launch
:done
pause