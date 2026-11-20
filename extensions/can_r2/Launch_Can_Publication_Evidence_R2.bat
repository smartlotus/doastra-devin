@echo off
cd /d "%~dp0..\.."
if not exist "reports\branch3_can_r2_20261020\can_publication_evidence_r2\RESOURCE_GRANT.json" (
 echo R2 is local-only. No new resource ticket; launch is not authorized.
 goto done
)
python -B -X utf8 extensions/can_r2/reset_publication_control_r2.py freeze
if errorlevel 1 goto done
python -B -X utf8 extensions/can_r2/reset_publication_control_r2.py launch
:done
pause