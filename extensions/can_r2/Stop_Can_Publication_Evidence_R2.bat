@echo off
cd /d "%~dp0..\.."
if not exist "reports\branch3_can_r2_20261020\can_publication_evidence_r2\CPU_BINDING.json" (
 echo No owned R2 runtime to stop.
 goto done
)
python -B -X utf8 extensions/can_r2/reset_publication_control_r2.py stop
:done
pause