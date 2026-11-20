@echo off
cd /d "%~dp0..\.."
python -B -m research.pusht_data_extension_20261022.status --pause
pause
