@echo off
cd /d "%~dp0..\.."
python -B -X utf8 extensions\can_r2\canonical_c2_operator.py monitor
pause
