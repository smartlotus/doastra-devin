@echo off
cd /d "%~dp0..\.."
python -B -X utf8 extensions/can_r2/reset_publication_status_r2.py --monitor
pause