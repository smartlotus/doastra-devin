@echo off
cd /d "%~dp0"
python guard.py apply-hz-bypass
echo HZVPN must reload routing before exclusions become effective.
pause
