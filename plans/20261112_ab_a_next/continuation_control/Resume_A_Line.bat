@echo off
setlocal
cd /d "%~dp0..\..\.."
python -B research\ab_a_next\continuation_control.py resume
echo Read .ops\PROJECT.md before continuing from the saved stage.
pause
