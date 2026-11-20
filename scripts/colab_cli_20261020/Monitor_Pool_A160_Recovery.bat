@echo off
title PushT MAINLINE A160 recovery CPU - READ ONLY - Q closes monitor only
python -B "%~dp0pool_a_control.py" monitor --attempt 2
