@echo off
cd /d "%~dp0..\..\.."
python -B -m scripts.colab_cli_20261020.m2_v2.m2_control monitor
pause
