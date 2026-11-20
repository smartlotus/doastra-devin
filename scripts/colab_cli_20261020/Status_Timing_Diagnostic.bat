@echo off
cd /d "%~dp0../.."
python -B -m scripts.colab_cli_20261020.saved_timing_control status
pause
