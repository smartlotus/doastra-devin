@echo off
pushd "%~dp0..\.."
python -B scripts/colab_cli_20261020/collection_control.py status
popd
pause
