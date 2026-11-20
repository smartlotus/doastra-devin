@echo off
echo A-line native live engineering run: ab_a_next_native_live_20261115_001
echo Expected saved version 9; fixed 12 controls and 1 policy query.
pushd "%~dp0..\..\.."
"%~dp0..\..\..\..\kaggle_adapter_20261024\venv\Scripts\python.exe" -B research\ab_a_next\operate_native_live.py inspect
if errorlevel 1 echo Reconcile the same run; no replay was submitted.
popd
pause
