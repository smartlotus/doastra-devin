@echo off
echo Continue only a clean QUALIFICATION_STAGE1_SAVED receipt in the same fixed run.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0B1_Qualification.ps1" -Mode qualify-resume
pause
