@echo off
echo Fixed B1 qualification stage1 only; not formal training. An existing attempt is rejected.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0B1_Qualification.ps1" -Mode qualify-start
pause
