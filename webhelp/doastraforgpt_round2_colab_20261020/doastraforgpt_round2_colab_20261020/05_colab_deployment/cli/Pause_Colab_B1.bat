@echo off
echo Requests pause for the exact B1 qualification. It will close incomplete; it does not reset or retry.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0B1_Qualification.ps1" -Mode pause
pause
