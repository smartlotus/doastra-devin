@echo off
cd /d "%~dp0"
echo This restarts the UU host service and can disconnect remote users.
choice /c YN /n /m "Recover now? [Y/N] "
if errorlevel 2 exit /b 0
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0manage.ps1" -Action Recover
pause
