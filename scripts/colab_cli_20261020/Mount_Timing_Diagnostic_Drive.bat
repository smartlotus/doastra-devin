@echo off
title PushT MAINLINE timing diagnostic CPU - Google Drive authorization
echo Only for the newly authorized timing diagnostic VM. Open the shown Google link, grant Drive access, return here and press Enter.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Colab_Timing_CLI.ps1" drivemount -s pusht-mainline-timing-diagnostic-cpu-20261021
echo.
pause
