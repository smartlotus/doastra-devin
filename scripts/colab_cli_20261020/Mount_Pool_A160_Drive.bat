@echo off
title PushT MAINLINE A160 CPU - Google Drive authorization
echo This window belongs ONLY to pusht-mainline-pool-a160-cpu-20261021.
echo Open the Google URL below, grant access, return HERE and press Enter.
call "%~dp0Colab_CLI.bat" drivemount -s pusht-mainline-pool-a160-cpu-20261021
echo.
echo Report the actual mount result to the execution chat.
pause
