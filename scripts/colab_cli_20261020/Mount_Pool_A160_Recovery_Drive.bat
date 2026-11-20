@echo off
title PushT MAINLINE A160 RECOVERY CPU - Google Drive authorization
echo This window belongs ONLY to the one authorized replacement CPU VM.
echo Open the current Google URL below, grant access, return HERE and press Enter.
call "%~dp0Colab_CLI.bat" drivemount -s pusht-mainline-pool-a160-recovery-cpu-20261021
echo.
echo Drive command finished. This window does not control the research worker.
pause
