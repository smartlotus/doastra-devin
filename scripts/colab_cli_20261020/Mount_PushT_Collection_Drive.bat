@echo off
title PushT MAINLINE collection CPU - Drive authorization
echo This window belongs ONLY to pusht-mainline-collect-cpu-20261020.
echo Authorize Drive for this new mainline VM using the Google URL below.
echo Return to this window and press Enter when requested.
call "%~dp0Colab_CLI.bat" drivemount -s pusht-mainline-collect-cpu-20261020
echo.
echo Mainline collection Drive command finished with exit code %errorlevel%.
pause
