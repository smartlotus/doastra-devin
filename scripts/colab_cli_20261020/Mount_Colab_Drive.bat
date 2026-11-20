@echo off
title Google Colab CLI - Drive authorization
echo Mounting your Drive on pusht-mainline-env-cpu-20261020 only.
echo If Google requests authorization, open the displayed URL and approve it.
echo Return here and press Enter only when the program asks you to.
call "%~dp0Colab_CLI.bat" drivemount -s pusht-mainline-env-cpu-20261020
echo.
echo Drive mount command finished with exit code %errorlevel%.
pause
