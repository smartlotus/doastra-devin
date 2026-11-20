@echo off
title PushT MAINLINE readback CPU - Google Drive authorization
echo MAINLINE ONLY: pusht-mainline-reconcile-cpu-20261021
echo Open the Google authorization URL printed below in your browser.
echo Complete the Google permission page, return HERE, then press Enter.
echo No collection or training runs in this window.
call "%~dp0Colab_CLI.bat" drivemount -s pusht-mainline-reconcile-cpu-20261021
echo.
echo Drive mount command finished. Tell the execution chat the displayed result.
pause
