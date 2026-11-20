@echo off
title Google Colab CLI - project login
echo Sign in with the Google account that owns your Colab quota.
echo Open the Google URL below in your browser and approve access.
echo Paste the authorization code ONLY into this terminal, not into chat.
echo This login lists sessions; it does not create a VM or start training.
call "%~dp0Colab_CLI.bat" sessions
echo.
echo Login command finished with exit code %errorlevel%.
pause
