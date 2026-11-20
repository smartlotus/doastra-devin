@echo off
setlocal
echo CubePlace CP1-CP3: four fixed trainings, at most 108 episodes, four active hours.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\cubeplace_control.ps1" -Action launch -Execute
set "TaskExitCode=%ERRORLEVEL%"
pause
exit /b %TaskExitCode%
