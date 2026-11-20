@echo off
setlocal
if "%~1"=="" (
  echo Usage: Confirm_CubePlace_Memory.bat "absolute development operation path"
  pause
  exit /b 2
)
echo CubePlace CP4: original four models, at most 200 episodes, two active hours.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\cubeplace_control.ps1" -Action confirm -Operation "%~1" -Execute
set "TaskExitCode=%ERRORLEVEL%"
pause
exit /b %TaskExitCode%
