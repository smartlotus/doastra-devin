@echo off
setlocal
if "%~1"=="" (
  echo Usage: Resume_CubePlace_Memory.bat "absolute operation path"
  pause
  exit /b 2
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\cubeplace_control.ps1" -Action resume -Operation "%~1" -Execute
set "TaskExitCode=%ERRORLEVEL%"
pause
exit /b %TaskExitCode%
