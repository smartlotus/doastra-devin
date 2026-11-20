@echo off
chcp 65001 >nul
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0operations\restore_observation\entry.ps1" -Action pause
set "TASK_EXIT=%ERRORLEVEL%"
echo.
echo C006 pause exit code: %TASK_EXIT%
pause
exit /b %TASK_EXIT%
