@echo off
cd /d "%~dp0"
if "%~1"=="" (
  echo Usage: Rollback_HZ_Bypass.bat "absolute receipt path from Apply_HZ_Bypass"
  pause
  exit /b 1
)
python guard.py rollback-hz-bypass --receipt "%~1"
pause
