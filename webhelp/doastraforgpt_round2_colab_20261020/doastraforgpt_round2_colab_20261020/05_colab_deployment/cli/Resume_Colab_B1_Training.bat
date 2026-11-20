@echo off
echo Only resumes a clean PAUSED exact run and its recorded COMMITTED generation.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Training.ps1" -Mode resume
pause
