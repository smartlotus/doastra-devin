@echo off
setlocal
cd /d "%~dp0..\..\.."
if "%~1"=="" (
  echo Usage: Input_Status.bat ABSOLUTE_CAPSULE_DIRECTORY
  echo Read-only. This command never allocates a runtime.
) else (
  python -B -m research.mainline_input_ready_20261021.entry inspect --root "%~1"
)
pause
