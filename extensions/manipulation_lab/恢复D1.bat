@echo off
chcp 65001 >nul
title D1 - Resume
set "PYTHONPATH=%~dp0src"
set "PY=%~dp0.venv-train\Scripts\python.exe"
if exist "%~dp0.runtime\d1\STOP" del "%~dp0.runtime\d1\STOP"
echo [INFO] D1 resume: re-invoke the pool driver; completed seeds are skipped,
echo        pending second-windows continue, discarded seeds stay discarded.
choice /c 12 /m "Resume which pool (1=pool1 881xxx, 2=pool2 882xxx)"
if errorlevel 2 goto p2
"%PY%" -B scripts\run_d1_deepline_arm_20260928.py d1_pool1
goto done
:p2
"%PY%" -B scripts\run_d1_deepline_arm_20260928.py d1_pool2
:done
echo.
echo === D1 resumed run finished. ===
pause
