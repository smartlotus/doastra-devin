@echo off
setlocal
chcp 65001 >nul
set "LAB_ROOT=%~dp0"
set "PYTHONPATH=%LAB_ROOT%src"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONUTF8=1"
cd /d "%LAB_ROOT%"

echo CubePlace branch: bounded engineering microprofile only.
echo Two arms, up to 20 updates and 60 active seconds each; 180-second whole window.
echo This launcher does not start a new formal sampling-effect experiment.
echo.

if not exist "%LAB_ROOT%.venv-train\Scripts\python.exe" (
    echo Missing the existing branch training environment: .venv-train
    set "RUN_RC=3"
    goto finish
)

"%LAB_ROOT%.venv-train\Scripts\python.exe" -B "%LAB_ROOT%scripts\run_budget_microprofile.py" --spec "%LAB_ROOT%reports\training_budget_audit_20260924\timing_001\MICROPROFILE_SPEC.json" --launch
set "RUN_RC=%ERRORLEVEL%"

:finish
echo.
if "%RUN_RC%"=="0" (
    echo Engineering microprofile finished. Read reports\training_budget_audit_20260924\timing_001\MICROPROFILE.json
) else (
    echo Launcher stopped safely. Read the message above; no budget or resource gate was bypassed.
)
pause
exit /b %RUN_RC%
