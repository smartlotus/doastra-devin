@echo off
setlocal
chcp 65001 >nul
set "LAB=%~dp0"
cd /d "%LAB%"
title D1 pause request - revision r2
if not exist "%LAB%.runtime\d1" mkdir "%LAB%.runtime\d1"
echo {"reason": "operator pause, r2 honours it at the next probe"} > "%LAB%.runtime\d1\STOP"
echo [OK] Pause requested. The r2 driver checks the marker on every resource probe, so a waiting
echo worker is released within one poll interval instead of after the whole retry budget.
pause
