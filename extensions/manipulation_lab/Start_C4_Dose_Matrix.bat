@echo off
chcp 65001 >nul
title Manipulation Lab - C4 Nested Dose Ladder
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run.ps1" c4-dose --launch
if errorlevel 1 pause
