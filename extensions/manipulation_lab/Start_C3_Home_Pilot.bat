@echo off
chcp 65001 >nul
title Manipulation Lab - C3 Home Pilot
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run.ps1" c3-pilot
if errorlevel 1 pause
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run.ps1" c3-report
if errorlevel 1 pause
