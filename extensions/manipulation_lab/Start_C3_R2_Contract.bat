@echo off
chcp 65001 >nul
title Manipulation Lab - C3 R2 Task-Reference Contract (corrected)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run.ps1" r2-pilot
if errorlevel 1 pause
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run.ps1" r2-report
if errorlevel 1 pause
