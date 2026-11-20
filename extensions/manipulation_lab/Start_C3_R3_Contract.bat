@echo off
chcp 65001 >nul
title Manipulation Lab - C3 R3 Object-Side Reference Contract
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run.ps1" r3-pilot
if errorlevel 1 pause
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run.ps1" r3-report
if errorlevel 1 pause
