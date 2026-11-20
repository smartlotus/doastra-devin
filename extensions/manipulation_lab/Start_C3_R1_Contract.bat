@echo off
chcp 65001 >nul
title Manipulation Lab - C3 R1 Task-Reference Contract
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run.ps1" r1-pilot
if errorlevel 1 pause
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run.ps1" r1-report
if errorlevel 1 pause
