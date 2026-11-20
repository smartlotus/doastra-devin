@echo off
chcp 65001 >nul
title Manipulation Lab - Time Estimates
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run.ps1" estimate
pause
