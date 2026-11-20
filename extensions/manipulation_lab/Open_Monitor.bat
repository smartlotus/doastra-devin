@echo off
chcp 65001 >nul
title Manipulation Lab - Read-only Monitor
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run.ps1" monitor
if errorlevel 1 pause
