@echo off
chcp 65001 >nul
title Manipulation Lab - Manual Launch
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run.ps1" launch-menu
if errorlevel 1 pause
