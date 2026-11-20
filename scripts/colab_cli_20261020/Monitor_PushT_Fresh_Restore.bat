@echo off
title PushT MAINLINE fresh T4 recovery - READ ONLY - Q closes display only
cd /d "%~dp0..\.."
python -B -m research.pusht_fresh_restore_20261022.status --watch
