@echo off
setlocal
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
"C:/Users/28389/Desktop/lerobot/so101-workspace/envs/so101/python.exe" -u -B "C:\Users\28389\Desktop\doastraforgpt\reports\branch1_cubeplace_20261019\corrective_monitor.py"
if errorlevel 1 pause
