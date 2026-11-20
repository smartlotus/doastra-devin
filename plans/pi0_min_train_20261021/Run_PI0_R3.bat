@echo off
cd /d "%~dp0\..\.."
"C:\Users\28389\anaconda3\python.exe" -X utf8 -B -m research.pi0_min_train_20261021.runtime_r3.launch --binding plans/pi0_min_train_20261021/HOST_BINDING_R3_FINAL.json --ticket plans/pi0_min_train_20261021/PUBLIC_TICKET_R3.json
pause
