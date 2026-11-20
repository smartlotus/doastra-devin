' Resume the frozen student campaign OUTSIDE the ZCode session tree.
' Explorer/wscript-spawned processes are children of the user shell and
' survive ZCode app restarts. run.ps1 supplies the full runtime environment
' (caches, PYTHONPATH, offline flags) exactly as every other entry point does.
' cmd /c is required for the >> redirection to be parsed.
Set sh = CreateObject("WScript.Shell")
sh.CurrentDirectory = "C:\Users\28389\Desktop\doastraforgpt"
sh.Run "cmd /c powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run.ps1 student-launch --confirm RELAUNCH --config configs\student.json --run runs\student_campaign_20260910_095428_89133ce2 >> .runtime\resume_logs\auto_launch.log 2>&1", 0, False
