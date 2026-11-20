' Session-independent N6 launcher: Explorer -> wscript -> run.ps1 chain.
' Detached from any chat session; closing the IDE or chat does not affect it.
Set sh = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
root = fso.GetParentFolderName(fso.GetParentFolderName(WScript.ScriptFullName))
sh.CurrentDirectory = root
sh.Run "powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run.ps1 n6 --launch", 0, False
sh.Run "powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run.ps1 n6-monitor", 1, False
