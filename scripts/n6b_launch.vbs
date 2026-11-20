' Session-independent N6b launcher: evaluation-only continuation of the frozen N6 group b.
' Detached from any chat session; closing the IDE or chat does not affect it.
Set sh = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
root = fso.GetParentFolderName(fso.GetParentFolderName(WScript.ScriptFullName))
sh.CurrentDirectory = root
sh.Run "powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run.ps1 n6b --watch", 1, False
sh.Run "powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run.ps1 n6b --launch", 0, False
