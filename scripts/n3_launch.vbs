Set sh = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
root = fso.GetParentFolderName(fso.GetParentFolderName(WScript.ScriptFullName))
sh.CurrentDirectory = root
sh.Run "powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run.ps1 n3 --launch", 0, False
sh.Run "powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run.ps1 n3-monitor", 1, False
