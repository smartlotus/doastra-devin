' Session-independent launcher for the N2 diagnostic.
' Spawned from N2.bat. wscript and its children are shell-owned, so they
' survive a ZCode application restart. Each worker is a detached hidden
' cmd writing to its own log; no console is required to stay open.
' Optional argument: the run directory (defaults to the registered name).
Set sh = CreateObject("WScript.Shell")
root = "C:\Users\28389\Desktop\doastraforgpt"
sh.CurrentDirectory = root
py = "C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe"
runArg = ""
If WScript.Arguments.Count > 0 Then runArg = " --run " & WScript.Arguments(0)
nWorkers = 2
For i = 0 To nWorkers - 1
  inner = """" & py & """ -B scripts\n2_diagnostic.py --worker " & i & " --n-workers " & nWorkers & runArg
  full = "cmd /c """ & inner & " > .runtime\n2_logs\worker" & i & ".log 2>&1"""
  sh.Run full, 0, False
  If i < nWorkers - 1 Then WScript.Sleep 15000   ' stagger init RAM peaks
Next
