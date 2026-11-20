param([ValidateSet('Prepare','Launch','Pause','Resume','Status','Monitor')][string]$Action='Status',[string]$UserNote='')
$ErrorActionPreference='Stop';$ProjectRoot=Split-Path -Parent (Split-Path -Parent $PSScriptRoot);Set-Location -LiteralPath $ProjectRoot
$PythonExe='C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe';$env:PYTHONPATH="$ProjectRoot;$(Join-Path $ProjectRoot 'src')";$env:PYTHONDONTWRITEBYTECODE='1';$env:PYTHONUTF8='1'
if($Action -eq 'Prepare'){& $PythonExe -B -m research.f4_learning.control prepare}
elseif($Action -eq 'Status'){& $PythonExe -B -m research.f4_learning.control status}
elseif($Action -eq 'Monitor'){& $PythonExe -B -m research.f4_learning.control monitor}
else {if([string]::IsNullOrWhiteSpace($UserNote)){ $UserNote='manual F4 action from BAT' }; & $PythonExe -B -m research.f4_learning.control $Action.ToLower() --user-note $UserNote}
exit $LASTEXITCODE
