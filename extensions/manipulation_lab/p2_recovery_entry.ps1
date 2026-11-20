param([ValidateSet('preview','resume','pause','status','monitor')][string]$Action='preview',[switch]$Execute)
$ErrorActionPreference='Stop'
$LabRoot=$PSScriptRoot
$PythonExe=Join-Path $LabRoot '.venv-train/Scripts/python.exe'
if(-not(Test-Path -LiteralPath $PythonExe)){throw 'Missing existing branch Python runtime'}
$env:PYTHONPATH=Join-Path $LabRoot 'src';$env:PYTHONUTF8='1';$env:PYTHONDONTWRITEBYTECODE='1';$env:PYTHONNOUSERSITE='1'
$argsToSend=@($Action);if($Execute){$argsToSend+='--execute'}
& $PythonExe -u -B (Join-Path $LabRoot 'p2_recovery_adapter.py') @argsToSend
exit $LASTEXITCODE
