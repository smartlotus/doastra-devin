param([ValidateSet('Run','Status','Resources')][string]$Action='Status')
$ErrorActionPreference='Stop'
$ProjectRoot=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location -LiteralPath $ProjectRoot
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONNOUSERSITE='1'
$env:PYTHONUTF8='1'
$PythonExe='C:/Users/28389/Desktop/lerobot/so101-workspace/envs/so101/python.exe'
& $PythonExe -u -B -m research.smolvla_training_smoke_20261018 $Action.ToLowerInvariant()
exit $LASTEXITCODE
