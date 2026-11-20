param([ValidateSet('Run','Continue','Resume','Prepare','Launch','Pause','Status','Monitor','Check','QualifyFirst','QualifySecond')][string]$Action='Status')
$ErrorActionPreference='Stop'
$ProjectRoot=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location -LiteralPath $ProjectRoot
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONNOUSERSITE='1'
$env:PYTHONUTF8='1'
$env:PYTHONPATH=Join-Path $ProjectRoot 'src'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
$PythonExe='C:/Users/28389/Desktop/lerobot/so101-workspace/envs/so101/python.exe'
if($Action -eq 'Run') { & $PythonExe -B -u -m research.smolvla_compact.worker run }
elseif($Action -eq 'Continue') { & $PythonExe -B -u -m research.smolvla_compact.worker resume }
elseif($Action -eq 'QualifyFirst') { & $PythonExe -B -u -m research.smolvla_compact.worker qualify-first }
elseif($Action -eq 'QualifySecond') { & $PythonExe -B -u -m research.smolvla_compact.worker qualify-second }
elseif($Action -eq 'Resume') { & $PythonExe -B -u -m research.smolvla_compact.ops resume }
else { & $PythonExe -B -u -m research.smolvla_compact.ops $Action.ToLowerInvariant() }
exit $LASTEXITCODE
