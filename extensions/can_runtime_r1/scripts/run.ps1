param([ValidateSet('Prepare','Compile','Status','Monitor','Pause')][string]$Action='Status')
$ErrorActionPreference='Stop'
$canR1Root=Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
$canR1Script=Join-Path $canR1Root 'reports/branch3_runtime_compile_r1/runtime_probe.py'
& 'C:\Users\28389\anaconda3\python.exe' -u -B $canR1Script $Action.ToLowerInvariant()
exit $LASTEXITCODE
