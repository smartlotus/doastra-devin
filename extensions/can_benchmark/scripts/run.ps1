param([ValidateSet('Launch','Status','Monitor','Pause','Resume')][string]$Action='Status')
$ErrorActionPreference='Stop'
$canProject=Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
$canNativeHost=Join-Path $canProject 'reports/branch3_can_20261020/native_host.py'
Write-Host 'Can / B3: fixed two-training-demo native interface qualification'
Write-Host 'No student training or full-task evaluation; existing campaign ownership and STOP apply.'
& 'C:\Users\28389\anaconda3\python.exe' -u -B $canNativeHost $Action.ToLowerInvariant()
exit $LASTEXITCODE
