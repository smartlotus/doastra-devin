param([ValidateSet('Start','Resume','Pause','Monitor','Status')][string]$Action='Monitor')
$ErrorActionPreference='Stop'
$N9Root=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location -LiteralPath $N9Root
# Reuse the unchanged project environment entrypoint in this process.
& (Join-Path $N9Root 'scripts/run.ps1') -Command status | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'Project environment/status preflight failed' }
$N9Python='C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe'
if ($Action -eq 'Monitor') {
    & $N9Python -B (Join-Path $N9Root 'scripts/n9_monitor.py')
} else {
    $N9Argument='--'+$Action.ToLowerInvariant()
    & $N9Python -B (Join-Path $N9Root 'scripts/n9_operations.py') $N9Argument
}
exit $LASTEXITCODE
