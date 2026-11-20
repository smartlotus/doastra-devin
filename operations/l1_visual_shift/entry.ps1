param([ValidateSet('Start','Resume','Pause','Status','Monitor','Prepare')][string]$Action='Status')
$ErrorActionPreference='Stop'
$ProjectRoot=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location -LiteralPath $ProjectRoot
# Reuse the unchanged project environment entrypoint in this process.
& (Join-Path $ProjectRoot 'scripts/run.ps1') -Command status | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'Project environment/status preflight failed' }
$PythonExe='C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe'
if ($Action -eq 'Monitor') {
    & $PythonExe -B (Join-Path $ProjectRoot 'scripts/l1_visual_shift_monitor.py')
} else {
    $Argument='--'+$Action.ToLowerInvariant()
    if ($Action -eq 'Start') { $Argument='--start' }
    & $PythonExe -B (Join-Path $ProjectRoot 'scripts/l1_visual_shift_operations.py') $Argument
}
exit $LASTEXITCODE
