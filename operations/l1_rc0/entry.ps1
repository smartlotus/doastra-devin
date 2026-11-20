param([ValidateSet('Start','Resume','Pause','Status','Prepare','Prefix')][string]$Action='Status')
$ErrorActionPreference='Stop'
$ProjectRoot=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location -LiteralPath $ProjectRoot
# Reuse the unchanged project environment entrypoint in this process.
& (Join-Path $ProjectRoot 'scripts/run.ps1') -Command status | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'Project environment/status preflight failed' }
$PythonExe='C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe'
$Script=Join-Path $ProjectRoot 'scripts/l1_rc0_operations.py'
if ($Action -eq 'Prepare') {
    & $PythonExe -B $Script --prepare
} elseif ($Action -eq 'Prefix') {
    & $PythonExe -B $Script --prefix-only
} else {
    $Argument='--'+$Action.ToLowerInvariant()
    & $PythonExe -B $Script $Argument
}
exit $LASTEXITCODE
