param([ValidateSet('Start','Resume','Pause','Monitor','Status')][string]$Action='Status')
$ErrorActionPreference='Stop'
$N9Root=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location -LiteralPath $N9Root
# Reuse the unchanged project environment entrypoint in this process.
& (Join-Path $N9Root 'scripts/run.ps1') -Command status | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'Project environment/status preflight failed' }
$N9Python='C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe'
$Argument=switch ($Action) {
  'Monitor' { @('-B', (Join-Path $N9Root 'scripts/p1_monitor.py')) }
  default { @('-B', (Join-Path $N9Root 'scripts/p1_operations.py'), ('--'+$Action.ToLowerInvariant())) }
}
& $N9Python @Argument
exit $LASTEXITCODE
