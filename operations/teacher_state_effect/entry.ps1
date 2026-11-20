param([ValidateSet('status','launch')][string]$Action='status')
$ErrorActionPreference='Stop'
$TaskRoot=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location -LiteralPath $TaskRoot
$Run=Join-Path $TaskRoot 'runs/teacher_state_effect_20261014_r6'
if($Action -eq 'status'){
  & powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$TaskRoot/scripts/run.ps1" teacher-state-effect status --run $Run
} else {
  & powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$TaskRoot/scripts/run.ps1" teacher-state-effect launch --confirm Q1_TEACHER_STATE_20261014 --run $Run
}
exit $LASTEXITCODE
