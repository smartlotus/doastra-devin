param([ValidateSet('native','prepare','launch','pause','resume','status','monitor')][string]$Action='status')
$ErrorActionPreference='Stop'
$taskRoot=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location -LiteralPath $taskRoot
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$taskRoot/scripts/run.ps1" fte-module research.p1_closeout.pipeline nonlinear-geometry $Action --user-note 'User2026-10-13 authorizes continued saved-data method diagnosis after stage-one paper;fixed2000-update nonlinear probe only'
exit $LASTEXITCODE
