param([ValidateSet('prepare','launch','pause','resume','monitor','status','rehearsal')][string]$Action='status')
$ErrorActionPreference='Stop'
$taskRoot=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location -LiteralPath $taskRoot
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$taskRoot/scripts/run.ps1" fte-module research.p1_closeout.pipeline encoder-control $Action --user-note "User2026-10-13 explicitly requests same-structure encoder control, stage-one empirical paper closeout, then separate method innovation"
exit $LASTEXITCODE
