param([ValidateSet('rehearsal','prepare','launch','pause','resume','status','monitor')][string]$Action='status')
$ErrorActionPreference='Stop'
$taskRoot=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location -LiteralPath $taskRoot
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$taskRoot/scripts/run.ps1" fte-module research.p1_closeout.pipeline g1-fte-reference $Action --user-note "User2026-10-13 authorizes continued method research after stage-one closeout; fixed40-episode same-pool FTE baseline calibration"
exit $LASTEXITCODE
