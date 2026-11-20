param([ValidateSet('prepare','launch','pause','resume','monitor','status','rehearsal','audit')][string]$Action='status')
$ErrorActionPreference='Stop'
$taskRoot=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location -LiteralPath $taskRoot
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$taskRoot/scripts/run.ps1" fte-module research.p1_closeout.pipeline paired-effect $Action --user-note "Active publication Goal authorizes prospectively fixed paired-effect comparison"
exit $LASTEXITCODE
