param([ValidateSet('prepare','launch','pause','resume','monitor','status','audit','rehearsal')][string]$Action='status')
$ErrorActionPreference='Stop'
$taskRoot=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location -LiteralPath $taskRoot
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$taskRoot/scripts/run.ps1" fte-module research.p1_closeout.pipeline temporal-edit $Action --user-note "User BAT or active publication Goal authorized this bounded temporal selection experiment"
exit $LASTEXITCODE
