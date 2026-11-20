param([ValidateSet('compile','prepare','launch','pause','resume','monitor','status','evaluate','rehearsal')][string]$Action='status')
$ErrorActionPreference='Stop'
$taskRoot=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location -LiteralPath $taskRoot
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$taskRoot/scripts/run.ps1" fte-module research.p1_closeout.pipeline action-effect $Action --user-note "Active publication Goal authorizes bounded CUDA:0 offline action-effect prototype"
exit $LASTEXITCODE
