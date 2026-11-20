param([ValidateSet('prepare','launch','pause','resume','monitor','status','audit','rehearsal','gpu-probe')][string]$Action='status')
$ErrorActionPreference='Stop'
$taskRoot=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location -LiteralPath $taskRoot
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$taskRoot/scripts/run.ps1" fte-module research.p1_closeout.pipeline shared-cut $Action --user-note "Active publication Goal authorizes bounded shared-cut first-command experiment on verified NVIDIA discrete GPU"
exit $LASTEXITCODE
