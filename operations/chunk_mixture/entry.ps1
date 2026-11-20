param([ValidateSet('rehearsal','diagnose','materialize','prepare','launch','pause','resume','monitor','status','audit')][string]$Action='status',[switch]$Once)
$ErrorActionPreference='Stop'
$taskRoot=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location -LiteralPath $taskRoot
$extra=@()
if ($Once) {$extra+='--once'}
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$taskRoot/scripts/run.ps1" fte-module research.p1_closeout.pipeline g1-noise $Action --user-note "Active publication Goal authorizes fixed G1 Gaussian-noise-removal comparison" @extra
exit $LASTEXITCODE
