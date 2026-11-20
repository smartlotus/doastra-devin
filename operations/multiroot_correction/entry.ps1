param([ValidateSet('prepare','check','launch','resume','pause','status','monitor','audit')][string]$Action='status',[switch]$Once,[string]$Decision)
$ErrorActionPreference='Stop'
$TaskRoot=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$TaskArgs=@('fte-module','research.multiroot_correction',$Action)
if ($Once) {$TaskArgs+='--once'}
if ($Decision) {$TaskArgs+=@('--decision',$Decision)}
& (Join-Path $TaskRoot 'scripts/run.ps1') @TaskArgs
exit $LASTEXITCODE
