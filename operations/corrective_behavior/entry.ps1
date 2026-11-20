param([ValidateSet('prepare','freeze','check','launch','resume','pause','status','monitor')][string]$Action='status',[switch]$Once)
$ErrorActionPreference='Stop'
$TaskRoot=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$TaskArgs=@('fte-module','research.corrective_behavior',$Action)
if ($Once) {$TaskArgs+='--once'}
& (Join-Path $TaskRoot 'scripts/run.ps1') @TaskArgs
exit $LASTEXITCODE
