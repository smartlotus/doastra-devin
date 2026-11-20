param([ValidateSet('prepare','check','launch','resume','pause','status','monitor')][string]$Action='status',[switch]$Once)
$ErrorActionPreference='Stop'
$TaskRoot=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$TaskArgs=@('fte-module','research.action_segment_probe',$Action)
if ($Once) {$TaskArgs+='--once'}
& (Join-Path $TaskRoot 'scripts/run.ps1') @TaskArgs
exit $LASTEXITCODE
