param([ValidateSet('preview','launch','pause','resume','monitor','status')][string]$Action='preview', [string]$Operation, [switch]$Execute)
$ErrorActionPreference='Stop'
$Arguments=@($Action)
if ($Operation) { $Arguments+=@('--operation',$Operation) }
if ($Execute) { $Arguments+='--execute' }
& (Join-Path $PSScriptRoot 'run.ps1') -Command placement-provenance-control -Rest $Arguments
exit $LASTEXITCODE
