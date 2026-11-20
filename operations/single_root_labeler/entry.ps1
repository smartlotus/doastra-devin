param([ValidateSet('Prepare','Launch','Monitor','Status','Stop','Verify')][string]$Action='Status')
$ErrorActionPreference='Stop'
$singleRoot=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
& (Join-Path $singleRoot 'scripts/run.ps1') fte-module research.single_root_labeler.cli $Action.ToLowerInvariant()
exit $LASTEXITCODE
