param([ValidateSet('Prepare','Launch','Monitor','Status','Stop','Verify')][string]$Action='Status')
$ErrorActionPreference='Stop'
$labelerRoot=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
& (Join-Path $labelerRoot 'scripts/run.ps1') fte-module research.matched_labeler.cli $Action.ToLowerInvariant()
exit $LASTEXITCODE
