param([ValidateSet('Prepare','Launch','Monitor','Status','Stop','Verify')][string]$Action='Status')
$ErrorActionPreference='Stop'
$scienceRoot=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
& (Join-Path $scienceRoot 'scripts/run.ps1') fte-module research.matched_labeler_science.cli $Action.ToLowerInvariant()
exit $LASTEXITCODE
