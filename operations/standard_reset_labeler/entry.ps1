param([ValidateSet('Prepare','Launch','Monitor','Status','Stop','Verify')][string]$Action='Status')
$ErrorActionPreference='Stop'
$stdRoot=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
& (Join-Path $stdRoot 'scripts/run.ps1') fte-module research.standard_reset_labeler.cli $Action.ToLowerInvariant()
exit $LASTEXITCODE
