param([ValidateSet('Prepare','Launch','Resume','Monitor','Status','Stop','Verify')][string]$Action='Status')
$ErrorActionPreference='Stop'
$p3aRoot=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
& (Join-Path $p3aRoot 'scripts/run.ps1') fte-module research.p3a_data_scale.cli $Action.ToLowerInvariant()
exit $LASTEXITCODE
