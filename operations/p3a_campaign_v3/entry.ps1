param([ValidateSet('Prepare','Launch','Resume','Stop','Monitor','Status')][string]$Action='Status')
$ErrorActionPreference='Stop'
$p3Root=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
& (Join-Path $p3Root 'scripts/run.ps1') fte-module research.p3a_campaign_v3 $Action.ToLowerInvariant()
exit $LASTEXITCODE
