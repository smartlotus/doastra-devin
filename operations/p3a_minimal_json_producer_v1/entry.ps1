param([ValidateSet('Launch','Pause','Resume','Status','Monitor')][string]$Action='Status')
$ErrorActionPreference='Stop'
$ProjectRoot=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$Map=@{Launch='launch';Pause='pause';Resume='resume';Status='status';Monitor='monitor'}
& (Join-Path $ProjectRoot 'scripts/run.ps1') fte-module research.p3a_minimal_json_producer_v1.cli $Map[$Action]
