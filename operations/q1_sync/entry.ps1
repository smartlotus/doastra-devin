param([ValidateSet('Prepare','Launch','Monitor','Status','Stop','Verify','CloseIncomplete')][string]$Action='Status')
$ErrorActionPreference='Stop'
$q1Root=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$q1Map=@{Prepare='prepare';Launch='launch';Monitor='monitor';Status='status';Stop='stop';Verify='verify';CloseIncomplete='close-incomplete'}
& (Join-Path $q1Root 'scripts/run.ps1') fte-module research.q1_sync.cli $q1Map[$Action]
exit $LASTEXITCODE
