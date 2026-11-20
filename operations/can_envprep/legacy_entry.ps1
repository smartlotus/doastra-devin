param([ValidateSet('1','2','3')][string]$Version='1',[ValidateSet('Launch','Worker','Status','Monitor','Pause','Resume')][string]$Action='Status')
$ErrorActionPreference='Stop'
if ($Action -notin @('Status','Monitor')) {
  Write-Host "Can environment preparation lineage V$Version is CLOSED. Its records are preserved; no replay or control request was written. Use the explicitly named current recovery entry."
  exit 10
}
$legacyScript=if ($Version -eq '1') {'entry.ps1'} elseif ($Version -eq '2') {'entry_v2.ps1'} else {'entry_v3.ps1'}
& (Join-Path $PSScriptRoot $legacyScript) -Action $Action
exit $LASTEXITCODE
