param([Parameter(Mandatory=$true)][string]$Request,[Parameter(Mandatory=$true)][string]$EvidenceDirectory)
. (Join-Path $PSScriptRoot 'request_evidence.ps1')
$Result = Invoke-P3ARequestEvidence -Request $Request -EntryScript (Join-Path $PSScriptRoot 'fixture_entry.ps1') -EvidenceDirectory $EvidenceDirectory
exit $Result
