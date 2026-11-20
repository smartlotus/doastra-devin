param([ValidateSet('launch','resume','pause','status','monitor')][string]$Action='status')
$ErrorActionPreference='Stop'
$taskRoot=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location -LiteralPath $taskRoot
$taskArgs=@('fte-module','research.p1_closeout.pipeline','paired-state-penalty',$Action)
if($Action -in @('launch','resume')) { $taskArgs+=@('--user-note','User supplemental-experiment goal and continuation authorize the fixed saved-data matched-penalty control; no new rollout, teacher, actor or encoder update.') }
& (Join-Path $taskRoot 'scripts/run.ps1') @taskArgs
exit $LASTEXITCODE
