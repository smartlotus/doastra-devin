param([ValidateSet('launch','resume','pause','status','monitor')][string]$Action='status')
$ErrorActionPreference='Stop'
$taskRoot=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location -LiteralPath $taskRoot
$taskArgs=@('fte-module','research.p1_closeout.pipeline','paired-state-probe',$Action)
if($Action -in @('launch','resume')) { $taskArgs+=@('--user-note','User continuation authorizes the frozen saved-data three-input diagnostic; zero new rollouts, teacher queries or actor/encoder updates.') }
& (Join-Path $taskRoot 'scripts/run.ps1') @taskArgs
exit $LASTEXITCODE
