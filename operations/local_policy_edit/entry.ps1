param([ValidateSet('compile','rehearsal','prepare','launch','pause','resume','monitor','status','audit')][string]$Action='status',[switch]$Once)
$ErrorActionPreference='Stop'
$taskRoot=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$taskArgs=@('fte-module','research.p1_closeout.pipeline','local-edit',$Action)
if($Once){$taskArgs+='--once'}
if($Action -in @('launch','resume')){$taskArgs+=@('--user-note','Manual user BAT instruction for exact local policy edit pilot')}
& (Join-Path $taskRoot 'scripts/run.ps1') @taskArgs
exit $LASTEXITCODE
