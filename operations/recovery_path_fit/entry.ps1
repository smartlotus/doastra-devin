param([ValidateSet('native','prepare','launch','resume','pause','status','monitor','audit')][string]$Action='status', [string]$UserNote='', [string]$NativeId='v1')
$ErrorActionPreference='Stop'
$taskRoot=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location -LiteralPath $taskRoot
$taskArgs=@('fte-module','research.p1_closeout.pipeline','recovery-path-fit',$Action)
if($Action -eq 'native' -or $Action -eq 'prepare') { $taskArgs+=@('--native-id',$NativeId) }
if($Action -in @('launch','resume')) {
  if(-not $UserNote) { $UserNote='Manual BAT operator instructs the frozen four-head/eight-cache-input CUDA diagnostic; at most32 H6 outputs,120s,zero training/query/reset/rollout.' }
  $taskArgs+=@('--user-note',$UserNote)
}
& (Join-Path $taskRoot 'scripts/run.ps1') @taskArgs
exit $LASTEXITCODE
