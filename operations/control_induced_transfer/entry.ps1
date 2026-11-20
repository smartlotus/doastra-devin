param([ValidateSet('prepare','check','launch','resume','pause-main','status-main','monitor-main','prepare-native','freeze-native','validate-native','qualify','resume-native','pause','status','monitor')][string]$Action='status-main',[string]$AuthorizationSource='',[switch]$Once)
$ErrorActionPreference='Stop'
$taskRoot=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location -LiteralPath $taskRoot
$extra=@()
if ($AuthorizationSource) {$extra+=@('--authorization-source',$AuthorizationSource)}
if ($Once) {$extra+='--once'}
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$taskRoot/scripts/run.ps1" fte-module research.p1_closeout.pipeline control-induced-transfer $Action @extra
exit $LASTEXITCODE
