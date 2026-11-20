param([ValidateSet('prepare','check','launch','resume','pause','status','monitor')][string]$Action='status',[string]$AuthorizationSource='',[switch]$Once)
$ErrorActionPreference='Stop'
$taskRoot=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location -LiteralPath $taskRoot
$extra=@()
if ($AuthorizationSource) {$extra+=@('--authorization-source',$AuthorizationSource)}
if ($Once) {$extra+='--once'}
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$taskRoot/scripts/run.ps1" fte-module research.p1_closeout.pipeline control-transfer-teacher $Action @extra
exit $LASTEXITCODE
