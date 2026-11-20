param([ValidateSet('Launch','QualifyNative','Pause','Resume','Monitor','Status')][string]$Action='Status',[switch]$Once)
$ErrorActionPreference='Stop'
$b2Root=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$b2Map=@{Launch='launch';QualifyNative='qualify-native';Pause='pause';Resume='resume';Monitor='monitor';Status='status'}
$b2Args=@($b2Map[$Action])
if($Once){$b2Args+='--once'}
& (Join-Path $b2Root 'scripts/run.ps1') fte-module research.branch2_cubelift.control @b2Args
exit $LASTEXITCODE
