param(
  [ValidateSet('validate','status','monitor','launch','pause','resume')][string]$Action='status',
  [string]$Run='',
  [string]$Contract='',
  [switch]$Worker
)
$ErrorActionPreference='Stop'
$TaskRoot=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location -LiteralPath $TaskRoot
if(-not $Run){$Run=Join-Path $TaskRoot 'runs/student636_targeted_correction_20261015'}
$ResolvedRun=[System.IO.Path]::GetFullPath($Run)
if(-not $ResolvedRun.StartsWith($TaskRoot+[System.IO.Path]::DirectorySeparatorChar,[System.StringComparison]::OrdinalIgnoreCase)){
  throw 'Run must be inside this project.'
}
if(-not $Contract){
  $Manifest=Join-Path $ResolvedRun 'MANIFEST.json'
  $Frozen=Join-Path $TaskRoot 'plans/20261015_student636_targeted_correction/CONTRACT_FROZEN.json'
  if(Test-Path -LiteralPath $Manifest){$Contract=[string](Get-Content -LiteralPath $Manifest -Raw | ConvertFrom-Json).contract_path}
  elseif(Test-Path -LiteralPath $Frozen){$Contract=$Frozen}
  else{$Contract=Join-Path $TaskRoot 'plans/20261015_student636_targeted_correction/CONTRACT_DRAFT.json'}
}
$Runner=Join-Path $TaskRoot 'scripts/run.ps1'
if($Action -in @('validate','status','monitor')){
  & $Runner student636-points $Action --run $ResolvedRun --contract $Contract
  exit $LASTEXITCODE
}
if($Action -eq 'pause'){
  & $Runner student636-points pause --run $ResolvedRun --contract $Contract
  exit $LASTEXITCODE
}
# A confirmation string is never treated as authorization. The draft fails this
# check until a specific user instruction is recorded in a frozen contract.
& $Runner student636-points admit --run $ResolvedRun --contract $Contract
if($LASTEXITCODE -ne 0){exit $LASTEXITCODE}
if($Worker){
  & $Runner student636-points $Action --run $ResolvedRun --contract $Contract
  exit $LASTEXITCODE
}
New-Item -ItemType Directory -Path (Join-Path $ResolvedRun 'logs') -Force | Out-Null
$Stamp=[DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
$Log=Join-Path $ResolvedRun "logs/dispatch-$Stamp.log"
$Arguments=@('-NoProfile','-ExecutionPolicy','Bypass','-File',('"'+$PSCommandPath+'"'),'-Action',$Action,'-Run',('"'+$ResolvedRun+'"'),'-Contract',('"'+$Contract+'"'),'-Worker')
$Process=Start-Process -FilePath powershell.exe -ArgumentList $Arguments -WindowStyle Hidden -PassThru -RedirectStandardOutput $Log -RedirectStandardError ($Log+'.stderr')
$Process.Refresh()
@{pid=$Process.Id;created_utc=$Process.StartTime.ToUniversalTime().ToString('o');run=$ResolvedRun;log=$Log;action=$Action} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $ResolvedRun "DISPATCH_$Stamp.json") -Encoding utf8
Write-Host "Dispatched PID $($Process.Id). Exact run: $ResolvedRun. Log: $Log"
