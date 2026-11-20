param([ValidateSet('Launch','Worker','Status','Monitor','Pause','Resume')][string]$Action='Status')
$ErrorActionPreference='Stop'
$canRoot=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$canBase='C:\Users\28389\anaconda3\python.exe'
$canScript=Join-Path $canRoot 'reports/branch3_can_20261020/prepare_environment_offline_candidate_v3.py'
if ($Action -in @('Launch','Resume')) {
  $canStatePath=Join-Path $canRoot 'runs/branch3_can_offline_candidate_20261020_v3/PROGRESS.json'
  $canState=Get-Content -LiteralPath $canStatePath -Raw | ConvertFrom-Json
  $canExpected=if ($Action -eq 'Launch') {'PREPARED'} else {'PAUSED'}
  if ($canState.status -ne $canExpected) { throw "Expected $canExpected; actual $($canState.status). No duplicate or terminal replay." }
  if (Test-Path -LiteralPath (Join-Path $canRoot 'STOP')) { throw 'Project STOP is present.' }
  if ($canState.owner) {
    $canOldProcess=Get-Process -Id ([int]$canState.owner.pid) -ErrorAction SilentlyContinue
    if ($canOldProcess) {
      $canOldCreated=([DateTimeOffset]$canOldProcess.StartTime.ToUniversalTime()).ToUnixTimeMilliseconds()/1000.0
      if ([Math]::Abs($canOldCreated-[double]$canState.owner.created) -lt 0.01) { throw 'Exact prior owner remains live; wait for its exit before dispatch.' }
    }
  }
  $canWorkerAction=if ($Action -eq 'Launch') {'worker'} else {'resume'}
  $canCommand='"'+$canBase+'" -u -B "'+$canScript+'" '+$canWorkerAction
  $canGeneration=if ($Action -eq 'Launch') {'0'} else {[string]$canState.pause_generation}
  $canReservation=Join-Path (Split-Path -Parent $canStatePath) ('DISPATCH_RESERVATION_'+$canGeneration+'.json')
  $canReservationStream=[IO.File]::Open($canReservation,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::Read)
  try {
    $canReservationBytes=[Text.UTF8Encoding]::new($false).GetBytes((@{action=$Action;generation=$canGeneration;requested_utc=[DateTime]::UtcNow.ToString('o')}|ConvertTo-Json -Compress))
    $canReservationStream.Write($canReservationBytes,0,$canReservationBytes.Length)
  } finally { $canReservationStream.Dispose() }
  $canRequest=Join-Path $canRoot ('.runtime/branch3_can_offline_candidate_20261020_v3/REQUEST_'+$Action+'_'+[DateTime]::UtcNow.Ticks+'.json')
  [IO.File]::WriteAllText($canRequest,(@{command_line=$canCommand;project_root=$canRoot}|ConvertTo-Json -Compress),[Text.UTF8Encoding]::new($false))
  & (Join-Path $canRoot 'tools/research_wait/detach.ps1') -Request $canRequest
  exit $LASTEXITCODE
}
& $canBase -u -B $canScript $Action.ToLowerInvariant()
exit $LASTEXITCODE
