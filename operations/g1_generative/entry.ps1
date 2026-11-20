param([ValidateSet('Prepare','Launch','Resume','Pause','Monitor','Status')][string]$Action='Status')
$ErrorActionPreference='Stop'
$ProjectRoot=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location -LiteralPath $ProjectRoot
$Runtime=Join-Path $ProjectRoot 'scripts/run.ps1'
$Run=Join-Path $ProjectRoot 'runs/g1_generative_20261009'
Write-Host 'G1: compact generative baseline; completed P1 is a read-only reference.'
Write-Host 'Scope: two 3000-update mixture heads; 20 new shared home states; 80 paired episodes; then report and STOP.'
Write-Host 'Stage caps: 2h per training, 4h per evaluation; at most 12h. These are caps, not predicted runtime.'
Write-Host "Run: $Run"
switch ($Action) {
 'Prepare' { & $Runtime fte-module research.p1_closeout.pipeline g1 prepare }
 'Launch' { & $Runtime fte-module research.p1_closeout.pipeline g1 launch --run $Run --detach --user-note 'User manually clicked G1 generative baseline Launch; authorize only the fixed G1 cycle.' }
 'Resume' { & $Runtime fte-module research.p1_closeout.pipeline g1 resume --run $Run --detach --user-note 'User manually clicked exact G1 run Resume; retain scope and cumulative budgets.' }
 'Pause' { & $Runtime fte-module research.p1_closeout.pipeline g1 pause --run $Run }
 'Monitor' { & $Runtime fte-module research.p1_closeout.pipeline g1 monitor --run $Run }
 'Status' { & $Runtime fte-module research.p1_closeout.pipeline g1 status --run $Run }
}
$TaskExit=$LASTEXITCODE
if ($TaskExit -eq 0 -and $Action -in @('Launch','Resume')) {
 # A manual launch opens an independent read-only monitor; it never controls the worker.
 Start-Process -FilePath 'powershell.exe' -WorkingDirectory $ProjectRoot -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-NoExit','-File','operations\g1_generative\entry.ps1','Monitor') -WindowStyle Normal | Out-Null
}
exit $TaskExit
