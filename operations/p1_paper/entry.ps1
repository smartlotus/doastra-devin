param([ValidateSet('Launch','LaunchP1Only','Pause','Resume','Monitor','Status','Prepare')][string]$Action='Status')
$ErrorActionPreference='Stop'
$ProjectRoot=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location -LiteralPath $ProjectRoot
$Runtime=Join-Path $ProjectRoot 'scripts/run.ps1'
$Run=Join-Path $ProjectRoot 'runs/p1_closeout_20261008'
Write-Host "Task: P1 paper closeout and conditional long-term research"
Write-Host "Run: $Run"
Write-Host "P1: 4 fixed BC trainings, 40 hold diagnostic episodes, 800 common-state episodes, 8 cost measurements, English paper."
Write-Host "Full plan additionally runs generative baselines, equal-RMS mechanisms, evidence-gated weighting and native CubePlace diagnostics."
switch ($Action) {
 'Launch' { & $Runtime fte-module research.p1_closeout.pipeline launch --run $Run --detach --user-note 'User manually clicked the full research-plan Launch BAT; execute the frozen plan and conditional branches.' }
 'LaunchP1Only' { & $Runtime fte-module research.p1_closeout.pipeline launch --run $Run --detach --p1-only --user-note 'User manually clicked the P1-only Launch BAT; execute the fixed P1 cycle.' }
 'Pause' { & $Runtime fte-module research.p1_closeout.pipeline pause --run $Run --user-note 'User requested a safe pause of this exact research-plan run.' }
 'Resume' { & $Runtime fte-module research.p1_closeout.pipeline resume --run $Run --detach --user-note 'User requested continuation of the exact frozen research-plan run.' }
 'Monitor' { & $Runtime fte-module research.p1_closeout.monitor --run $Run }
 'Status' { & $Runtime fte-module research.p1_closeout.pipeline status --run $Run }
 'Prepare' { & $Runtime fte-module research.p1_closeout.pipeline prepare }
}
exit $LASTEXITCODE
