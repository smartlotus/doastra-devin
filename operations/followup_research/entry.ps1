param([ValidateSet('all','g2','g3','g4')][string]$Phase='all',[ValidateSet('Prepare','Launch','Resume','Pause','Monitor','Status')][string]$Action='Status')
$ErrorActionPreference='Stop'
$ProjectRoot=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location -LiteralPath $ProjectRoot
$Runtime=Join-Path $ProjectRoot 'scripts/run.ps1'
Write-Host "Prepared follow-up research: $Phase"
Write-Host 'G1 baseline -> G2 structured error/contact-phase mechanisms -> evidence-gated G3 weighting -> gated native CubePlace G4 learning/confirmation.'
Write-Host 'Completed P1 is read-only. Negative or unresolved gates close that version; no sample/seed/budget expansion. No physical robot or RL.'
Write-Host 'Stage allowances: G1 <=12h, G2 <=12h, G3 <=12h if admitted, G4 <=37h if admitted; <=73h upper allocation, not a duration prediction.'
switch ($Action) {
 'Prepare' { & $Runtime fte-module research.p1_closeout.pipeline followup prepare }
 'Launch' { & $Runtime fte-module research.p1_closeout.pipeline followup launch --phase $Phase --detach --user-note "User manually clicked $Phase follow-up Launch; authorize the registered stage/conditional chain only." }
 'Resume' { & $Runtime fte-module research.p1_closeout.pipeline followup resume --phase $Phase --detach --user-note "User manually resumed the exact $Phase follow-up run with its original cumulative budget." }
 'Pause' { & $Runtime fte-module research.p1_closeout.pipeline followup pause --phase $Phase }
 'Monitor' { & $Runtime fte-module research.p1_closeout.pipeline followup monitor --phase $Phase }
 'Status' { & $Runtime fte-module research.p1_closeout.pipeline followup status --phase $Phase }
}
$TaskExit=$LASTEXITCODE
if ($TaskExit -eq 0 -and $Action -in @('Launch','Resume')) {
 Start-Process -FilePath 'powershell.exe' -WorkingDirectory $ProjectRoot -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-NoExit','-File','operations\followup_research\entry.ps1','-Phase',$Phase,'-Action','Monitor') -WindowStyle Normal | Out-Null
}
exit $TaskExit
