param([ValidateSet('Status','Monitor','Pause','Resume')][string]$Action='Status')
$ErrorActionPreference='Stop'
$geometryRoot=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$geometryRun=Join-Path $geometryRoot 'runs/relative_geometry_io_recovery_20261018'
$geometryEntry=Join-Path $geometryRoot 'scripts/run.ps1'
$geometryModule='research.relative_geometry_io_recovery_20261018'
if($Action -eq 'Resume') {
    if(Test-Path (Join-Path $geometryRun 'owner.json')) { throw 'Existing owner: inspect exact process before resume.' }
    $geometryBudget=Get-Content (Join-Path $geometryRun 'BUDGET.json') -Raw | ConvertFrom-Json
    if($geometryBudget.status -ne 'PAUSED' -or $geometryBudget.pending -or $geometryBudget.session_open) { throw 'Only an exact clean PAUSED run may resume.' }
    $geometryLogs=Join-Path $geometryRoot '.runtime/relative_geometry_io_recovery_20261018'
    $geometryLog=Join-Path $geometryLogs ('Resume-'+[DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfff')+'.log')
    $geometryLine='powershell.exe -WindowStyle Hidden -NoProfile -ExecutionPolicy Bypass -Command "& '''+$geometryEntry+''' fte-module '+$geometryModule+' run *> '''+$geometryLog+'''; exit $LASTEXITCODE"'
    $geometryReply=Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$geometryLine;CurrentDirectory=$geometryRoot}
    if($geometryReply.ReturnValue -ne 0) { throw 'WMI resume refused' }
    [ordered]@{status='DISPATCHED_NOT_COMPLETION';pid=$geometryReply.ProcessId;log=$geometryLog;run=$geometryRun} | ConvertTo-Json
} else {
    $geometryCommand=@{Status='status';Monitor='monitor';Pause='pause'}[$Action]
    & $geometryEntry fte-module $geometryModule $geometryCommand
    exit $LASTEXITCODE
}
