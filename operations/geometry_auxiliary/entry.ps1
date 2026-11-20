param([ValidateSet('Prepare','Launch','Pause','Resume','Status','Monitor','CPUChecks')][string]$Action='Status')
$ErrorActionPreference='Stop'
$auxRoot=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$auxRun=Join-Path $auxRoot 'runs/geometry_auxiliary_baseline_20261018'
$auxEntry=Join-Path $auxRoot 'scripts/run.ps1'
$auxModule='research.geometry_auxiliary_20261018'
if($Action -in @('Launch','Resume')) {
    if(Test-Path (Join-Path $auxRun 'owner.json')) { throw 'An owner record exists; inspect PID and creation time before control.' }
    $auxBudget=Get-Content (Join-Path $auxRun 'BUDGET.json') -Raw | ConvertFrom-Json
    $auxExpected=if($Action -eq 'Launch'){'PREPARED'}else{'PAUSED'}
    if($auxBudget.status -ne $auxExpected -or $auxBudget.pending -or $auxBudget.session_open) { throw 'Expected exact clean prepared/paused state, with no UNKNOWN unit.' }
    $auxLogs=Join-Path $auxRoot '.runtime/geometry_auxiliary_baseline_20261018'
    New-Item -ItemType Directory -Force -Path $auxLogs | Out-Null
    $auxLog=Join-Path $auxLogs ($Action+'-'+[DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfff')+'.log')
    $auxCommand=if($Action -eq 'Launch'){'run'}else{'resume'}
    $auxLine='powershell.exe -WindowStyle Hidden -NoProfile -ExecutionPolicy Bypass -Command "& '''+$auxEntry+''' fte-module '+$auxModule+' '+$auxCommand+' *> '''+$auxLog+'''; exit $LASTEXITCODE"'
    $auxReply=Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$auxLine;CurrentDirectory=$auxRoot}
    if($auxReply.ReturnValue -ne 0) { throw 'Native process creation refused.' }
    [ordered]@{status='DISPATCHED_NOT_COMPLETION';pid=$auxReply.ProcessId;run=$auxRun;log=$auxLog} | ConvertTo-Json
} else {
    $auxCommand=@{Prepare='prepare';Pause='pause';Status='status';Monitor='monitor';CPUChecks='cpu-checks'}[$Action]
    & $auxEntry fte-module $auxModule $auxCommand
    exit $LASTEXITCODE
}
