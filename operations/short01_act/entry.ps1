param([ValidateSet('Launch','Resume','Pause','Monitor','Status')][string]$Action='Status')
$ErrorActionPreference='Stop'
$shortRoot=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$shortRun=Join-Path $shortRoot 'runs/short01_act_formal_20261017'
$shortEntry=Join-Path $shortRoot 'scripts/run.ps1'
$shortModule='research.short01_act_formal_20261017'
if($Action -in @('Launch','Resume')) {
    if(Test-Path (Join-Path $shortRun 'owner.json')) { throw 'Owner exists. Inspect Status before dispatching.' }
    if($Action -eq 'Launch' -and (Test-Path (Join-Path $shortRun 'BUDGET.json'))) { throw 'Existing run. Use Resume for a clean pause.' }
    if($Action -eq 'Resume') {
        $shortBudget=Get-Content (Join-Path $shortRun 'BUDGET.json') -Raw | ConvertFrom-Json
        if($shortBudget.status -ne 'PAUSED' -or $shortBudget.session_open -or $shortBudget.pending) { throw 'Resume requires clean PAUSED state.' }
    }
    $shortLogs=Join-Path $shortRoot '.runtime/short01_act_formal_20261017'
    New-Item -ItemType Directory -Force -Path $shortLogs | Out-Null
    $shortLog=Join-Path $shortLogs ($Action+'-'+[DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfff')+'.log')
    $shortCommand=if($Action -eq 'Launch'){'run'}else{'resume'}
    $shortLine='powershell.exe -WindowStyle Hidden -NoProfile -ExecutionPolicy Bypass -Command "& '''+$shortEntry+''' fte-module '+$shortModule+' '+$shortCommand+' *> '''+$shortLog+'''; exit $LASTEXITCODE"'
    $shortReply=Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$shortLine;CurrentDirectory=$shortRoot}
    if($shortReply.ReturnValue -ne 0) { throw ('WMI rejected dispatch: '+$shortReply.ReturnValue) }
    [ordered]@{status='DISPATCHED_NOT_COMPLETION';pid=$shortReply.ProcessId;log=$shortLog;run=$shortRun} | ConvertTo-Json
} else {
    $shortCommand=@{Pause='pause';Monitor='monitor';Status='status'}[$Action]
    & $shortEntry fte-module $shortModule $shortCommand
    exit $LASTEXITCODE
}
