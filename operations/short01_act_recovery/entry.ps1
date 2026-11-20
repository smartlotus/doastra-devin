param([ValidateSet('Status','Monitor','Pause','Resume','Evaluate','ResumeEvaluation')][string]$Action='Status')
$ErrorActionPreference='Stop'
$recoveryRoot=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$recoveryRun=Join-Path $recoveryRoot 'runs/short01_act_recovery_20261017'
$recoveryEntry=Join-Path $recoveryRoot 'scripts/run.ps1'
if($Action -in @('Status','Monitor','Pause')) {
    $recoveryCommand=@{Status='status';Monitor='monitor';Pause='pause'}[$Action]
    & $recoveryEntry fte-module research.short01_act_recovery_20261017 $recoveryCommand
    exit $LASTEXITCODE
}
if(Test-Path (Join-Path $recoveryRun 'owner.json')) { throw 'Owner exists: inspect actual identity before any dispatch.' }
$recoveryBudget=Get-Content (Join-Path $recoveryRun 'BUDGET.json') -Raw | ConvertFrom-Json
if($recoveryBudget.pending -or $recoveryBudget.session_open) { throw 'Unclosed work is UNKNOWN; automatic replay is prohibited.' }
if($Action -eq 'Resume') {
    if($recoveryBudget.status -ne 'PAUSED') { throw 'Training resume requires a clean PAUSED state.' }
    $recoveryModule='research.short01_act_recovery_20261017';$recoveryCommand='resume'
} elseif($Action -eq 'Evaluate') {
    if($recoveryBudget.status -ne 'TRAINING_COMPLETE_BOTH_ENDPOINTS_SEALED') { throw 'Both5000 endpoints must complete before evaluation.' }
    $recoveryModule='research.short01_act_evaluation_20261017';$recoveryCommand='run'
} else {
    if($recoveryBudget.status -ne 'PAUSED_EVALUATION') { throw 'Evaluation resume requires clean PAUSED_EVALUATION.' }
    $recoveryModule='research.short01_act_evaluation_20261017';$recoveryCommand='resume'
}
$recoveryLogs=Join-Path $recoveryRoot '.runtime/short01_act_recovery_20261017'
New-Item -ItemType Directory -Force -Path $recoveryLogs | Out-Null
$recoveryLog=Join-Path $recoveryLogs ($Action+'-'+[DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfff')+'.log')
$recoveryLine='powershell.exe -WindowStyle Hidden -NoProfile -ExecutionPolicy Bypass -Command "& '''+$recoveryEntry+''' fte-module '+$recoveryModule+' '+$recoveryCommand+' *> '''+$recoveryLog+'''; exit $LASTEXITCODE"'
$recoveryReply=Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$recoveryLine;CurrentDirectory=$recoveryRoot}
if($recoveryReply.ReturnValue -ne 0) { throw ('Dispatch refused: '+$recoveryReply.ReturnValue) }
[ordered]@{status='DISPATCHED_NOT_COMPLETION';pid=$recoveryReply.ProcessId;log=$recoveryLog;run=$recoveryRun} | ConvertTo-Json
