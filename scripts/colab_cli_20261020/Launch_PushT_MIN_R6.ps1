param()
$ErrorActionPreference='Stop'
$taskRoot=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
Set-Location -LiteralPath $taskRoot
$taskPython=(Get-Command python.exe).Source
if(Test-Path -LiteralPath (Join-Path $taskRoot '.runtime/pusht_min_train_20261021/attempt004/OWNER.json')){throw 'This attempt already has an owner receipt; inspect, never launch twice'}
& $taskPython -B -c "from research.pusht_min_train_20261021.sdk_runtime_r6_windows import grant; grant(); print('Exact new policy/source/resource ticket verified; no GPU requested yet')"
if($LASTEXITCODE -ne 0){throw 'MIN source/input/resource admission missing; no launch'}
[System.IO.Directory]::CreateDirectory((Join-Path $taskRoot 'reports/pusht_min_train_20261021/attempt004')) | Out-Null
$taskCommand='"'+$taskPython+'" -u -B -m research.pusht_min_train_20261021.controller_runtime_r6_windows'
$taskCreated=Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$taskCommand;CurrentDirectory=$taskRoot}
if($taskCreated.ReturnValue -ne 0){throw 'Persistent MIN owner creation failed; no paid request by this launcher'}
$taskProcess=Get-CimInstance Win32_Process -Filter ('ProcessId='+$taskCreated.ProcessId)
if($null -eq $taskProcess){throw 'MIN owner ended before dispatch confirmation; inspect receipts, do not repeat'}
@{pid=$taskCreated.ProcessId;creation_time=$taskProcess.CreationDate.ToUniversalTime().ToString('o');role='PUSHT_MIN_TRAIN_PERSISTENT_OWNER'} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $taskRoot 'reports/pusht_min_train_20261021/attempt004/CONTROLLER_DISPATCH.json') -Encoding utf8
Write-Output 'Persistent finite-work MIN owner dispatched. No artificial user CU/time/day ceiling; completion/failure saves and releases the exact VM.'
