param()
$ErrorActionPreference = 'Stop'
$taskRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$taskPython = (Get-Command python.exe).Source
$taskControl = Join-Path $PSScriptRoot 'saved_timing_control.py'
& $taskPython -B $taskControl allocate
if ($LASTEXITCODE -ne 0) { throw 'Allocation refused or uncertain. Do not retry or allocate another VM.' }
try {
    $taskCommand = '"' + $taskPython + '" -B "' + $taskControl + '" serve'
    $taskCreated = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$taskCommand;CurrentDirectory=$taskRoot}
    if ($taskCreated.ReturnValue -ne 0) { throw 'Independent controller creation failed.' }
    $taskIdentity = Get-CimInstance Win32_Process -Filter ('ProcessId=' + $taskCreated.ProcessId)
    if ($null -eq $taskIdentity) { throw 'Controller identity could not be read.' }
    @{pid=$taskCreated.ProcessId;creation_time=$taskIdentity.CreationDate.ToUniversalTime().ToString('o');role='PUSHT_TIMING_DIAGNOSTIC_LOCAL_LEASE_CONTROLLER';independence='Implementation only; actual lifecycle must be verified'} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $taskRoot 'reports/pusht_pool_a160_20261021_v1/attempt002/timing_lifecycle/CONTROLLER_DISPATCH.json') -Encoding utf8
} catch {
    & $taskPython -B $taskControl release-unstarted
    throw
}
Start-Process -FilePath $env:ComSpec -ArgumentList '/k',('"' + (Join-Path $PSScriptRoot 'Mount_Timing_Diagnostic_Drive.bat') + '"') -WindowStyle Normal
Write-Output 'One authorized CPU allocated. Complete Drive authorization in the named terminal; controller maintains the finite lease.'
