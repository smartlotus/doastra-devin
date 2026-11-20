param()
$ErrorActionPreference = 'Stop'
$taskRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../..')).Path
$taskPython = (Get-Command python.exe).Source
Set-Location -LiteralPath $taskRoot
& $taskPython -B -m scripts.colab_cli_20261020.m2_v4.m2_control preflight
if ($LASTEXITCODE -ne 0) { throw 'M1 refused/uncertain. Do not repeat allocation or reuse an old ticket.' }
try {
    $taskBootstrap = Join-Path $PSScriptRoot 'm2_bootstrap.py'
    $taskCommand = '"' + $taskPython + '" -u -B "' + $taskBootstrap + '" launch'
    $taskCreated = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$taskCommand;CurrentDirectory=$taskRoot}
    if ($taskCreated.ReturnValue -ne 0) { throw 'M1 independent controller creation failed.' }
    $taskIdentity = Get-CimInstance Win32_Process -Filter ('ProcessId=' + $taskCreated.ProcessId)
    if ($null -eq $taskIdentity) { throw 'M1 controller identity not observed.' }
    @{pid=$taskCreated.ProcessId;creation_time=$taskIdentity.CreationDate.ToUniversalTime().ToString('o');role='M2_LOCAL_LEASE_CONTROLLER';independence='Must be verified in actual run'} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $taskRoot 'reports/pusht_m2_collect_v4_20261021/CONTROLLER_DISPATCH.json') -Encoding utf8
} catch {
    # No paid call is made by this interactive launcher. Check the durable owner
    # before any recovery; never issue a second allocation.
    throw
}
Write-Output 'M2 persistent pre-allocation controller dispatched; it owns the single request. No browser or Drive mount.'
