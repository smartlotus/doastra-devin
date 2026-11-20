param()
$ErrorActionPreference = 'Stop'
$taskRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$taskPython = (Get-Command python.exe).Source
Set-Location -LiteralPath $taskRoot
& $taskPython -B -m scripts.colab_cli_20261020.m1_control_v2 allocate
if ($LASTEXITCODE -ne 0) { throw 'M1 refused/uncertain. Do not repeat allocation or reuse an old ticket.' }
try {
    $taskBootstrap = Join-Path $PSScriptRoot 'm1_bootstrap_v2.py'
    $taskCommand = '"' + $taskPython + '" -u -B "' + $taskBootstrap + '" serve'
    $taskCreated = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$taskCommand;CurrentDirectory=$taskRoot}
    if ($taskCreated.ReturnValue -ne 0) { throw 'M1 independent controller creation failed.' }
    $taskIdentity = Get-CimInstance Win32_Process -Filter ('ProcessId=' + $taskCreated.ProcessId)
    if ($null -eq $taskIdentity) { throw 'M1 controller identity not observed.' }
    @{pid=$taskCreated.ProcessId;creation_time=$taskIdentity.CreationDate.ToUniversalTime().ToString('o');role='M1_LOCAL_LEASE_CONTROLLER';independence='Must be verified in actual run'} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $taskRoot 'reports/pusht_pool_a160_20261021_v1/attempt002/m1_transport_v2/CONTROLLER_DISPATCH.json') -Encoding utf8
} catch {
    & $taskPython -B -m scripts.colab_cli_20261020.m1_control_v2 release-unstarted
    throw
}
Write-Output 'M1 finite CPU controller dispatched. No browser or Drive mount is used.'
