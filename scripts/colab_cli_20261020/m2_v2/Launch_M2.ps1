param()
$ErrorActionPreference = 'Stop'
$taskRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../..')).Path
$taskPython = (Get-Command python.exe).Source
Set-Location -LiteralPath $taskRoot
& $taskPython -B -m scripts.colab_cli_20261020.m2_v2.m2_control allocate
if ($LASTEXITCODE -ne 0) { throw 'M1 refused/uncertain. Do not repeat allocation or reuse an old ticket.' }
try {
    $taskBootstrap = Join-Path $PSScriptRoot 'm2_bootstrap.py'
    $taskCommand = '"' + $taskPython + '" -u -B "' + $taskBootstrap + '" serve'
    $taskCreated = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$taskCommand;CurrentDirectory=$taskRoot}
    if ($taskCreated.ReturnValue -ne 0) { throw 'M1 independent controller creation failed.' }
    $taskIdentity = Get-CimInstance Win32_Process -Filter ('ProcessId=' + $taskCreated.ProcessId)
    if ($null -eq $taskIdentity) { throw 'M1 controller identity not observed.' }
    @{pid=$taskCreated.ProcessId;creation_time=$taskIdentity.CreationDate.ToUniversalTime().ToString('o');role='M2_LOCAL_LEASE_CONTROLLER';independence='Must be verified in actual run'} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $taskRoot 'reports/pusht_m2_collect_v2_20261021/CONTROLLER_DISPATCH.json') -Encoding utf8
} catch {
    & $taskPython -B -m scripts.colab_cli_20261020.m2_v2.m2_control release-unstarted
    throw
}
Write-Output 'M2 finite CPU controller dispatched. No browser or Drive mount is used.'
