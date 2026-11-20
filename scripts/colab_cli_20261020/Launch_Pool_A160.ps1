param([switch]$ControllerOnly, [ValidateSet(1,2)][int]$Attempt = 1)
$ErrorActionPreference = 'Stop'
$taskRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$taskPython = (Get-Command python.exe).Source
$taskControl = Join-Path $PSScriptRoot 'pool_a_control.py'
if (-not $ControllerOnly) {
    & $taskPython -B $taskControl allocate --attempt $Attempt
    if ($LASTEXITCODE -ne 0) { throw 'Allocation refused/uncertain; no second allocation.' }
}
$taskCommand = '"' + $taskPython + '" -B "' + $taskControl + '" serve --attempt ' + $Attempt
$taskProcess = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine = $taskCommand
    CurrentDirectory = $taskRoot
}
if ($taskProcess.ReturnValue -ne 0) { throw 'Controller creation failed; inspect owned allocation, do not reallocate.' }
$taskIdentity = Get-CimInstance Win32_Process -Filter ('ProcessId=' + $taskProcess.ProcessId)
$taskEvidence = @{
    pid = $taskProcess.ProcessId
    creation_time = $taskIdentity.CreationDate.ToUniversalTime().ToString('o')
    role = 'PUSHT_MAINLINE_POOL_A160_CPU_COST_LEASE_CONTROLLER'
    child_lifecycle = 'WMI process, independent of launcher; actual continued work must be verified'
}
$taskReport = 'reports/pusht_pool_a160_20261021_v1/'
$taskMount = 'Mount_Pool_A160_Drive.bat'
if ($Attempt -eq 2) { $taskReport += 'attempt002/'; $taskMount = 'Mount_Pool_A160_Recovery_Drive.bat' }
$taskEvidence | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $taskRoot ($taskReport + 'CONTROLLER_DISPATCH.json')) -Encoding utf8
Start-Process -FilePath $env:ComSpec -ArgumentList '/k',('"' + (Join-Path $PSScriptRoot $taskMount) + '"') -WindowStyle Normal
$taskEvidence | ConvertTo-Json
