param(
    [ValidateSet('Install', 'Start', 'Stop', 'Remove', 'Recover')][string]$Action,
    [string]$Python,
    [switch]$Elevated
)
$ErrorActionPreference = 'Stop'
$taskName = 'UU-Remote-Guard-28389'
$guard = Join-Path $PSScriptRoot 'guard.py'
$state = Join-Path (Split-Path (Split-Path $PSScriptRoot)) '.runtime\uu-remote-guard'
if (-not $Python) { $Python = (Get-Command python.exe -ErrorAction Stop).Source }
$Python = [IO.Path]::GetFullPath($Python)
$principal = [Security.Principal.WindowsPrincipal]::new([Security.Principal.WindowsIdentity]::GetCurrent())
$admin = $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin -and $Action -in @('Install', 'Remove', 'Recover')) {
    if ($Elevated) { throw 'Administrator token was not granted.' }
    if ($PSCommandPath.Contains('"') -or $Python.Contains('"')) { throw 'Invalid executable path.' }
    $arguments = '-NoProfile -ExecutionPolicy Bypass -File "' + $PSCommandPath + '" -Action ' + $Action + ' -Python "' + $Python + '" -Elevated'
    $child = Start-Process powershell.exe -Verb RunAs -ArgumentList $arguments -PassThru -Wait -WindowStyle Hidden
    if ($child.ExitCode -ne 0) { throw "Administrator operation failed: $($child.ExitCode)" }
    exit 0
}
function Get-OwnedTask {
    $existing = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
    if ($existing) {
        $expectedPython = Join-Path (Split-Path $Python) 'pythonw.exe'
        if (@($existing.Actions).Count -ne 1 -or $existing.Actions[0].Arguments -ne ('"' + $guard + '" watch --recover') -or $existing.Actions[0].Execute -ne $expectedPython) {
            throw 'An unrelated scheduled task owns this name.'
        }
    }
    return $existing
}
try {
    if ($Action -eq 'Install') {
        $existing = Get-OwnedTask
        $identity = [Security.Principal.WindowsIdentity]::GetCurrent().Name
        $pythonw = Join-Path (Split-Path $Python) 'pythonw.exe'
        if (-not (Test-Path -LiteralPath $pythonw)) { throw 'pythonw.exe missing beside Python.' }
        $taskAction = New-ScheduledTaskAction -Execute $pythonw -Argument ('"' + $guard + '" watch --recover') -WorkingDirectory $PSScriptRoot
        $trigger = New-ScheduledTaskTrigger -AtLogOn -User $identity
        $taskPrincipal = New-ScheduledTaskPrincipal -UserId $identity -LogonType Interactive -RunLevel Highest
        $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 3 -RestartInterval ([TimeSpan]::FromMinutes(1))
        Register-ScheduledTask -TaskName $taskName -Action $taskAction -Trigger $trigger -Principal $taskPrincipal -Settings $settings -Description 'UU service availability guard; bounded recovery, local logs; no VPN or network reset.' -Force | Out-Null
        New-Item -ItemType Directory -Path $state -Force | Out-Null
        Remove-Item -LiteralPath (Join-Path $state 'STOP') -ErrorAction SilentlyContinue
        Start-ScheduledTask -TaskName $taskName
        Write-Output 'UU guard installed for this user logon and started.'
    } elseif ($Action -eq 'Start') {
        if (-not (Get-OwnedTask)) { throw 'Install the guard first.' }
        Remove-Item -LiteralPath (Join-Path $state 'STOP') -ErrorAction SilentlyContinue
        Start-ScheduledTask -TaskName $taskName
    } elseif ($Action -eq 'Stop') {
        & $Python $guard stop
        if ($LASTEXITCODE -ne 0) { throw 'Stop request failed.' }
    } elseif ($Action -eq 'Remove') {
        & $Python $guard stop
        if ($LASTEXITCODE -ne 0) { throw 'Stop request failed.' }
        if (Get-OwnedTask) { Unregister-ScheduledTask -TaskName $taskName -Confirm:$false }
        Write-Output 'Removed guard autostart. UU and HZVPN exclusions are unchanged.'
    } else {
        & $Python $guard recover-now
        if ($LASTEXITCODE -ne 0) { throw 'UU recovery failed.' }
    }
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 1
}
