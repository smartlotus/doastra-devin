param([Parameter(Mandatory=$true)][string]$Request)
$ErrorActionPreference = 'Stop'
$Spec = Get-Content -LiteralPath $Request -Raw | ConvertFrom-Json
$Startup = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}
# As in the existing project dispatcher, WMI owns the child rather than the caller's job.
$Result = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine=[string]$Spec.command_line
    CurrentDirectory=[string]$Spec.project_root
    ProcessStartupInformation=$Startup
}
if ($Result.ReturnValue -ne 0) { throw "Observer WMI dispatch failed: $($Result.ReturnValue)" }
[int]$Result.ProcessId
