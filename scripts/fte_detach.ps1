param([Parameter(Mandatory=$true)][string]$Request)
$ErrorActionPreference = 'Stop'
$Worker = Join-Path $PSScriptRoot 'fte_detached_worker.ps1'
$Startup = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}
# WMI owns the new process, so a host job object's cleanup cannot terminate it.
# Request is a file path; model arguments are data read inside the worker.
$CommandLine = 'powershell.exe -NoProfile -ExecutionPolicy Bypass -File "' + $Worker + '" -Request "' + $Request + '"'
$Result = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine=$CommandLine
    CurrentDirectory=(Split-Path -Parent $PSScriptRoot)
    ProcessStartupInformation=$Startup
}
if ($Result.ReturnValue -ne 0) { throw "WMI process dispatch failed: $($Result.ReturnValue)" }
[int]$Result.ProcessId
