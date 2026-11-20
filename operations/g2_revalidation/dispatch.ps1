param([Parameter(Mandatory=$true)][string]$Request)
$ErrorActionPreference='Stop'
$ProjectRoot=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$Entry=Join-Path $PSScriptRoot 'entry.ps1'
$Startup=New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}
$CommandLine='powershell.exe -NoProfile -ExecutionPolicy Bypass -File "'+$Entry+'" -Action Run -Request "'+$Request+'"'
$Result=Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$CommandLine;CurrentDirectory=$ProjectRoot;ProcessStartupInformation=$Startup}
if($Result.ReturnValue -ne 0){throw "WMI dispatch failed: $($Result.ReturnValue)"}
[int]$Result.ProcessId
