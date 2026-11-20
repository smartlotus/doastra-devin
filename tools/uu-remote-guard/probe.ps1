param([string]$InstallRoot = 'C:\Program Files\Netease\GameViewer')
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$root = [IO.Path]::GetFullPath($InstallRoot).TrimEnd('\')
$processes = @(Get-Process -Name 'GameViewer*' -ErrorAction SilentlyContinue | ForEach-Object {
    $path = $null
    $created = $null
    try { $path = $_.Path; $created = $_.StartTime.ToUniversalTime().ToString('o') } catch {}
    [pscustomobject]@{ name = $_.ProcessName; pid = $_.Id; path = $path; created = $created }
})
$svc = Get-Service -Name GameViewerService -ErrorAction SilentlyContinue
$identity = $false
try {
    $key = Get-ItemProperty -LiteralPath HKLM:\SYSTEM\CurrentControlSet\Services\GameViewerService
    $expected = '"' + $root + '\GameViewerService.exe" --service'
    $identity = $key.ImagePath -eq $expected
} catch {}
[pscustomobject]@{
    service = $(if ($svc) { $svc.Status.ToString() } else { 'Missing' })
    identity_ok = $identity
    server_present = @($processes | Where-Object name -eq 'GameViewerServer').Count -gt 0
    processes = $processes
} | ConvertTo-Json -Depth 5 -Compress
