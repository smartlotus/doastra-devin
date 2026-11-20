param(
    [ValidateSet('Start', 'Restart')][string]$Action,
    [string]$InstallRoot = 'C:\Program Files\Netease\GameViewer'
)
$ErrorActionPreference = 'Stop'
$expected = '"' + [IO.Path]::GetFullPath($InstallRoot).TrimEnd('\') + '\GameViewerService.exe" --service'
$key = Get-ItemProperty -LiteralPath HKLM:\SYSTEM\CurrentControlSet\Services\GameViewerService
if ($key.ImagePath -ne $expected) { throw 'GameViewer service executable identity changed.' }
$signature = Get-AuthenticodeSignature -LiteralPath (Join-Path $InstallRoot 'GameViewerService.exe')
if ($signature.Status -ne 'Valid' -or $signature.SignerCertificate.Subject -notmatch 'NetEase|Netease') {
    throw 'GameViewer service signature is not a verified NetEase signature.'
}
$service = Get-Service GameViewerService
if ($Action -eq 'Start') {
    if ($service.Status -ne 'Stopped') { throw 'Service is no longer stopped.' }
    Start-Service GameViewerService
} else {
    if ($service.Status -ne 'Running') { throw 'Service is no longer running.' }
    Restart-Service GameViewerService
}
$service.Refresh()
$service.WaitForStatus('Running', [TimeSpan]::FromSeconds(30))
Write-Output 'SERVICE_RUNNING'
