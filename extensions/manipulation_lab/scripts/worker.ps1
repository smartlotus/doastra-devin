param([string]$Request)
$ErrorActionPreference = 'Stop'
$LabRoot = Split-Path -Parent $PSScriptRoot
$RequestPath = [IO.Path]::GetFullPath($Request)
$ControlRoot = [IO.Path]::GetFullPath((Join-Path $LabRoot '.runtime/control/operations')) + [IO.Path]::DirectorySeparatorChar
if (-not $RequestPath.StartsWith($ControlRoot, [StringComparison]::OrdinalIgnoreCase)) {
  throw 'Worker request must be under this module control directory'
}
$Payload = Get-Content -LiteralPath $RequestPath -Raw -Encoding UTF8 | ConvertFrom-Json
$StageCommand = [string]$Payload.command[0]
$StageArguments = [string[]]@($Payload.command | Select-Object -Skip 1)
& (Join-Path $PSScriptRoot 'run.ps1') -Command $StageCommand -Rest $StageArguments
exit $LASTEXITCODE
