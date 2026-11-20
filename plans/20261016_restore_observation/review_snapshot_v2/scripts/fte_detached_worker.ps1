param([Parameter(Mandatory=$true)][string]$Request)
$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Spec = Get-Content -LiteralPath $Request -Raw | ConvertFrom-Json
$WorkerArgs = @($Spec.args | ForEach-Object { [string]$_ })
Set-Location -LiteralPath $ProjectRoot
& (Join-Path $PSScriptRoot 'run.ps1') fte-module ([string]$Spec.module) @WorkerArgs *> ([string]$Spec.log)
exit $LASTEXITCODE
