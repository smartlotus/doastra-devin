param([Parameter(Mandatory=$true)][string]$Operation, [switch]$Once)
$ErrorActionPreference = 'Stop'
$LabRoot = Split-Path -Parent $PSScriptRoot
$OperationPath = [IO.Path]::GetFullPath($Operation)
$ControlRoot = [IO.Path]::GetFullPath((Join-Path $LabRoot '.runtime/control/operations')) + [IO.Path]::DirectorySeparatorChar
if (-not $OperationPath.StartsWith($ControlRoot, [StringComparison]::OrdinalIgnoreCase)) {
  throw 'Specify the exact CubePlace operation under .runtime/control/operations'
}
$env:PYTHONPATH = Join-Path $LabRoot 'src'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$Arguments = @('--operation',$OperationPath)
if ($Once) { $Arguments += '--once' }
& (Join-Path $PSScriptRoot 'run.ps1') -Command cubeplace-observe -Rest $Arguments
exit $LASTEXITCODE
