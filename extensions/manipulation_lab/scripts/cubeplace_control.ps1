param([ValidateSet('preview','launch','confirm','pause','resume')][string]$Action = 'preview', [string]$Operation, [switch]$Execute)
$ErrorActionPreference = 'Stop'
$LabRoot = Split-Path -Parent $PSScriptRoot
$env:PYTHONPATH = Join-Path $LabRoot 'src'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$Arguments = @($Action)
if ($Operation) {
  $OperationPath = [IO.Path]::GetFullPath($Operation)
  $ControlRoot = [IO.Path]::GetFullPath((Join-Path $LabRoot '.runtime/control/operations')) + [IO.Path]::DirectorySeparatorChar
  if (-not $OperationPath.StartsWith($ControlRoot, [StringComparison]::OrdinalIgnoreCase)) { throw 'Operation outside lab control directory' }
  $Arguments += @('--operation',$OperationPath)
}
if ($Execute) { $Arguments += '--execute' }
& (Join-Path $PSScriptRoot 'run.ps1') -Command cubeplace-control -Rest $Arguments
exit $LASTEXITCODE
