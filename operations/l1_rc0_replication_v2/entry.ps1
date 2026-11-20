<#
.SYNOPSIS
  Operations entry point for L1_RC0_COHORT_REPLICATION_V2 (S1 cross-cohort replication).
.DESCRIPTION
  Reuses the environment discipline of scripts/run.ps1 (project-local cache roots, reparse-point
  refusal, the verified read-only production interpreter, offline flags, deterministic BLAS setup).
  Each action is explicit; there is no default action and unknown actions are refused.
  Collection and training still respect the project-root STOP marker and the idle-GPU requirement
  enforced inside the frozen spatial runtime.
  This entry point is authorized for the V2 replication protocol only. It never reuses the RC0 or
  RC1 authorization markers.
#>
param(
  [Parameter(Position=0)][string]$Action = "",
  [Parameter(Position=1)][string]$Target = "",
  [Parameter(ValueFromRemainingArguments=$true)][string[]]$Rest = @()
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location -LiteralPath $ProjectRoot

$Usage = @"
entry.ps1 <action> [target]

  status                 machine state (GPU idle, free disk, STOP) - read only
  plan    <cohort>       print the bound attempt plan - dispatches nothing
  collect <cohort>       run the expert collector for one cohort (queue_a or queue_b)
  admit   <cohort>       family admission plus bundle building for one collected cohort
  help                   this text

Cohorts: queue_a, queue_b
"@

if ([string]::IsNullOrWhiteSpace($Action)) { Write-Output $Usage; exit 2 }
$Known = @("status","plan","collect","admit","help")
if ($Known -notcontains $Action) { Write-Output "unknown action: $Action"; Write-Output $Usage; exit 2 }
if ($Action -eq "help") { Write-Output $Usage; exit 0 }
if ($Action -in @("plan","collect","admit") -and $Target -notin @("queue_a","queue_b")) {
  Write-Output "target must be queue_a or queue_b"; exit 2
}

$CachePaths = @{
  HF_HOME=".runtime/cache/hf"; HF_HUB_CACHE=".runtime/cache/hf/hub"
  HF_DATASETS_CACHE=".runtime/cache/datasets"; TORCH_HOME=".runtime/cache/torch"
  TORCH_EXTENSIONS_DIR=".runtime/torch_extensions"; MPLCONFIGDIR=".runtime/matplotlib"
  XDG_CACHE_HOME=".runtime/cache"; TEMP=".runtime/tmp"; TMP=".runtime/tmp"; TMPDIR=".runtime/tmp"
  CUDA_CACHE_PATH=".runtime/cuda"; NUMBA_CACHE_DIR=".runtime/numba"
}
foreach ($key in $CachePaths.Keys) {
  $value = Join-Path $ProjectRoot $CachePaths[$key]
  $check = $value
  while ($check -and $check.Length -ge $ProjectRoot.Length) {
    if (Test-Path -LiteralPath $check) {
      $item = Get-Item -LiteralPath $check -Force
      if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw "Refusing runtime directory through reparse point: $check"
      }
    }
    if ($check -eq $ProjectRoot) { break }
    $check = Split-Path -Parent $check
  }
  New-Item -ItemType Directory -Force -Path $value | Out-Null
  [Environment]::SetEnvironmentVariable($key, $value, "Process")
}

$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONNOUSERSITE = "1"
$env:PYTHONUTF8 = "1"
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
$env:HF_HUB_OFFLINE = "1"
$env:HF_DATASETS_OFFLINE = "1"
$env:PYTHONPATH = (Join-Path $ProjectRoot "src") + [IO.Path]::PathSeparator + $ProjectRoot

$PythonExe = "C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe"
if (-not (Test-Path -LiteralPath $PythonExe)) { throw "Missing read-only runtime: $PythonExe" }

$Driver = Join-Path $ProjectRoot "research/generalization/rc0_replication_v2_collect.py"
if (-not (Test-Path -LiteralPath $Driver)) { throw "Missing replication driver: $Driver" }
if ((Test-Path -LiteralPath (Join-Path $ProjectRoot "STOP")) -and $Action -ne "status") {
  Write-Output "project-root STOP present; refusing to dispatch $Action"
  exit 3
}

switch ($Action) {
  "status"  { & $PythonExe -B $Driver --status-only }
  "plan"    { & $PythonExe -B $Driver --plan-cohort $Target }
  "collect" { & $PythonExe -B $Driver --collect $Target @Rest }
  "admit"   { & $PythonExe -B $Driver --admit $Target @Rest }
}
exit $LASTEXITCODE
