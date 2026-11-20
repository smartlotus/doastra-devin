<#
.SYNOPSIS
  CPU-only research audit entry point for the 2026-10-01 evidence repair package.
.DESCRIPTION
  Reuses the environment discipline of scripts/run.ps1: project-local caches, no reparse points,
  the verified production interpreter, offline flags, PYTHONDONTWRITEBYTECODE, and forced CPU
  device. It never dispatches training, rendering, expert collection, closed-loop evaluation or
  hardware work, and unknown subcommands are refused rather than forwarded to an experiment entry.
  Scientific launch remains a separate command with separate authorization.
.NOTES
  Created by task A09 of plans/20261001_evidence_repair_and_research. ASCII only by design.
#>
param(
  [Parameter(Position=0)][string]$Action = "",
  [Parameter(ValueFromRemainingArguments=$true)][string[]]$Rest = @()
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot

$Usage = @"
research_audit_cpu_20261001.ps1 <action> [args]

  status      show machine state, run protection and write scope (read-only)
  inventory   rebuild BASELINE_SNAPSHOT.json, RUNTIME_OBSERVATION.json, WRITE_SCOPE.json, FILE_INVENTORY.jsonl
  reconcile   rebuild RC1 result tables from run receipts (read-only over historical runs)
  contracts   rebuild lineage, action and loss contract artifacts
  test        run the CPU acceptance suite and write TEST_REPORT.json
  package     run every step above in order and write RELEASE_READINESS.json
  help        show this text

No action defaults to help. Nothing here launches an experiment.
"@

if ([string]::IsNullOrWhiteSpace($Action)) { Write-Output $Usage; exit 2 }

$Allowed = @("status","inventory","reconcile","contracts","test","package","help")
if ($Allowed -notcontains $Action) {
  Write-Output "unknown action: $Action"
  Write-Output $Usage
  exit 2
}
if ($Action -eq "help") { Write-Output $Usage; exit 0 }

$CachePaths = @{
  HF_HOME=".runtime/cache/hf"; HF_HUB_CACHE=".runtime/cache/hf/hub"
  HF_DATASETS_CACHE=".runtime/cache/datasets"; TORCH_HOME=".runtime/cache/torch"
  TORCH_EXTENSIONS_DIR=".runtime/torch_extensions"; MPLCONFIGDIR=".runtime/matplotlib"
  XDG_CACHE_HOME=".runtime/cache"; TEMP=".runtime/tmp"; TMP=".runtime/tmp"; TMPDIR=".runtime/tmp"
  NUMBA_CACHE_DIR=".runtime/numba"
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

# CPU fixture mode: no device selection, no downloads, no user-site packages.
$env:CUDA_VISIBLE_DEVICES = ""
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONNOUSERSITE = "1"
$env:PYTHONUTF8 = "1"
$env:HF_HUB_OFFLINE = "1"
$env:HF_DATASETS_OFFLINE = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:TOKENIZERS_PARALLELISM = "false"

$PythonExe = "C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe"
if (-not (Test-Path -LiteralPath $PythonExe)) { throw "Missing read-only runtime: $PythonExe" }

$Audit = Join-Path $ProjectRoot "research/audit_20261001"
function Invoke-Step([string]$Module, [string[]]$Args) {
  Write-Output "== $Module =="
  & $PythonExe -B (Join-Path $Audit "$Module.py") @Args
  if ($LASTEXITCODE -ne 0) { throw "$Module failed with exit code $LASTEXITCODE" }
}

switch ($Action) {
  "status" {
    $latest = "reports/research_audit_20261001/rev_001/RUNTIME_OBSERVATION.json"
    $scope = "reports/research_audit_20261001/rev_001/WRITE_SCOPE.json"
    if (Test-Path -LiteralPath $latest) {
      Write-Output "last recorded machine observation (read-only, not a fresh measurement):"
      Get-Content -LiteralPath $latest -TotalCount 25
    } else { Write-Output "no recorded runtime observation yet" }
    if (Test-Path -LiteralPath $scope) {
      Write-Output "approved write scope:"
      Get-Content -LiteralPath $scope -TotalCount 20
    }
    exit 0
  }
  "inventory" { Invoke-Step "inventory" @(); exit 0 }
  "reconcile" { Invoke-Step "rc1_receipts" @(); exit 0 }
  "contracts" {
    Invoke-Step "state_contract" @()
    Invoke-Step "schedule" @()
    Invoke-Step "loss_v2" @()
    Invoke-Step "action_contract" @()
    Invoke-Step "lineage" @()
    Invoke-Step "integrity" @()
    Invoke-Step "latent_path" @()
    exit 0
  }
  "test" { Invoke-Step "test_runner" @(); exit $LASTEXITCODE }
  "package" {
    Invoke-Step "inventory" @()
    Invoke-Step "state_contract" @()
    Invoke-Step "schedule" @()
    Invoke-Step "loss_v2" @()
    Invoke-Step "action_contract" @()
    Invoke-Step "lineage" @()
    Invoke-Step "integrity" @()
    Invoke-Step "latent_path" @()
    Invoke-Step "rc1_receipts" @()
    Invoke-Step "test_runner" @()
    Invoke-Step "readiness" @()
    exit $LASTEXITCODE
  }
}
