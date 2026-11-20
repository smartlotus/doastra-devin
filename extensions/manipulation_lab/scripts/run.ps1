param([string]$Command = 'status', [Parameter(ValueFromRemainingArguments=$true)][string[]]$Rest)
$ErrorActionPreference = 'Stop'
$LabRoot = Split-Path -Parent $PSScriptRoot
$PythonExe = Join-Path $LabRoot '.venv/Scripts/python.exe'
if ($Command -in @('placement-control','placement-ablation-control','placement-provenance-control','placement-residual-control','horizon-control','cubeplace-control','cubeplace-observe','train','train-resume','evaluate','evaluate-resume','compare-sampling','test-learning','c3-report','r1-pilot','r1-report','r2-pilot','r2-report','r3-pilot','r3-report','c4-dose','collect','prepare-data','compare','rehearse','audit-data')) {
  $PythonExe = Join-Path $LabRoot '.venv-train/Scripts/python.exe'
}
if (-not (Test-Path -LiteralPath $PythonExe)) { throw 'Missing isolated .venv; see README.md' }
$localPaths = @{
  TEMP='.runtime/tmp'; TMP='.runtime/tmp'; TMPDIR='.runtime/tmp';
  HF_HOME='.runtime/hf'; HF_HUB_CACHE='.runtime/hf/hub'; HF_DATASETS_CACHE='.runtime/datasets';
  TORCH_HOME='.runtime/torch'; TORCH_EXTENSIONS_DIR='.runtime/torch_extensions';
  XDG_CACHE_HOME='.runtime/cache'; MPLCONFIGDIR='.runtime/matplotlib';
  CUDA_CACHE_PATH='.runtime/cuda'; NUMBA_CACHE_DIR='.runtime/numba'
}
foreach ($key in $localPaths.Keys) {
  $path = Join-Path $LabRoot $localPaths[$key]
  $probe = $path
  while ($probe.Length -ge $LabRoot.Length) {
    if ((Test-Path -LiteralPath $probe) -and ((Get-Item -LiteralPath $probe -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
      throw "Refusing reparse point: $probe"
    }
    if ($probe -eq $LabRoot) { break }
    $probe = Split-Path -Parent $probe
  }
  New-Item -ItemType Directory -Force -Path $path | Out-Null
  [Environment]::SetEnvironmentVariable($key, $path, 'Process')
}
$env:PYTHONPATH = Join-Path $LabRoot 'src'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'
$env:HF_DATASETS_OFFLINE = '1'
$env:OMP_NUM_THREADS = '1'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
if ($Command -eq 'test-learning') {
  & $PythonExe -B -m unittest discover -s (Join-Path $LabRoot 'tests_learning') -v @Rest
} elseif ($Command -eq 'test') {
  & $PythonExe -B -m unittest discover -s (Join-Path $LabRoot 'tests') -v @Rest
} else {
  & $PythonExe -B -m manipulation_lab $Command @Rest
}
exit $LASTEXITCODE
