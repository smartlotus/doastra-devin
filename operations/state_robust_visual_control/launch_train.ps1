param()
$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location -LiteralPath $ProjectRoot
$runtime = Join-Path $ProjectRoot '.runtime'
$paths = @{
  HF_HOME = Join-Path $runtime 'cache/hf'
  HF_HUB_CACHE = Join-Path $runtime 'cache/hf/hub'
  HF_DATASETS_CACHE = Join-Path $runtime 'cache/datasets'
  TORCH_HOME = Join-Path $runtime 'cache/torch'
  TORCH_EXTENSIONS_DIR = Join-Path $runtime 'torch_extensions'
  MPLCONFIGDIR = Join-Path $runtime 'matplotlib'
  XDG_CACHE_HOME = Join-Path $runtime 'cache'
  TEMP = Join-Path $runtime 'tmp'
  TMP = Join-Path $runtime 'tmp'
  TMPDIR = Join-Path $runtime 'tmp'
  CUDA_CACHE_PATH = Join-Path $runtime 'cuda'
  NUMBA_CACHE_DIR = Join-Path $runtime 'numba'
}
foreach ($key in $paths.Keys) {
  New-Item -ItemType Directory -Force -Path $paths[$key] | Out-Null
  [Environment]::SetEnvironmentVariable($key, $paths[$key], 'Process')
}
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONUTF8 = '1'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
$env:HF_HUB_OFFLINE = '1'
$env:HF_DATASETS_OFFLINE = '1'
$env:PYTHONPATH = "$ProjectRoot;$(Join-Path $ProjectRoot 'src')"
$python = 'C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw "Missing project runtime: $python" }
$run = Join-Path $ProjectRoot 'runs/state_robust_p2_20261018_v2'
New-Item -ItemType Directory -Force -Path $run | Out-Null
$log = Join-Path $run 'TRAINING_WORKER.log'
$errlog = Join-Path $run 'TRAINING_WORKER.err.log'
$proc = Start-Process -WindowStyle Hidden -FilePath $python -ArgumentList @('-u','-B','-m','research.state_robust_visual_control_20261018.p2_train') -WorkingDirectory $ProjectRoot -RedirectStandardOutput $log -RedirectStandardError $errlog -PassThru
$owner = [ordered]@{ pid = $proc.Id; created = $proc.StartTime.ToUniversalTime().ToString('o'); run = $run; command = 'p2_train'; log = $log }
$owner | ConvertTo-Json | Set-Content -Encoding utf8 (Join-Path $run 'owner.json')
Write-Output ($proc.Id)
