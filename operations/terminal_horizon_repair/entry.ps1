param([ValidateSet('Pause','Resume','Monitor','Status','Rehearsal')][string]$Action='Status',[switch]$Once)
$ErrorActionPreference='Stop'
$ProjectRoot=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location -LiteralPath $ProjectRoot
$paths=@{HF_HOME='.runtime/cache/hf';HF_HUB_CACHE='.runtime/cache/hf/hub';HF_DATASETS_CACHE='.runtime/cache/datasets';TORCH_HOME='.runtime/cache/torch';TORCH_EXTENSIONS_DIR='.runtime/torch_extensions';MPLCONFIGDIR='.runtime/matplotlib';XDG_CACHE_HOME='.runtime/cache';TEMP='.runtime/tmp';TMP='.runtime/tmp';TMPDIR='.runtime/tmp';CUDA_CACHE_PATH='.runtime/cuda';NUMBA_CACHE_DIR='.runtime/numba'}
foreach($key in $paths.Keys){$value=Join-Path $ProjectRoot $paths[$key];New-Item -ItemType Directory -Force -Path $value|Out-Null;[Environment]::SetEnvironmentVariable($key,$value,'Process')}
$env:PYTHONDONTWRITEBYTECODE='1';$env:PYTHONNOUSERSITE='1';$env:PYTHONUTF8='1';$env:HF_HUB_OFFLINE='1';$env:HF_DATASETS_OFFLINE='1';$env:CUBLAS_WORKSPACE_CONFIG=':4096:8';$env:PYTHONPATH="$ProjectRoot;$(Join-Path $ProjectRoot 'src')"
$PythonExe='C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe'
if(-not(Test-Path -LiteralPath $PythonExe)){throw 'Missing read-only project Python runtime'}
$TaskArgs=@($Action.ToLowerInvariant())
if($Action -eq 'Launch'){$TaskArgs+=@('--user-note','Goal-authorized automatic PushT N21 diagnostic: fixed N20 endpoints, execute five lanes from each six-lane chunk on the same known late state, zero training, zero new teacher query/reset, bounded evaluation only.')}
if($Action -eq 'Resume'){$TaskArgs+=@('--user-note','User resumed the exact N21 execution-length diagnostic; retain committed episodes and budget.')}
if($Once){$TaskArgs+='--once'}
Write-Host 'N21: fixed endpoints, five executed lanes, four paired known-state episodes; Q closes observation only.'
if($Action -eq 'Rehearsal') {
 & $PythonExe -u -B -m research.terminal_horizon_repair.rehearsal
} else {
 & $PythonExe -u -B -m research.terminal_horizon_repair.control @TaskArgs
}
exit $LASTEXITCODE

