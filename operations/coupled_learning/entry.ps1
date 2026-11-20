param([ValidateSet('Prepare','Launch','Pause','Resume','Monitor','Status','Rehearsal')][string]$Action='Status',[switch]$Once)
$ErrorActionPreference='Stop'
$ProjectRoot=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location -LiteralPath $ProjectRoot
$paths=@{HF_HOME='.runtime/cache/hf';HF_HUB_CACHE='.runtime/cache/hf/hub';HF_DATASETS_CACHE='.runtime/cache/datasets';TORCH_HOME='.runtime/cache/torch';TORCH_EXTENSIONS_DIR='.runtime/torch_extensions';MPLCONFIGDIR='.runtime/matplotlib';XDG_CACHE_HOME='.runtime/cache';TEMP='.runtime/tmp';TMP='.runtime/tmp';TMPDIR='.runtime/tmp';CUDA_CACHE_PATH='.runtime/cuda';NUMBA_CACHE_DIR='.runtime/numba'}
foreach($key in $paths.Keys){
 $value=Join-Path $ProjectRoot $paths[$key];$check=$value
 while($check -and $check.Length -ge $ProjectRoot.Length){
  if(Test-Path -LiteralPath $check){if(((Get-Item -LiteralPath $check -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0){throw "Refusing reparse directory: $check"}}
  if($check -eq $ProjectRoot){break};$check=Split-Path -Parent $check
 }
 New-Item -ItemType Directory -Force -Path $value|Out-Null
 [Environment]::SetEnvironmentVariable($key,$value,'Process')
}
$env:PYTHONDONTWRITEBYTECODE='1';$env:PYTHONNOUSERSITE='1';$env:PYTHONUTF8='1';$env:HF_HUB_OFFLINE='1';$env:HF_DATASETS_OFFLINE='1';$env:CUBLAS_WORKSPACE_CONFIG=':4096:8';$env:PYTHONPATH="$ProjectRoot;$(Join-Path $ProjectRoot 'src')"
$PythonExe='C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe'
if(-not(Test-Path -LiteralPath $PythonExe)){throw 'Missing read-only Python runtime'}
Write-Host 'N30 |68 executed coupled labels |4x200 updates/8 known-state continuations | elapsed advisory'
if($Action -eq 'Rehearsal'){
 & $PythonExe -u -B -m research.coupled_learning.rehearsal
}else{
 $TaskArgs=@($Action.ToLowerInvariant())
 if($Action -eq 'Launch'){$TaskArgs+=@('--user-note','Goal-authorized PushT N30:12 verified N29 contexts/68 executed lanes, four matched200-update trainings from N27 candidate AdamW3400 with all source samplers restored and new fourth stream;8 continuations at cut870/130 actions and cut600/400 actions;zero teacher sampling/new resets;advisory elapsed/manual STOP.')}
 if($Action -eq 'Resume'){$TaskArgs+=@('--manual-resume','--user-note','Explicit user Resume BAT for exact N30; preserve committed units, four sampler streams, checkpoints and accumulated elapsed time.')}
 if($Once){$TaskArgs+='--once'}
 & $PythonExe -u -B -m research.coupled_learning.control @TaskArgs
}
exit $LASTEXITCODE
