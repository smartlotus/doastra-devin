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
Write-Host 'N29 | coupled goal teacher reachability | one fixed state | elapsed advisory'
if($Action -eq 'Rehearsal'){
 & $PythonExe -u -B -m research.coupled_goal.rehearsal
}else{
 $TaskArgs=@($Action.ToLowerInvariant())
 if($Action -eq 'Launch'){$TaskArgs+=@('--user-note','Goal-authorized PushT N29: one fixed N28 coupled-goal state, genuine bank then DDPM100 teacher continuation <=130 actions/42 attempts, zero training/new resets, advisory elapsed time/manual STOP.')}
 if($Action -eq 'Resume'){$TaskArgs+=@('--manual-resume','--user-note','Explicit user Resume BAT for exact N29; preserve bank, teacher queries, committed episodes and accumulated elapsed time.')}
 if($Once){$TaskArgs+='--once'}
 & $PythonExe -u -B -m research.coupled_goal.control @TaskArgs
}
exit $LASTEXITCODE
