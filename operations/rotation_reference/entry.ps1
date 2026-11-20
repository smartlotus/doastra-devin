param([ValidateSet('Prepare','Launch','Pause','Resume','Monitor','Status','Rehearsal','Diagnose','WindowProbe','ContextProbe')][string]$Action='Status',[switch]$Once)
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
Write-Host 'N25 | early/late rotation reference | four teacher continuations | no training | Q: close monitor'
if($Action -eq 'ContextProbe'){
 & $PythonExe -u -B -m research.audits.masked_terminal_20261012.n25_source_context_probe
}elseif($Action -eq 'WindowProbe'){
 & $PythonExe -u -B -m research.audits.masked_terminal_20261012.n25_window_probe
}elseif($Action -eq 'Diagnose'){
 & $PythonExe -u -B -m research.audits.masked_terminal_20261012.n25_camera_probe
}elseif($Action -eq 'Rehearsal'){
 & $PythonExe -u -B -m research.rotation_reference.rehearsal
}else{
 $TaskArgs=@($Action.ToLowerInvariant())
 if($Action -eq 'Launch'){$TaskArgs+=@('--user-note','Goal-authorized PushT N25: two fixed reused student failures at early48 and late600 cuts, four DDPM100 reference continuations of at most400 steps,288 attempted calls/1200 active seconds, genuine RGB/raw executed-label recording, no training or new reset states.')}
 if($Action -eq 'Resume'){$TaskArgs+=@('--user-note','Explicit operator resume of exact N25 run; preserve commits and cumulative budget.')}
 if($Once){$TaskArgs+='--once'}
 & $PythonExe -u -B -m research.rotation_reference.control @TaskArgs
}
exit $LASTEXITCODE
