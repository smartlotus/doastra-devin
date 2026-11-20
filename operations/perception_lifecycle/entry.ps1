param([ValidateSet('Prepare','Launch','Pause','Resume','Monitor','Status')][string]$Action='Status',[switch]$Once)
$ErrorActionPreference='Stop'
$ProjectRoot=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location -LiteralPath $ProjectRoot
$paths=@{HF_HOME='.runtime/cache/hf';HF_HUB_CACHE='.runtime/cache/hf/hub';HF_DATASETS_CACHE='.runtime/cache/datasets';TORCH_HOME='.runtime/cache/torch';TORCH_EXTENSIONS_DIR='.runtime/torch_extensions';MPLCONFIGDIR='.runtime/matplotlib';XDG_CACHE_HOME='.runtime/cache';TEMP='.runtime/tmp';TMP='.runtime/tmp';TMPDIR='.runtime/tmp';CUDA_CACHE_PATH='.runtime/cuda';NUMBA_CACHE_DIR='.runtime/numba'}
foreach($key in $paths.Keys){
 $value=Join-Path $ProjectRoot $paths[$key];$check=$value
 while($check -and $check.Length -ge $ProjectRoot.Length){
  if(Test-Path -LiteralPath $check){if(((Get-Item -LiteralPath $check -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0){throw "Refusing reparse runtime directory: $check"}}
  if($check -eq $ProjectRoot){break};$check=Split-Path -Parent $check
 }
 New-Item -ItemType Directory -Force -Path $value | Out-Null
 [Environment]::SetEnvironmentVariable($key,$value,'Process')
}
$env:PYTHONDONTWRITEBYTECODE='1';$env:PYTHONNOUSERSITE='1';$env:PYTHONUTF8='1';$env:HF_HUB_OFFLINE='1';$env:HF_DATASETS_OFFLINE='1';$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
$env:PYTHONPATH="$ProjectRoot;$(Join-Path $ProjectRoot 'src')"
$PythonExe='C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe'
if(-not(Test-Path -LiteralPath $PythonExe)){throw 'Missing read-only project Python runtime'}
$TaskArgs=@($Action.ToLowerInvariant())
if($Action -eq 'Launch'){$TaskArgs+=@('--user-note','User authorizes automatic PushT N9 perception lifecycle diagnostic: two isolated teardown arms, three phases and three fixed reused states each, 18 observations, zero policy actions/training/teacher sampling, cap15min per arm.')}
if($Action -eq 'Resume'){$TaskArgs+=@('--user-note','User manually resumed the exact N9 run; retain committed stages, checkpoints, episodes and cumulative budgets.')}
if($Once){$TaskArgs+='--once'}
Write-Host 'N9: auxiliary-renderer lifecycle; 18 observation captures, zero actions/training, 15min per arm. Q closes observation only.'
& $PythonExe -u -B -m research.perception_lifecycle.control @TaskArgs
$TaskExit=$LASTEXITCODE
if($TaskExit -eq 0 -and $Action -in @('Launch','Resume')){
 Start-Process -FilePath 'powershell.exe' -WorkingDirectory $ProjectRoot -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-NoExit','-File','operations\perception_lifecycle\entry.ps1','-Action','Monitor') -WindowStyle Normal | Out-Null
}
exit $TaskExit
