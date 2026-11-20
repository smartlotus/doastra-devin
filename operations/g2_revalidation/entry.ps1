param([ValidateSet('Prepare','Launch','Resume','Pause','Monitor','Status','Run')][string]$Action='Status',[string]$Request)
$ErrorActionPreference='Stop'
$ProjectRoot=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location -LiteralPath $ProjectRoot
# Same project-local environment as scripts/run.ps1, isolated to preserve its frozen hashes.
$paths=@{HF_HOME='.runtime/cache/hf';HF_HUB_CACHE='.runtime/cache/hf/hub';HF_DATASETS_CACHE='.runtime/cache/datasets';TORCH_HOME='.runtime/cache/torch';TORCH_EXTENSIONS_DIR='.runtime/torch_extensions';MPLCONFIGDIR='.runtime/matplotlib';XDG_CACHE_HOME='.runtime/cache';TEMP='.runtime/tmp';TMP='.runtime/tmp';TMPDIR='.runtime/tmp';CUDA_CACHE_PATH='.runtime/cuda';NUMBA_CACHE_DIR='.runtime/numba'}
foreach($key in $paths.Keys){
 $value=Join-Path $ProjectRoot $paths[$key]
 $check=$value
 while($check -and $check.Length -ge $ProjectRoot.Length){
  if(Test-Path -LiteralPath $check){if(((Get-Item -LiteralPath $check -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0){throw "Refusing reparse runtime directory: $check"}}
  if($check -eq $ProjectRoot){break};$check=Split-Path -Parent $check
 }
 New-Item -ItemType Directory -Force -Path $value | Out-Null
 [Environment]::SetEnvironmentVariable($key,$value,'Process')
}
$env:PYTHONDONTWRITEBYTECODE='1';$env:PYTHONNOUSERSITE='1';$env:PYTHONUTF8='1'
$env:HF_HUB_OFFLINE='1';$env:HF_DATASETS_OFFLINE='1';$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
$env:PYTHONPATH="$ProjectRoot;$(Join-Path $ProjectRoot 'src')"
$PythonExe='C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe'
if(-not(Test-Path -LiteralPath $PythonExe)){throw 'Missing read-only project Python runtime'}
$TaskArgs=@($Action.ToLowerInvariant())
if($Action -eq 'Launch'){$TaskArgs+=@('--user-note','User manually clicked G2 diagnostic Launch; authorize only 240 registered development episodes, no training or downstream chain.')}
if($Action -eq 'Resume'){$TaskArgs+=@('--user-note','User manually resumed the exact G2 diagnostic run; retain checkpoints, episodes and cumulative budget.')}
if($Action -eq 'Run'){
 $Spec=Get-Content -LiteralPath $Request -Raw | ConvertFrom-Json
 $TaskArgs+=@('--run',[string]$Spec.run,'--user-note',[string]$Spec.user_note)
 & $PythonExe -u -B -m research.g2_revalidation.control @TaskArgs *> ([string]$Spec.log)
}else{
 Write-Host 'G2 independent-process revalidation: 2 unchanged models, 20 explicitly reused development states, 240 episodes, two model workers <=1h each; image/action parity first.'
 Write-Host 'No new training; no automatic G3/G4; Q closes only the observer.'
 & $PythonExe -u -B -m research.g2_revalidation.control @TaskArgs
}
$TaskExit=$LASTEXITCODE
if($TaskExit -eq 0 -and $Action -in @('Launch','Resume')){
 Start-Process -FilePath 'powershell.exe' -WorkingDirectory $ProjectRoot -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-NoExit','-File','operations\g2_revalidation\entry.ps1','-Action','Monitor') -WindowStyle Normal | Out-Null
}
exit $TaskExit
