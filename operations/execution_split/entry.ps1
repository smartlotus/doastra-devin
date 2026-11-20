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
if($Action -eq 'Launch'){$TaskArgs+=@('--user-note','User explicitly ordered F2 launch; authorize only the 40 registered lane0_frozen episodes on the reused F1 development pool, no training, no anchor re-run, no downstream chain.')}
if($Action -eq 'Resume'){$TaskArgs+=@('--user-note','User manually resumed the exact F2 run; retain committed episodes and cumulative budget.')}
if($Action -eq 'Run'){
 $Spec=Get-Content -LiteralPath $Request -Raw | ConvertFrom-Json
 $TaskArgs+=@('--run',[string]$Spec.run,'--user-note',[string]$Spec.user_note)
 & $PythonExe -u -B -m research.execution_split.control @TaskArgs *> ([string]$Spec.log)
}else{
 Write-Host 'F2 queue-tail vs conditioning recency: 2 unchanged models x 20 reused F1 states x 1 new arm = 40 episodes.'
 Write-Host 'h6 and h1 anchors are re-verified from F1 receipts, never re-simulated. No new training; no teacher action query.'
 Write-Host 'Q closes only the observer. Pause and resume keep committed episodes and the cumulative ledger.'
 & $PythonExe -u -B -m research.execution_split.control @TaskArgs
}
$TaskExit=$LASTEXITCODE
if($TaskExit -eq 0 -and $Action -in @('Launch','Resume')){
 Start-Process -FilePath 'powershell.exe' -WorkingDirectory $ProjectRoot -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-NoExit','-File','operations\execution_split\entry.ps1','-Action','Monitor') -WindowStyle Normal | Out-Null
}
exit $TaskExit
