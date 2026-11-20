param([ValidateSet('Prepare','Launch','Pause','Resume','Monitor','Status','Rehearsal','Tests','Audit','UpstreamAudit')][string]$Action='Status',[switch]$Once)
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
Write-Host 'N32 |2 real loss states |4 continuations |134 DDPM100 attempt cap |0 training/new reset'
if($Action -eq 'Tests'){
 & $PythonExe -B -m pytest tests/p1_closeout/test_failure_recovery.py -q -p no:cacheprovider --basetemp .runtime/n32_cpu_tests
}elseif($Action -eq 'Audit'){
 & $PythonExe -u -B -m research.failure_recovery.audit
}elseif($Action -eq 'UpstreamAudit'){
 & $PythonExe -u -B -m research.coupled_transfer.audit
}elseif($Action -eq 'Rehearsal'){
 & $PythonExe -u -B -m research.failure_recovery.rehearsal
}else{
 $TaskArgs=@($Action.ToLowerInvariant())
 if($Action -eq 'Launch'){$TaskArgs+=@('--user-note','User Goal2026-10-12 continue next step: N32 fixed two N31 candidate losses at600, four banked400-action continuations,134 teacher attempts and134 student forwards,zero training/new resets; original success/horizon,serial GPU,manual STOP and cumulative work counts.')}
 if($Action -eq 'Resume'){$TaskArgs+=@('--manual-resume','--user-note','Explicit user Resume BAT for exact N32; preserve banks, committed queries/episodes, cumulative attempts and elapsed time; unchanged source checkpoints.')}
 if($Once){$TaskArgs+='--once'}
 & $PythonExe -u -B -m research.failure_recovery.control @TaskArgs
}
exit $LASTEXITCODE
