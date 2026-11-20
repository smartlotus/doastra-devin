param([ValidateSet('Prepare','Launch','Resume','Pause','Status','Monitor')][string]$Action='Status')
$ErrorActionPreference='Stop'
$LabRoot=$PSScriptRoot
$NativeEntry=Join-Path $LabRoot 'branch1_corrective.py'
$RunRoot=Join-Path $LabRoot '.runtime/branch1_corrective_qualification_20261020_v1'
$PythonExe=Join-Path $LabRoot '.venv-train/Scripts/python.exe'
$env:PYTHONUTF8='1';$env:PYTHONDONTWRITEBYTECODE='1';$env:PYTHONNOUSERSITE='1'
if($Action -eq 'Monitor') {
  while($true) {
    Clear-Host
    Write-Host 'Branch01 | actual student error -> original simulation expert | READ ONLY'
    Write-Host 'Q/Esc closes observation only. F/R/P/arrows never control the experiment.'
    & $PythonExe -B $NativeEntry status
    for($tick=0;$tick -lt 20;$tick++) {
      if([Console]::KeyAvailable) {
        $key=[Console]::ReadKey($true)
        if($key.Key -eq [ConsoleKey]::Q -or $key.Key -eq [ConsoleKey]::Escape){return}
      }
      Start-Sleep -Milliseconds 100
    }
  }
}
if($Action -in @('Prepare','Pause','Status')) {
  $NativeAction=$Action.ToLowerInvariant()
  & $PythonExe -B $NativeEntry $NativeAction
  exit $LASTEXITCODE
}
# Native Python validates the frozen contract, stage, pause and resource conditions.
$Operation=if($Action -eq 'Resume'){'resume-request'}else{'request'}
$RawRequest=& $PythonExe -B $NativeEntry $Operation
if($LASTEXITCODE -ne 0){throw 'Native pending dispatch refused; preserve output and inspect, do not click repeatedly.'}
$Request=($RawRequest -join "`n") | ConvertFrom-Json
if($Request.status -ne 'PENDING_HOST_WMI_DISPATCH' -or $Request.run -ne $RunRoot -or $Request.source -ne $NativeEntry){throw 'Pending dispatch target mismatch'}
$Contract=Get-Content -LiteralPath (Join-Path $RunRoot 'CONTRACT.json') -Raw | ConvertFrom-Json
$Claim=Get-Content -LiteralPath (Join-Path $RunRoot 'dispatch.claim') -Raw | ConvertFrom-Json
if($Contract.sha256 -ne $Request.contract_digest -or $Claim.contract_digest -ne $Request.contract_digest -or $Claim.action -ne 'worker'){throw 'Frozen dispatch/claim mismatch'}
if((Get-FileHash -LiteralPath $NativeEntry -Algorithm SHA256).Hash.ToLowerInvariant() -ne $Request.source_sha256){throw 'Worker source changed after pending dispatch'}
$OwnerPath=Join-Path $RunRoot 'owner.json'
if(Test-Path -LiteralPath $OwnerPath) {
  if($Action -ne 'Resume'){throw 'Owner exists; new launch refused'}
  $Previous=Get-Content -LiteralPath $OwnerPath -Raw | ConvertFrom-Json
  $Existing=Get-Process -Id $Previous.pid -ErrorAction SilentlyContinue
  if($null -ne $Existing){throw 'Recorded owner PID still exists; verify creation time before any resume'}
}
# Existing native WMI path: child belongs to Win32_Process, not the BAT/Agent job.
$Startup=New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}
$Created=Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
  CommandLine=[string]$Request.command_line;CurrentDirectory=$LabRoot;ProcessStartupInformation=$Startup
}
if($Created.ReturnValue -ne 0){throw "WMI dispatch not confirmed ($($Created.ReturnValue)); preserve pending claim, do not repeat."}
$NativeProcess=Get-Process -Id $Created.ProcessId
$Epoch=($NativeProcess.StartTime.ToUniversalTime()-[DateTime]::SpecifyKind([DateTime]'1970-01-01',[DateTimeKind]::Utc)).TotalSeconds
$Token=@{pid=[int]$Created.ProcessId;created=$Epoch;run=$RunRoot;contract_digest=$Request.contract_digest}
$PendingOwner=Join-Path $RunRoot 'owner.broker.pending'
[IO.File]::WriteAllText($PendingOwner,($Token|ConvertTo-Json -Compress),[Text.UTF8Encoding]::new($false))
if(Test-Path -LiteralPath $OwnerPath) {
  $Archive=Join-Path $RunRoot ('previous_owner_'+[DateTime]::UtcNow.Ticks+'.json')
  [IO.File]::Move($OwnerPath,$Archive)
}
[IO.File]::Move($PendingOwner,$OwnerPath)
Write-Host 'Native dispatch confirmed; closing this launcher does not stop the worker.'
$Token|ConvertTo-Json -Compress
