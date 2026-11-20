param([switch]$ValidateOnly)
$ErrorActionPreference='Stop'
$taskRoot=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
Set-Location -LiteralPath $taskRoot
$taskPython=(Get-Command python.exe).Source
if(Test-Path -LiteralPath (Join-Path $taskRoot '.runtime/pusht_data_extension_20261022/attempt001/OWNER.json')){throw 'This attempt already has an owner receipt; inspect, never launch twice'}
if(-not $ValidateOnly){
& $taskPython -B -c "from research.pusht_data_extension_20261022.sdk import grant; grant(); print('Exact new policy/source/resource ticket verified; no GPU requested yet')"
if($LASTEXITCODE -ne 0){throw 'MIN source/input/resource admission missing; no launch'}
}
$taskPrivateRoot=Join-Path $taskRoot '.runtime/pusht_data_extension_20261022/attempt001'
[System.IO.Directory]::CreateDirectory($taskPrivateRoot) | Out-Null
$taskAcl=Get-Acl -LiteralPath $taskPrivateRoot
$taskAcl.SetAccessRuleProtection($true,$false)
foreach($taskRule in @($taskAcl.Access)){$taskAcl.RemoveAccessRuleSpecific($taskRule)}
$taskUser=[System.Security.Principal.WindowsIdentity]::GetCurrent().User
$taskSystem=[System.Security.Principal.SecurityIdentifier]::new('S-1-5-18')
foreach($taskIdentity in @($taskUser,$taskSystem)){
 $taskRule=[System.Security.AccessControl.FileSystemAccessRule]::new($taskIdentity,[System.Security.AccessControl.FileSystemRights]::FullControl,([System.Security.AccessControl.InheritanceFlags]::ContainerInherit -bor [System.Security.AccessControl.InheritanceFlags]::ObjectInherit),[System.Security.AccessControl.PropagationFlags]::None,[System.Security.AccessControl.AccessControlType]::Allow)
 $taskAcl.AddAccessRule($taskRule)
}
$taskItem=Get-Item -LiteralPath $taskPrivateRoot
if($PSVersionTable.PSEdition -eq 'Core'){[System.IO.FileSystemAclExtensions]::SetAccessControl($taskItem,$taskAcl)}else{$taskItem.SetAccessControl($taskAcl)}
$taskActual=Get-Acl -LiteralPath $taskPrivateRoot
if(-not $taskActual.AreAccessRulesProtected -or $taskActual.Access.Count -ne 2){throw 'Private scope ACL verification failed'}
if($ValidateOnly){Write-Output ('PRIVATE_ACL_PASS_POWERSHELL_'+$PSVersionTable.PSVersion.ToString());return}
[System.IO.Directory]::CreateDirectory((Join-Path $taskRoot 'reports/pusht_data_extension_20261022/attempt001')) | Out-Null
$taskCommand='"'+$taskPython+'" -u -B -m research.pusht_data_extension_20261022.controller'
$taskCreated=Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$taskCommand;CurrentDirectory=$taskRoot}
if($taskCreated.ReturnValue -ne 0){throw 'Persistent MIN owner creation failed; no paid request by this launcher'}
$taskProcess=Get-CimInstance Win32_Process -Filter ('ProcessId='+$taskCreated.ProcessId)
if($null -eq $taskProcess){throw 'MIN owner ended before dispatch confirmation; inspect receipts, do not repeat'}
@{pid=$taskCreated.ProcessId;creation_time=$taskProcess.CreationDate.ToUniversalTime().ToString('o');role='PUSHT_DATA32_PERSISTENT_OWNER'} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $taskRoot 'reports/pusht_data_extension_20261022/attempt001/CONTROLLER_DISPATCH.json') -Encoding utf8
Write-Output 'Persistent finite-work MIN owner dispatched. No artificial user CU/time/day ceiling; completion/failure saves and releases the exact VM.'
