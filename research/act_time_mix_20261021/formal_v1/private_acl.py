"""Exact MX private ACLs; no shared canonical ACL edits or recursive traversal."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import stat

ROOT=Path(__file__).resolve().parents[3]
PRIVATE=ROOT/'.runtime/mx_formal_v1/private'
FIXTURES=ROOT/'reports/act_time_mix_20261021/local'
PWSH=Path('C:/Users/28389/.cache/codex-runtimes/codex-primary-runtime/dependencies/native/powershell/pwsh.exe')


def exact(path, *, create=False, fixture=False):
    if os.name!='nt':raise OSError('Exact Windows ACL required')
    path=Path(os.path.abspath(path))
    if fixture:
        rel=path.relative_to(FIXTURES.resolve())
        if not rel.parts or not rel.parts[0].startswith('mx_acl_fixture_'):
            raise ValueError('Only task-owned dummy ACL fixture allowed')
    else:path.relative_to(PRIVATE.resolve())
    cursor=path
    while cursor!=ROOT:
        attributes=getattr(cursor.lstat(),'st_file_attributes',0)
        if cursor.is_symlink() or attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError('Reparse private path refused')
        cursor=cursor.parent
    text=r'''
$ErrorActionPreference='Stop'
$path=$env:MX_ACL_EXACT_PATH
$item=Get-Item -LiteralPath $path -Force
if(($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0){throw 'Reparse refused'}
$sid=[Security.Principal.WindowsIdentity]::GetCurrent().User
$system=[Security.Principal.SecurityIdentifier]::new('S-1-5-18')
if($env:MX_ACL_SET -eq '1'){
  if($item.PSIsContainer){$acl=[Security.AccessControl.DirectorySecurity]::new()}
  else{$acl=[Security.AccessControl.FileSecurity]::new()}
  $acl.SetOwner($sid);$acl.SetAccessRuleProtection($true,$false)
  foreach($principal in @($sid,$system)){
    if($item.PSIsContainer){$rule=[Security.AccessControl.FileSystemAccessRule]::new($principal,'FullControl','ContainerInherit,ObjectInherit','None','Allow')}
    else{$rule=[Security.AccessControl.FileSystemAccessRule]::new($principal,'FullControl','Allow')}
    $acl.AddAccessRule($rule)
  }
  Set-Acl -LiteralPath $path -AclObject $acl
}
$acl=Get-Acl -LiteralPath $path
if($item.PSIsContainer -and -not $acl.AreAccessRulesProtected){throw 'Private parent unprotected'}
$seen=@()
foreach($rule in $acl.Access){
  $who=$rule.IdentityReference.Translate([Security.Principal.SecurityIdentifier]).Value
  if($rule.AccessControlType -ne 'Allow' -or $who -notin @($sid.Value,'S-1-5-18') -or
     ($rule.FileSystemRights -band [Security.AccessControl.FileSystemRights]::FullControl) -ne [Security.AccessControl.FileSystemRights]::FullControl){throw 'Private DACL rejected'}
  $seen+=$who
}
if(@($seen|Select-Object -Unique).Count -ne 2){throw 'Both owner and SYSTEM required'}
@{verified=$true;directory=$item.PSIsContainer;sddl=$acl.Sddl}|ConvertTo-Json -Compress
'''
    env=dict(os.environ,MX_ACL_EXACT_PATH=str(path),MX_ACL_SET='1' if create else '0')
    env.pop('PSModulePath',None)
    result=subprocess.run([str(PWSH),'-NoProfile','-NonInteractive','-Command',text],env=env,capture_output=True,timeout=20)
    if result.returncode:raise OSError('Exact MX private ACL rejected')
    proof=json.loads(result.stdout);descriptor=proof.pop('sddl')
    proof.update(sddl_sha256=hashlib.sha256(descriptor.encode()).hexdigest(),recursive=False,ACL_writes=int(create))
    return proof
