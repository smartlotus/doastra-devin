"""Read only SmolVLA canonical/parent Windows ACLs; no recursive traversal or auth."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT / 'reports/colab_maintenance_20261021/storage'
TARGET_REL = '.runtime/drive_transport_20261021/private/short/access-smolvla.json'


def verify_smol_canonical(*, _fixture_root=None):
    """Return owner/SYSTEM exact-target proof, or raise OSError; never edit ACLs.

    Production has no configurable target. The optional test root is restricted
    to a newly created S-private acl_exact_fixture_ directory with dummy files.
    No credential file contents, sibling entries, grants or VM state are read.
    """
    if os.name != 'nt':
        raise OSError('Native Windows ACL verification required')
    root = ROOT
    if _fixture_root is not None:
        root = Path(_fixture_root).resolve(strict=True)
        root.relative_to((REPORT / '.private').resolve())
        if not root.name.startswith('acl_exact_fixture_'):
            raise ValueError('Exact private ACL fixture root required')
    target = root / TARGET_REL
    parent = target.parent
    # Runtime dependency already used by S's 076/081/082 production ACL checks.
    pwsh = Path('C:/Users/28389/.cache/codex-runtimes/codex-primary-runtime/dependencies/native/powershell/pwsh.exe')
    if not pwsh.is_file():
        raise OSError('Existing bundled PowerShell runtime unavailable')
    quote = lambda p: str(p).replace("'", "''")
    command = r"""
$ErrorActionPreference='Stop'
$sid=[System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value
$rows=@()
$targets=@(@{path='PARENT';directory=$true},@{path='TARGET';directory=$false})
foreach($entry in $targets){
  $item=Get-Item -LiteralPath $entry.path -Force
  if(($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0){throw 'Reparse target refused'}
  if($item.PSIsContainer -ne $entry.directory){throw 'Unexpected target type'}
  $acl=Get-Acl -LiteralPath $entry.path
  if($entry.directory -and -not $acl.AreAccessRulesProtected){throw 'Parent inheritance must be blocked'}
  $seen=@()
  foreach($rule in $acl.Access){
    $who=$rule.IdentityReference.Translate([System.Security.Principal.SecurityIdentifier]).Value
    if($rule.AccessControlType -ne 'Allow' -or $who -notin @($sid,'S-1-5-18') -or
       ($rule.FileSystemRights -band [System.Security.AccessControl.FileSystemRights]::FullControl) -ne [System.Security.AccessControl.FileSystemRights]::FullControl){throw 'Unexpected private ACL rule'}
    $seen+=$who
  }
  if(@($seen|Select-Object -Unique).Count -ne 2){throw 'Owner and SYSTEM both required'}
  $rows+=@{directory=$entry.directory;protected=$acl.AreAccessRulesProtected;principal_count=2;sddl=$acl.Sddl}
}
@{verified=$true;entries=$rows}|ConvertTo-Json -Depth 4 -Compress
""".replace("path='PARENT'", "path='" + quote(parent) + "'").replace("path='TARGET'", "path='" + quote(target) + "'")
    env = os.environ.copy()
    # Avoid PS5/PS7 module autoload contamination without changing host settings.
    env.pop('PSModulePath', None)
    try:
        process = subprocess.run([str(pwsh), '-NoProfile', '-NonInteractive', '-Command', command],
                                 capture_output=True, timeout=20, env=env)
    except subprocess.TimeoutExpired as error:
        raise OSError('Exact SmolVLA ACL read operation timed out') from error
    if process.returncode:
        # Caller retains its existing private failure capture; stderr contains
        # no credential bytes, but is not included in a public exception.
        raise OSError('Exact SmolVLA canonical or parent ACL rejected')
    proof = json.loads(process.stdout)
    entries = proof['entries']
    if proof.get('verified') is not True or len(entries) != 2:
        raise OSError('Exact ACL evidence incomplete')
    for entry in entries:
        descriptor = entry.pop('sddl')
        entry['sddl_sha256'] = hashlib.sha256(descriptor.encode()).hexdigest()
    return dict(verified=True, method='BUNDLED_PWSH_GETACL_EXACT_TARGET',
                target=TARGET_REL, parent=Path(TARGET_REL).parent.as_posix(),
                directory=entries[0], canonical=entries[1], recursive=False,
                credential_contents_read=False, ACL_writes=0, auth_calls=0,
                fixture=_fixture_root is not None)
