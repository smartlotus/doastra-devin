"""Independent committed-B1 Drive archival/restore. No deletion or run mutation.

CLI: python -B -m research.b1_remaining_kaggle_20261025.archive_retention
      inspect|backup|reconcile|restore --index N [--destination PATH]
Cloud actions use the existing project WSL environment and original LocalAuth.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath, PurePosixPath
import re
import shutil
import signal
import stat
import tarfile

ROOT = Path(__file__).resolve().parents[2]
WIN_ROOT = PureWindowsPath('C:/Users/28389/Desktop/doastraforgpt')
CAMPAIGN = '.runtime/b1_remaining_kaggle_20261025/formal_batch001'
BASE = '.runtime/b1_remaining_kaggle_20261025/archive_retention'
RESTORES = '.runtime/b1_remaining_kaggle_20261025/archive_restores'
LEGACY = 'reports/b1_remaining_kaggle_20261025/DRIVE_BACKUP_STEP1000_001.json'
LEGACY_ATTEMPT = '.runtime/b1_remaining_kaggle_20261025/drive_backup_step1000_001'
PARENT = '1CnEC9iU0jTBs3N4kvNfa7PUC-SujCSTh'
TIER = 'PROVIDER_API_FULL_BYTE_SHA256_READBACK'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def local_path(value, root=ROOT):
    """Map only this project's recorded Windows paths to the current WSL root."""
    raw = str(value)
    windows = PureWindowsPath(raw)
    if Path(raw).is_absolute():
        path = Path(raw)
    elif windows.drive:
        relative = windows.relative_to(WIN_ROOT)
        path = root.joinpath(*relative.parts)
    else:
        path = Path(*windows.parts) if '\\' in raw else Path(raw)
        if not path.is_absolute():path = root / path
    if '..' in path.parts:
        raise ValueError('Parent traversal forbidden')
    path = path.absolute()
    path.relative_to(root.absolute())
    path.resolve().relative_to(root.resolve())
    for item in [path, *path.parents]:
        if item.exists() or item.is_symlink():
            info = item.lstat()
            if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 1024:
                raise ValueError('Reparse or symlink path forbidden')
        if item == root.absolute():break
    return path


def write_once(path, value):
    """Durable no-overwrite small receipt; a partial receipt fails closed on reentry."""
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2); stream.flush(); os.fsync(stream.fileno())


def binding(index, root=ROOT, require_archive=False):
    if type(index) is not int or not 0 <= index < 44:raise ValueError('Exact unit index required')
    campaign = local_path(CAMPAIGN, root)
    state = read(campaign / 'controller.json')
    if state.get('schema') != 'b1.segment-controller.v1':raise ValueError('Controller schema differs')
    rows = [r for r in state['committed_units'] if r['index'] == index]
    if len(rows) != 1 or state['next_index'] <= index:raise ValueError('Unit is not committed')
    commit = rows[0]; unit = campaign / f'unit{index:03d}'
    receipt_path = local_path(unit / 'export/B1_PREDECESSOR_ACCEPTANCE.json', root)
    receipt = read(receipt_path)
    lifecycle = local_path(unit / 'lifecycle', root)
    source = read(lifecycle / 'SOURCE.json'); release = read(lifecycle / 'RELEASE.json')
    host = read(lifecycle / 'HOST_ACCEPTANCE.json')
    operation = read(lifecycle / 'COMMIT_EVIDENCE.json')
    registered = [r for r in state['provider_operations'] if r['index'] == index]
    provider = receipt['provider']
    if (digest(receipt) != commit['receipt_sha256'] or sha(receipt_path) != commit['receipt_file_sha256']
            or receipt.get('status') != 'KAGGLE_SEGMENT_FULL_STATE_ACCEPTED_NOT_CAMPAIGN_ADMISSION'
            or receipt.get('tier') != 'KAGGLE_VERSIONED_OUTPUT_FULL_BYTE_HOST_READBACK'
            or receipt.get('provider_artifact_verified') is not True
            or receipt['unit']['id'] != commit['unit_id']
            or receipt['runtime_revision_sha256'] != state['runtime_revision_sha256']
            or digest(operation) != commit['operation_sha256'] or registered != [operation]
            or operation.get('status') != 'COLLECTED_AND_RELEASE_VERIFIED'
            or sha(lifecycle / 'RELEASE.json') != commit['release_sha256']
            or source.get('source_verified') is not True
            or any(source.get(k) != provider.get(k) for k in ('kernel_id','version','ref','notebook_sha256'))
            or release.get('kernel_id') != provider['kernel_id'] or release.get('version') != provider['version']
            or host.get('receipt_sha256') != digest(receipt)
            or host.get('archive_sha256') != receipt['archive_sha256']
            or commit['archive_sha256'] != receipt['archive_sha256']):
        raise ValueError('Exact committed source/acceptance/release identity differs')
    archive = local_path(host['archive'], root)
    archive.relative_to(unit)
    if type(receipt['archive_bytes']) is not int or receipt['archive_bytes'] <= 0:
        raise ValueError('Positive archive size required')
    if require_archive and (not archive.is_file() or archive.stat().st_size != receipt['archive_bytes']
                            or sha(archive) != receipt['archive_sha256']):
        raise ValueError('Original accepted archive bytes differ')
    manifest_path = local_path(archive.with_name('ARCHIVE.json'), root)
    manifest = read(manifest_path)
    if (manifest.get('sha256') != receipt['archive_sha256'] or manifest.get('bytes') != receipt['archive_bytes']
            or manifest.get('members', {}).get('result/state.pt') != receipt['capsule_sha256']):
        raise ValueError('Archive inventory differs from accepted state')
    return dict(index=index, unit_id=commit['unit_id'], archive=archive.relative_to(root).as_posix(),
                sha256=receipt['archive_sha256'], bytes=receipt['archive_bytes'], parent_id=PARENT,
                archive_manifest=manifest_path.relative_to(root).as_posix(), archive_manifest_sha256=sha(manifest_path),
                source_acceptance_sha256=sha(receipt_path), original_provider=provider,
                release_sha256=commit['release_sha256'], runtime_revision_sha256=state['runtime_revision_sha256'])


def generation(b):
    return 'b1-archive-' + digest(b)


def provider_valid(provider, b, expected_generation):
    if (any(provider.get(k) != v for k,v in dict(parent_id=PARENT, line='b1',
            sha256=b['sha256'], bytes=b['bytes'], generation=expected_generation, tier=TIER).items())
            or not re.fullmatch(r'[A-Za-z0-9_-]+', str(provider.get('file_id', '')))):
        raise ValueError('Provider file/generation/hash identity differs')


def existing(index, b, root=ROOT):
    if index == 1 and local_path(LEGACY, root).exists():
        saved = read(local_path(LEGACY, root)); intent = read(local_path(LEGACY_ATTEMPT, root) / 'INTENT.json')
        if (saved.get('status') != 'DRIVE_ARCHIVE_FULL_BYTE_READBACK_VERIFIED'
                or saved.get('source_acceptance_sha256') != b['source_acceptance_sha256']
                or saved.get('original_provider') != b['original_provider']
                or intent.get('receipt_sha256') != b['source_acceptance_sha256']
                or local_path(intent['source'], root) != local_path(b['archive'], root)):
            raise ValueError('Legacy backup differs from exact committed source')
        provider = saved['provider']; provider_valid(provider,b,intent['generation'])
        journal = read(local_path(LEGACY_ATTEMPT, root) / 'private/uploads' / ('b1-'+intent['generation']+'.json'))
        if journal.get('status') != 'COMMITTED' or journal.get('receipt') != provider or journal.get('file_id') != provider['file_id']:
            raise ValueError('Legacy stable-ID journal differs')
        return dict(binding=b, provider=provider, imported_legacy=True)
    attempt = local_path(local_path(BASE, root) / f'unit{index:03d}',root)
    if (attempt / 'COMMITTED.json').exists():
        saved = read(attempt / 'COMMITTED.json')
        if saved['binding'] != b:raise ValueError('Saved backup binding differs')
        provider_valid(saved['provider'],b,generation(b))
        journal=read(attempt/'private/uploads'/('b1-'+generation(b)+'.json'))
        if (journal.get('file_id') != saved['provider']['file_id']
                or any(journal.get(k)!=v for k,v in dict(line='b1',generation=generation(b),parent=PARENT,
                                                       sha256=b['sha256'],bytes=b['bytes']).items())
                or (not saved.get('reconciled') and journal.get('receipt') != saved['provider'])):
            raise ValueError('Saved stable file ID differs')
        return saved
    return None


def verify_remote(api, provider, b, output=None):
    """Metadata before/after plus full bytes, pinned to the same file ID."""
    for phase in range(2):
        meta = api.metadata(provider['file_id'])
        if (meta.get('id') != provider['file_id'] or PARENT not in meta.get('parents', [])
                or int(meta.get('size', -1)) != b['bytes']
                or meta.get('appProperties', {}).get('doastra_line') != 'b1'
                or meta.get('appProperties', {}).get('sha256') != b['sha256']
                or meta.get('name') != provider['generation']+'-'+b['sha256']):
            raise ValueError('Remote namespace/generation/file metadata differs')
        if phase == 0 and api.verify_bytes(provider['file_id'],b['sha256'],b['bytes'],output) != b['bytes']:
            raise ValueError('Remote byte count differs')


def backup(index, store, root=ROOT):
    b = binding(index,root,True)
    saved = existing(index,b,root)
    if saved:
        verify_remote(store.api,saved['provider'],b)
        return saved
    attempt = local_path(local_path(BASE,root) / f'unit{index:03d}',root)
    # Legacy attempts, including an interrupted first upload, must never be replayed elsewhere.
    if index == 1 and local_path(LEGACY_ATTEMPT,root).exists():
        raise ValueError('Reconcile original legacy attempt; no new upload')
    if attempt.exists():raise ValueError('Existing attempt: reconcile only, never replay put')
    attempt.mkdir(parents=True,exist_ok=False)
    write_once(attempt/'INTENT.json',dict(binding=b,generation=generation(b),automatic_replay=False))
    claims=local_path(BASE,root)/'claims';claims.mkdir(exist_ok=True)
    claim=claims/generation(b);claim.mkdir(exist_ok=False)
    write_once(claim/'INTENT.json',dict(binding=b,attempt=attempt.relative_to(root).as_posix()))
    store.private = attempt/'private'
    store.bind_namespace(dict(schema='doastra.drive.namespace.v1',line='b1',parent_id=PARENT,
                             app_property_key='doastra_line',app_property_value='b1'),'b1')
    provider=store.put(local_path(b['archive'],root),'b1',generation(b),b['sha256'],b['bytes'])
    stable=read(attempt/'private/uploads'/('b1-'+generation(b)+'.json'))
    if stable.get('file_id') != provider.get('file_id') or stable.get('receipt') != provider:
        raise ValueError('Original Store stable-ID commit differs')
    provider_valid(provider,b,generation(b));verify_remote(store.api,provider,b)
    if binding(index,root,True) != b:raise ValueError('Source identity changed during backup')
    result=dict(binding=b,provider=provider,backup_only=True,local_deletion=False)
    write_once(attempt/'COMMITTED.json',result)
    return result


def reconcile(index, api, root=ROOT):
    b=binding(index,root);saved=existing(index,b,root)
    if saved:
        verify_remote(api,saved['provider'],b);return saved
    attempt=local_path(local_path(BASE,root)/f'unit{index:03d}',root)
    intent=read(attempt/'INTENT.json')
    if intent != dict(binding=b,generation=generation(b),automatic_replay=False):raise ValueError('Intent differs')
    journal=read(attempt/'private/uploads'/('b1-'+generation(b)+'.json'))
    if any(journal.get(k)!=v for k,v in dict(line='b1',generation=generation(b),parent=PARENT,
                                           sha256=b['sha256'],bytes=b['bytes']).items()):
        raise ValueError('Original stable-ID journal differs')
    provider=dict(file_id=journal['file_id'],parent_id=PARENT,line='b1',generation=generation(b),
                  sha256=b['sha256'],bytes=b['bytes'],tier=TIER)
    provider_valid(provider,b,generation(b));verify_remote(api,provider,b)
    result=dict(binding=b,provider=provider,backup_only=True,local_deletion=False,reconciled=True)
    write_once(attempt/'COMMITTED.json',result)
    return result


def restore(index, destination, api, root=ROOT):
    b=binding(index,root);saved=existing(index,b,root)
    if not saved:raise ValueError('Verified backup required before restore')
    dest=local_path(destination,root);dest.relative_to(local_path(RESTORES,root))
    if dest == local_path(RESTORES,root):raise ValueError('Named isolated restoration directory required')
    if dest.exists():raise FileExistsError('Restore destination already exists; retained attempt is not overwritten')
    if shutil.disk_usage(root).free < b['bytes'] + (64<<20):raise ValueError('Insufficient local restoration space')
    dest.mkdir(parents=True,exist_ok=False)
    write_once(dest/'INTENT.json',dict(binding=b,provider=saved['provider']))
    temporary=dest/'RESULTS.tar.partial'
    with temporary.open('xb') as stream:
        verify_remote(api,saved['provider'],b,stream);stream.flush();os.fsync(stream.fileno())
    if temporary.stat().st_size != b['bytes'] or sha(temporary) != b['sha256']:
        raise ValueError('Restored local bytes differ; partial retained')
    member_count = audit_members(temporary,b,root)
    target=dest/'RESULTS.tar'
    os.link(temporary,target);temporary.unlink()
    result=dict(status='ISOLATED_ARCHIVE_RESTORED_FULL_SHA_VERIFIED',binding=b,provider=saved['provider'],
                destination=target.relative_to(root).as_posix(),member_count=member_count,
                original_accepted_bytes=True, new_optimizer_updates=0,
                observed_utc=datetime.now(timezone.utc).isoformat())
    write_once(dest/'RESTORED.json',result)
    return result


def audit_members(archive,b,root=ROOT):
    """Same safe-file/member hash conditions as the existing acceptor's read_archive.

    No model loading: exact archive and member hashes retain the original full
    acceptance; this check does not rerun the optimizer or claim new acceptance.
    """
    manifest_path=local_path(b['archive_manifest'],root)
    if sha(manifest_path)!=b['archive_manifest_sha256']:raise ValueError('Manifest changed')
    expected=read(manifest_path)['members'];observed={}
    with tarfile.open(archive) as stream:
        for member in stream:
            name=member.name;rel=PurePosixPath(name)
            if (not member.isfile() or rel.is_absolute() or '..' in rel.parts or ':' in name
                    or '\\' in name or rel.as_posix()!=name or name in observed):
                raise ValueError('Unsafe or duplicate archive member')
            h=hashlib.sha256()
            with stream.extractfile(member) as source:
                for block in iter(lambda:source.read(8*1024**2),b''):h.update(block)
            observed[name]=h.hexdigest()
    if observed!=expected:raise ValueError('Restored member inventory differs')
    return len(observed)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['inspect','backup','reconcile','restore']);p.add_argument('--index',type=int,required=True)
    p.add_argument('--destination');a=p.parse_args()
    if a.action=='inspect':
        b=binding(a.index);print(json.dumps(dict(binding=b,existing_backup=existing(a.index,b)),indent=2));return
    if os.name != 'posix':raise ValueError('Use existing project WSL Drive venv')
    if a.action=='restore' and not a.destination:p.error('restore requires --destination')
    from research.pusht_formal_act_20261024.runtime_assets.drive_transport import DriveAPI,LocalAuth,Store
    def timeout(*unused):raise TimeoutError('Finite600s operation expired; preserve original attempt')
    signal.signal(signal.SIGALRM,timeout);signal.alarm(600)
    os.umask(0o077)
    try:
        api=DriveAPI(LocalAuth())
        result=backup(a.index,Store(api)) if a.action=='backup' else (
            reconcile(a.index,api) if a.action=='reconcile' else restore(a.index,a.destination,api))
        print(json.dumps(result,indent=2))
    except Exception as error:
        # Transport exception text can include signed session URLs. Keep it private.
        print(json.dumps(dict(status='FAILED_PRESERVE_ORIGINAL_ATTEMPT',error_type=type(error).__name__,
                              automatic_replay=False)))
        raise SystemExit(1) from None
    finally:signal.alarm(0)


if __name__=='__main__':main()
