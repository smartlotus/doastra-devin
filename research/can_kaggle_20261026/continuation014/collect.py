"""Root-invoked terminal evidence collection, never launch or resource release.

Download existing raw reports/logs from CPU012, including failed attempts.
This is explicitly not a portable copy of the installed environment.
"""
import json
from pathlib import Path
import re
import shutil
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic, read, sha
from research.b1_remaining_kaggle_20261025.reference_outputs import identity, normalize_ref
from research.b1_remaining_kaggle_20261025.provider_snapshot import snapshot

PATTERN = r'^can_runtime012/(?:reports/[^/]+[.]json|LIBRARY_MAP[.]json|restore/work/cache/[^/]+[.](?:log|lock))$'


def collect(api, submission, notebook, destination, *, query=snapshot):
    """Supply original SAVE_RESPONSE and frozen runtime012 notebook objects."""
    return _collect(api, submission, notebook, destination, query=query, pattern=PATTERN)


def _collect(api, submission, notebook, destination, *, query, pattern):
    ref = normalize_ref(submission['ref'])
    if ref != 'lotus30/can-cpu-restore012':
        raise ValueError('Exact original Can CPU012 submission required')
    destination = Path(destination)
    if shutil.disk_usage(destination.parent).free < 3 * 1024**3:
        raise OSError('Preserve original 3GiB headroom')
    destination.mkdir(exist_ok=False)
    payload = destination / 'files'
    payload.mkdir()
    atomic(destination / 'INTENT.json', dict(submission=submission,
        scope='CAN_CPU_RESTORE_ONLY_012', automatic_replay=False,
        full_environment_archive=False, pattern=pattern))
    try:
        before = query(ref)
        atomic(destination / 'BEFORE.json', before)
        status = identity(before, submission, notebook)
        files = {}
        token = ''
        seen = set()
        for page in range(8):
            names, following = api.kernels_output(ref, path=str(payload.resolve()),
                file_pattern=pattern, quiet=True, force=False, page_token=token, page_size=100)
            atomic(destination / ('PAGE_%d.json' % page), dict(files=names, next_page_token=following))
            for name in names:
                path = Path(name).resolve()
                relative = path.relative_to(payload.resolve()).as_posix()
                if not re.fullmatch(pattern, relative) or relative in files or not path.is_file():
                    raise ValueError('Unexpected/duplicate output')
                files[relative] = dict(bytes=path.stat().st_size, sha256=sha(path))
            if not following:
                break
            if following in seen:
                raise ValueError('Repeated cursor')
            seen.add(following)
            token = following
        else:
            raise ValueError('Evidence page bound exceeded')
        after = query(ref)
        atomic(destination / 'AFTER.json', after)
        if identity(after, submission, notebook) != status:
            raise ValueError('Terminal status changed')
        result = dict(status='RAW_CPU_EVIDENCE_COLLECTED_NOT_ACCEPTED',
            provider_status=status, submission=submission, files=files,
            resource_release_verified=False, full_environment_archive=False,
            science_admission=False)
        atomic(destination / 'DOWNLOAD.json', result)
        return result
    except BaseException as exc:
        atomic(destination / 'ERROR.json', dict(status='PARTIAL_RETAINED_NO_REPLAY', error_type=type(exc).__name__))
        raise


def collect_engineering(api, submission, notebook, destination, *, query=snapshot):
    """Collect revision014 raw evidence then its full recovery tar, if finalized.

    Supply the actual revision014 notebook used for this submission. A partial
    cloud archive is retained by the provider and is never accepted as complete.
    """
    pattern = r'^can_cpu012_engineering014/(?:[^/]+[.](?:json|log)|source/[^/]+)$'
    raw = _collect(api, submission, notebook, destination, query=query, pattern=pattern)
    destination = Path(destination)
    prefix = 'can_cpu012_engineering014'
    payload = destination/'files'
    receipt_path = payload/prefix/'RECOVERY.json'
    if not receipt_path.is_file():
        return dict(raw, full_archive_status='NO_FINALIZED_ARCHIVE_PRESERVE_PROVIDER_PARTIAL')
    receipt = read(receipt_path)
    if receipt.get('status') != 'FULL_TREE_ARCHIVED_AND_READBACK_VERIFIED':
        raise ValueError('Cloud full recovery manifest not verified')
    size = receipt.get('bytes')
    if type(size) is not int or size <= 0 or shutil.disk_usage(destination).free < size+3*1024**3:
        raise OSError('Full archive plus original3GiB headroom required')
    target = payload/prefix/'RECOVERY.tar'
    if target.exists():
        raise FileExistsError('Existing output retained; never overwrite')
    ref = normalize_ref(submission['ref'])
    names, following = api.kernels_output(ref,path=str(payload.resolve()),
        file_pattern=r'^can_cpu012_engineering014/RECOVERY[.]tar$',quiet=True,
        force=False,page_token='',page_size=100)
    if following or [Path(name).resolve() for name in names] != [target.resolve()]:
        raise ValueError('Exact one recovery archive required')
    if target.stat().st_size != size or sha(target) != receipt['sha256']:
        raise ValueError('Full recovery archive provider readback differs')
    after = query(ref)
    atomic(destination/'ARCHIVE_AFTER.json',after)
    if identity(after,submission,notebook) != raw['provider_status']:
        raise ValueError('Provider terminal identity changed during archive download')
    result = dict(status='FULL_RECOVERY_ARCHIVE_BYTES_READBACK_NOT_SCIENCE',
        archive_bytes=size,archive_sha256=receipt['sha256'],
        installed_environment_present=receipt.get('installed_environment_present'),
        resource_release_verified=False,science_admission=False,
        source_submission=submission)
    atomic(destination/'FULL_ARCHIVE_READBACK.json',result)
    return result
