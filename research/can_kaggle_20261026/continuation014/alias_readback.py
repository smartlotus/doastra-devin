"""Exact observed version1 transport alias, never arbitrary normalization."""
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import zipfile
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic, read, sha
from research.b1_remaining_kaggle_20261025.dataset_transport import metadata, indexed_files

ORIGINAL = 'libstdc++.so.6.0.33'
REMOTE = 'libstdc.so.6.0.33'
REF = 'lotus30/can-cpu-restore-assets012'
ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT/'.runtime/can_kaggle_20261026/runtime012_stage'
REPORT = ROOT/'reports/can_kaggle_20261026/runtime012_stage'


def transport_map(expected):
    if ORIGINAL not in expected or REMOTE in expected:
        raise ValueError('Exact one-to-one alias required; collision or missing original')
    names = {name: REMOTE if name == ORIGINAL else name for name in expected}
    if len(set(names.values())) != len(names):
        raise ValueError('Transport filename collision')
    return names


def verify_index(actual, expected):
    names = transport_map(expected)
    if actual != {names[name]: row['bytes'] for name,row in expected.items()}:
        raise ValueError('Only exact observed alias and unchanged full index allowed')
    return names


def download(api, expected, destination, *, describe=metadata, index=indexed_files):
    names = verify_index(index(api, REF+'/1'), expected)
    if describe(api, REF) != dict(private=True, version=1):
        raise ValueError('Private version1 required')
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError('Existing/partial alias readback retained; no automatic overwrite')
    reserve = sum(row['bytes'] for row in expected.values()) + max(row['bytes'] for row in expected.values()) + 3*1024**3
    if shutil.disk_usage(destination.parent).free < reserve:
        raise OSError('Original full-byte readback capacity guard')
    destination.mkdir()
    atomic(destination/'INTENT.json', dict(dataset=REF+'/1',aliases={ORIGINAL:REMOTE},expected=expected,automatic_replay=False))
    verified = {}
    try:
        for number, (name,row) in enumerate(expected.items()):
            remote = names[name]
            attempt = destination/('%02d'%number)
            attempt.mkdir()
            if shutil.disk_usage(destination).free < row['bytes']*2+3*1024**3:
                raise OSError('Realtime readback capacity')
            with contextlib.redirect_stdout(io.StringIO()):
                api.dataset_download_file(REF+'/1',remote,path=str(attempt),quiet=True,force=False,unzip=False)
            candidate = attempt/remote
            envelope = candidate.with_suffix(candidate.suffix+'.zip')
            if not candidate.exists() and envelope.is_file():
                with zipfile.ZipFile(envelope) as archive:
                    members = archive.infolist()
                    if len(members)!=1 or members[0].filename!=remote or members[0].file_size!=row['bytes']:
                        raise ValueError('Unexpected alias download envelope')
                    with archive.open(members[0]) as inp,candidate.open('xb') as out:
                        shutil.copyfileobj(inp,out)
            if not candidate.is_file() or candidate.stat().st_size!=row['bytes'] or sha(candidate)!=row['sha256']:
                raise ValueError('Full SHA readback differs: '+name)
            local = attempt/name
            if local != candidate:
                os.link(candidate,local)  # preserve raw provider filename and original-name bytes
            verified[name] = dict(**row,provider_name=remote,local_original_name=str(local),raw_provider_path=str(candidate))
        if describe(api,REF)!=dict(private=True,version=1):
            raise ValueError('Provider dataset identity changed')
        verify_index(index(api,REF+'/1'),expected)
        result = dict(status='PRIVATE_VERSION1_EXACT_ALIAS_FULL_BYTES_VERIFIED',dataset=REF+'/1',
            aliases={ORIGINAL:REMOTE},files=verified,science_admission=False,vm_submitted=False)
        atomic(destination/'READBACK_ALIAS014.json',result)
        return result
    except BaseException as exc:
        atomic(destination/'ERROR.json',dict(status='PARTIAL_RETAINED_NO_AUTOMATIC_RETRY',error_type=type(exc).__name__))
        raise


def main():
    from .host import actions
    can = actions()
    expected = can.check()['files']
    if len(expected)!=26:
        raise ValueError('Original26 files required')
    if read(BASE/'upload/INTENT.json')['ref'] != REF:
        raise ValueError('Original create intent required')
    from research.kaggle_adapter_20261024.account import authenticated_api
    result=download(authenticated_api(),expected,BASE/'upload/readback_alias014')
    print(json.dumps(dict(status=result['status'],files=len(result['files']),aliases=result['aliases'])))


if __name__=='__main__': main()
