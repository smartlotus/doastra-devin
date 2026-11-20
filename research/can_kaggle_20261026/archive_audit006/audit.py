"""Inspect original Can archive in place; never extract, install or import native code."""
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import sys
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'reports/can_kaggle_20261026/archive_audit006'
ORIGINAL = ROOT / 'reports/branch3_can_r2_20261020'

def digest(stream):
    return hashlib.file_digest(stream, 'sha256').hexdigest()

def file_sha(path):
    with path.open('rb') as stream:
        return digest(stream)

def main():
    archive = ROOT / '.runtime/can_kaggle_20261026/environment_restore006/environment.tar'
    contract_path = ORIGINAL / 'can_min_path_diag_v4/CPU_PREPARATION_CONTRACT.json'
    contract = json.loads(contract_path.read_text())
    expected = contract['installed_source_files']
    shared = ROOT / 'research/act_eval_suffix_kaggle_20261026/exact_runtime_integration.py'
    spec = importlib.util.spec_from_file_location('shared_tags', shared)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    source_rows = {}; wheels = []; library_rows = []
    with tarfile.open(archive, 'r:') as tar:
        members = tar.getmembers(); names = [m.name for m in members]
        assert len(names) == len(set(names)) == 82
        lock = json.load(tar.extractfile('run/WHEEL_LOCK.json'))
        libraries = json.load(tar.extractfile('run/OSMESA_STATIC.json'))
        for manifest in ('WHEEL_LOCK.json', 'OSMESA_STATIC.json'):
            original = ORIGINAL / 'c1_recovery_v3/received/run' / manifest
            assert digest(tar.extractfile('run/'+manifest)) == file_sha(original)
        for row in lock['wheels']:
            member = tar.getmember('wheelhouse/'+row['filename'])
            actual_sha = digest(tar.extractfile(member))
            assert member.size == row['bytes'] and actual_sha == row['sha256']
            with tar.extractfile(member) as stream, zipfile.ZipFile(stream) as wheel:
                entries = wheel.namelist()
                meta = next(n for n in entries if n.endswith('.dist-info/WHEEL'))
                tags = [line[5:] for line in wheel.read(meta).decode().splitlines() if line.startswith('Tag: ')]
                assert any(module.compatible_tag(tag) for tag in tags)
                for name in expected:
                    if name in entries:
                        assert name not in source_rows
                        actual = hashlib.sha256(wheel.read(name)).hexdigest()
                        source_rows[name] = dict(wheel=row['filename'],sha256=actual,match=actual==expected[name])
                        assert actual == expected[name]
            wheels.append(dict(filename=row['filename'],bytes=member.size,sha256=actual_sha,tags=tags))
        assert set(source_rows) == set(expected)
        prefix = '/content/doastra_can_c1_recovery_v3/'
        for name, identity in libraries['files'].items():
            member_name = name[len(prefix):] if name.startswith(prefix) else name.lstrip('/')
            member = next((m for m in members if m.name == member_name and m.isfile()), None)
            contained = dict(bytes=member.size,sha256=digest(tar.extractfile(member))) if member else None
            if contained is not None: assert contained == identity
            path = Path(name)
            local = dict(bytes=path.stat().st_size,sha256=file_sha(path)) if sys.platform=='linux' and path.is_file() else None
            library_rows.append(dict(original_path=name,expected=identity,archive_bytes=contained,
                local=local,local_status='MATCH' if local==identity else 'MISSING' if local is None else 'DIFFERENT'))
    result = dict(status='ARCHIVE_STATIC_CONTENT_PASS_LOCAL_RESTORE_BLOCKED',
        platform=dict(python=sys.version,machine=platform.machine(),libc=platform.libc_ver()),
        archive=dict(path=str(archive),bytes=archive.stat().st_size,members=len(members),sha256=file_sha(archive)),
        wheels=wheels,installed_source_files=source_rows,libraries=library_rows,
        external_libraries_have_no_archive_bytes=[r['original_path'] for r in library_rows if r['archive_bytes'] is None],
        extraction_bytes=0,native_calls=0,model_calls=0,installation_calls=0,
        inputs={str(p.relative_to(ROOT)):file_sha(p) for p in (contract_path,shared,Path(__file__))})
    assert result['archive']['sha256']=='db1accf72b29bcec5a89008f8d3edd48170f17a1b479070d34664e05400b9db2'
    with (OUT/'RESULT.json').open('x') as stream:
        json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps(dict(wheels=len(wheels),sources=len(source_rows),libraries_with_bytes=sum(r['archive_bytes'] is not None for r in library_rows),local={s:sum(r['local_status']==s for r in library_rows) for s in ('MATCH','DIFFERENT','MISSING')},extraction_bytes=0)))

if __name__ == '__main__': main()
