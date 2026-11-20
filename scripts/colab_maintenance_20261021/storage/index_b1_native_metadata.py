"""One fixed Drive tar stream; persist only verified dependency text, no wheels."""
from datetime import datetime, timezone
from email.parser import BytesParser
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import time
import traceback
import zipfile

ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT / 'reports/colab_maintenance_20261021/storage'
FILE_ID = '1Wrf7P29z4Qub-NUI02LKOFGdpx0NhGSD'
EXPECTED_BYTES = 34088960
EXPECTED_SHA = '6cf319965ab52bbeb48c49dd918c0f3e9496070478405921738956ec85057378'
TRANSPORT_SHA = '77961ab7581281f27f08dd2dbf61a9e7525c808a9e5dde5867a7f20b60eb59aa'


def dependency_analysis(wheels):
    from packaging.markers import default_environment
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    from packaging.version import Version
    env = default_environment()
    env.update(python_version='3.13', python_full_version='3.13.0',
               os_name='posix', sys_platform='linux', platform_system='Linux',
               platform_machine='x86_64', implementation_name='cpython',
               platform_python_implementation='CPython', implementation_version='3.13.0')
    by_name = {canonicalize_name(w['name']): w for w in wheels}
    if len(by_name) != len(wheels):
        raise ValueError('Duplicate wheel distribution identity')
    extras = {name: set() for name in by_name}
    # All pinned native distributions are installed. Follow extras requested by
    # their active requirements without importing any packaged code.
    for _ in range(len(wheels) + 1):
        changed = False
        for name, wheel in by_name.items():
            for raw in wheel['requires_dist']:
                req = Requirement(raw)
                active = req.marker is None or any(req.marker.evaluate(dict(env, extra=e))
                                                   for e in [''] + sorted(extras[name]))
                dep = canonicalize_name(req.name)
                if active and dep in extras:
                    before = len(extras[dep]); extras[dep].update(req.extras)
                    changed |= len(extras[dep]) != before
        if not changed:
            break
    else:
        raise ValueError('Extras closure did not converge')
    edges = []
    for name, wheel in by_name.items():
        wheel['activated_extras_from_native_dependencies'] = sorted(extras[name])
        for raw in wheel['requires_dist']:
            req = Requirement(raw)
            if canonicalize_name(req.name) != 'fsspec':
                continue
            active = req.marker is None or any(req.marker.evaluate(dict(env, extra=e))
                                               for e in [''] + sorted(extras[name]))
            edges.append(dict(distribution=wheel['name'], version=wheel['version'],
                              requires_dist=raw, active_in_native_closure=active,
                              allows_fsspec_2026_2_0=Version('2026.2.0') in req.specifier))
    return dict(target_environment=env, candidate_fsspec='2026.2.0',
                fsspec_requirement_edges=edges,
                all_active_native_fsspec_requirements_accept_candidate=all(
                    e['allows_fsspec_2026_2_0'] for e in edges if e['active_in_native_closure']),
                scope='Native wheel declared fsspec constraints only; not merged pip check or native runtime qualification')


def main():
    private = REPORT / '.private/b1_native_metadata_scan'
    output = REPORT / 'B1_NATIVE_DEPENDENCY_METADATA_072.json'
    small = REPORT / 'b1_native_metadata_small_text'
    if private.exists() or output.exists() or small.exists():
        raise FileExistsError('Immutable scan output already exists; inspect it instead of repeating GET')
    private.mkdir()
    staged = private / 'small_pending'; staged.mkdir()
    transport = ROOT / 'webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/drive_transport_20261021/drive_transport.py'
    if hashlib.sha256(transport.read_bytes()).hexdigest() != TRANSPORT_SHA:
        raise ValueError('Original transport source changed')
    spec = importlib.util.spec_from_file_location('b1_native_read', transport)
    tr = importlib.util.module_from_spec(spec); spec.loader.exec_module(tr)
    class Cached:
        def bearer(self, force=False):
            if force:
                raise RuntimeError('No refresh in metadata scan')
            info = json.loads((ROOT / '.runtime/drive_transport_20261021/private/token.json').read_bytes())
            expiry = datetime.fromisoformat(info['expiry'].replace('Z', '+00:00')).timestamp()
            if expiry <= time.time() + 60 or set(info['scopes']) != set(tr.SCOPES):
                raise RuntimeError('Existing cached grant insufficient; no login or refresh fallback')
            return info['token'], None
    import requests
    proxy = requests.utils.get_environ_proxies('https://www.googleapis.com/').get('https')
    if not proxy:
        raise RuntimeError('Existing per-session user route required')
    session = requests.Session(); session.trust_env = False
    session.proxies = {'http': proxy, 'https': proxy}
    session.verify = os.environ.get('REQUESTS_CA_BUNDLE') or os.environ.get('CURL_CA_BUNDLE') or True
    api = tr.DriveAPI(Cached(), session=session); response = None
    result = dict(schema='doastra.storage.native_dependency_metadata.v1',
                  handoff_id='B1-STUDENT-ONE-01/native-lock-metadata/6cf31996',
                  observed_at_utc=datetime.now(timezone.utc).isoformat(),
                  archive=dict(file_id=FILE_ID, expected_bytes=EXPECTED_BYTES, expected_sha256=EXPECTED_SHA),
                  scanner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  transport_sha256=TRANSPORT_SHA, members=[], wheels=[], small_text_files=[],
                  credential_refreshes=0, access_exports=0, provider_writes=0, VM_calls=0,
                  package_installs=0, wheel_or_archive_files_saved=0, packaged_code_imports=0)
    class Reader:
        def __init__(self, raw):
            self.raw = raw; self.count = 0; self.digest = hashlib.sha256()
        def read(self, n=-1):
            b = self.raw.read(n); self.count += len(b)
            if self.count > EXPECTED_BYTES:
                raise ValueError('Archive exceeds exact frozen length')
            self.digest.update(b); return b
    pending = []; captured = {}; seen = set(); total = 0
    def stage_text(relative, data):
        if len(data) > 1024 * 1024:
            raise ValueError('Dependency text too large')
        data.decode('utf8')
        if re.search(rb'(?i)(access_token|refresh_token|client_secret|runtime_proxy_token)\s*["\x27]?\s*[:=]', data):
            raise ValueError('Credential-like field found in metadata')
        target = staged / relative; target.resolve().relative_to(staged.resolve())
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as f:
            f.write(data); f.flush(); os.fsync(f.fileno())
        pending.append((relative, data))
    try:
        meta = api.metadata(FILE_ID)
        if int(meta.get('size', -1)) != EXPECTED_BYTES or meta.get('sha256Checksum', EXPECTED_SHA) != EXPECTED_SHA:
            raise ValueError('Original provider metadata differs')
        response = api.request('GET', tr.API + 'files/' + FILE_ID, params={'alt': 'media'},
                              headers={'Accept-Encoding': 'identity', 'Cache-Control': 'no-cache'}, stream=True)
        if response.headers.get('Content-Encoding', 'identity') not in ('', 'identity'):
            raise ValueError('Unexpected transfer encoding')
        reader = Reader(response.raw)
        with tarfile.open(fileobj=reader, mode='r|*') as archive:
            for member in archive:
                path = PurePosixPath(member.name)
                if member.name in seen or path.is_absolute() or '..' in path.parts or '\\' in member.name or ':' in member.name:
                    raise ValueError('Unsafe or duplicate tar member')
                seen.add(member.name)
                if len(seen) > 512 or not (member.isfile() or member.isdir()):
                    raise ValueError('Unexpected member count/type')
                if member.isdir():
                    continue
                total += member.size
                if total > 128 * 1024**2 or member.size > 40 * 1024**2:
                    raise ValueError('Frozen environment member capacity exceeded')
                capture = path.name in ('requirements.lock', 'manifest.json') or path.name.endswith('.whl')
                stream = archive.extractfile(member); h = hashlib.sha256(); count = 0
                data = bytearray() if capture else None
                while True:
                    block = stream.read(1024 * 1024)
                    if not block:
                        break
                    h.update(block); count += len(block)
                    if capture:
                        data.extend(block)
                stream.close()
                if count != member.size:
                    raise ValueError('Truncated tar member')
                result['members'].append(dict(path=member.name, bytes=count, sha256=h.hexdigest()))
                if path.name in ('requirements.lock', 'manifest.json'):
                    if path.name in captured:
                        raise ValueError('Ambiguous lock/manifest basename')
                    captured[path.name] = bytes(data)
                    stage_text(Path(path.name), bytes(data))
                elif path.name.endswith('.whl'):
                    with zipfile.ZipFile(io.BytesIO(data)) as wheel:
                        infos = [i for i in wheel.infolist() if i.filename.endswith('.dist-info/METADATA')]
                        if len(infos) != 1 or infos[0].file_size > 1024 * 1024:
                            raise ValueError('Ambiguous or oversized wheel METADATA')
                        metadata = wheel.read(infos[0])
                    msg = BytesParser().parsebytes(metadata)
                    relative = Path('wheels') / path.name / 'METADATA'
                    stage_text(relative, metadata)
                    result['wheels'].append(dict(wheel_member=member.name, wheel_bytes=count,
                        wheel_sha256=h.hexdigest(), metadata_member=infos[0].filename,
                        metadata_sha256=hashlib.sha256(metadata).hexdigest(), metadata_bytes=len(metadata),
                        name=msg['Name'], version=msg['Version'], requires_python=msg['Requires-Python'],
                        provides_extra=msg.get_all('Provides-Extra', []), requires_dist=msg.get_all('Requires-Dist', [])))
                del data
        while reader.read(1024 * 1024):
            pass
        if reader.count != EXPECTED_BYTES or reader.digest.hexdigest() != EXPECTED_SHA:
            raise ValueError('Whole fixed environment SHA/length mismatch')
        if set(captured) != {'requirements.lock', 'manifest.json'}:
            raise ValueError('Required original lock/manifest missing')
        rows = {r['path']: r for r in result['members']}
        manifest = json.loads(captured['manifest.json'])
        matches = []
        for asset in manifest['assets']:
            row = rows[asset['path']]
            ok = row['bytes'] == asset['bytes'] and row['sha256'] == asset['sha256']
            if not ok:
                raise ValueError('Original manifest member mismatch')
            matches.append(asset['path'])
        result['manifest_assets_verified'] = matches
        result['dependency_analysis'] = dependency_analysis(result['wheels'])
        small.mkdir()
        for relative, data in pending:
            target = small / relative; target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(staged / relative, target)
            if hashlib.sha256(target.read_bytes()).digest() != hashlib.sha256(data).digest():
                raise ValueError('Small dependency text readback differs')
            result['small_text_files'].append(dict(path=target.relative_to(ROOT).as_posix(),
                bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
        result.update(status='WHOLE_ARCHIVE_MEMBER_MANIFEST_AND_METADATA_VERIFIED',
                      actual_archive_bytes=reader.count, actual_archive_sha256=reader.digest.hexdigest(),
                      completed_at_utc=datetime.now(timezone.utc).isoformat())
    except Exception as error:
        raw = traceback.format_exc().encode()
        with (private / 'scan_error.txt').open('xb') as f:
            f.write(raw); f.flush(); os.fsync(f.fileno())
        result.update(status='METADATA_NOT_FULLY_VERIFIED', error_type=type(error).__name__,
                      private_error_sha256=hashlib.sha256(raw).hexdigest())
    finally:
        if response is not None:
            response.close()
        session.close()
    with output.open('x', encoding='utf8') as f:
        json.dump(result, f, indent=2); f.write('\n'); f.flush(); os.fsync(f.fileno())
    print(json.dumps({k: result[k] for k in ('status', 'archive', 'credential_refreshes', 'provider_writes', 'VM_calls', 'wheel_or_archive_files_saved')}))
    return 0 if result['status'] == 'WHOLE_ARCHIVE_MEMBER_MANIFEST_AND_METADATA_VERIFIED' else 1


if __name__ == '__main__':
    raise SystemExit(main())
