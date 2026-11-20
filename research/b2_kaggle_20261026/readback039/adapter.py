"""Root-only bounded continuation of original B2 input full-byte readback.

No provider/auth on import. Existing bytes and failed attempts remain immutable.
"""
import argparse
import contextlib
import hashlib
import io
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
BASE = ROOT/'reports/b2_kaggle_20261026/execution036/final001'
OUT = ROOT/'reports/b2_kaggle_20261026/readback039'
REF = 'lotus30/b2-hold-eight-attempts011-input/1'
FLOOR = 3*1024**3


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    with Path(path).open('x', encoding='utf8') as f:
        json.dump(value, f, indent=2, allow_nan=False)


def valid(path, row):
    return (not path.is_symlink() and path.is_file()
            and path.stat().st_size == row['bytes'] and sha(path) == row['sha256'])


def download(api, name, destination):
    """Never let timestamp/length skip bypass the SDK's resume validator.

    Caller already skipped fully SHA-verified files. force=False preserves
    Range/If-Range for genuinely shorter matching partials. Equal-size corrupt
    copies instead reach download_file, whose validator refuses their resume.
    """
    original = api.download_needed
    api.download_needed = lambda *args, **kwargs: True
    try:
        return api.dataset_download_file(REF, name, path=destination,
                                        force=False, quiet=True, unzip=False)
    finally:
        api.download_needed = original


def worker(pipe, operation, payload):
    """Each worker owns its requests; its process handle bounds even DNS/TLS."""
    try:
        import requests
        original = requests.sessions.Session.send
        def bounded_send(session, request, **kwargs):
            kwargs['timeout'] = (20, 60)
            kwargs['verify'] = True
            return original(session, request, **kwargs)
        requests.sessions.Session.send = bounded_send
        from research.kaggle_adapter_20261024.account import authenticated_api
        from research.b1_remaining_kaggle_20261025.dataset_transport import metadata, indexed_files
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            api = authenticated_api()
            if operation == 'metadata':
                result = metadata(api, REF.rsplit('/', 1)[0])
            elif operation == 'index':
                result = indexed_files(api, REF)
            elif operation == 'download':
                name, destination = payload
                download(api, name, destination)
                result = {'download_returned': True}
            else:
                raise ValueError('Unknown readonly operation')
        pipe.send({'ok': True, 'result': result})
    except BaseException as exc:
        # Exception strings can contain signed URLs or credentials.
        pipe.send({'ok': False, 'error_type': type(exc).__name__})
    finally:
        pipe.close()


def bounded(operation, payload, seconds, target=worker):
    ctx = mp.get_context('spawn')
    receiver, sender = ctx.Pipe(duplex=False)
    process = ctx.Process(target=target, args=(sender, operation, payload))
    process.start()
    sender.close()
    try:
        if not receiver.poll(seconds):
            raise TimeoutError('Readonly operation deadline: '+operation)
        result = receiver.recv()
        if not result['ok']:
            raise RuntimeError('Readonly operation failed: '+result['error_type'])
        return result['result']
    finally:
        # Only the exact child handle created above; no PID discovery/tree kill.
        process.join(0.2)
        if process.is_alive():
            process.terminate()
            process.join(5)
        if process.is_alive():
            process.kill()
            process.join(5)
        receiver.close()
        if process.is_alive():
            raise RuntimeError('Owned readonly child did not exit')


def extract(attempt, name, row):
    candidate = attempt/name
    envelope = attempt/(name+'.zip')
    if valid(candidate, row):
        return candidate
    if envelope.is_file():
        # Preserve even an incomplete bare candidate; never overwrite it while
        # accepting a separately downloaded correct archive.
        extracted = attempt/'extracted'/name
        extracted.parent.mkdir(exist_ok=True)
        with zipfile.ZipFile(envelope) as z:
            if z.namelist() != [name] or z.getinfo(name).file_size != row['bytes']:
                raise ValueError('Unexpected provider envelope')
            with z.open(name) as source, extracted.open('xb') as dest:
                shutil.copyfileobj(source, dest)
        candidate = extracted
    if not valid(candidate, row):
        raise ValueError('Full readback differs: '+name)
    return candidate


def continue_readback(destination, *, prior=(), seconds=1800, call_seconds=180,
                      provider=bounded, base=BASE, check=None, floor=FLOOR):
    deadline = time.monotonic()+seconds
    destination = Path(destination).resolve()
    destination.relative_to(OUT.resolve())
    if seconds <= 0 or call_seconds <= 0 or seconds > 3600 or call_seconds > 600:
        raise ValueError('Finite bounded readback budget required')
    if check is None:
        from research.b2_kaggle_20261026.execution036.root_actions import check
    value = check(base)
    frozen = sha(base/'STAGING.json')
    if value['dataset_ref'] != REF or len(value['files']) != 34:
        raise ValueError('Original exact 34-file v1 required')
    if read(base/'upload/INTENT.json')['ref'] != REF.rsplit('/', 1)[0]:
        raise ValueError('Original publication intent required')
    if (base/'upload/READBACK.json').exists():
        raise FileExistsError('Readback already published')
    roots = [base/'upload/readback']
    for item in prior:
        p = Path(item).resolve(); p.relative_to(OUT.resolve())
        receipt = read(p/'INTENT.json')
        if receipt['staging_sha256'] != frozen or receipt['ref'] != REF:
            raise ValueError('Prior attempt identity differs')
        roots.append(p/'files')
    destination.mkdir(parents=True, exist_ok=False)
    write(destination/'INTENT.json', dict(ref=REF, staging_sha256=frozen,
          seconds=seconds, call_seconds=call_seconds, floor_bytes=floor,
          original_owner_confirmed_exited_by_root=True))
    def call(operation, payload=None):
        remaining = deadline-time.monotonic()
        if remaining <= 0: raise TimeoutError('Overall readback deadline')
        return provider(operation, payload, min(call_seconds, remaining))
    def identity():
        if call('metadata') != dict(private=True, version=1):
            raise ValueError('Private v1 changed')
        if call('index') != {n:r['bytes'] for n,r in value['files'].items()}:
            raise ValueError('Exact v1 index differs')
    paths = {}
    try:
        identity()
        for index, (name, row) in enumerate(value['files'].items()):
            if Path(name).name != name: raise ValueError('Flat names required')
            candidates = [path for p in roots for path in
                          (p/('%02d'%index)/name, p/('%02d'%index)/'extracted'/name)]
            existing = next((p for p in candidates if valid(p, row)), None)
            if existing:
                paths[name] = str(existing)
            else:
                if shutil.disk_usage(base).free < 2*row['bytes']+floor:
                    raise OSError('Original 3GiB floor required')
                attempt = destination/'files'/('%02d'%index)
                attempt.mkdir(parents=True)
                # Copy opaque SDK partial + marker, never parse/log marker.
                # SDK validates ETag/Last-Modified before Range/If-Range resume.
                for old in reversed(candidates):
                    for source in (old, old.with_name(name+'.zip')):
                        marker = Path(str(source)+'.kaggle-partial')
                        if (source.is_file() and not source.is_symlink() and marker.is_file()
                                and 0 < source.stat().st_size <= row['bytes']+1024*1024
                                and (source.name == name+'.zip' or source.stat().st_size < row['bytes'])):
                            shutil.copyfile(source, attempt/source.name)
                            shutil.copyfile(marker, attempt/marker.name)
                            break
                    else:
                        continue
                    break
                call('download', (name, str(attempt)))
                paths[name] = str(extract(attempt, name, row))
            with (destination/'PROGRESS.jsonl').open('a', encoding='utf8') as stream:
                stream.write(json.dumps(dict(name=name, path=paths[name], verified=True))+'\n')
        identity()
        if sha(base/'STAGING.json') != frozen: raise ValueError('Staging changed')
        for name, path in paths.items():
            if not valid(Path(path), value['files'][name]): raise ValueError('Final bytes changed')
        if time.monotonic() >= deadline: raise TimeoutError('Overall readback deadline')
        receipt = dict(status='PRIVATE_VERSION1_FULL_BYTES_VERIFIED', ref=REF,
                       files=value['files'], staging_sha256=frozen)
        write(destination/'PROVENANCE.json', dict(paths=paths, inherited_roots=list(map(str, roots))))
        write(destination/'READBACK.json', receipt)
        # Same original schema; only Root invocation publishes this new receipt.
        write(base/'upload/READBACK.json', receipt)
        return receipt
    except BaseException as exc:
        write(destination/'ERROR.json', dict(status='INCOMPLETE_RETAINED_NO_SUBMIT',
              error_type=type(exc).__name__, verified_files=len(paths)))
        raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--destination', required=True)
    p.add_argument('--prior', action='append', default=[])
    p.add_argument('--seconds', type=int, default=1800)
    p.add_argument('--call-seconds', type=int, default=180)
    a = p.parse_args()
    print(json.dumps(continue_readback(a.destination, prior=a.prior,
                    seconds=a.seconds, call_seconds=a.call_seconds)))
