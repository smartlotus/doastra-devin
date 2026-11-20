"""Prospective B2 cooperative STOP overlay; original science remains immutable.

Each Drive poll is a separate bounded subprocess. Lost/ambiguous control is
STOP, never absence. This is not provider cancellation or release evidence.
"""
import argparse
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

API = 'https://www.googleapis.com/drive/v3/files'
REF = 'lotus30/b2-hold-eight-attempts011'
OUTPUT = Path('/kaggle/working/b2_hold011_once')
TRANSPORT_SHA = '442887732886fdaa2477aee965194407ab91d961fcb87fa8c7f4e73a9e360bb1'
SCIENCE_MANIFEST = '640cec70deb60a172e3ff8b7f743f7a9b271fc1bd031f994e25b11a8802b74ce'


def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(value): return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def binding(intent, operational_sha):
    if (intent['ref'] != REF or intent['launch_config']['output'] != str(OUTPUT)
            or intent['hold008_manifest_sha256'] != SCIENCE_MANIFEST
            or not re.fullmatch('[a-f0-9]{32}', intent['nonce'])
            or not re.fullmatch('[A-Za-z0-9_-]+', intent['namespace_parent_id'])
            or not re.fullmatch('[a-f0-9]{64}', operational_sha)):
        raise ValueError('EXACT_B2_SCOPE_REQUIRED')
    return dict(action='STOP', intent_sha256=digest(intent), operational_sha256=operational_sha)


def generation(intent, operational_sha):
    return 'b2-runtime024-stop-' + digest(binding(intent, operational_sha))


def publish_stop(store, intent, operational_sha, path):
    """Root explicitly invokes with original Store and protected local auth."""
    namespace = read(Path(store.private)/'namespaces.json').get('b2', {})
    if namespace.get('status') != 'READY' or namespace.get('id') != intent['namespace_parent_id']:
        raise ValueError('ORIGINAL_B2_NAMESPACE_REQUIRED')
    path = Path(path)
    with path.open('x', encoding='utf8') as stream:
        json.dump(binding(intent, operational_sha), stream, sort_keys=True)
    receipt = store.put(path, 'b2', generation(intent, operational_sha), sha(path), path.stat().st_size)
    if receipt.get('parent_id') != namespace['id'] or receipt.get('tier') != 'PROVIDER_API_FULL_BYTE_SHA256_READBACK':
        raise ValueError('ORIGINAL_STORE_FULL_READBACK_REQUIRED')
    return receipt


def poll(api, intent, operational_sha):
    expected = binding(intent, operational_sha)
    parent, gen = intent['namespace_parent_id'], generation(intent, operational_sha)
    meta = api.metadata(parent)
    if meta.get('mimeType') != 'application/vnd.google-apps.folder' or meta.get('appProperties', {}).get('doastra_line') != 'b2':
        raise ValueError('EXACT_B2_NAMESPACE_METADATA')
    response = api.request('GET', API, params=dict(q=f"'{parent}' in parents and trashed = false and name contains '{gen}-'",
        fields='nextPageToken,files(id,name,size,parents,appProperties)', pageSize=100, spaces='drive'))
    try: listing = response.json()
    finally: response.close()
    rows = listing.get('files', [])
    if listing.get('nextPageToken') or len(rows) > 1: raise ValueError('AMBIGUOUS_STOP')
    if not rows: return False
    row = rows[0]; h = row.get('appProperties', {}).get('sha256', ''); size = int(row.get('size', -1))
    if (not re.fullmatch('[a-f0-9]{64}', h) or not 0 < size <= 4096 or row['name'] != gen+'-'+h
            or parent not in row.get('parents', []) or row.get('appProperties', {}).get('doastra_line') != 'b2'):
        raise ValueError('STOP_OBJECT_IDENTITY')
    raw = io.BytesIO()
    if api.verify_bytes(row['id'], h, size, raw) != size or hashlib.sha256(raw.getvalue()).hexdigest() != h:
        raise ValueError('STOP_BYTES')
    if json.loads(raw.getvalue()) != expected: raise ValueError('FOREIGN_STOP')
    return True


def local_stop(private, output, reason):
    """Do not pre-create worker directories; repeat while they are being made.

    hold008 later symlinks output/STOP to native_run/STOP. Resolve that exact
    expected link only, never overwrite or follow an arbitrary symlink.
    """
    private, output = Path(private), Path(output)
    science = output/'project/reports/b2_kaggle_20261026/hold006/native_run'
    targets = [private/'STOP', output/'STOP']
    written = []
    for target in targets:
        if target.is_symlink():
            if target != output/'STOP' or target.resolve() != (science/'STOP').resolve():
                raise ValueError('UNEXPECTED_STOP_SYMLINK')
            target = science/'STOP'
        if not target.parent.is_dir(): continue
        try:
            with target.open('x', encoding='utf8') as stream:
                stream.write(reason+'\n'); stream.flush(); os.fsync(stream.fileno())
            written.append(str(target))
        except FileExistsError: pass
    return written


def supervise(command, poll_command, private, output, evidence, *, poll_seconds=45, interval=15, total_seconds=2385):
    """Original notebook retains 2385+10+5 outer timeout; no budget reset.

    Cooperative shutdown only. Does not claim child-tree exit if the worker
    hangs: original notebook owns its timeout, provider release is separate.
    """
    evidence = Path(evidence); evidence.mkdir(exist_ok=False)
    started = time.monotonic(); reason = None; child = None
    def check():
        try:
            result = subprocess.run(poll_command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                    timeout=min(poll_seconds, max(.001, total_seconds-(time.monotonic()-started))))
            return None if result.returncode == 0 else ('REMOTE_STOP' if result.returncode == 10 else 'CONTROL_LOST')
        except (subprocess.TimeoutExpired, OSError): return 'CONTROL_LOST'
    reason = check()
    if reason:
        (evidence/'STOP_REASON.json').write_text(json.dumps(dict(reason=reason, child_started=False)))
        return 10
    try:
        child = subprocess.Popen(command)  # same original entry process group
        next_poll = time.monotonic()+interval
        while child.poll() is None:
            now = time.monotonic()
            if reason is None and now >= next_poll:
                reason = check(); next_poll = time.monotonic()+interval
            if reason is None and now-started >= total_seconds: reason = 'ORIGINAL_OUTER_DEADLINE'
            if reason:
                local_stop(private, output, reason)
                marker = evidence/'STOP_REASON.json'
                if not marker.exists(): marker.write_text(json.dumps(dict(reason=reason, child_started=True)))
            # The original outer notebook will enforce timeout; this wrapper
            # never grants another science attempt or extends worker deadlines.
            time.sleep(.1 if reason else .5)
        result = dict(returncode=child.returncode, stop_reason=reason, provider_release_verified=False,
                      automatic_replay=False, elapsed_seconds=time.monotonic()-started)
        (evidence/'WORKER_EXIT.json').write_text(json.dumps(result))
        return child.returncode or (10 if reason else 0)
    finally:
        if child is not None and child.poll() is None:
            local_stop(private, output, 'CONTROL_OWNER_EXIT')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['poll', 'run'])
    p.add_argument('--operational-sha256', required=True)
    p.add_argument('--entry', required=True)
    for name in ('intent', 'intent-digest', 'old-bundle', 'transport', 'bootstrap', 'bootstrap-sha256', 'private'):
        p.add_argument('--'+name, required=True)
    a = p.parse_args()
    if sha(__file__) != a.operational_sha256: raise ValueError('OPERATIONAL_SOURCE_CHANGED')
    intent = read(a.intent)
    binding(intent, a.operational_sha256)
    if digest(intent) != a.intent_digest or a.private != '/tmp/b2-hold009-'+intent['nonce']:
        raise ValueError('ORIGINAL_INTENT_PRIVATE_BINDING')
    for path in (a.entry, a.intent, a.old_bundle, a.transport, a.bootstrap):
        if not Path(path).resolve().is_relative_to('/kaggle/input'): raise ValueError('READONLY_MOUNTS_REQUIRED')
    if sha(a.transport) != TRANSPORT_SHA or sha(a.bootstrap) != a.bootstrap_sha256:
        raise ValueError('ORIGINAL_TRANSPORT_BOOTSTRAP')
    if a.mode == 'poll':
        spec = importlib.util.spec_from_file_location('b2_original_transport', a.transport)
        tr = importlib.util.module_from_spec(spec); spec.loader.exec_module(tr)
        return 10 if poll(tr.DriveAPI(tr.ShortAuth(a.bootstrap)), intent, a.operational_sha256) else 0
    args = []
    for name in ('intent', 'intent-digest', 'old-bundle', 'transport', 'bootstrap', 'bootstrap-sha256', 'private'):
        args += ['--'+name, getattr(a, name.replace('-', '_'))]
    poll_args = [sys.executable, '-B', __file__, 'poll', '--operational-sha256', a.operational_sha256,
                 '--entry', a.entry, *args]
    return supervise([sys.executable, '-B', a.entry, *args], poll_args, a.private, OUTPUT,
                     Path('/kaggle/working')/('b2-control024-'+intent['nonce']))


if __name__ == '__main__':
    try: sys.exit(main())
    except Exception: sys.exit(20)  # never expose credential or provider bodies
