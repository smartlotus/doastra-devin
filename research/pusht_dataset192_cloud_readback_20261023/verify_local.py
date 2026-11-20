"""Real localhost reader and relocated packet/return transport checks; no cloud."""
from pathlib import Path
import argparse
import hashlib
import http.server
import io
import json
import math
import os
import subprocess
import sys
import tarfile
import threading
import time

ROOT = Path(__file__).resolve().parents[2]


def digest(raw): return hashlib.sha256(raw).hexdigest()
def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2)+'\n', encoding='utf8')


def child(server, source, output, expected):
    import requests
    from research.pusht_dataset192_cloud_readback_20261023.reader import verify_source
    source = json.loads(Path(source).read_bytes()); output = Path(output); output.mkdir()
    class API:
        def request(self, method, url, **kwargs):
            if method != 'GET' or not url.startswith('https://www.googleapis.com/drive/v3/files/'):
                raise ValueError('Fixture accepts only expected provider GET operation')
            s = requests.Session(); s.trust_env = False
            return s.get(server + '/' + url.rsplit('/', 1)[-1], stream=True, timeout=2)
        def verify_bytes(self, file_id, checksum, limit, target=None):
            response = self.request('GET', 'https://www.googleapis.com/drive/v3/files/' + file_id)
            h = hashlib.sha256(); n = 0
            try:
                if response.status_code != 200: raise ValueError('Fixture HTTP status')
                for block in response.iter_content(1024):
                    h.update(block); n += len(block)
                    if n > limit: raise ValueError('Fixture response exceeded bound')
                    if target is not None: target.write(block)
            finally: response.close()
            if h.hexdigest() != checksum: raise ValueError('Fixture checksum differs')
            return n
    class Boundary:
        inflight = False
        def ensure(self):
            if self.inflight: raise ValueError('In-flight boundary call')
    try:
        proof = verify_source(source, API, Boundary(), output, lambda: 'fixture-only-token')
        if expected != 'pass': raise AssertionError('Invalid first part was accepted')
        if proof['verified_parts'] != 41 or not (output/'FIRST_PART_PREFLIGHT.json').exists():
            raise AssertionError('Full original-count reader proof missing')
        write(output/'CHILD_RESULT.json', dict(status='LOCAL_FIXTURE_ALL41_AND_METADATA_PASS', proof=proof))
    except ValueError:
        if expected != 'reject': raise
        if (output/'FIRST_PART_PREFLIGHT.json').exists(): raise AssertionError('Failed first part promoted')
        write(output/'CHILD_RESULT.json', dict(status='LOCAL_CORRUPT_FIRST_PART_REFUSED'))


def run():
    from .prepare import build
    from .small_bundle import prepare, materialize
    from research.pusht_dataset192_cloud_20261022.common import unpack
    output = ROOT/'reports/pusht_dataset192_cloud_readback_20261023'/('local_' + str(time.time_ns()))
    output.mkdir(parents=True)
    prepared = build(output/'package')
    cold = output/'unrelated_root'; unpack(prepared['source_packet'], cold, 8*1024*1024)
    inventory = json.loads((cold/'PACKET_MANIFEST.json').read_bytes())
    for name, ref in inventory.items():
        p = cold/name
        if p.stat().st_size != ref['bytes'] or digest(p.read_bytes()) != ref['sha256']:
            raise AssertionError('Cold packet identity differs')
    actual_source = json.loads((cold/'inputs/SOURCE_FINAL.json').read_bytes())
    if len(actual_source['artifact']['parts']) != 41 or actual_source['artifact']['artifact']['bytes'] != 2723082240:
        raise AssertionError('Production input identity differs')
    manifest = dict(schema='doastra.round2.portable.v1', episodes=[dict(id=str(i), fixture=True) for i in range(96)])
    manifest['contract_id'] = digest(json.dumps(manifest, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode())
    raw_manifest = json.dumps(manifest, indent=2).encode(); admission = dict(status='FIXTURE_ONLY', manifest_sha256=digest(raw_manifest))
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode='w') as archive:
        for name, data in [('ADMISSION_RECEIPT.json', json.dumps(admission).encode()),
                           ('data/fixture.bin', bytes(range(256))*128), ('manifest.json', raw_manifest)]:
            info = tarfile.TarInfo(name); info.size = len(data); archive.addfile(info, io.BytesIO(data))
    whole = raw.getvalue(); objects = {}; parts = []; part_size = math.ceil(len(whole)/41)
    for index, offset in enumerate(range(0, len(whole), part_size), 1):
        data = whole[offset:offset+part_size]; objects[str(index)] = data
        parts.append(dict(index=index, offset=offset, file_id=str(index), bytes=len(data), sha256=digest(data),
                          tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK'))
    descriptor = dict(transport_schema='doastra.ordered-tar-shards.v1', artifact=dict(format='tar', bytes=len(whole), sha256=digest(whole)), parts=parts)
    encoded = json.dumps(descriptor).encode(); objects['descriptor'] = encoded
    source = dict(artifact=dict(descriptor, descriptor=dict(file_id='descriptor', bytes=len(encoded), sha256=digest(encoded))),
                  compute_result=dict(receipt=admission))
    write(output/'FIXTURE_SOURCE.json', source); requests_seen = []
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args): pass
        def do_GET(self):
            key = self.path.strip('/'); requests_seen.append(key); value = objects[key]
            self.send_response(200); self.send_header('Content-Length', str(len(value))); self.end_headers(); self.wfile.write(value)
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    try:
        command = [sys.executable, '-B', '-m', 'research.pusht_dataset192_cloud_readback_20261023.verify_local',
            '--child', '--server', 'http://127.0.0.1:'+str(server.server_port), '--source', str(output/'FIXTURE_SOURCE.json')]
        env = dict(os.environ, PYTHONPATH=str(cold), PYTHONDONTWRITEBYTECODE='1')
        result = subprocess.run(command+['--output', str(output/'good'), '--expected', 'pass'], cwd=cold, env=env, capture_output=True, timeout=60)
        if result.returncode: raise AssertionError(result.stderr.decode(errors='replace'))
        if len(requests_seen) != 42: raise AssertionError('Expected one descriptor and exactly41 part reads')
        requests_seen.clear(); objects['1'] = b'x' * len(objects['1'])
        result = subprocess.run(command+['--output', str(output/'bad_first'), '--expected', 'reject'], cwd=cold, env=env, capture_output=True, timeout=30)
        if result.returncode or requests_seen != ['descriptor', '1']:
            raise AssertionError('First-part failure did not stop remaining reads: '+str(requests_seen))
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=3)
    good = output/'good'; context = dict(task_id='FIXTURE_ONLY', endpoint='fixture', notebook_uuid='fixture')
    write(good/'FINAL.json', dict(status='FIXTURE_ONLY', **context)); write(good/'JOB_EXIT.json', dict(exit_code=0, fixture_only=True))
    bundle = prepare(good, output/'small_parts', context)
    materialize(output/'small_parts', output/'returned', context)
    if (output/'returned/SCIENTIFIC_METADATA/manifest.json').read_bytes() != raw_manifest:
        raise AssertionError('Original metadata bytes changed')
    first = output/'small_parts'/bundle['parts'][0]['name']; original = first.read_bytes(); first.write_bytes(b'x'+original[1:])
    try: materialize(output/'small_parts', output/'bad_return', context)
    except ValueError: pass
    else: raise AssertionError('Corrupt small return accepted')
    if (output/'bad_return').exists(): raise AssertionError('Failed return was published')
    # Exercise the complete production host validation on real frozen inputs.
    binding = output/'HOST_BINDING_TEST.json'; write(binding, prepared['binding'])
    from .host import validate
    validate(binding, require_access=False)
    report = dict(status='LOCAL_COLD_PRODUCTION_READER_AND_RETURN_PASS', source_packet_sha256=prepared['sha256'],
        actual_input_parts=41, fixture_parts=41, full_fixture_tar_bytes=len(whole),
        real_local_HTTP=True, cold_process_reader=True, first_failure_stops_remaining_parts=True,
        small_return_original_bytes_preserved=True, corrupt_return_rejected_before_publish=True,
        actual_host_source_validation=True, Google_requests=0, VM_calls=0, scientific_data_admitted=False,
        source_sha256={p.relative_to(ROOT).as_posix(): digest(p.read_bytes()) for p in Path(__file__).parent.glob('*.py')})
    write(output/'VERIFICATION.json', report)
    print(json.dumps(dict(report, report=str(output/'VERIFICATION.json'))))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--child', action='store_true')
    p.add_argument('--server'); p.add_argument('--source'); p.add_argument('--output'); p.add_argument('--expected')
    a = p.parse_args()
    if a.child: child(a.server, a.source, a.output, a.expected)
    else: run()
