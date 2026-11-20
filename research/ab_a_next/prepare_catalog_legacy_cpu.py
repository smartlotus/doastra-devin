"""Freeze a bounded cloud-only conservative legacy exclusion compilation."""
import base64
import json

import lzma
from prepare_legacy_scope import build
from catalog_legacy_cpu import sha, require
from operate_cloud_audit import TASK, write

RUN = 'ab_a_next_a2_catalog_legacy_20261114_001'
REF = 'lotus30/doastra-ab-a-next-a2-catalog-legacy-20261114-001'
PROPOSAL = TASK / 'plans/20261112_ab_a_next/catalog_legacy_cpu_001'


def prepare():
    require(not PROPOSAL.exists(), 'Reconcile the existing immutable catalog extension')
    old = json.loads((TASK / 'plans/20261112_ab_a_next/admission_cpu_001/INPUTS.json').read_bytes())
    modules = {name: (TASK / 'research/ab_a_next' / name).read_bytes() for name in
               ('catalog_legacy_cpu.py', 'prospective_admission.py', 'reset_configuration_cpu.py', 'frozen_rng_cpu.py')}
    scope, scope_files = build()
    capsule = lzma.compress((json.dumps({name: base64.b64encode(body).decode() for name, body in scope_files.items()},
        sort_keys=True, separators=(',', ':'))+'\n').encode())
    require(len(capsule) <= 262144, 'Bounded legacy metadata capsule required')
    modules['LEGACY_SOURCES.xz'] = capsule
    pins = dict(run_id=RUN, training_manifest=old['training_manifest'], numpy_asset=old['numpy_asset'],
                scope_members=[dict(name=name, bytes=len(body), sha256=sha(body)) for name, body in scope_files.items()],
                unknown_units=['2036103200/home/24_7101', '2036103204/home/24_7101'],
                max_active_seconds=240, source_sha256={name: sha(body) for name, body in modules.items()},
                automatic_replay=False)
    for key, report, name in (
            ('catalog_parent', 'catalog_extension_cloud_001', 'ADMISSION_CATALOG.xz'),
            ('native_parent', 'native_reset_cloud_002', 'NATIVE_RESET_RECORDS.json'),
            ('rng_parent', 'rng_source_cloud_001', 'FROZEN_RNG_SOURCES.json')):
        receipt = json.loads((TASK / 'reports/ab_a_next' / report / 'AB_A_DRIVE_RECEIPT.json').read_bytes())
        require(receipt['status'] == receipt['uploaded']['provider_readback'] == 'FULL_BYTE_SHA256_PASS',
                'Accepted full-byte parent archive required')
        member, = [row for row in receipt['archive']['files'] if row['name'] == name]
        pins[key] = dict(run_id=receipt['run_id'], source=receipt['compute']['ref'] + '/1', file=member,
                         durable=receipt['uploaded'])
    pb = json.dumps(pins, separators=(',', ':')).encode()
    payload = base64.b64encode(json.dumps(dict(inputs=base64.b64encode(pb).decode(),
        files={name: base64.b64encode(body).decode() for name, body in modules.items()}), separators=(',', ':')).encode()).decode()
    code = f'''import base64, hashlib, json, sys, tarfile, time
from pathlib import Path
assert Path.cwd().resolve() == Path('/kaggle/working')
sys.dont_write_bytecode = True
run = {RUN!r}
root = Path('/kaggle/working')
work = root / run
work.mkdir(exist_ok=False)
payload = json.loads(base64.b64decode({payload!r}))
pb = base64.b64decode(payload['inputs'])
assert hashlib.sha256(pb).hexdigest() == {sha(pb)!r}
pins = json.loads(pb)
(work / 'INPUTS.json').write_bytes(pb)
for name, encoded in payload['files'].items():
    body = base64.b64decode(encoded)
    assert hashlib.sha256(body).hexdigest() == pins['source_sha256'][name]
    (work / name).write_bytes(body)
sys.path.insert(0, str(work))
started = time.monotonic()
error = None

def save(path, value):
    with path.open('x', encoding='utf8') as stream:
        json.dump(value, stream, separators=(',', ':'), allow_nan=False)

try:
    from catalog_legacy_cpu import run as audit
    result = audit(work, pins, started + pins['max_active_seconds'])
    (root / 'ADMISSION_AUDIT.json').write_bytes((work / 'ADMISSION_AUDIT.json').read_bytes())
    assert time.monotonic() - started < pins['max_active_seconds']
except Exception as failure:
    error = dict(type=type(failure).__name__, message=str(failure)[:600])
compute = dict(run_id=run, active_seconds=time.monotonic()-started,
    source_sha256=pins['source_sha256']['catalog_legacy_cpu.py'], pins_sha256={sha(pb)!r},
    status='PARTIAL_OR_FAILED_DURABLE_UPLOAD_PENDING' if error else 'CPU_COMPUTED_DURABLE_UPLOAD_PENDING',
    completed_sources=[] if error else ['CONSERVATIVE_LEGACY_EXCLUSION_COMPILATION'], error=error,
    native_calls=0, model_loads=0, policy_queries=0, optimizer_updates=0, new_Y_labels=0, automatic_replay=False)
save(work / 'COMPUTE.json', compute)
files = [dict(name=p.name, bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(work.iterdir())]
assert len(files) <= 10 and all(0 < row['bytes'] <= 1048576 for row in files)
save(work / 'MANIFEST.json', dict(files=files))
final_deadline = time.monotonic() + 60
pending = root / (run + '.tar.gz')
with tarfile.open(pending, 'x:gz') as archive:
    for path in sorted(work.iterdir()):
        assert path.is_file() and not path.is_symlink() and time.monotonic() < final_deadline
        archive.add(path, arcname=path.name, recursive=False)
digest = hashlib.sha256(pending.read_bytes()).hexdigest()
final = pending.with_name('doastra_' + run + '_' + digest[:16] + '.tar.gz')
pending.rename(final)
save(root / 'AUDIT_COMPUTE_RECEIPT.json', dict(compute, archive=dict(name=final.name, bytes=final.stat().st_size, sha256=digest),
    durable_accepted=False, full_byte_readback_required=True))
print(json.dumps(dict(status=compute['status'], error=error)))
'''
    compile(code, 'catalog_extend_cloud_notebook', 'exec')
    notebook = dict(nbformat=4, nbformat_minor=5,
        metadata=dict(kernelspec=dict(name='python3', display_name='Python 3', language='python')),
        cells=[dict(cell_type='code', id='catalog-extension', metadata={}, execution_count=None,
                    outputs=[], source=code.splitlines(keepends=True))])
    nb = json.dumps(notebook, separators=(',', ':')).encode()
    sources = list(dict.fromkeys(pins[key]['source'] for key in
                                ('catalog_parent', 'native_parent', 'rng_parent')))
    purpose = ('Add2007source-supported conservative legacy projections and382numeric reservations;'
               'preserve104actual references,all4723prior virtual rows andbothUNKNOWNs;'
               'retain unverified original early execution contexts;no fresh roots or model work')
    proposal = dict(schema='ab-a-next-legacy-exclusion-cpu-proposal-v1', run_id=RUN, ref=REF,
        status='PREPARED_NOT_SUBMITTED', purpose=purpose, execution_enabled=False,
        enable_gpu=False, enable_tpu=False, enable_internet=False, is_private=True, session_timeout_seconds=360,
        audit_active_wall_seconds_cap=240, isolated_worker_seconds_cap=180, finalization_wall_seconds_cap=60,
        cap_is_measured_completion_estimate=False,
        dataset_sources=['lotus30/doastra-original-cp313-environment-20261024-v2/1'], kernel_sources=sources,
        parser=dict(path='research/ab_a_next/catalog_legacy_cpu.py', bytes=len(modules['catalog_legacy_cpu.py']), sha256=sha(modules['catalog_legacy_cpu.py'])),
        code_pins=[dict(path=(PROPOSAL / 'source' / name).relative_to(TASK).as_posix(), bytes=len(body), sha256=sha(body)) for name, body in modules.items()],
        inputs=dict(pins_sha256=sha(pb)), compact_result_names=['ADMISSION_AUDIT.json'],
        notebook=dict(bytes=len(nb), sha256=sha(nb)), inputs_pinned=False, new_roots_selected=False,
        durable_destination=dict(provider='Google Drive', folder_id='1XWBGBjWPqo_SyZlBAwtydT64SkxUn4am', full_byte_readback_required=True),
        host_download_bytes_cap=256*1024, authority='USER_A_LINE_AUTONOMOUS_CLOUD_AUTHORIZATION_20261112', automatic_replay=False)
    PROPOSAL.mkdir()
    (PROPOSAL / 'source').mkdir()
    for name, body in modules.items():
        (PROPOSAL / 'source' / name).write_bytes(body)
    (PROPOSAL / 'INPUTS.json').write_bytes(pb)
    (PROPOSAL / 'notebook.ipynb').write_bytes(nb)
    write(PROPOSAL / 'PROPOSAL.json', proposal)
    return dict(status=proposal['status'], run_id=RUN, ref=REF, notebook_bytes=len(nb), parents=sources,
                cpu_only=True, scientific_calls=0)


if __name__ == '__main__':
    print(json.dumps(prepare()))
