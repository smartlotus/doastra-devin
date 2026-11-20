"""Freeze an outcome-independent legacy reset scalar audit."""
import base64
import json

from legacy_scalar_cpu import sha, require
from operate_cloud_audit import TASK, write

RUN = 'ab_a_next_a2_legacy_scalar_20261114_001'
REF = 'lotus30/doastra-ab-a-next-a2-legacy-scalar-20261114-001'
PROPOSAL = TASK / 'plans/20261112_ab_a_next/legacy_scalar_cpu_001'


def prepare():
    require(not PROPOSAL.exists(), 'Reconcile the existing immutable catalog extension')
    old = json.loads((TASK / 'plans/20261112_ab_a_next/admission_cpu_001/INPUTS.json').read_bytes())
    modules = {name: (TASK / 'research/ab_a_next' / name).read_bytes() for name in
               ('legacy_scalar_cpu.py', 'reset_configuration_cpu.py', 'frozen_rng_cpu.py')}
    pins = dict(run_id=RUN, training_manifest=old['training_manifest'], numpy_asset=old['numpy_asset'],
                unknown_units=['2036103200/home/24_7101', '2036103204/home/24_7101'],
                max_active_seconds=120, source_sha256={name: sha(body) for name, body in modules.items()},
                automatic_replay=False)
    from prepare_legacy_scope import build
    scope, sources = build()
    specs = (
        ('FTE_DEFAULT', 'runs/fte_bridge_20261007_dev/RESETS_MATERIALIZED.json', 20261301,20261501,20,6,20),
        ('RBC_DEFAULT', 'runs/rbc_dev_h6_pilot_20261006/RESETS_MATERIALIZED.json', 20261301,20261501,20,6,20),
        ('G03', 'runs/g03_peval_v2_92059f43fbd0/RESETS_MATERIALIZED.json', 20261002,20261202,25,6,0),
        ('G04', 'runs/g04_fewstep_9efc1be07c05/RESETS_MATERIALIZED.json', 20261101,20261301,25,4,0),
        ('G05', 'runs/g05_eval_d0c15909e3b9/RESETS_MATERIALIZED.json', 20261201,20261401,25,2,25),
        ('G05R', 'runs/g05r_eval_f7c517d1e0ae/RESETS_MATERIALIZED.json', 20270101,20270301,25,6,25),
        ('FRESH', 'runs/local_policy_edit_fresh_20261013/states/RESETS_MATERIALIZED.json', 20310001,20310501,20,7,20),
        ('G1', 'runs/g1_noise_removal_20261013/states/RESETS_MATERIALIZED.json', 20320001,20320501,20,9,20))
    pins['families'] = [dict(id=label,path=path,low=low,high=high,accepted_count=accepted,rejected_count=rejected,
        retained_accepted_count=retained,sha256=sha(sources[path]),data=base64.b64encode(sources[path]).decode())
        for label,path,low,high,accepted,rejected,retained in specs]
    pins['scene_sha256'] = scope['context']['scene_sha256']
    receipt = json.loads((TASK/'reports/ab_a_next/rng_source_cloud_001/AB_A_DRIVE_RECEIPT.json').read_bytes())
    require(receipt['status'] == receipt['uploaded']['provider_readback'] == 'FULL_BYTE_SHA256_PASS',
            'Accepted full-byte scene and RNG source required')
    member, = [row for row in receipt['archive']['files'] if row['name']=='FROZEN_RNG_SOURCES.json']
    pins['rng_parent'] = dict(run_id=receipt['run_id'],source=receipt['compute']['ref']+'/1',file=member,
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
    from legacy_scalar_cpu import run as audit
    result = audit(work, pins, started + pins['max_active_seconds'])
    (root / 'SCALAR_AUDIT.json').write_bytes((work / 'SCALAR_AUDIT.json').read_bytes())
    assert time.monotonic() - started < pins['max_active_seconds']
except Exception as failure:
    error = dict(type=type(failure).__name__, message=str(failure)[:600])
compute = dict(run_id=run, active_seconds=time.monotonic()-started,
    source_sha256=pins['source_sha256']['legacy_scalar_cpu.py'], pins_sha256={sha(pb)!r},
    status='PARTIAL_OR_FAILED_DURABLE_UPLOAD_PENDING' if error else 'CPU_COMPUTED_DURABLE_UPLOAD_PENDING',
    completed_sources=[] if error else ['ORIGINAL_RESET_SCALAR_COMPARISON'], error=error,
    native_calls=0, model_loads=0, policy_queries=0, optimizer_updates=0, new_Y_labels=0, automatic_replay=False)
save(work / 'COMPUTE.json', compute)
files = [dict(name=p.name, bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(work.iterdir())]
assert len(files) <= 9 and all(0 < row['bytes'] <= 524288 for row in files)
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
    sources = [pins['rng_parent']['source']]
    purpose = 'Compare retained rounded reset scalars with conservative home pose projections and report missing observations'
    proposal = dict(schema='ab-a-next-legacy-reset-scalar-cpu-proposal-v1', run_id=RUN, ref=REF,
        status='PREPARED_NOT_SUBMITTED', purpose=purpose, execution_enabled=False,
        enable_gpu=False, enable_tpu=False, enable_internet=False, is_private=True, session_timeout_seconds=240,
        audit_active_wall_seconds_cap=120, isolated_worker_seconds_cap=70, finalization_wall_seconds_cap=60,
        cap_is_measured_completion_estimate=False,
        dataset_sources=['lotus30/doastra-original-cp313-environment-20261024-v2/1'], kernel_sources=sources,
        parser=dict(path='research/ab_a_next/legacy_scalar_cpu.py', bytes=len(modules['legacy_scalar_cpu.py']), sha256=sha(modules['legacy_scalar_cpu.py'])),
        code_pins=[dict(path=(PROPOSAL / 'source' / name).relative_to(TASK).as_posix(), bytes=len(body), sha256=sha(body)) for name, body in modules.items()],
        inputs=dict(pins_sha256=sha(pb)), compact_result_names=['SCALAR_AUDIT.json'],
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
