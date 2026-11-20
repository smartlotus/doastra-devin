"""Freeze finite cloud-native candidate screening before any A2 outcomes."""

import base64
import hashlib
import json
import lzma

import operate_cloud_audit as audit
from prepare_capture_projection_cpu import PLANS, SCOPE, capture_source, original_folder, pin
from scoped_candidate_ci_transfer import RUN, REF
from scoped_candidate_worker import POOL_SIZE, RECENT_WITNESS_COUNT, limits


PROPOSAL = PLANS/'scoped_candidate_cpu_001'
SEED_NAMESPACE = 'AB11.12-A2-SCOPED-001/OUTCOME_FREE_POOL/001'
B_REPORTS = audit.PROJECT/'.runtime/ops_ab_b_bottleneck/reports/ab_b/B02b/matched_recovery_fit_cpu'


def recent_b():
    contract_path = B_REPORTS/'formal_cloud/CONTRACT_FROZEN.json'
    proof_path = B_REPORTS/'NATIVE_QUALIFICATION_001.json'
    contract, proof = audit.read(contract_path), audit.read(proof_path)
    roots = contract['evaluation_roots']
    hashes = proof['physical_roots']
    if (contract['contract_id'] != '540749168e73530802456665ce639ccff71c815dd02dba7f97d8dabc6fe86855'
            or proof['status'] != 'MATCHED_NATIVE_QUALIFICATION_VERIFIED'
            or proof['archive']['provider_readback'] != 'FULL_BYTE_SHA256_PASS'
            or len(roots) != 8 or {row['id'] for row in roots} != hashes.keys()):
        raise ValueError('Reconcile the current recorded B matrix input sources')
    rows = [dict(row, role='RECENT_B_WITNESS', historical_native_sha256=hashes[row['id']]) for row in roots]
    rows.append(dict(id='B_MATCHED_ENGINEERING', reset_seed=contract['engineering_reset_seed'],
                     role='RECENT_B_WITNESS', historical_native_sha256=contract['engineering_physical_root_sha256']))
    pins = [dict(path=path.relative_to(audit.PROJECT).as_posix(), bytes=path.stat().st_size,
                 sha256=audit.sha(path.read_bytes())) for path in (contract_path, proof_path)]
    return rows, pins


def candidate_table():
    recent, witnesses = recent_b()
    candidates = [dict(id=f'a2s-candidate-{index:03d}', order=index, role='OUTCOME_FREE_CANDIDATE',
                       reset_seed=int.from_bytes(hashlib.sha256(f'{SEED_NAMESPACE}/{index}'.encode()).digest()[:4], 'big'))
                  for index in range(POOL_SIZE)]
    rows = recent + candidates
    if len(recent) != RECENT_WITNESS_COUNT or len({row['reset_seed'] for row in rows}) != len(rows):
        raise ValueError('Preserve candidate seeds and report deterministic collisions before freeze')
    return dict(rows=rows, seed_namespace=SEED_NAMESPACE, seed_algorithm='SHA-256 prefix uint32 big-endian',
                recent_B_records=witnesses, no_replacement=True, outcome_access=False)


def parent_pins():
    reports = audit.TASK/'reports/ab_a_next'
    catalog = audit.read(reports/'legacy_catalog_cloud_001/VERIFICATION.json')
    projection = audit.read(reports/'capture_projection_cloud_001/VERIFICATION.json')
    scope = audit.read(SCOPE)
    if (catalog['durable']['provider_readback'] != 'FULL_BYTE_SHA256_PASS'
            or projection['durable']['provider_readback'] != 'FULL_BYTE_SHA256_PASS'
            or catalog['audit']['preserved_UNKNOWN_ids'] != projection['preserved_UNKNOWN_ids']
            or projection['scope_id'] != scope['scope_id'] or projection['rows'] != 50):
        raise ValueError('Require both accepted scoped evidence sources')
    member, = [row for row in catalog['archive']['files'] if row['name'] == 'ADMISSION_CATALOG.xz']
    legacy = dict(archive=catalog['durable'], member=member, compute=catalog['compute'])
    reconstruction = dict(archive=projection['durable'], member=projection['configuration_file'], compute=projection['compute'])
    return scope, legacy, reconstruction


def prepare():
    audit.guard()
    if PROPOSAL.exists():
        raise FileExistsError('Reconcile the existing frozen candidate workload')
    scope, legacy, reconstruction = parent_pins()
    table = candidate_table()
    native_plan = PLANS/'native_reset_cpu_002'
    native = audit.read(native_plan/'INPUTS.json')
    native.update(expected_states=len(table['rows']), isolated_worker_seconds=165)
    native_cost = sum(limits(len(table['rows'])).values())
    modules = audit.TASK/'research/ab_a_next'
    names = ('scoped_candidate_cpu.py', 'scoped_candidate_worker.py', 'native_reset_worker.py', 'native_reset_cpu.py',
             'frozen_rng_cpu.py', 'frozen_rng_worker.py', 'reset_configuration_cpu.py', 'prospective_admission.py', 'scoped_admission.py')
    code_pins = [pin(modules/name) for name in names]
    bodies = {name: (modules/name).read_bytes() for name in names}
    bodies['NATIVE_MANIFEST.json'] = (native_plan/'source/NATIVE_MANIFEST.json').read_bytes()
    if audit.sha(bodies['NATIVE_MANIFEST.json']) != native['native_packet_manifest']['sha256']:
        raise ValueError('Original native packet manifest differs')
    encoded = {name: base64.b64encode(body).decode() for name, body in bodies.items()}
    bundle = lzma.compress(json.dumps(encoded, separators=(',', ':')).encode())
    pins = dict(run_id=RUN, scope_id=scope['scope_id'], scope=pin(SCOPE),
        authority=scope['scope_authority']['standing_execution_authority'],
        table=table, legacy_catalog=legacy, reconstruction=reconstruction, capture_source=capture_source(scope),
        native=native, native_api_calls_cap=native_cost, active_seconds_cap=540, finalization_seconds_cap=60,
        source_bundle=dict(name='SOURCES.xz', bytes=len(bundle), sha256=audit.sha(bundle)),
        module_sha256={name: audit.sha(body) for name, body in bodies.items()}, automatic_replay=False)
    raw = json.dumps(pins, separators=(',', ':')).encode()
    parser = code_pins[0]
    code = '''from pathlib import Path
import base64, hashlib, json, lzma, signal, sys, tarfile, time

root = Path('/kaggle/working')
assert Path.cwd().resolve() == root and not (root/'STOP').exists()
sys.dont_write_bytecode = True
run_id = {run!r}
work = root/run_id
work.mkdir(exist_ok=False)
started = time.monotonic()
raw = base64.b64decode({raw!r}, validate=True)
assert hashlib.sha256(raw).hexdigest() == {pins_sha!r}
pins = json.loads(raw)
packed = base64.b64decode({bundle!r}, validate=True)
assert hashlib.sha256(packed).hexdigest() == pins['source_bundle']['sha256']
(work/'INPUTS.json').write_bytes(raw)
(work/'SOURCES.xz').write_bytes(packed)
codes = json.loads(lzma.decompress(packed))
assert codes.keys() == pins['module_sha256'].keys()
for name,value in codes.items():
    assert Path(name).name == name
    body = base64.b64decode(value, validate=True)
    assert hashlib.sha256(body).hexdigest() == pins['module_sha256'][name]
    (work/name).write_bytes(body)
sys.path.insert(0, str(work))

def write(path, value):
    with path.open('x', encoding='utf8') as stream:
        stream.write(json.dumps(value, separators=(',', ':'), allow_nan=False)+'\\n')

def pin(path):
    return dict(name=path.name, bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())

def expired(*unused):
    raise TimeoutError('Bounded candidate workload deadline reached')

result = error = None
signal.signal(signal.SIGALRM, expired)
signal.alarm(pins['active_seconds_cap'])
try:
    from scoped_candidate_cpu import run
    result = run(work, pins, started + pins['active_seconds_cap'])
except Exception as failure:
    error = dict(type=type(failure).__name__, message=str(failure)[:280])
finally:
    signal.alarm(0)

active = time.monotonic()-started
signal.alarm(pins['finalization_seconds_cap'])
names = ['INPUTS.json', 'SOURCES.xz', 'scoped_candidate_cpu.py']
for name in ('PRECHECK.jsonl', 'NATIVE_RESET_PROGRESS.json', 'NATIVE_RESET_AUDIT.json'):
    if (work/name).is_file() and (work/name).stat().st_size:
        names.append(name)
states = work/'NATIVE_RESET_RECORDS.json'
if states.is_file():
    compressed = work/'NATIVE_RESET_RECORDS.xz'
    compressed.write_bytes(lzma.compress(states.read_bytes()))
    names.append(compressed.name)
if result is not None:
    result.update(native_evidence=pin(compressed), precheck_evidence=pin(work/'PRECHECK.jsonl'))
    write(work/'CANDIDATE_AUDIT.json', result)
    write(root/'CANDIDATE_AUDIT.json', result)
    names.append('CANDIDATE_AUDIT.json')
progress_path = work/'NATIVE_RESET_PROGRESS.json'
progress = json.loads(progress_path.read_bytes()) if progress_path.exists() else dict(native_calls=0,native_api_completed=0)
compute = dict(run_id=run_id, pins_sha256={pins_sha!r}, source_sha256={parser_sha!r}, active_seconds=active,
    native_calls=progress['native_calls'], native_api_completed=progress['native_api_completed'],
    model_loads=0, policy_queries=0, optimizer_updates=0, new_Y_labels=0, physics_steps=0, renders=0,
    completed_sources=[] if error else ['EXACT_SCOPED_CANDIDATE_TABLE'], error=error, automatic_replay=False,
    status='PARTIAL_OR_FAILED_DURABLE_UPLOAD_PENDING' if error else 'CPU_COMPUTED_DURABLE_UPLOAD_PENDING')
write(work/'COMPUTE.json', compute)
names.append('COMPUTE.json')
members = [pin(work/name) for name in sorted(names)]
assert len(members) <= 11 and all(0 < row['bytes'] <= 512*1024 for row in members)
write(work/'MANIFEST.json', dict(files=members))
pending = root/(run_id+'.tar.gz')
with tarfile.open(pending,'x:gz') as archive:
    for name in sorted([*names,'MANIFEST.json']):
        archive.add(work/name, arcname=name, recursive=False)
digest = hashlib.sha256(pending.read_bytes()).hexdigest()
final = pending.with_name('doastra_'+run_id+'_'+digest[:16]+'.tar.gz')
pending.rename(final)
write(root/'AUDIT_COMPUTE_RECEIPT.json', dict(compute, archive=pin(final), durable_accepted=False))
signal.alarm(0)
print(json.dumps(dict(status=compute['status'],error=error)))
'''.format(run=RUN, raw=base64.b64encode(raw).decode(), pins_sha=audit.sha(raw),
           bundle=base64.b64encode(bundle).decode(), parser_sha=parser['sha256'])
    compile(code, 'scoped_candidate_cpu_notebook', 'exec')
    notebook = dict(nbformat=4, nbformat_minor=5,
        metadata=dict(kernelspec=dict(name='python3', display_name='Python 3', language='python')),
        cells=[dict(cell_type='code', id='scoped-candidate-screen', metadata={}, execution_count=None,
                    outputs=[], source=code.splitlines(keepends=True))])
    nb_body = (json.dumps(notebook, separators=(',', ':'))+'\n').encode()
    sources = [f"{parent['compute']['ref']}/{parent['compute']['version']}" for parent in (legacy, reconstruction)]
    old = audit.read(native_plan/'PROPOSAL.json')
    worker = pin(modules/'scoped_candidate_ci_transfer.py')
    profile = pin(modules/'a1_ci_transfer.py')
    value = dict(schema='ab-a-next-scoped-candidate-proposal-v1', run_id=RUN, ref=REF,
        status='PREPARED_NOT_SUBMITTED', execution_enabled=False, is_private=True, enable_gpu=False,
        enable_tpu=False, enable_internet=False, session_timeout_seconds=720,
        purpose='Materialize and screen 320 prospective roots once without any task outcome',
        dataset_sources=old['dataset_sources'], kernel_sources=[*sources, old['kernel_sources'][1]],
        parser=parser, code_pins=[*code_pins, worker, pin(SCOPE)], compact_result_names=['CANDIDATE_AUDIT.json'],
        inputs=dict(pins_sha256=audit.sha(raw)), notebook=dict(bytes=len(nb_body), sha256=audit.sha(nb_body)),
        transfer_worker=worker['path'], transfer_support_files=[dict(profile, cloud_name='ab_a_profile_base.py')],
        durable_destination=dict(provider='Google Drive', folder_id=original_folder(), full_byte_readback_required=True),
        host_download_bytes_cap=128*1024, native_api_calls_cap=native_cost,
        authority=pins['authority'], automatic_replay=False)
    PROPOSAL.mkdir()
    (PROPOSAL/'INPUTS.json').write_bytes(raw)
    (PROPOSAL/'notebook.ipynb').write_bytes(nb_body)
    audit.write(PROPOSAL/'PROPOSAL.json', value)
    return dict(status=value['status'], candidates=POOL_SIZE, recent_witnesses=RECENT_WITNESS_COUNT,
                native_api_calls_cap=native_cost, exact_sources=value['kernel_sources'])


if __name__ == '__main__':
    print(json.dumps(prepare()))
