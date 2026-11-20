"""Freeze a CPU-only projection of the accepted v18 capture archive."""

import base64
import json
from pathlib import Path

import operate_cloud_audit as audit
from prospective_admission import CONTEXT


RUN = 'ab_a_next_a2_capture_projection_20261116_001'
REF = 'lotus30/doastra-ab-a-a2-capture-projection-20261116-001'
PLANS = audit.TASK/'plans/20261112_ab_a_next'
PROPOSAL = PLANS/'capture_projection_cpu_001'
SCOPE = PLANS/'A2_SCOPED_CONTRACT_DRAFT_001.json'


def pin(path):
    body = path.read_bytes()
    return dict(path=path.relative_to(audit.TASK).as_posix(), bytes=len(body), sha256=audit.sha(body))


def capture_source(scope):
    accept_pin = scope['baselines']['capture']
    path = audit.TASK/accept_pin['path']
    if pin(path) != accept_pin:
        raise ValueError('Scope-bound capture acceptance differs')
    accepted = audit.read(path)
    receipt = accepted['receipt']
    archive, uploaded = receipt['archive'], receipt['uploaded']
    if (accepted['status'] != 'CAPTURE_COMPARISON_EXECUTION_AND_DURABILITY_ACCEPTED'
            or accepted['compute']['kernel_id'] != 145145744 or accepted['compute']['version'] != 18
            or accepted['compute']['provider_status'] != 'COMPLETE'
            or receipt['status'] != uploaded['provider_readback'] or receipt['status'] != 'FULL_BYTE_SHA256_PASS'
            or any(uploaded[key] != archive[key] for key in ('name', 'bytes', 'sha256'))):
        raise ValueError('Exact accepted v18 archive is required')
    original = audit.read(PLANS/'capture_compatibility_002/SPEC.json')
    if original['run_id'] != receipt['run_id'] or original['binding'] != receipt['binding']:
        raise ValueError('Original capture scope or digest differs')
    rows = [(cohort['name'], row) for cohort in original['cohorts']
            for row in cohort['observation_manifest']['document']['manifest']]
    ordered = []
    for index, (label, row) in enumerate(rows):
        seed = row['reset_seed']
        member = f'worker/capture_compatibility/rows/{index:03d}_{label}_{seed}.npz'
        ordered.append(dict(cohort=label, reset_seed=seed, observation_id=row['observation_id'], member=member))
    listed = {row['name'] for row in archive['files'] if row['name'].startswith('worker/capture_compatibility/rows/')}
    if len(ordered) != len(listed) or len(ordered) != 50 or {row['member'] for row in ordered} != listed:
        raise ValueError('Exact fifty ordered v18 capture rows are required')
    return dict(run_id=receipt['run_id'], compute=accepted['compute'], archive=archive, durable=uploaded,
                ordered_rows=ordered, context=CONTEXT, binding=receipt['binding'])


def prepare():
    audit.guard()
    if PROPOSAL.exists():
        raise FileExistsError('Reconcile the existing frozen CPU proposal')
    scope = audit.read(SCOPE)
    if scope['scope_id'] != 'AB11.12-A2-SCOPED-001' or scope['execution_enabled'] is not False:
        raise ValueError('User-selected separate A2 scope required')
    source = capture_source(scope)
    pins = dict(run_id=RUN, scope_id=scope['scope_id'], source=source, scope=pin(SCOPE),
                authority=scope['scope_authority']['standing_execution_authority'],
                preserved_UNKNOWN_ids=scope['exclusions']['preserved_UNKNOWN_ids'],
                active_seconds_cap=90, finalization_seconds_cap=60, automatic_replay=False)
    pins_body = json.dumps(pins, separators=(',', ':')).encode()
    modules = audit.TASK/'research/ab_a_next'
    parser = modules/'capture_projection_cpu.py'
    source_body = parser.read_bytes()
    parser_pin = pin(parser)
    worker = modules/'auxiliary_cpu_ci_transfer.py'
    profile = pin(modules/'a1_ci_transfer.py')
    code = '''from pathlib import Path
import base64, hashlib, json, platform, signal, sys, tarfile, time

root = Path('/kaggle/working')
assert Path.cwd().resolve() == root, 'Cloud working directory required'
sys.dont_write_bytecode = True
run_id = {run!r}
work = root / run_id
work.mkdir(exist_ok=False)
started = time.monotonic()
pins_body = base64.b64decode({pins!r}, validate=True)
assert hashlib.sha256(pins_body).hexdigest() == {pins_sha!r}
pins = json.loads(pins_body)
parser = base64.b64decode({parser_b64!r}, validate=True)
assert hashlib.sha256(parser).hexdigest() == {parser_sha!r}
(work / 'INPUTS.json').write_bytes(pins_body)
(work / 'capture_projection_cpu.py').write_bytes(parser)
sys.path.insert(0, str(work))

def write(path, value):
    body = (json.dumps(value, separators=(',', ':'), allow_nan=False) + '\\n').encode()
    with path.open('xb') as stream:
        stream.write(body)
    return dict(name=path.name, bytes=len(body), sha256=hashlib.sha256(body).hexdigest())

def expired(*unused):
    raise TimeoutError('Frozen cloud CPU budget exhausted')

error = None
inventory = []
completed = []
signal.signal(signal.SIGALRM, expired)
signal.alarm(pins['active_seconds_cap'])
try:
    from capture_projection_cpu import project
    source = pins['source']
    candidates = list(Path('/kaggle/input').rglob(source['archive']['name']))
    if len(candidates) != 1:
        raise ValueError('Exact v18 output archive missing or ambiguous in kernel source')
    result, configurations = project(candidates[0], source, started + pins['active_seconds_cap'])
    if result['status'] != 'CAPTURE_RECONSTRUCTION_VETO_ROWS_EXTRACTED' or len(configurations['rows']) != 50:
        raise ValueError('Expected fifty conditional veto rows')
    result.update(run_id=run_id, scope_id=pins['scope_id'], source_archive_sha256=source['archive']['sha256'],
                  preserved_UNKNOWN_ids=pins['preserved_UNKNOWN_ids'])
    configurations.update(run_id=run_id, scope_id=pins['scope_id'], historical_physical_states_admitted=False)
    result['configuration_file'] = write(work / 'CONDITIONAL_CONFIGURATIONS.json', configurations)
    inventory.append(result['configuration_file'])
    inventory.append(write(work / 'CAPTURE_PROJECTION_AUDIT.json', result))
    write(root / 'CAPTURE_PROJECTION_AUDIT.json', result)
    completed.append(source['run_id'])
except Exception as failure:
    error = dict(type=type(failure).__name__, message=str(failure)[:240])
finally:
    signal.alarm(0)

signal.alarm(pins['finalization_seconds_cap'])
compute = dict(run_id=run_id, active_seconds=time.monotonic()-started, python=platform.python_version(),
               source_sha256={parser_sha!r}, pins_sha256={pins_sha!r},
               native_calls=0, model_loads=0, policy_queries=0, optimizer_updates=0, new_Y_labels=0,
               result_inventory=inventory, completed_sources=completed,
               remaining_planned_sources=[] if completed else [pins['source']['run_id']], error=error,
               status='CPU_COMPUTED_DURABLE_UPLOAD_PENDING' if error is None else 'PARTIAL_OR_FAILED_DURABLE_UPLOAD_PENDING',
               automatic_replay=False)
write(work / 'COMPUTE.json', compute)
members = [dict(name=p.name, bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
           for p in sorted(work.iterdir())]
assert len(members) <= 5 and all(0 < row['bytes'] <= 512*1024 for row in members)
write(work / 'MANIFEST.json', dict(files=members))
pending = root / (run_id + '.tar.gz')
with tarfile.open(pending, 'x:gz') as archive:
    for path in sorted(work.iterdir()):
        archive.add(path, arcname=path.name, recursive=False)
digest = hashlib.sha256(pending.read_bytes()).hexdigest()
archive = pending.with_name('doastra_' + run_id + '_' + digest[:16] + '.tar.gz')
pending.rename(archive)
write(root / 'AUDIT_COMPUTE_RECEIPT.json', dict(compute,
      archive=dict(name=archive.name, bytes=archive.stat().st_size, sha256=digest),
      durable_accepted=False, full_byte_readback_required=True))
signal.alarm(0)
print(json.dumps(dict(status=compute['status'], error=error)))
'''.format(run=RUN, pins=base64.b64encode(pins_body).decode(), pins_sha=audit.sha(pins_body),
           parser_b64=base64.b64encode(source_body).decode(), parser_sha=parser_pin['sha256'])
    compile(code, 'capture_projection_cpu_notebook', 'exec')
    notebook = dict(nbformat=4, nbformat_minor=5,
        metadata=dict(kernelspec=dict(name='python3', display_name='Python 3', language='python')),
        cells=[dict(cell_type='code', id='conditional-projection', metadata={}, execution_count=None,
                    outputs=[], source=code.splitlines(keepends=True))])
    notebook_body = (json.dumps(notebook, separators=(',', ':')) + '\n').encode()
    parent = f"{source['compute']['ref']}/{source['compute']['version']}"
    proposal = dict(schema='ab-a-next-capture-projection-proposal-v1', run_id=RUN, ref=REF,
        status='PREPARED_NOT_SUBMITTED', execution_enabled=False, is_private=True, enable_gpu=False,
        enable_tpu=False, enable_internet=False, session_timeout_seconds=240,
        purpose='Derive conditional exclusions from the exact fifty reconstructed configurations without native replay',
        kernel_sources=[parent], dataset_sources=[], parser=parser_pin,
        inputs=dict(pins_sha256=audit.sha(pins_body), archive_count=1, member_count=len(source['archive']['files'])),
        notebook=dict(name='notebook.ipynb', bytes=len(notebook_body), sha256=audit.sha(notebook_body)),
        code_pins=[pin(SCOPE), pin(worker)], compact_result_names=['CAPTURE_PROJECTION_AUDIT.json'],
        transfer_worker=pin(worker)['path'], transfer_support_files=[dict(profile, cloud_name='ab_a_profile_base.py')],
        durable_destination=dict(provider='Google Drive', folder_id=original_folder(), full_byte_readback_required=True),
        host_download_bytes_cap=128*1024, native_calls_cap=0, new_Y_labels=0, outcome_access=False,
        authority=pins['authority'], automatic_replay=False)
    PROPOSAL.mkdir()
    (PROPOSAL/'INPUTS.json').write_bytes(pins_body)
    (PROPOSAL/'notebook.ipynb').write_bytes(notebook_body)
    audit.write(PROPOSAL/'PROPOSAL.json', proposal)
    return dict(status=proposal['status'], run_id=RUN, parent=parent, notebook_bytes=len(notebook_body))


def original_folder():
    return audit.read(PLANS/'capture_compatibility_002/SPEC.json')['folder_id']


if __name__ == '__main__':
    print(json.dumps(prepare()))
