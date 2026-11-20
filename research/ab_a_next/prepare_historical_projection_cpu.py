"""Freeze a bounded ACT/B historical geometry audit without selecting new roots."""
import base64
import json
from pathlib import Path

from historical_projection_cpu import sha
from operate_cloud_audit import PROJECT, TASK, write

RUN = 'ab_a_next_a2_historical_pose_20261114_001'
REF = 'lotus30/doastra-ab-a-next-a2-historical-pose-20261114-001'


def prepare():
    folder = TASK / 'plans/20261112_ab_a_next/historical_pose_cpu_001'
    if folder.exists():
        raise FileExistsError('Reconcile the existing historical pose audit')
    inputs = json.loads((TASK / 'plans/20261112_ab_a_next/admission_cpu_001/INPUTS.json').read_bytes())
    report = TASK / 'reports/ab_a_next'
    act_manifest = json.loads((report / 'act_source_cloud_001/MANIFEST.json').read_bytes())['files']
    act_pin, = [row for row in act_manifest if row['name'] == 'ACT_SOURCE_AUDIT.json']
    contract_path = PROJECT / 'plans/pusht_formal_act_20261022/OUTPUT_CONTRACT.json'
    contract_body = contract_path.read_bytes()
    require_sha = '7be8aef5f9710c7f42e4ba0f87f3ee10618b0b11256216ef7c53c771a8cde7d8'
    if sha(contract_body) != require_sha:
        raise ValueError('Original ACT seed contract differs')
    roots = json.loads(contract_body)['experiment']['evaluation_root_ids']
    b_body = (report / 'input_preparation/B_HOME_SOURCE_WITNESS_011.json').read_bytes()
    context = (report / 'input_preparation/ACT_DEPENDENCY_CONTEXT_012.json').read_bytes()
    b = json.loads(b_body)
    if roots != list(range(2036103200, 2036103248)) or [row['reset_seed'] for row in b['roots']] != list(range(955113001, 955113007)):
        raise ValueError('Historical family order differs')
    modules = {name: (TASK / 'research/ab_a_next' / name).read_bytes()
               for name in ('historical_projection_cpu.py', 'reset_configuration_cpu.py', 'frozen_rng_cpu.py')}
    modules.update({'ACT_CONTRACT.json': contract_body, 'B_HOME_CONTEXT.json': b_body, 'ACT_DEPENDENCY_CONTEXT.json': context})
    pins = dict(run_id=RUN, training_manifest=inputs['training_manifest'], numpy_asset=inputs['numpy_asset'],
                rng_parent=dict(run_id=inputs['rng_parent']['run_id'], file=inputs['rng_parent']['witness'], source=inputs['rng_parent']['source']),
                act_parent=dict(run_id='ab_a_next_a2_act_source_20261114_001', file=act_pin,
                                source='lotus30/doastra-ab-a-next-a2-act-source-20261114-001/1'),
                act_roots=roots, b_roots=b['roots'], scene_sha256=b['context']['scene']['sha256'],
                act_conditions=json.loads(context)['registered_conditions'],
                unknown_units=json.loads(context)['unknown_ids'], max_active_seconds=180,
                source_sha256={name: sha(body) for name, body in modules.items()}, automatic_replay=False)
    pins_body = json.dumps(pins, separators=(',', ':')).encode()
    payload = dict(INPUTS=base64.b64encode(pins_body).decode(),
                   files={name: base64.b64encode(body).decode() for name, body in modules.items()})
    encoded = base64.b64encode(json.dumps(payload, separators=(',', ':')).encode()).decode()
    code = f'''import base64, hashlib, json, sys, tarfile, time
from pathlib import Path
assert Path.cwd().resolve() == Path('/kaggle/working')
sys.dont_write_bytecode = True
run = {RUN!r}
root = Path('/kaggle/working')
work = root / run
work.mkdir(exist_ok=False)
payload = json.loads(base64.b64decode({encoded!r}))
pb = base64.b64decode(payload['INPUTS'])
assert hashlib.sha256(pb).hexdigest() == {sha(pins_body)!r}
pins = json.loads(pb)
(work / 'INPUTS.json').write_bytes(pb)
for name, encoded_file in payload['files'].items():
    body = base64.b64decode(encoded_file)
    assert hashlib.sha256(body).hexdigest() == pins['source_sha256'][name]
    (work / name).write_bytes(body)
sys.path.insert(0, str(work))
started = time.monotonic()
error = None

def save(path, value):
    with path.open('x', encoding='utf8') as stream:
        json.dump(value, stream, separators=(',', ':'), allow_nan=False)

try:
    from historical_projection_cpu import run as audit
    result = audit(work, pins, started + pins['max_active_seconds'])
    (root / 'HISTORICAL_POSE_AUDIT.json').write_bytes((work / 'HISTORICAL_POSE_AUDIT.json').read_bytes())
except Exception as failure:
    error = dict(type=type(failure).__name__, message=str(failure)[:600])
compute = dict(run_id=run, active_seconds=time.monotonic()-started,
    source_sha256=pins['source_sha256']['historical_projection_cpu.py'], pins_sha256={sha(pins_body)!r},
    status='PARTIAL_OR_FAILED_DURABLE_UPLOAD_PENDING' if error else 'CPU_COMPUTED_DURABLE_UPLOAD_PENDING',
    completed_sources=[] if error else ['ACT_B_HISTORICAL_POSE_ASSIGNMENT'], error=error,
    native_calls=0, model_loads=0, policy_queries=0, optimizer_updates=0, new_Y_labels=0, automatic_replay=False)
save(work / 'COMPUTE.json', compute)
files = [dict(name=p.name, bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(work.iterdir())]
assert len(files) <= 10 and all(0 < row['bytes'] <= 262144 for row in files)
save(work / 'MANIFEST.json', dict(files=files))
pending = root / (run + '.tar.gz')
with tarfile.open(pending, 'x:gz') as archive:
    for path in sorted(work.iterdir()):
        assert path.is_file() and not path.is_symlink()
        archive.add(path, arcname=path.name, recursive=False)
sha = hashlib.sha256(pending.read_bytes()).hexdigest()
final = pending.with_name('doastra_' + run + '_' + sha[:16] + '.tar.gz')
pending.rename(final)
save(root / 'AUDIT_COMPUTE_RECEIPT.json', dict(compute, archive=dict(name=final.name, bytes=final.stat().st_size, sha256=sha), durable_accepted=False))
print(json.dumps(dict(status=compute['status'], error=error)))
'''
    compile(code, 'historical_pose_cpu_notebook', 'exec')
    notebook = dict(nbformat=4, nbformat_minor=5,
                    metadata=dict(kernelspec=dict(name='python3', display_name='Python 3', language='python')),
                    cells=[dict(cell_type='code', id='historical-poses', metadata={}, execution_count=None,
                                outputs=[], source=code.splitlines(keepends=True))])
    body = json.dumps(notebook, separators=(',', ':')).encode()
    proposal = dict(schema='ab-a-historical-pose-cpu-proposal-v1', run_id=RUN, ref=REF,
        status='PREPARED_NOT_SUBMITTED', enable_gpu=False, enable_tpu=False, enable_internet=False,
        session_timeout_seconds=300, is_private=True,
        dataset_sources=['lotus30/doastra-original-cp313-environment-20261024-v2/1'],
        kernel_sources=[pins['rng_parent']['source'], pins['act_parent']['source']],
        parser=dict(path='research/ab_a_next/historical_projection_cpu.py', bytes=len(modules['historical_projection_cpu.py']), sha256=sha(modules['historical_projection_cpu.py'])),
        code_pins=[dict(path=(folder / name).relative_to(TASK).as_posix(), bytes=len(data), sha256=sha(data)) for name, data in modules.items()],
        inputs=dict(pins_sha256=sha(pins_body)), compact_result_names=['HISTORICAL_POSE_AUDIT.json'],
        notebook=dict(bytes=len(body), sha256=sha(body)), inputs_pinned=False, new_roots_selected=False,
        authority='USER_A_LINE_AUTONOMOUS_CLOUD_AUTHORIZATION_20261112', automatic_replay=False)
    folder.mkdir()
    for name, data in modules.items():
        (folder / name).write_bytes(data)
    (folder / 'INPUTS.json').write_bytes(pins_body)
    (folder / 'notebook.ipynb').write_bytes(body)
    write(folder / 'PROPOSAL.json', proposal)
    return dict(run_id=RUN, ref=REF, status=proposal['status'], frozen_historical_configurations=102,
                new_roots_selected=False, scientific_calls=0)


if __name__ == '__main__':
    print(json.dumps(prepare()))
