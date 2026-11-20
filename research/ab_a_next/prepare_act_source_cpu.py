"""Freeze a CPU-only audit of the historical ACT046 input packet."""
import base64
import json
from pathlib import Path

from act_source_cpu import digest
from operate_cloud_audit import PROJECT, TASK, write


RUN = 'ab_a_next_a2_act_source_20261114_001'
REF = 'lotus30/doastra-ab-a-next-a2-act-source-20261114-001'
ROUTE = 'reports/three_lines_completion_20261104/act/continuation019/prepared001/delta_input/PAYLOAD.json'
SOURCE = 'research/ab_a_next/act_source_cpu.py'


def prepare():
    folder = TASK / 'plans/20261112_ab_a_next/act_source_cpu_001'
    if folder.exists():
        raise FileExistsError('Reconcile the existing ACT source audit')
    raw = (PROJECT / ROUTE).read_bytes()
    route_sha = 'd8006788ed6fc013d413da365fccb159e575f07d7d16cae94e07ac0efe95cebb'
    if digest(raw) != route_sha:
        raise ValueError('ACT046 source routing record differs')
    packet = json.loads(raw)['source_packet_route']
    source = (TASK / SOURCE).read_bytes()
    pins = dict(run_id=RUN, packet=packet, producer_route=dict(path=ROUTE, sha256=route_sha),
                act_output_contract_sha256='7be8aef5f9710c7f42e4ba0f87f3ee10618b0b11256216ef7c53c771a8cde7d8',
                act046_freeze_sha256='0569116d37124e24a00088e0b76c685749407893e8d6028ce8e537424f9250c8',
                world_a_sha256='3b99763c42cf0352d1d27f7db49b5d68e7bf050974a2488581f10e7ae390107e',
                unknown_units=['2036103200/home/24_7101', '2036103204/home/24_7101'],
                active_seconds_cap=180, automatic_replay=False, inputs_pinned=False)
    data = json.dumps(pins, separators=(',', ':')).encode()
    encoded_inputs = base64.b64encode(data).decode()
    encoded_source = base64.b64encode(source).decode()
    code = f'''import base64, hashlib, json, signal, sys, tarfile, time
from pathlib import Path

root = Path('/kaggle/working')
assert Path.cwd().resolve() == root
sys.dont_write_bytecode = True
run = {RUN!r}
work = root / run
work.mkdir(exist_ok=False)
started = time.monotonic()
for name, value, sha in [('INPUTS.json', {encoded_inputs!r}, {digest(data)!r}),
                         ('act_source_cpu.py', {encoded_source!r}, {digest(source)!r})]:
    body = base64.b64decode(value)
    assert hashlib.sha256(body).hexdigest() == sha
    (work / name).write_bytes(body)
sys.path.insert(0, str(work))
from act_source_cpu import inspect_packet
pins = json.loads((work / 'INPUTS.json').read_bytes())

def expired(*_):
    raise TimeoutError('ACT source read exceeded the frozen CPU budget')

def save(path, value):
    with path.open('x', encoding='utf8') as stream:
        json.dump(value, stream, separators=(',', ':'), allow_nan=False)

signal.signal(signal.SIGALRM, expired)
signal.alarm(pins['active_seconds_cap'])
error = None
try:
    packet = pins['packet']
    account, slug, _ = packet['dataset_ref'].split('/')
    mounts = (Path('/kaggle/input/datasets') / account / slug, Path('/kaggle/input') / slug)
    candidates = {{(mount / packet['filename']).resolve() for mount in mounts
                  if (mount / packet['filename']).is_file()}}
    path, = candidates
    assert path.is_relative_to('/kaggle/input')
    result = inspect_packet(path, pins)
    save(work / 'ACT_SOURCE_AUDIT.json', result)
    (root / 'ACT_SOURCE_AUDIT.json').write_bytes((work / 'ACT_SOURCE_AUDIT.json').read_bytes())
except Exception as failure:
    error = dict(type=type(failure).__name__, message=str(failure)[:200])
finally:
    signal.alarm(0)

compute = dict(run_id=run, active_seconds=time.monotonic()-started,
    source_sha256={digest(source)!r}, pins_sha256={digest(data)!r},
    completed_sources=[] if error else ['ACT046_FROZEN_RESET_SOURCE'], error=error,
    status='PARTIAL_OR_FAILED_DURABLE_UPLOAD_PENDING' if error else 'CPU_COMPUTED_DURABLE_UPLOAD_PENDING',
    native_calls=0, model_loads=0, policy_queries=0, optimizer_updates=0, new_Y_labels=0, automatic_replay=False)
save(work / 'COMPUTE.json', compute)
members = [dict(name=p.name, bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
           for p in sorted(work.iterdir())]
assert all(0 < row['bytes'] <= 262144 for row in members)
save(work / 'MANIFEST.json', dict(files=members))
pending = root / (run + '.tar.gz')
with tarfile.open(pending, 'x:gz') as archive:
    for path in sorted(work.iterdir()):
        archive.add(path, arcname=path.name, recursive=False)
sha = hashlib.sha256(pending.read_bytes()).hexdigest()
final = pending.with_name('doastra_' + run + '_' + sha[:16] + '.tar.gz')
pending.rename(final)
archive = dict(name=final.name, bytes=final.stat().st_size, sha256=sha)
save(root / 'AUDIT_COMPUTE_RECEIPT.json', dict(compute, archive=archive, durable_accepted=False))
print(json.dumps(dict(status=compute['status'], archive=archive, error=error)))
'''
    compile(code, 'act_source_cpu_notebook', 'exec')
    notebook = dict(nbformat=4, nbformat_minor=5,
                    metadata=dict(kernelspec=dict(name='python3', display_name='Python 3', language='python')),
                    cells=[dict(id='act-source-cpu', cell_type='code', metadata={}, execution_count=None,
                                outputs=[], source=code.splitlines(keepends=True))])
    notebook_body = json.dumps(notebook, separators=(',', ':')).encode()
    folder.mkdir()
    (folder / 'INPUTS.json').write_bytes(data)
    (folder / 'notebook.ipynb').write_bytes(notebook_body)
    pin = dict(path=SOURCE, bytes=len(source), sha256=digest(source))
    proposal = dict(schema='ab-a-act-source-cpu-proposal-v1', run_id=RUN, ref=REF,
                    status='PREPARED_NOT_SUBMITTED', is_private=True, enable_gpu=False, enable_tpu=False,
                    enable_internet=False, session_timeout_seconds=300, kernel_sources=[],
                    dataset_sources=[packet['dataset_ref']], parser=pin, code_pins=[pin],
                    inputs=dict(pins_sha256=digest(data)), compact_result_names=['ACT_SOURCE_AUDIT.json'],
                    notebook=dict(bytes=len(notebook_body), sha256=digest(notebook_body)),
                    authority='USER_A_LINE_AUTONOMOUS_CLOUD_AUTHORIZATION_20261112',
                    durable_destination=dict(provider='Google Drive', folder_id='1XWBGBjWPqo_SyZlBAwtydT64SkxUn4am',
                                             full_byte_readback_required=True),
                    new_native_calls_cap=0, new_policy_queries_cap=0, new_optimizer_updates_cap=0,
                    new_task_outcomes_created=False, automatic_replay=False)
    write(folder / 'PROPOSAL.json', proposal)
    return proposal


if __name__ == '__main__':
    print(json.dumps(prepare(), separators=(',', ':')))
