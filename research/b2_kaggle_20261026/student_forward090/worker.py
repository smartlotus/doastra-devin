"""Single-use offline forward diagnostic. Model execution occurs only in --child."""
import argparse
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from research.b2_kaggle_20261026.student_fit063 import analyze as fit
from research.b1_cloud_eval_20261021 import adapter

PLAN = 'reports/b2_kaggle_20261026/student_fit063/analysis003/REQUESTS.json'
PLAN_HASH = 'a26c5642eecd6b35501a34cf569d98d73f566035eab2d4204b63a15844e030ce'
MODEL = 'reports/b1_remaining_kaggle_20261025/paired_evaluation001/historical_export008/files/b1_export_cpu001/export/inference'
ENV_SOURCE = '.runtime/b1_remaining_20261024/integration003/package/native_source/lab/src/manipulation_lab/env.py'
PACKAGES = {'torch':'2.10.0+cu128','torchvision':'0.25.0+cu128','lerobot':'0.4.4','numpy':'2.2.6','safetensors':'0.6.2','pillow':'11.3.0'}

def write(path, value):
    with Path(path).open('x', encoding='utf8') as f:
        json.dump(value, f, indent=2, allow_nan=False); f.flush(); os.fsync(f.fileno())

def path(name):
    return ROOT / name.replace('\\', '/')

def plan():
    value = fit.read(path(PLAN))
    fit.require(fit.sha(fit.packed(value)) == PLAN_HASH and len(value['requests']) == 300, 'Frozen003 plan changed')
    return value

def environment_metadata():
    versions = {}
    for name in PACKAGES:
        try: versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: versions[name] = None
    return dict(platform=sys.platform, python=list(sys.version_info[:2]), versions=versions,
                executable=sys.executable, host=platform.platform())

def check_environment(actual, expected):
    fit.require(all(actual[k] == expected[k] for k in ('platform','python','versions')), 'Runtime environment differs; no fallback')

def verify_sources(scope):
    for name, expected in scope['sources'].items():
        fit.require(adapter.sha(path(name)) == expected, 'Frozen code/input changed: '+name)

class Inputs:
    """At most one episode's arrays resident; no archive extraction or observation substitution."""
    def __init__(self, request_plan):
        self.plan = request_plan; self.receipts = {}; self.current = None; self.arrays = None
        self.packet = tarfile.open(path(request_plan['source_packet']))
        self.student = tarfile.open(path(request_plan['trace_archive']))
    def close(self):
        self.packet.close(); self.student.close()
    def load(self, request):
        import numpy as np
        dev = request['cohort'] == 'retained_development'
        key = 'development' if dev else request['episode_id']
        if key != self.current:
            self.arrays = None
            if dev:
                raw = fit.member(self.student, 'native/trace.npz', self.receipts, request['trace_sha256'])
                with np.load(io.BytesIO(raw), allow_pickle=False) as z:
                    self.arrays = {k:z[k] for k in (*adapter.OBS_KEYS, 'action', 'memory_channel')}
            else:
                self.arrays = {}
                for k, spec in request['source_members'].items():
                    name = 'deployment/'+spec['path']
                    raw = fit.member(self.packet, name, self.receipts, spec['sha256'])
                    self.arrays[k] = np.load(io.BytesIO(raw), allow_pickle=False)
            self.current = key
        frame = request['frame']; arrays = self.arrays
        fit.require(request['past_accepted_action_range'] == [0,frame] and request['history_end_exclusive'], 'History drift')
        if not dev:
            fit.require(np.array_equal(arrays['action'][frame], request['immediate_teacher_action']), 'Target alignment differs')
        return {k:arrays[k][frame] for k in adapter.OBS_KEYS}, arrays['action'][:frame]

def prepare(destination):
    """No model import/forward. Produce reusable source/member inventory, not resource authorization."""
    q = plan(); receipts = {}
    with tarfile.open(path(q['trace_archive'])) as t:
        original_expected = json.loads(fit.member(t, 'STUDENT_BINDING.json', receipts))['model']
    packet_binding_receipts = {}
    with tarfile.open(path(q['source_packet'])) as t:
        expected = json.loads(fit.member(t, 'MODEL_INPUTS.json', packet_binding_receipts))['models']['dose30_seed886101']['expected']
    differences = {k:dict(original=original_expected.get(k),reexport=expected.get(k))
                   for k in set(original_expected)|set(expected) if original_expected.get(k)!=expected.get(k)}
    fit.require(set(differences) == {'manifest_sha256','inference_contract_id'}, 'Reexport changed model scientific identity')
    checkpoint = fit.read(path(MODEL)/'SOURCE_CHECKPOINT.json')
    fit.require(expected['model_sha256'] == q['identity']['model_sha256'] and
                checkpoint['sha256'] == q['identity']['checkpoint_sha256'], 'Wrong dose/model/checkpoint')
    adapter.verify_package(path(MODEL), expected, path(ENV_SOURCE))
    inputs = Inputs(q)
    try:
        for request in q['requests']: inputs.load(request)
        members = inputs.receipts.copy()
    finally: inputs.close()
    sources = {PLAN:adapter.sha(path(PLAN)), ENV_SOURCE:adapter.sha(path(ENV_SOURCE))}
    for name in ('worker.py','receive.py'):
        p = path('research/b2_kaggle_20261026/student_forward066/'+name)
        sources[p.relative_to(ROOT).as_posix()] = adapter.sha(p)
    for name in ('research/b1_cloud_eval_20261021/adapter.py','research/b2_kaggle_20261026/student_fit063/analyze.py'):
        sources[name] = adapter.sha(path(name))
    for name, expected_sha in q['preprocessing_sources'].items():
        fit.require(adapter.sha(path(name)) == expected_sha, 'Original063 preprocessing bytes differ')
        sources[name] = expected_sha
    manifest = fit.read(path(MODEL)/'manifest.json')
    for name in ['manifest.json']+[x['relative_path'] for x in manifest['assets']]:
        sources[MODEL+'/'+name] = adapter.sha(path(MODEL)/name)
    scope = dict(schema='student_forward066_v1', status='PREPARED_REQUIRES_ROOT_RESOURCE_RECEIPT',
                 authority='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016; Root delegation066',
                 plan_sha256=PLAN_HASH, identity=q['identity'], model_expected=expected, sources=sources,
                 input_member_sha256=members, student_binding_member_sha256=receipts,
                 packet_binding_member_sha256=packet_binding_receipts, reexport_packaging_differences=differences,
                 budget=dict(max_queries=300,max_chunks=300,wall_seconds=900,retries=0,training=0,teacher=0,native=0,old_budget_changed=False),
                 environment=dict(platform='linux',python=[3,13],versions=PACKAGES,cuda='12.8',device='cuda',device_name='Tesla T4'),
                 local_metadata=environment_metadata(), inference_seed=886101,
                 runtime_reuse=dict(model=MODEL,environment_source=ENV_SOURCE,source_packet=q['source_packet'],trace_archive=q['trace_archive']))
    write(destination, scope)
    return scope

def execute_requests(q, student, inputs, out, ensure, synchronize):
    """Testable serial loop; intent precedes any policy call, output follows synchronization."""
    import numpy as np
    rows = []
    for i, request in enumerate(q['requests']):
        ensure(); observation, history = inputs.load(request); ensure()
        student.reset(request['known_goal_xy'])
        for action in history: student.memory.commit(action)
        if request['cohort'] == 'retained_development':
            fit.require(np.array_equal(student.memory.channel(),np.asarray(request['memory_channel'],dtype=np.float32)), 'Development memory differs')
        ensure()
        write(out/f'QUERY_{i:03d}_INTENT.json',dict(index=i,sample_id=request['sample_id'],sample_sha256=request['sample_sha256'],reserved_queries=1,reserved_chunks=1))
        prediction = student.propose(observation); synchronize(); ensure()
        fit.require(student.generated_H16_chunks == 1, 'Exactly one immediate H16 chunk required')
        raw = np.asarray(prediction['raw_action'])
        fit.require(raw.shape == (4,) and np.isfinite(raw).all(), 'Nonfinite/malformed output')
        row = dict(index=i,sample_id=request['sample_id'],sample_sha256=request['sample_sha256'],raw_action=raw.tolist(),confirmed_chunks=1)
        write(out/f'QUERY_{i:03d}_RESULT.json',row); rows.append(row)
    return rows

def child(scope_path, out, deadline):
    scope = fit.read(scope_path); q = plan()
    intent = fit.read(out/'INTENT.json')
    fit.require(intent['scope_sha256'] == adapter.sha(scope_path) and deadline == intent['deadline_monotonic'], 'Supervisor lifetime binding differs')
    fit.require(0 < deadline-time.monotonic() <= 900, 'Invalid lifetime deadline')
    fit.require(not scope.get('synthetic_fixture',False), 'Synthetic scope cannot execute model')
    write(out/'CHILD_CLAIM.json',dict(pid=os.getpid(),deadline_monotonic=deadline,scope_sha256=adapter.sha(scope_path)))
    def ensure():
        if time.monotonic() >= deadline: raise TimeoutError('Lifetime deadline; no retry')
        if (out/'STOP').exists(): raise RuntimeError('STOP; no retry')
    ensure(); verify_sources(scope); ensure()
    fit.require(scope['plan_sha256'] == PLAN_HASH and scope['identity'] == q['identity'], 'Scope identity differs')
    actual = environment_metadata(); check_environment(actual,scope['environment']); ensure()
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    import torch
    fit.require(torch.cuda.is_available() and torch.version.cuda == scope['environment']['cuda']
                and torch.cuda.get_device_name() == scope['environment']['device_name'], 'CUDA/device differs; no fallback')
    torch.manual_seed(scope['inference_seed']); torch.cuda.manual_seed_all(scope['inference_seed']); torch.set_num_threads(1)
    actual.update(cuda=torch.version.cuda,device=torch.cuda.get_device_name(),cudnn=torch.backends.cudnn.version(),
                  deterministic_algorithms=torch.are_deterministic_algorithms_enabled())
    write(out/'ENVIRONMENT.json',actual); ensure()
    student = adapter.FreshStudent(path(MODEL),scope['model_expected'],path(ENV_SOURCE),device='cuda')
    fit.require(not student.policy.training, 'Policy must be eval')
    ensure(); inputs = Inputs(q)
    try:
        with torch.no_grad():
            rows = execute_requests(q,student,inputs,out,ensure,torch.cuda.synchronize)
        consumed = {}
        for request in q['requests']:
            if request['cohort'] == 'retained_development':
                consumed['native/trace.npz'] = True
            else:
                for spec in request['source_members'].values():
                    consumed['deployment/' + spec['path']] = True
        # The scope may stage inputs this plan never reads (the trace archive); what must
        # match exactly is the set actually consumed, hash for hash.
        fit.require(set(inputs.receipts) == set(consumed)
                    and all(scope['input_member_sha256'].get(k) == v
                            for k, v in inputs.receipts.items()),
                    'Execution input member set differs')
        prediction = dict(plan_sha256=PLAN_HASH,identity=q['identity'],semantics='reset_immediate_raw_action_v1',rows=rows)
        write(out/'PREDICTIONS.json',prediction)
        write(out/'MODEL_EXECUTION_RECEIPT.json',dict(status='COMPLETE_ACTUAL_FORWARD',pid=os.getpid(),
              scope_sha256=adapter.sha(scope_path),plan_sha256=PLAN_HASH,identity=q['identity'],
              prediction_sha256=adapter.sha(out/'PREDICTIONS.json'),environment_sha256=adapter.sha(out/'ENVIRONMENT.json'),
              confirmed_queries=len(rows),confirmed_chunks=len(rows),sources=scope['sources'],
              input_member_sha256=inputs.receipts,optimizer_updates=0,native_calls=0,teacher_queries=0))
    finally: inputs.close()

def wait_owned(proc, deadline, stop):
    """Terminate only the Popen handle this supervisor just created."""
    reason='EXITED'
    while proc.poll() is None:
        if time.monotonic() >= deadline or stop.exists():
            reason='TIMEOUT' if time.monotonic() >= deadline else 'STOP'
            proc.kill(); proc.wait(); break
        time.sleep(min(.1,max(0,deadline-time.monotonic())))
    return reason

def supervise(scope_path, output, resource_path):
    scope = fit.read(scope_path); resource = fit.read(resource_path)
    fit.require(scope['budget'] == dict(max_queries=300,max_chunks=300,wall_seconds=900,retries=0,training=0,teacher=0,native=0,old_budget_changed=False), 'Budget drift')
    fit.require(resource.get('scope_sha256') == adapter.sha(scope_path) and resource.get('authorized') is True
                and resource.get('device') == 'cuda', 'Root resource receipt required')
    output.mkdir(parents=True,exist_ok=False)
    with (output/'RESOURCE_RECEIPT.json').open('xb') as f: f.write(resource_path.read_bytes())
    start=time.monotonic(); deadline=start+900
    write(output/'INTENT.json',dict(scope_sha256=adapter.sha(scope_path),resource_receipt_sha256=adapter.sha(resource_path),
                                  budget=scope['budget'],no_replay=True,caller_authorization_claim=resource,deadline_monotonic=deadline))
    command=[sys.executable,'-B',str(Path(__file__).resolve()),'--child',str(scope_path),'--output',str(output),'--deadline',str(deadline)]
    with (output/'stdout.log').open('x') as log:
        proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT,
                              creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        write(output/'PROCESS.json',dict(pid=proc.pid,created_wall_epoch=time.time(),command=command,ownership='new child of this supervisor',scope_sha256=adapter.sha(scope_path)))
        reason=wait_owned(proc,deadline,output/'STOP')
    write(output/'SUPERVISOR.json',dict(reason=reason,returncode=proc.returncode,elapsed_seconds=time.monotonic()-start,
                                      lifetime_cap_seconds=900,retry_allowed=False,scope_sha256=adapter.sha(scope_path)))

def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--prepare',type=Path);g.add_argument('--run',type=Path);g.add_argument('--child',type=Path)
    p.add_argument('--output',type=Path);p.add_argument('--resource-receipt',type=Path);p.add_argument('--deadline',type=float)
    a=p.parse_args()
    if a.prepare: prepare(a.prepare)
    elif a.run:
        fit.require(a.output is not None and a.resource_receipt is not None,'Output/resource receipt required')
        supervise(a.run.resolve(),a.output.resolve(),a.resource_receipt.resolve())
    else:
        fit.require(a.output is not None and a.deadline is not None,'Supervisor context required')
        fit.require((a.output/'INTENT.json').exists() and not (a.output/'SUPERVISOR.json').exists(),'Closed or absent supervisor intent')
        child(a.child.resolve(),a.output.resolve(),a.deadline)

if __name__ == '__main__': main()
