"""Prepare/qualify two archived student states without policy inference.

Native execution needs a separately authorized frozen contract. Preparation,
validation, status and monitor paths do not construct a simulator or model.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from research.skill_recovery import common

ROOT = common.ROOT
REPORT = ROOT / 'reports/l1_post_q2_direction_20261014'
PLAN = ROOT / 'plans/20261015_student_state636'
DEFAULT_RUN = ROOT / 'runs/student_state636_qualification_20261015'
CASES = ('candidate_6101', 'candidate_6102')
STATE_ID = 'candidate_6102|20300005|cut600'
TOLERANCES = dict(block_xy=1e-6, target_xy=1e-6, ee_xy=1e-6,
                  joint_state=1e-6, dxy=1e-7, yaw_error_deg=1e-5,
                  signed_yaw_error_deg=1e-5)
CAPS = dict(controls=2592, resets=4, attempts_per_case=2, seconds=900)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def scoped(path):
    path = Path(path).resolve()
    path.relative_to(ROOT.resolve())
    return path


def native_resources():
    # These are the existing, explicitly designated read-only environment
    # sources. This qualification never loads either policy checkpoint.
    from spatial.core import SOURCE, source_files
    paths=source_files()
    files={paths['env_source']/n for n in ('env_gym_ee.py','helper.py')}
    files.update(p for p in paths['xml'].parent.rglob('*') if p.is_file()
                 and p.suffix.lower() in ('.xml','.stl','.obj','.png'))
    files.update(p for p in (paths['dataset']/'meta').rglob('*') if p.is_file()
                 and p.suffix.lower() in ('.json','.jsonl','.parquet'))
    files.add(SOURCE/'cache/torch/hub/checkpoints/resnet18-f37072fd.pth')
    result={}
    for p in sorted(files):
        p.resolve().relative_to(SOURCE.resolve())
        result[str(p.resolve())]=common.sha256_file(p)
    return result


def saved_inputs():
    proof = common.read_json(REPORT / 'SAVED_REPLAY_INPUTS.json')
    path = REPORT / 'SAVED_REPLAY_INPUTS.npz'
    if proof['status'] != 'PASS_ARCHIVED_B_REPLAY_PREPARATION' or proof['state_id'] != STATE_ID:
        raise ValueError('wrong archived B preparation')
    if common.sha256_file(path) != proof['packed_arrays_sha256']:
        raise ValueError('packed replay arrays changed')
    for name, expected in proof['inputs'].items():
        if common.sha256_file(scoped(ROOT/name)) != expected:
            raise ValueError('saved input drift: '+name)
    if tuple(c['model'] for c in proof['cases']) != CASES:
        raise ValueError('fixed case order changed')
    with np.load(path, allow_pickle=False) as z:
        arrays = {k:z[k].copy() for k in z.files}
    for model in CASES:
        action = arrays[model+'__action_xy']
        if action.shape != (642, 2) or action.dtype != np.float32 or not np.isfinite(action).all():
            raise ValueError('exact 642 archived float32 controls required')
    return proof, arrays


def prepare(path, run=DEFAULT_RUN):
    path = scoped(path)
    if path.exists():
        raise ValueError('retain existing contract; do not overwrite')
    proof, _ = saved_inputs()
    old = common.read_json(ROOT/'plans/20261012_recovery_learning/CONTRACT.json')
    paths = {scoped(ROOT/p) for p in old['sources']}
    paths.update((ROOT/'src/spatial').glob('*.py'))
    paths.update([Path(__file__), ROOT/'operations/student_state636/entry.ps1',
                  REPORT/'SAVED_REPLAY_INPUTS.json', REPORT/'SAVED_REPLAY_INPUTS.npz'])
    sources = {p.relative_to(ROOT).as_posix():common.sha256_file(p) for p in sorted(paths)}
    value = dict(schema='student-state636-qualification-v1', status='DRAFT_NOT_AUTHORIZED',
        launch_authorized=False, authorization_source=None, cases=list(CASES), state_id=STATE_ID,
        run=scoped(run).relative_to(ROOT).as_posix(),
        target_step=636, copy_check_controls=6, caps=CAPS, sources=sources,
        readonly_native_resources=native_resources(),
        input_digest=digest(proof), new_teacher_queries=0, new_model_forwards=0,
        new_training=0, new_reset_ids=0, automatic_downstream=False,
        pause_boundary='at most six physical controls; incomplete case replay is charged',
        resume_rule='skip committed cases; at most two charged attempts per case; technical failures stop')
    value['digest'] = digest(value)
    common.write_json(path, value)
    return value


def contract(path, *, authorized=False):
    value = common.read_json(scoped(path))
    raw = {k:v for k,v in value.items() if k!='digest'}
    if digest(raw) != value.get('digest'):
        raise ValueError('contract digest mismatch')
    if value.get('schema')!='student-state636-qualification-v1' or value.get('cases')!=list(CASES):
        raise ValueError('wrong qualification contract/cases')
    if value.get('caps')!=CAPS or value.get('state_id')!=STATE_ID:
        raise ValueError('qualification scope changed')
    if authorized and (value.get('status')!='FROZEN_AUTHORIZED' or value.get('launch_authorized') is not True
                       or not value.get('authorization_source')):
        raise ValueError('explicit user authorization and frozen contract required')
    for p, expected in value['sources'].items():
        if common.sha256_file(scoped(ROOT/p))!=expected:
            raise ValueError('contract source drift: '+p)
    if value.get('readonly_native_resources')!=native_resources():
        raise ValueError('read-only native environment resource drift')
    proof, _ = saved_inputs()
    if digest(proof)!=value['input_digest']:
        raise ValueError('preparation identity changed')
    return value


class PauseRequested(Exception):
    pass


class BudgetExceeded(Exception):
    pass


class Ledger:
    """Charge reset/control attempts before work; preserve charges across resume."""
    def __init__(self, run, frozen_digest, clock=time.monotonic):
        self.run = scoped(run)
        self.path = self.run/'budget_ledger.json'
        self.clock = clock
        self.last = clock()
        self.state = common.read_json(self.path) if self.path.exists() else dict(
            contract_digest=frozen_digest, caps=CAPS, controls=0, resets=0,
            attempts={m:0 for m in CASES}, spent_seconds=0.)
        if self.state['contract_digest']!=frozen_digest or self.state['caps']!=CAPS:
            raise ValueError('ledger identity/cap changed')

    def account(self):
        now = self.clock()
        self.state['spent_seconds'] += max(0., now-self.last)
        self.last = now
        common.write_json(self.path, self.state)

    def tick(self):
        self.account()
        if self.state['spent_seconds']>=CAPS['seconds']:
            raise BudgetExceeded('cumulative wall-time ceiling reached')
        if any((p/'STOP').exists() for p in (self.run, ROOT)):
            raise PauseRequested('manual STOP; uncommitted case retained as charged work')

    def begin_case(self, model):
        self.tick()
        if self.state['attempts'][model]>=CAPS['attempts_per_case'] or self.state['resets']>=CAPS['resets']:
            raise BudgetExceeded('fixed reset/case-attempt ceiling reached')
        self.state['attempts'][model] += 1
        self.state['resets'] += 1
        self.account()

    def reserve_control(self):
        self.account()
        if self.state['spent_seconds']>=CAPS['seconds'] or self.state['controls']>=CAPS['controls']:
            raise BudgetExceeded('fixed control/time ceiling reached')
        self.state['controls'] += 1
        self.account()


def check_values(actual, expected, label):
    for key, tolerance in TOLERANCES.items():
        a, b = np.asarray(actual[key]), np.asarray(expected[key])
        if a.shape!=b.shape or not np.isfinite(a).all() or not np.allclose(a,b,atol=tolerance,rtol=0):
            raise ValueError(label+' historical state mismatch: '+key)


def check_cameras(window, expected, config):
    from research.perception_lifecycle.probe import camera_stats
    actual = [{c:camera_stats(frame[c],config) for c in ('cam_top','cam_side')} for frame in window]
    if len(actual)!=2 or len(expected)!=2:
        raise ValueError('two actual consecutive camera frames required')
    for observed, reference in zip(actual, expected):
        for camera in ('cam_top','cam_side'):
            if not observed[camera]['healthy'] or observed[camera]['sha256']!=reference[camera]['sha256']:
                raise ValueError('student636 camera signature mismatch: '+camera)
    return actual


def validate_unit(case, row, trace, reference):
    model=case['model']
    if (row.get('status')!='PASS_NATIVE_STUDENT636_REPLAY_COPY' or row.get('model')!=model
        or row.get('state_id')!=STATE_ID or row.get('source_endpoint_sha256')!=case['endpoint_sha256']):
        raise ValueError('saved qualification case identity mismatch')
    for key,tolerance in TOLERANCES.items():
        expected=reference[model+'__'+key][:637]
        actual=trace['prefix__'+key]
        if actual.shape!=expected.shape or not np.allclose(actual,expected,atol=tolerance,rtol=0):
            raise ValueError('saved prefix drift: '+key)
    for key in ('integration','action_xy',*TOLERANCES):
        if not np.array_equal(trace['copy0__'+key],trace['copy1__'+key]):
            raise ValueError('saved independent copy drift: '+key)
    for key,tolerance in TOLERANCES.items():
        if not np.allclose(trace['copy0__'+key],reference[model+'__'+key][636:643],atol=tolerance,rtol=0):
            raise ValueError('saved continuation drift: '+key)
    if not np.array_equal(trace['copy0__integration'][0],trace['native636']):
        raise ValueError('saved copy start differs from native636 snapshot')
    if not np.array_equal(trace['copy0__action_xy'],reference[model+'__action_xy'][636:642]):
        raise ValueError('saved copy action source differs')
    if len(row['camera_receipts'])!=2 or len(case['camera_receipts'])!=2:
        raise ValueError('saved two-frame camera signatures required')
    for observed,expected in zip(row['camera_receipts'],case['camera_receipts']):
        for key in ('cam_top','cam_side'):
            if observed[key]['sha256']!=expected[key]['sha256']:
                raise ValueError('saved camera identity mismatch')


def qualify_case(backend, case, arrays, ledger, camera_config, progress):
    """Replay one case, then independently copy/execute the saved H6 twice."""
    from research.teacher_state_effect import branch
    from research.fte_followup.recovery_validation import physical_initial_state
    model = case['model']
    a = {k.removeprefix(model+'__'):v for k,v in arrays.items() if k.startswith(model+'__')}
    receipt = common.read_json(ROOT/case['receipt'])['row']
    ledger.begin_case(model)
    env = backend.env
    obs = backend.reset(common.condition_for_cell('home'), 20300005)
    env.max_steps = 1000
    if physical_initial_state(backend)[0]!=receipt['initial_state_sha256']:
        raise ValueError('initial complete physical fingerprint mismatch')
    states = []
    history = [copy.deepcopy(obs)]
    def check(step):
        value = branch.truth(backend, obs)
        check_values(value, {k:a[k][step] for k in TOLERANCES}, f'{model}@{step}')
        states.append({k:np.asarray(value[k]).copy() for k in TOLERANCES})
    check(0)
    for i, action in enumerate(a['action_xy'][:636]):
        ledger.reserve_control()
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            raise ValueError('historical prefix unexpectedly terminated')
        check(i+1)
        history.append(copy.deepcopy(obs))
        if len(history)>2:history.pop(0)
        if i+1==600 and physical_initial_state(backend)[0]!=receipt['cut_physical_sha256']:
            raise ValueError('cut600 complete physical fingerprint mismatch')
        if (i+1)%6==0:
            progress(model, i+1)
            ledger.tick()
    cameras = check_cameras(history, case['camera_receipts'], camera_config)
    joints = np.array([[frame[n] for n in common.STATE_NAMES] for frame in history])
    if not np.allclose(joints,case['joint_window'],atol=1e-6,rtol=0):
        raise ValueError('two-frame joint window differs')
    saved = branch.snapshot(backend)
    traces = []
    original_step = env.step
    def counted_step(action):
        ledger.reserve_control()
        return original_step(action)
    env.step = counted_step
    try:
        for _ in range(2):
            _, trace = branch.execute_branch(backend, saved, a['action_xy'][636:642], ledger.tick)
            for k, tolerance in TOLERANCES.items():
                if not np.allclose(trace[k],a[k][636:643],atol=tolerance,rtol=0):
                    raise ValueError('post636 historical continuation mismatch: '+k)
            traces.append(trace)
    finally:
        env.step = original_step
    if not all(np.array_equal(traces[0][k],traces[1][k]) for k in traces[0]):
        raise ValueError('independent native copies do not reproduce exactly')
    output = {f'prefix__{k}':np.asarray([s[k] for s in states]) for k in TOLERANCES}
    output.update({f'copy{j}__{k}':v for j,t in enumerate(traces) for k,v in t.items()})
    output.update(native636=saved['integration'], model_body_pos=saved['body_pos'],model_body_quat=saved['body_quat'],
        cam_top=np.stack([f['cam_top'] for f in history]),cam_side=np.stack([f['cam_side'] for f in history]),joint_window=joints)
    row = dict(status='PASS_NATIVE_STUDENT636_REPLAY_COPY',model=model,state_id=STATE_ID,
        target_step=636,prefix_controls=636,copy_check_controls=12,camera_receipts=cameras,
        source_endpoint_sha256=case['endpoint_sha256'],native_rng_state=saved['rng'],
        historical_full_native636_archived=False,scope='historical physical/observation replay and new in-memory complete-state copy; zero teacher reachability or student learning')
    return row, output


def execute(run, contract_path, *, resume=False):
    run = scoped(run)
    c = contract(contract_path, authorized=True)
    if run!=scoped(ROOT/c['run']):
        raise ValueError('contract binds a different exact run; budgets cannot move to a fresh run')
    proof, arrays = saved_inputs()
    if (run/'RESULT.json').exists():
        raise ValueError('completed/failed result retained; do not rerun')
    if common.owner_alive(run):
        raise ValueError('existing live owner')
    manifest = dict(contract_digest=c['digest'],contract_path=str(scoped(contract_path)),state_id=STATE_ID)
    if resume:
        if common.read_json(run/'MANIFEST.json')!=manifest:
            raise ValueError('exact run/contract identity required for resume')
        if (ROOT/'STOP').exists():
            raise ValueError('project STOP remains binding')
        # Only this run's explicit resume consumes its pause marker.
        for name in ('STOP','PAUSE_REQUEST.json'):
            p=run/name
            if p.exists():
                history=run/'control_history';history.mkdir(exist_ok=True)
                p.replace(history/f'{time.time_ns()}_{name}')
    else:
        run.mkdir(parents=True,exist_ok=True)
        with (run/'MANIFEST.json').open('x',encoding='utf-8') as stream:
            json.dump(manifest,stream,indent=2)
    ledger=Ledger(run,c['digest'])
    old=common.read_json(ROOT/'plans/20261012_recovery_learning/CONTRACT.json')
    backend=None
    with common.worker_session(run,stage='student636 native replay and copy qualification',device='cuda:0'):
        try:
            from research.shared_cut.runner import dedicated_backends
            with dedicated_backends() as identities:
                rows=[]
                for case in proof['cases']:
                    saved=common.episode_unit(run,'qualification',case['model'])
                    if saved:
                        validate_unit(case,*saved,arrays)
                        rows.append(saved[0]);continue
                    if backend is None:
                        from spatial.backend import RealBackend
                        backend=RealBackend('cuda:0')
                    def progress(model,step):
                        from research.p1_closeout.runtime import progress as show
                        show(run,'student636 qualification',model=model,episode_step=step,episodes_done=len(rows),episodes_planned=2)
                    row,trace=qualify_case(backend,case,arrays,ledger,old['camera_health'],progress)
                    validate_unit(case,row,trace,arrays)
                    ledger.account()
                    common.episode_unit(run,'qualification',case['model'],row=row,arrays=trace)
                    rows.append(row)
                contract(contract_path,authorized=True)
                common.write_json(run/'RESULT.json',dict(status='PASS_NATIVE_STUDENT636_QUALIFICATION',rows=rows,
                    gpu_receipts=identities,budget=ledger.state,new_teacher_queries=0,new_model_forwards=0,
                    new_training=0,new_reset_ids=0,teacher_recoverability='UNKNOWN',independent_confirmation=False))
                common.write_json(run/'PIPELINE_STATE.json',dict(status='COMPLETE',cases_complete=2,contract_digest=c['digest']))
        except PauseRequested as exc:
            common.write_json(run/'PAUSE_REQUEST.json',dict(reason=str(exc),budget=ledger.state))
            common.write_json(run/'PIPELINE_STATE.json',dict(status='PAUSED',reason=str(exc)))
        except BudgetExceeded as exc:
            common.write_json(run/'BUDGET_EXHAUSTED.json',dict(reason=str(exc),budget=ledger.state))
            common.write_json(run/'PIPELINE_STATE.json',dict(status='BUDGET_EXHAUSTED',reason=str(exc)))
        except BaseException as exc:
            common.write_json(run/'RESULT.json',dict(status='FAILED_TECHNICAL',error=str(exc),budget=ledger.state))
            common.write_json(run/'PIPELINE_STATE.json',dict(status='FAILED',error=str(exc)))
            raise
        finally:
            ledger.account()
            if backend is not None:
                from research.perception_lifecycle.probe import bound_release
                bound_release(backend)
    return common.read_json(run/'PIPELINE_STATE.json')['status']


def request_pause(run):
    run=scoped(run)
    if (run/'RESULT.json').exists():
        raise ValueError('completed or technically failed run retained; no STOP written')
    manifest=common.read_json(run/'MANIFEST.json')
    if manifest.get('state_id')!=STATE_ID:
        raise ValueError('not this qualification run')
    (run/'STOP').write_text('User requested student636 qualification pause.\n',encoding='utf-8')
    print('Pause requested; observe the safe-boundary result in the monitor.')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','validate','admit','launch','pause','resume','status','monitor'))
    parser.add_argument('--run',default=str(DEFAULT_RUN))
    parser.add_argument('--contract',default=str(PLAN/'CONTRACT_DRAFT_V6.json'))
    args=parser.parse_args(argv)
    if args.action=='pause':request_pause(args.run);return
    if args.action=='prepare':
        c=prepare(args.contract,args.run);print(json.dumps({'status':c['status'],'digest':c['digest'],'sources':len(c['sources'])}));return
    if args.action=='validate':
        c=contract(args.contract);print(json.dumps({'status':'PASS_STATIC_INPUTS_AND_CONTRACT','launch_authorized':c['launch_authorized']}));return
    if args.action=='admit':
        c=contract(args.contract,authorized=True)
        if scoped(args.run)!=scoped(ROOT/c['run']):raise ValueError('different run than frozen contract')
        if common.owner_alive(scoped(args.run)) or (scoped(args.run)/'RESULT.json').exists():
            raise ValueError('run already owned, completed or technically failed')
        print('Frozen authorization and current inputs verified; no native work started.');return
    if args.action in ('status','monitor'):
        from research.p1_closeout import monitor
        original=monitor.snapshot
        def snapshot(run):
            text=original(run).replace('P1 research and paper closeout','Student636 native qualification')
            ledger=monitor.read(Path(run)/'budget_ledger.json')
            return text+'\n'+f"Control attempts: {ledger.get('controls',0)}/{CAPS['controls']} | reset calls: {ledger.get('resets',0)}/{CAPS['resets']}\nZero policy forward, teacher query and training. Teacher reachability remains UNKNOWN."
        monitor.snapshot=snapshot
        if args.action=='status':print(monitor.snapshot(scoped(args.run)))
        else:monitor.main(['--run',str(scoped(args.run))])
        return
    result=execute(args.run,args.contract,resume=args.action=='resume')
    if result=='BUDGET_EXHAUSTED':raise SystemExit(2)


if __name__=='__main__':main()
