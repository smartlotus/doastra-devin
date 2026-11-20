"""B1-3S-PHASE: one earlier-H4 prefix -> original ACT, bounded simulation diagnostic.

Expert intervention is explicit, never counted as autonomous student success.
All old sources/checkpoints/results remain immutable. Native task/control primitives reused.
"""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

LAB = Path(__file__).resolve().parent
PROJECT = LAB.parents[1]
RUN = LAB / '.runtime/branch1_phase_20261020_v2'
TRIAGE = LAB / '.runtime/branch1_triage_20261020_v2'
sys.path[:0] = [str(LAB), str(LAB / 'src')]
from manipulation_lab.storage import read_json, write_json, file_hash, digest, atomic_write


def prefix_boundary(actions):
    import numpy as np
    closing = np.flatnonzero(np.asarray(actions)[:, 3] > .5)
    if not len(closing) or closing[0] < 8:
        raise ValueError('Expert closing boundary cannot establish one complete prior H4 block')
    first = int(closing[0])
    return max(0, ((first - 4) // 4) * 4 - 4)


def prepare():
    from manipulation_lab.operator import fingerprint
    from manipulation_lab.runner import verify_episode
    from manipulation_lab.learning import runtime_identity
    import numpy as np
    if RUN.exists():
        frozen()
        return {'status': 'EXISTING_PREPARATION', 'run': str(RUN)}
    started = time.monotonic()
    triage = read_json(TRIAGE / 'RESULT.json')
    if not triage['complete'] or triage['routing']['branch'] != 'S':
        raise ValueError('Frozen triage does not admit S')
    timing = read_json(PROJECT / 'reports/branch1_cubeplace_20261019/T1_RESULT.json')
    if timing.get('T1_T') is not True or timing.get('T1_P') is not True:
        raise ValueError('T1 did not admit the one fixed phase pilot')
    p02 = read_json(LAB / '.runtime/control/operations/20261010_140459_placement_4e85dc1b/request.json')['plan']
    expert_run = LAB / 'runs/expert/cubeplace_placement_20261010_expert'
    manifest = read_json(expert_run / 'manifest.json')
    if digest(manifest['identity']) != manifest['identity_hash'] or manifest['identity']['spec'] != p02['task_spec']:
        raise ValueError('Original expert identity mismatch')
    files = {str((LAB / p).relative_to(PROJECT)).replace('\\', '/'): h for p, h in fingerprint().items()}
    paths = [Path(__file__), TRIAGE / 'RESULT.json', TRIAGE / 'CONTRACT.json', expert_run / 'manifest.json']
    paths += [LAB / 'assets/so100/so_arm100_leader.xml', LAB / 'requirements.lock', LAB / 'pyproject.toml']
    paths += [LAB / 'branch1_phase.py', PROJECT / 'reports/branch1_cubeplace_20261019/WMI_NATIVE_PROBE.json']
    paths += [LAB / 'branch1_handoff.py', PROJECT / 'reports/branch1_cubeplace_20261019/T1_RESULT.json',
              PROJECT / 'webhelp/chatgpt_review/b1_s_results_20261020_v1/response.md']
    paths += [p for p in (LAB / 'assets/so100/assets').glob('*') if p.is_file()]
    prefixes = []
    for job in (0, 7):
        directory = expert_run / 'episodes' / f'{job:03d}'
        receipt = verify_episode(directory, manifest)
        if not receipt['success'] or receipt['seed'] != 918000 + job:
            raise ValueError('Expert root qualification failed')
        trace = directory / 'trace.npz'
        with np.load(trace, allow_pickle=False) as blob:
            boundary = prefix_boundary(blob['action'])
        prefixes.append({'root': receipt['seed'], 'prefix_controls': boundary, 'trace': str(trace),
                         'trace_sha256': receipt['trace_sha256'], 'source_index': job})
        paths += [trace, directory / 'episode.json']
    models = [m for m in p02['models'] if m['arm'] == 'B']
    for model in models:
        endpoint = LAB / model['checkpoint']
        paths += [endpoint / 'state.pt', endpoint / 'checkpoint.json']
        if file_hash(endpoint / 'state.pt') != model['checkpoint_sha256']:
            raise ValueError('Original fixed model changed')
    for path in paths:
        files[path.relative_to(PROJECT).as_posix()] = file_hash(path)
    plan = {'schema': 'B1_3S_HANDOFF_PHASE_PILOT_V2', 'authority': 'USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016',
            'parent_prepared_run': 'branch1_handoff_20261020_v2 COMPLETE; this is one earlier-H4 sensitivity pilot, never a window search',
            'created_at': datetime.now(timezone.utc).isoformat(), 'parent_triage': triage['contract_digest'],
            'question': 'Does shifting the two fixed prefix cuts from20/16 to16/12 change the model-specific contact/lift and floor rejection?',
            'models': models, 'prefixes': prefixes, 'task_spec': p02['task_spec'], 'initial_states': [r for r in p02['initial_states'] if r['seed'] in (918000, 918007)],
            'source_files': files, 'runtime': runtime_identity(),
            'prefix_source': 'Previously qualified same-root simulation_expert commands, exact replay,0newteacherqueries',
            'handoff_boundary': 'Exactly oneH4earlier than registeredS: root918000cut16,root918007cut12; no additionalcutsearch',
            'memory': 'Original ControlMemory committed only after each accepted expert/student command',
            'student_inputs': 'Same dualRGB/6q/knownresetgoal/executedcommandmemory, no objectTruth',
            'horizon': 16, 'execution_steps': 4, 'episode_cap': 4, 'active_cap_seconds': 300,
            'controls_cap': 960, 'student_window_steps': 40,
            'same_prefix_tolerance': {'q_atol': 2e-6, 'object_xyz_atol': 1e-8, 'paired_integration_state_atol': 1e-10},
            'full_task_metric': 'Original18mmtolerance/240totalsteps includingprefix, original tracker; assisted system result',
            'positive_control': 'Compareonly two preregistered102roots againsttheiroriginalSfailures; reportall4newoutcomes',
            'S_signal': '102lift2/2withchangedfloorrejection supportswindowdependence;101regressionreportedseparately;notmethodsuccess',
            'branches': {'102bothlift': 'Windowdependence signal; nextwebdesignlearningstability,notchoosebestcut',
                         '102neitherlift': 'OneH4earlierexplanationweakened;stopwindowsearch',
                         'mixed_or_new101damage': 'Unclearphaseinteraction;noadditionalcutsearch'},
            'qualification': {'resets': 4, 'same_first_root_prefix_repeats': 2, 'max_seconds': 180, 'new_student_steps': 0,
                              'separate_engineering_cost': True},
            'disk_floor_bytes': 2 * 1024**3, 'max_output_bytes': 2 * 1024**3,
            'GPU_policy': '.runtime/resource_probes/cubeplace_memory_20261009_r3/RESOURCE_MEASUREMENT.json',
            'no_training': True, 'test_payloads_opened': False,
            'pause': 'Requests checked eachcontrol; safesave at episodeboundary. No duplicatecommittedepisodes',
            'recovery': 'UncleanfailureisINCOMPLETE, no automaticnativeepisode replay. SafePAUSEDcanresumeexactcontract',
            'preparation_seconds': time.monotonic() - started}
    RUN.mkdir(parents=True)
    write_json(RUN / 'CONTRACT.json', {'payload': plan, 'sha256': digest(plan)})
    write_json(RUN / 'STATE.json', {'status': 'PREPARED', 'contract_digest': digest(plan)})
    return {'status': 'PREPARED', 'run': str(RUN), 'contract_digest': digest(plan), 'prefixes': prefixes}


def frozen():
    envelope = read_json(RUN / 'CONTRACT.json')
    plan = envelope['payload']
    if digest(plan) != envelope['sha256']:
        raise ValueError('Handoff contract changed')
    for path, sha in plan['source_files'].items():
        if file_hash(PROJECT / path) != sha:
            raise ValueError('Handoff frozen input changed: ' + path)
    return plan, envelope['sha256']


def claim_json(path, token):
    """Publish complete claim bytes exclusively, including the shared project lease."""
    import tempfile
    path = Path(path).resolve()
    if PROJECT.resolve() not in path.parents:
        raise ValueError('Claim outside project')
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.pending-claim-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write((json.dumps(token, sort_keys=True, allow_nan=False) + '\n').encode('utf-8'))
            stream.flush(); os.fsync(stream.fileno())
        os.link(temporary, path)  # refuses an existing destination on Windows and POSIX
    finally:
        Path(temporary).unlink(missing_ok=True)


def release_claim(path, token):
    path = Path(path)
    if path.is_file() and read_json(path) == token:
        path.unlink()


def completion_caps(plan, elapsed, controls, qualification=False):
    cap = plan['qualification']['max_seconds'] if qualification else plan['active_cap_seconds']
    maximum = 160 if qualification else plan['controls_cap']
    if elapsed >= cap or controls > maximum:
        raise TimeoutError('Frozen time/control cap reached before commit')
    size = sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file())
    if size > plan['max_output_bytes'] or shutil.disk_usage(RUN).free < plan['disk_floor_bytes']:
        raise RuntimeError('Output/disk cap reached before commit')


def verified_episode(directory, plan, key, seed, root):
    """Validate exact pair and reconstruct primary outcomes from the saved Truth timeline."""
    import numpy as np
    from manipulation_lab.specs import TaskSpec, SuccessTracker, Truth
    receipt = read_json(directory / 'episode.json')
    prefix = next(p for p in plan['prefixes'] if p['root'] == root)
    model = next(m for m in plan['models'] if m['seed'] == seed)
    if (receipt.get('contract_digest'), receipt.get('optimizer_seed'), receipt.get('root'),
        receipt.get('prefix_controls'), receipt.get('checkpoint_sha256')) != (
            key, seed, root, prefix['prefix_controls'], model['checkpoint_sha256']):
        raise ValueError('Committed episode contract/model/root/prefix mismatch')
    for field in ('contact_within40', 'lift_within40', 'assisted_full_success'):
        if type(receipt.get(field)) is not bool:
            raise ValueError('Committed outcome must be boolean')
    if receipt.get('termination') not in ('success', 'timeout', 'policy_failure') or receipt.get('autonomous_student_success_claim') is not False:
        raise ValueError('Invalid terminal outcome/category')
    shared = RUN / 'prefix_states' / f'{root}.npz'
    if file_hash(shared) != receipt.get('prefix_state_sha256') or file_hash(directory / 'trace.npz') != receipt.get('trace_sha256'):
        raise ValueError('Committed trace/prefix bytes changed')
    with np.load(directory / 'trace.npz', allow_pickle=False) as data:
        n = len(data['action'])
        if n != receipt.get('student_controls') or n + prefix['prefix_controls'] > 240:
            raise ValueError('Committed control count mismatch')
        for k in ('time', 'observation.state', *Truth.__dataclass_fields__, 'contact', 'lifted', 'student_step'):
            if len(data[k]) != n + 1 or not np.isfinite(data[k]).all():
                raise ValueError('Missing/misaligned primary endpoint audit: ' + k)
        np.testing.assert_array_equal(data['student_step'], np.arange(n + 1))
        np.testing.assert_allclose(data['time'], (prefix['prefix_controls'] + np.arange(n + 1)) / 10, rtol=0, atol=1e-12)
        np.testing.assert_allclose(data['action'], np.clip(data['raw_policy_action'], -1, 1), rtol=0, atol=0)
        tracker = SuccessTracker(TaskSpec(**plan['task_spec']))
        contact40 = lift40 = False
        for t in range(n + 1):
            truth = Truth(**{k: data[k][t] for k in Truth.__dataclass_fields__})
            contact = bool(truth.fixed_contact and truth.moving_contact)
            tracker.update(truth)
            if contact != bool(data['contact'][t]) or tracker.lifted != bool(data['lifted'][t]):
                raise ValueError('Endpoint audit differs from raw Truth')
            if t == 0 and (contact or tracker.lifted):
                raise ValueError('Expert prefix already established contact/lift')
            if 1 <= t <= 40:
                contact40 |= contact; lift40 |= tracker.lifted
        if (contact40, lift40, tracker.success) != (receipt['contact_within40'], receipt['lift_within40'], receipt['assisted_full_success']):
            raise ValueError('Committed primary outcome differs from raw states')
    return receipt


def exact_coverage(rows, plan):
    expected = {(m['seed'], p['root']) for m in plan['models'] for p in plan['prefixes']}
    actual = [(r['optimizer_seed'], r['root']) for r in rows]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError('Missing, duplicate or foreign registered model/root pair')


def live():
    from manipulation_lab.runtime import owner_alive
    path = RUN / 'owner.json'
    return path.exists() and owner_alive(read_json(path))


def spawn(action, resume=False):
    import psutil
    from manipulation_lab.cubeplace_operation import worker_environment
    dispatched_started = time.monotonic()
    plan, key = frozen()
    if live():
        raise ValueError('Handoff worker already live')
    state = read_json(RUN / 'STATE.json')
    if action == 'worker' and not (RUN / 'QUALIFICATION.json').exists():
        raise ValueError('Native prefix qualification required')
    if action == 'worker' and read_json(RUN / 'QUALIFICATION.json')['status'] != 'PASS':
        raise ValueError('Prefix qualification did not pass')
    allowed = ('PREPARED',) if action == 'qualify_worker' else (('QUALIFIED', 'PAUSED') if resume else ('QUALIFIED',))
    if state['status'] not in allowed:
        raise ValueError('Unexpected/terminal state; never blindly replay native work')
    if any(p.exists() for p in (PROJECT / 'STOP', LAB / '.runtime/STOP', PROJECT / '.runtime/campaign.lock', LAB / '.runtime/worker.lock')):
        raise ValueError('STOP or existing exclusive owner prevents new GPU/render work')
    if (RUN / 'STOP').exists():
        if not (resume and state['status'] == 'PAUSED'): raise ValueError('Handoff scoped STOP active')
    if psutil.virtual_memory().available < 1600 * 1024**2 or shutil.disk_usage(RUN).free < plan['disk_floor_bytes']:
        raise ValueError('InsufficientRAM/diskforboundedhandoff')
    claim = {'contract_digest': key, 'action': action, 'at': time.time(), 'run': str(RUN),
             'pid': os.getpid(), 'created': psutil.Process().create_time(),
             'consume_pause': resume and (RUN / 'STOP').exists(),
             'pause_sha256': file_hash(RUN / 'STOP') if (RUN / 'STOP').exists() else None,
             'dispatch_epoch': time.time(), 'dispatch_seconds': time.monotonic() - dispatched_started}
    claim_json(RUN / 'dispatch.claim', claim)
    env = worker_environment()
    env['MANIPULATION_LAB_HORIZON_PLAN'] = str(LAB / 'configs/cubeplace_residual_20261011/PLAN.json')
    command = subprocess.list2cmdline([psutil.Process().exe(), '-u', '-B', str(Path(__file__)), action])
    quote = lambda value: "'" + str(value).replace("'", "''") + "'"
    script = (
        "$ErrorActionPreference='Stop';"
        "$s=New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0};"
        "$r=Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine="
        + quote(command) + ";CurrentDirectory=" + quote(LAB) + ";ProcessStartupInformation=$s};"
        "if($r.ReturnValue -ne 0){throw ('Native WMI dispatch refused: '+$r.ReturnValue)};[int]$r.ProcessId"
    )
    # WMI is the existing project-owned detached-launch path. No elevation/global policy change.
    launched = subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', script],
        capture_output=True, text=True, timeout=30)
    if launched.returncode:
        raise RuntimeError('WMI dispatch not confirmed; preserve claim, never retry blindly: ' + launched.stderr[-1200:])
    pid = int(launched.stdout.strip())
    token = {'pid': pid, 'created': psutil.Process(pid).create_time(), 'run': str(RUN), 'contract_digest': key}
    write_json(RUN / 'owner.json', token, replace=True)
    return {'status': 'DISPATCHED', **token}


def state_vector(env):
    import numpy as np
    mode = env.mj.mjtState.mjSTATE_INTEGRATION
    vector = np.empty(env.mj.mj_stateSize(env.model, mode))
    env.mj.mj_getState(env.model, env.data, vector, mode)
    return vector


def replay_prefix(env, recipe, plan, check):
    import numpy as np
    from manipulation_lab.control_memory import ControlMemory
    from manipulation_lab.cubeplace_initial_state import verify_reset
    prefix = next(p for p in plan['prefixes'] if p['root'] == recipe['seed'])
    with np.load(prefix['trace'], allow_pickle=False) as blob:
        actions = blob['action'][:prefix['prefix_controls']].copy()
        expected_q = blob['observation.state'][prefix['prefix_controls']].copy()
        expected_obj = blob['object_pose'][prefix['prefix_controls'], :3].copy()
    obs = env.reset(recipe['seed'])
    reset = verify_reset(env, recipe)
    memory = ControlMemory('executed_target_v1', max_delta=.008)
    for action in actions:
        check('expert_prefix', 1)
        obs, reward, terminated, truncated, info = env.step(action)
        memory.commit(action)
        if terminated or truncated: raise ValueError('Expert prefix reached terminal beforehandoff')
    np.testing.assert_allclose(obs['observation.state'], expected_q, rtol=0, atol=plan['same_prefix_tolerance']['q_atol'])
    np.testing.assert_allclose(np.asarray(env.truth().object_pose)[:3], expected_obj, rtol=0,
                               atol=plan['same_prefix_tolerance']['object_xyz_atol'])
    truth = env.truth()
    if (truth.fixed_contact and truth.moving_contact) or env.tracker.lifted:
        raise ValueError('Prefix already establishes contact/lift; cannot credit student')
    expected_channel = actions[:, :3].sum(0) * .008 / .1
    np.testing.assert_allclose(memory.channel(), expected_channel.astype(np.float32), rtol=0, atol=1e-7)
    return obs, memory, reset, state_vector(env)


def admission(plan):
    from manipulation_lab.runtime import preflight, process_inventory
    from manipulation_lab.horizon_runtime import resource_preflight, load_plan, RESIDUAL_PLAN_PATH
    # Reuse calibrated capacity admission; do not invoke stale historical preparation acceptance.
    return resource_preflight(load_plan(RESIDUAL_PLAN_PATH), inventory=process_inventory())


def worker(qualification=False):
    entered = time.monotonic()
    import numpy as np
    import torch
    from manipulation_lab.env import CubeEnv
    from manipulation_lab.specs import TaskSpec
    from manipulation_lab.runtime import RunLock
    from manipulation_lab.learning import load_checkpoint, TrainSpec, model, seed_all
    from manipulation_lab.dataset import normalize, FEATURES
    from manipulation_lab.control_memory import append_channels
    from manipulation_lab.runner import append_state, packed
    started = entered
    plan, key = frozen()
    import psutil
    for _ in range(100):
        if (RUN / 'owner.json').exists() and read_json(RUN / 'owner.json')['pid'] == os.getpid(): break
        time.sleep(.05)
    else: raise ValueError('No matching exact dispatched owner')
    own = read_json(RUN / 'owner.json')
    claim = read_json(RUN / 'dispatch.claim')
    if own['contract_digest'] != key or abs(own['created'] - psutil.Process().create_time()) >= .01 or claim['contract_digest'] != key or claim['run'] != str(RUN):
        raise ValueError('Dispatch owner/claim identity mismatch')
    old = read_json(RUN / 'BUDGET.json') if (RUN / 'BUDGET.json').exists() else {}
    startup = claim['dispatch_seconds'] + max(0, time.time() - claim['dispatch_epoch'])
    prior = (old.get('active_seconds', plan['preparation_seconds']) if not qualification else 0) + startup
    controls = old.get('controls', 0) if not qualification else 0
    phase = 'qualification' if qualification else 'scientific_handoff'
    cap = 180 if qualification else 300
    terminal = 'INCOMPLETE'
    lease = PROJECT / '.runtime/campaign.lock'
    lease_token = {'pid': os.getpid(), 'created': psutil.Process().create_time(), 'run': str(RUN),
                   'role': 'branch01_handoff', 'contract_digest': key}
    lease_acquired = False
    pause_requested = False
    def check(stage, increment=0):
        nonlocal controls, pause_requested
        controls += increment
        elapsed = prior + time.monotonic() - started
        write_json(RUN / ('QUALIFICATION_BUDGET.json' if qualification else 'BUDGET.json'),
            {'contract_digest': key, 'active_seconds': elapsed, 'cap_seconds': cap, 'controls': controls,
             'stage': stage, 'status': 'RUNNING', 'session_open': True, 'updated_at': time.time()}, replace=True)
        write_json(RUN / 'STATE.json', {'status': 'RUNNING', 'stage': stage, 'contract_digest': key, 'updated_at': time.time()}, replace=True)
        completion_caps(plan, elapsed, controls, qualification)
        pause_requested |= any(p.exists() for p in (PROJECT / 'STOP', LAB / '.runtime/STOP', RUN / 'STOP'))
    try:
        torch.set_num_threads(1)
        admission(plan)
        claim_json(lease, lease_token)
        lease_acquired = True
        if claim.get('consume_pause'):
            if not (RUN / 'STOP').exists() or file_hash(RUN / 'STOP') != claim.get('pause_sha256'):
                raise ValueError('Pause request changed during resume')
            (RUN / 'STOP').unlink()
        with RunLock(RUN):
            if qualification:
                snapshots = []
                for repeat in range(4):
                    check('qualify_prefix')
                    with CubeEnv(TaskSpec(**plan['task_spec']), render=True) as env:
                        _, memory, reset, vector = replay_prefix(env, plan['initial_states'][repeat // 2], plan, check)
                        snapshots.append(vector)
                        if pause_requested:
                            terminal = 'PAUSED'; return
                np.testing.assert_allclose(snapshots[0], snapshots[1], rtol=0, atol=1e-10)
                np.testing.assert_allclose(snapshots[2], snapshots[3], rtol=0, atol=1e-10)
                completion_caps(plan, prior + time.monotonic() - started, controls, True)
                write_json(RUN / 'QUALIFICATION.json', {'status': 'PASS', 'contract_digest': key, 'resets': 4,
                    'controls': controls, 'active_seconds': time.monotonic() - started,
                    'same_prefix_state_max_difference': float(max(np.max(np.abs(snapshots[0] - snapshots[1])), np.max(np.abs(snapshots[2] - snapshots[3])))),
                    'student_steps': 0, 'training': 0})
                terminal = 'QUALIFIED'
            else:
                rows = []
                for fixed in plan['models']:
                    seed = fixed['seed']
                    check(f'load_model{seed}')
                    base = load_checkpoint(LAB / fixed['checkpoint'])
                    spec = TrainSpec(**base['train_spec'])
                    policy = model(spec, plan['task_spec']['image_size'])
                    policy.load_state_dict(base['model']); policy.eval()
                    for recipe in plan['initial_states']:
                        root = recipe['seed']
                        dest = RUN / 'episodes' / f'{seed}_{root}'
                        if dest.exists():
                            receipt = verified_episode(dest, plan, key, seed, root)
                            rows.append(receipt); continue
                        if pause_requested or any(p.exists() for p in (PROJECT / 'STOP', LAB / '.runtime/STOP', RUN / 'STOP')):
                            terminal = 'PAUSED'; return
                        check(f'prefix_model{seed}_root{root}')
                        seed_all(root + 1000000); policy.reset()
                        with CubeEnv(TaskSpec(**plan['task_spec']), render=True) as env:
                            obs, memory, reset, vector = replay_prefix(env, recipe, plan, check)
                            shared = RUN / 'prefix_states' / f'{root}.npz'
                            if shared.exists():
                                with np.load(shared, allow_pickle=False) as blob:
                                    np.testing.assert_allclose(vector, blob['state'], rtol=0, atol=1e-10)
                            else: atomic_write(shared, packed({'state': vector}))
                            history = {'action': [], 'raw_policy_action': [], 'phase': [],
                                       'contact': [False], 'lifted': [False], 'student_step': [0]}
                            append_state(history, env, obs)
                            goal = np.asarray(env.model.body_pos[env.goal_body][:2], dtype=np.float32)
                            handoff_t = env.step_count
                            within_contact = within_lift = False
                            rejected = None
                            for j in range(240 - handoff_t):
                                check(f'student{seed}_root{root}_t{j}')
                                batch = {'observation.state': torch.as_tensor(np.r_[obs['observation.state'], goal][None].copy(), device=spec.device)}
                                for camera in FEATURES[1:3]:
                                    batch[camera] = torch.as_tensor(obs[camera].transpose(2, 0, 1)[None].copy(), device=spec.device)
                                normalized = append_channels(normalize(batch, base['stats'], 'goal_position_v1'), memory.channel()[None])
                                with torch.no_grad(): raw = policy.select_action(normalized)[0].cpu().numpy() * np.asarray(base['stats']['action']['std']) + np.asarray(base['stats']['action']['mean'])
                                if not np.isfinite(raw).all(): raise ValueError('Nonfinitepolicycommand')
                                command = np.clip(raw, -1, 1)
                                try:
                                    newobs, reward, terminated, truncated, info = env.step(command)
                                except ValueError as error:
                                    candidate = env.target + command[:3] * .008
                                    rejected = {'student_step': j, 'raw': raw.tolist(), 'clipped': command.tolist(),
                                                'candidate_target': candidate.tolist(), 'error': str(error)}
                                    break
                                controls += 1
                                memory.commit(command)
                                history['action'].append(command); history['raw_policy_action'].append(raw); history['phase'].append('student_after_expert_prefix')
                                obs = newobs; append_state(history, env, obs)
                                truth = env.truth()
                                history['contact'].append(bool(truth.fixed_contact and truth.moving_contact))
                                history['lifted'].append(bool(env.tracker.lifted)); history['student_step'].append(j + 1)
                                if j < 40:
                                    within_contact |= bool(truth.fixed_contact and truth.moving_contact)
                                    within_lift |= bool(env.tracker.lifted)
                                if terminated or truncated: break
                            arrays = {k: np.asarray(v) for k, v in history.items()}
                            arrays['action'] = arrays['action'].reshape(-1, 4)
                            arrays['raw_policy_action'] = arrays['raw_policy_action'].reshape(-1, 4)
                            staging = RUN / 'episodes' / f'.pending_{seed}_{root}'
                            staging.mkdir(parents=True, exist_ok=False)
                            atomic_write(staging / 'trace.npz', packed(arrays))
                            receipt = {'contract_digest': key, 'optimizer_seed': seed, 'root': root,
                                'checkpoint_sha256': fixed['checkpoint_sha256'],
                                'prefix_controls': handoff_t, 'student_controls': len(arrays['action']),
                                'contact_within40': within_contact, 'lift_within40': within_lift,
                                'assisted_full_success': bool(env.tracker.success),
                                'termination': 'success' if env.tracker.success else 'policy_failure' if rejected else 'timeout',
                                'rejected_attempt': rejected, 'trace_sha256': file_hash(staging / 'trace.npz'),
                                'prefix_state_sha256': file_hash(shared), 'autonomous_student_success_claim': False}
                            write_json(staging / 'episode.json', receipt)
                            completion_caps(plan, prior + time.monotonic() - started, controls)
                            staging.rename(dest)
                            rows.append(verified_episode(dest, plan, key, seed, root))
                            # Every committed episode is a raw-trace qualification checkpoint, including the first.
                            if pause_requested:
                                terminal = 'PAUSED'; return
                    del policy, base
                exact_coverage(rows, plan)
                summaries = {str(seed): {'n': sum(r['optimizer_seed'] == seed for r in rows),
                    'contact40': sum(r['optimizer_seed'] == seed and r['contact_within40'] for r in rows),
                    'lift40': sum(r['optimizer_seed'] == seed and r['lift_within40'] for r in rows),
                    'assisted_full': sum(r['optimizer_seed'] == seed and r['assisted_full_success'] for r in rows)} for seed in (886101, 886102)}
                positive = summaries['886102']['lift40'] == 2
                signal = positive and summaries['886101']['lift40'] == 2
                completion_caps(plan, prior + time.monotonic() - started, controls)
                write_json(RUN / 'RESULT.json', {'status': 'COMPLETE', 'complete': True, 'contract_digest': key,
                    'rows': rows, 'summaries': summaries, 'positive_control_pass': positive, 'signal': signal,
                    'verdict': 'CROSS_MODEL_PHASE_SENSITIVITY' if signal else 'MIXED_PHASE_SENSITIVITY' if positive else 'EARLIER_H4_NOT_SUFFICIENT',
                    'autonomous_student_success_claim': False, 'new_training': 0, 'new_teacher_queries': 0,
                    'controls': controls, 'active_seconds': prior + time.monotonic() - started})
                terminal = 'COMPLETE'
    except Exception as error:
        write_json(RUN / ('QUALIFICATION_FAILURE.json' if qualification else 'FAILURE.json'),
                   {'type': type(error).__name__, 'error': str(error), 'contract_digest': key}, replace=True)
        raise
    finally:
        if lease_acquired:
            release_claim(lease, lease_token)
        write_json(RUN / ('QUALIFICATION_BUDGET.json' if qualification else 'BUDGET.json'),
            {'contract_digest': key, 'status': terminal, 'active_seconds': prior + time.monotonic() - started,
             'controls': controls, 'cap_seconds': cap, 'session_open': False}, replace=True)
        write_json(RUN / 'STATE.json', {'status': terminal, 'contract_digest': key, 'updated_at': time.time()}, replace=True)
        release_claim(RUN / 'dispatch.claim', claim)


def status():
    return {'run': str(RUN), 'owner_alive': live(), 'readonly': True,
            'state': read_json(RUN / 'STATE.json') if (RUN / 'STATE.json').exists() else {'status': 'NOT_PREPARED'},
            'budget': read_json(RUN / 'BUDGET.json') if (RUN / 'BUDGET.json').exists() else {},
            'committed': len(list((RUN / 'episodes').glob('*/episode.json'))), 'planned': 4}


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=('prepare', 'qualify', 'qualify_worker', 'start', 'resume', 'worker', 'pause', 'status', 'monitor'))
    action = parser.parse_args().action
    if action in ('worker', 'qualify_worker'):
        from manipulation_lab.cubeplace_operation import worker_environment
        os.environ.update(worker_environment())
        log = (RUN / 'worker.log').open('a', encoding='utf-8', buffering=1)
        sys.stdout = sys.stderr = log
    if action == 'prepare': result = prepare()
    elif action == 'qualify': result = spawn('qualify_worker')
    elif action == 'qualify_worker': return worker(True)
    elif action == 'start': result = spawn('worker')
    elif action == 'resume': result = spawn('worker', True)
    elif action == 'worker': return worker()
    elif action == 'pause': write_json(RUN / 'STOP', {'scope': str(RUN), 'at': time.time()}, replace=True); result = {'pause_requested': True}
    elif action == 'status': result = status()
    else:
        while True:
            print('\033[2J\033[H支线01 S | 专家前缀交接 | Q/Esc关闭只读观察，不停止任务')
            print(json.dumps(status(), ensure_ascii=False, indent=2), flush=True)
            for _ in range(20):
                import msvcrt
                if msvcrt.kbhit():
                    key = msvcrt.getwch()
                    if key in ('\x00', '\xe0'): msvcrt.getwch()
                    elif key.lower() == 'q' or key == '\x1b': return
                time.sleep(.1)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
