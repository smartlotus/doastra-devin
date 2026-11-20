"""Six fixed same-DDPM attempts; original teacher, prospectively counted work."""
from pathlib import Path
from collections import deque
import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
ENTRY = time.monotonic()
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
PLAN = ROOT / 'plans/20261018_same_source_demo_availability'
RUN = ROOT / 'runs/same_source_demo_availability_20261018'
REPORT = ROOT / 'reports/same_source_demo_availability_20261018'
PACKAGE = 'SAME_DDPM_AVAILABILITY_20261018_V1'
CAMERAS = ('cam_top', 'cam_side')
COUNTERS = dict(attempts=6, resets=6, actions=6000, physics=300000,
                renders=12024, queries=1002, denoiser=100200, visual_queries=1002,
                image_units=4008, state_forwards=12, init_sessions=7,
                constructor_backbone_forwards=7, constructor_image_units=7)
ONE = dict(attempts=1, resets=1, actions=1000, physics=50000, renders=2004,
           queries=167, denoiser=16700, visual_queries=167, image_units=668,
           state_forwards=2)


class Incomplete(RuntimeError): pass
class Paused(RuntimeError): pass


def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def atomic(p, value):
    from research.skill_recovery.common import write_json as write
    write(Path(p), value)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode('utf8')).hexdigest()


def query_seed(weight_sha, reset_seed, step):
    text = f'{weight_sha}|{PACKAGE}|{int(reset_seed)}|{int(step)}'
    return int.from_bytes(hashlib.sha256(text.encode('ascii')).digest()[:8], 'little') % 2**31


def action_slice(raw):
    value = np.asarray(raw)
    if value.shape != (16, 2) or value.dtype != np.float32 or not np.isfinite(value).all():
        raise ValueError('Original finite float32 raw16 teacher actions required')
    return value[1:7].copy()


def legal_anchors(steps): return list(range(0, int(steps) - 5, 6))
def success(truth): return bool(truth['dxy'] <= .015 and truth['yaw_error_deg'] <= 5.)
def stop_requested(run=RUN): return (ROOT / 'STOP').exists() or (run / 'STOP').exists()


def close_resources(actions, primary):
    errors = []
    for close in actions:
        try: close()
        except BaseException as exc: errors.append(repr(exc))
    if errors and primary is None: primary = Incomplete('Cleanup failed: ' + '; '.join(errors))
    return primary, errors


def storage_bytes(roots):
    return sum(p.stat().st_size for root in roots if root.exists()
               for p in root.rglob('*') if p.is_file())


def admit_storage(c, roots, more, free=None):
    if more < 0: raise ValueError('Negative storage reservation')
    used = storage_bytes(roots)
    available = shutil.disk_usage(ROOT).free if free is None else free
    if used + more > c['persistent_bytes'] or available - more < c['free_floor_bytes']:
        raise Incomplete('Storage cap/free floor; preserve all prior data')


class Budget:
    """Whole-attempt reservations survive UNKNOWN; actual counters are separate."""
    def __init__(self, run, c, clock=time.monotonic):
        self.run, self.c, self.clock = Path(run), c, clock
        self.path = self.run / 'BUDGET.json'; self.last = clock()
        self.state = read(self.path)
        if self.state['contract_digest'] != c['contract_sha256']:
            raise Incomplete('Frozen contract drift')
        if self.state['pending'] or self.state['session_open']:
            raise Incomplete('Uncommitted attempt/session is UNKNOWN; no replay')

    def save(self): atomic(self.path, self.state)

    def tick(self, check_storage=True):
        now = self.clock(); self.state['spent_s']['collection'] += max(0., now - self.last)
        self.last = now; self.save()
        if sum(self.state['spent_s'].values()) >= self.c['total_activity_s']:
            raise Incomplete('Total activity cap')
        if check_storage: admit_storage(self.c, [self.run, PLAN, REPORT], 1024 * 1024)

    def check_clock(self):
        if sum(self.state['spent_s'].values()) + self.clock() - self.last >= self.c['total_activity_s']:
            raise Incomplete('Total activity cap before indivisible operation')

    def begin(self, seed):
        if str(seed) in self.state['units'] or self.state['pending']:
            raise Incomplete('Duplicate or uncommitted attempt')
        for k, n in ONE.items():
            if self.state['reserved'][k] + n > self.c['counter_caps'][k]:
                raise Incomplete('Reservation cap: ' + k)
        for k, n in ONE.items(): self.state['reserved'][k] += n
        self.state['units'][str(seed)] = dict(status='RESERVED_UNKNOWN',
            reserved=dict(ONE), actual={k: 0 for k in ONE})
        self.state['pending'] = str(seed); self.save()
        self.count('attempts'); self.tick()

    def count(self, key, n=1):
        self.check_clock()
        pending = self.state['pending']
        if pending is None: raise Incomplete('Unreserved work: ' + key)
        unit = self.state['units'][pending]
        if unit['actual'][key] + n > unit['reserved'][key]:
            raise Incomplete('Actual work exceeds reservation: ' + key)
        unit['actual'][key] += n; self.state['actual'][key] += n

    def initialize(self, key):
        if self.state['reserved'][key] + 1 > self.c['counter_caps'][key]:
            raise Incomplete('Initialization cap: ' + key)
        self.state['reserved'][key] += 1
        self.state['actual'][key] += 1
        self.save()

    def commit(self, row):
        unit = self.state['units'][str(row['reset_seed'])]
        if self.state['pending'] != str(row['reset_seed']): raise Incomplete('Wrong pending identity')
        unit.update(status='COMMITTED', row=row); self.state['pending'] = None
        self.state['completed_episodes'].append(str(row['reset_seed'])); self.tick()


class FrameStore:
    """Single-copy append-only uint8 RGB, indexed by genuine observation time."""
    def __init__(self, parent, seed, c, roots, shape=(224, 224, 3)):
        self.c, self.roots, self.shape = c, roots, tuple(shape)
        self.partial = Path(parent) / f'{seed}.partial'
        self.final = Path(parent) / str(seed)
        if self.final.exists() or self.partial.exists(): raise FileExistsError('Preserve attempt bytes')
        self.partial.mkdir(parents=True)
        self.files = {name: (self.partial / (name + '.u8')).open('xb', buffering=0) for name in CAMERAS}
        self.trace = (self.partial / 'STATE_ACTION_STREAM.jsonl').open('xb', buffering=0)
        self.frames = 0; self.hashes = []

    def append(self, obs):
        values = {name: np.asarray(obs[name]) for name in CAMERAS}
        if any(a.dtype != np.uint8 or a.shape != self.shape for a in values.values()):
            raise ValueError('RGB dtype/shape differs')
        admit_storage(self.c, self.roots, 2 * math.prod(self.shape) + 1024 * 1024)
        hashes = {}
        for name, a in values.items():
            raw = np.ascontiguousarray(a).tobytes(); self.files[name].write(raw)
            hashes[name] = hashlib.sha256(raw).hexdigest()
        self.hashes.append(hashes); self.frames += 1

    def record_state(self, step, state, joints, action=None):
        record = dict(step=step, time_s=step*.1,
            state={k: np.asarray(v).tolist() for k,v in state.items()},
            joints=[float(v) for v in joints], action_from_previous=None if action is None else np.asarray(action).tolist())
        raw=(json.dumps(record,allow_nan=False,separators=(',',':'))+'\n').encode('utf8')
        admit_storage(self.c,self.roots,len(raw)+4096); self.trace.write(raw)

    def flush(self):
        for f in [*self.files.values(),self.trace]: f.flush(); os.fsync(f.fileno())

    def close(self):
        for f in [*self.files.values(),self.trace]:
            if not f.closed: f.flush(); os.fsync(f.fileno()); f.close()

    def publish(self, row, arrays, queries):
        self.close()
        for name, value in arrays.items():
            value = np.asarray(value)
            if value.dtype.kind not in 'US' and not np.isfinite(value).all():
                raise ValueError('Nonfinite saved array: ' + name)
            admit_storage(self.c, self.roots, value.nbytes + 1024 * 1024)
            with (self.partial / (name + '.npy')).open('xb') as f:
                np.save(f, value, allow_pickle=False); f.flush(); os.fsync(f.fileno())
        metadata = dict(row=row, observation_frames=self.frames, rgb_shape=list(self.shape),
            rgb_dtype='uint8', frame_hashes=self.hashes, queries=queries,
            files={p.name: dict(bytes=p.stat().st_size, sha256=sha(p))
                   for p in self.partial.iterdir() if p.is_file()},
            actions_are_executed_only=True, terminal_pseudo_action_stored=False)
        admit_storage(self.c, self.roots, 2 * len(json.dumps(metadata).encode('utf8')) + 4096)
        atomic(self.partial / 'MANIFEST.json', metadata)
        from research.skill_recovery.common import atomic_replace as replace
        replace(self.partial, self.final)
        return metadata


class Meter:
    def __init__(self, backend, budget):
        self.backend, self.budget = backend, budget
        env = backend.env; mj = backend.mj
        if int(.1 / env.model.opt.timestep) != 50: raise ValueError('Original substep count changed')
        self.old = dict(render=env.renderer.render, step=env.step, reset=env.reset,
                        mjstep=mj.mj_step, forward=mj.mj_forward)
        def render(*args, **kwargs):
            budget.count('renders'); return self.old['render'](*args, **kwargs)
        def step(action):
            budget.count('actions'); return self.old['step'](action)
        def reset(*args, **kwargs):
            budget.count('resets'); return self.old['reset'](*args, **kwargs)
        def native(field, original, model, data, *args, **kwargs):
            if model is not env.model or data is not env.data: raise ValueError('Uncounted native instance')
            budget.count(field); return original(model, data, *args, **kwargs)
        env.renderer.render = render; env.step = step; env.reset = reset
        mj.mj_step = lambda model, data, *a, **kw: native('physics', self.old['mjstep'], model, data, *a, **kw)
        mj.mj_forward = lambda model, data, *a, **kw: native('state_forwards', self.old['forward'], model, data, *a, **kw)

    def close(self):
        env, mj = self.backend.env, self.backend.mj
        env.renderer.render = self.old['render']; env.step = self.old['step']; env.reset = self.old['reset']
        mj.mj_step = self.old['mjstep']; mj.mj_forward = self.old['forward']


def arrays_for(states, observations, actions):
    result = {key: np.asarray([s[key] for s in states]) for key in states[0]}
    result['joint_state'] = np.asarray(observations, dtype=np.float32)
    result['action_xy'] = np.asarray(actions, dtype=np.float32).reshape(-1, 2)
    result['t'] = np.arange(len(states), dtype=np.float64) * .1
    return result


def collect_one(server, budget, item, seen):
    from research.skill_recovery import common
    from research.fte_followup.recovery_validation import physical_initial_state
    seed = item['reset_seed']; budget.begin(seed)
    backend = server.backend; obs = backend.reset(common.condition_for_cell('home'), seed)
    identity, fields = physical_initial_state(backend)
    if identity in seen: raise Incomplete('Duplicate indexed or collected physical initial state')
    store = FrameStore(RUN / 'attempts', seed, budget.c, [RUN, PLAN, REPORT])
    try:
        state = backend.truth(obs); initial = success(state)
        states = [dict(state, qpos=backend.env.data.qpos.copy())]
        joints = [[obs[n] for n in common.STATE_NAMES]]; actions, queries = [], []
        history = deque([obs, obs], maxlen=2); store.append(obs)
        store.record_state(0,states[0],joints[0])
        until = 0 if initial else 1000
        while len(actions) < until:
            budget.tick(); t = len(actions); before = dict(budget.state['actual'])
            budget.count('queries'); budget.count('visual_queries')
            sample_seed = query_seed(budget.c['teacher']['weights_sha256'], seed, t)
            raw = server.chunk(list(history), sample_seed); chunk = action_slice(raw)
            observed = budget.state['actual']
            if observed['denoiser'] - before['denoiser'] != 100 or observed['image_units'] - before['image_units'] != 4:
                raise Incomplete('Actual teacher denoising/image workload differs from fixed path')
            query = dict(step=t, query_seed=sample_seed, observation_indices=[max(0, t-1), t],
                observation_hashes=[store.hashes[max(0, t-1)], store.hashes[t]],
                raw_actions16=raw.tolist(), executed_slice_1_7=chunk.tolist(),
                denoiser_evaluations=100, camera_frame_units=4, executed_lanes=0)
            queries.append(query)
            atomic(store.partial / 'QUERY_PROGRESS.json', dict(queries=queries))
            for action in chunk[:1000-t]:
                budget.tick(check_storage=False)
                obs, _, _, truncated, _ = backend.env.step(action)
                actions.append(action.copy()); query['executed_lanes'] += 1
                state = backend.truth(obs); states.append(dict(state, qpos=backend.env.data.qpos.copy()))
                joints.append([obs[n] for n in common.STATE_NAMES]); history.append(obs); store.append(obs)
                store.record_state(len(actions),states[-1],joints[-1],action)
                if success(state) or truncated: break
            store.flush(); budget.tick()
            if success(state) or len(actions) >= 1000: break
        done = success(state) and not initial; n = len(actions)
        actual = budget.state['units'][str(seed)]['actual']
        expected = dict(attempts=1, resets=1, actions=n, physics=n*50, renders=2*n+4,
                        queries=math.ceil(n/6), denoiser=100*math.ceil(n/6),
                        visual_queries=math.ceil(n/6), image_units=4*math.ceil(n/6), state_forwards=2)
        if actual != expected: raise Incomplete(f'Native/teacher count mismatch: {actual} != {expected}')
        row = dict(reset_seed=seed, condition='home', split='train', source='teacher_executed_trajectory',
            success=done, initial_success=initial, valid=not initial, actions=n,
            usable_demo=done and bool(legal_anchors(n)), legal_H6_anchors=legal_anchors(n),
            timeout=not done and not initial, termination='initial_success' if initial else 'first_joint_success' if done else '1000_action_timeout',
            final_dxy=float(state['dxy']), final_yaw_error_deg=float(state['yaw_error_deg']),
            initial_state_sha256=identity, actual=dict(actual), query_count=len(queries))
        store.publish(row, arrays_for(states, joints, actions), queries)
        atomic(store.final / 'INITIAL_STATE.json', {k: np.asarray(v).tolist() for k,v in fields.items()})
        budget.commit(row); seen.add(identity)
        print(json.dumps(dict(seed=seed, success=done, actions=n, usable=row['usable_demo']), ensure_ascii=True), flush=True)
        return row
    finally:
        primary = sys.exc_info()[1]
        try: store.close()
        except BaseException as exc:
            if primary is None: raise
            if hasattr(primary, 'add_note'): primary.add_note('Secondary frame-close error: ' + repr(exc))
            else: print('Secondary frame-close error: ' + repr(exc), file=sys.stderr, flush=True)


def prepare():
    start = time.monotonic()
    if (PLAN / 'CONTRACT.json').exists() or (RUN / 'BUDGET.json').exists():
        raise FileExistsError('Preserve frozen or started collection')
    draft = read(PLAN / 'CONTRACT_DRAFT.json'); ticket = read(REPORT / 'CPU_ACCEPTANCE.json')
    if ticket['status'] != 'PASS' or ticket['source_sha256'] != sha(__file__): raise ValueError('Actual CPU qualification missing/stale')
    from spatial.core import source_files
    from research.skill_recovery import common
    import lerobot.policies.diffusion.modeling_diffusion as diffusion
    assets = source_files(); protocol = read(ROOT / draft['teacher']['protocol'])
    paths = {Path(__file__), ROOT / 'scripts/run.ps1', PLAN / 'CONTRACT_DRAFT.json',
             PLAN / 'INDEXED_ID_EXCLUSION.json', REPORT / 'CPU_ACCEPTANCE.json', Path(diffusion.__file__),
             REPORT / 'qualify_cpu.py', REPORT / 'audit_result.py', REPORT / 'IMPLEMENTATION_ACCEPTANCE.md',
             ROOT / 'operations/same_source_demo/control.py', ROOT / 'research/deployment_efficiency/g05_teacher_cache.py',
             ROOT / 'research/deployment_efficiency/g05_contract.py', ROOT / draft['teacher']['protocol']}
    paths.update(ROOT / n for n in common.runtime_source_identity())
    paths.update(ROOT / n for n in draft['sources_sha256'])
    paths.update(assets['env_source'].glob('*.py')); paths.update(assets['xml'].parent.rglob('*.xml'))
    paths.update(assets['dataset'].joinpath('meta').glob('*.json'))
    library=Path(diffusion.__file__).parents[2]
    paths.update((library/'processor').glob('*.py'))
    paths.update((library/'policies/diffusion').glob('*.py'))
    for name in ('policies/utils.py','policies/factory.py','policies/pretrained.py','datasets/lerobot_dataset.py','utils/constants.py'):
        paths.add(library/name)
    paths.update(ROOT/'src/spatial'/name for name in ('backend.py','core.py','runtime.py'))
    for name, pin in protocol['teacher']['files'].items():
        p = Path(protocol['teacher']['weights_path']) / name
        if sha(p) != pin['sha256']: raise ValueError('Teacher checkpoint drift: ' + name)
        paths.add(p)
    exclusion = read(PLAN / 'INDEXED_ID_EXCLUSION.json'); known = set()
    def hashes(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in ('initial_state_sha256', 'initial_physical_sha256') and isinstance(v, str): known.add(v)
                hashes(v)
        elif isinstance(x, list):
            for v in x: hashes(v)
    for relative, oldsha in exclusion['source_sha256'].items():
        p = ROOT / relative
        if sha(p) != oldsha: raise ValueError('Indexed exclusion drift: ' + relative)
        hashes(read(p)); paths.add(p)
    bindings = ROOT / 'reports/l1_coordination_20261016/FEASIBILITY_BINDINGS.json'
    known.update(read(bindings)['root_inventory']['known_initial_hashes']); paths.add(bindings)
    c = dict(schema='same-DDPM-six-complete-attempts-v1', authority='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016',
        attempts=draft['attempts'], teacher=dict(draft['teacher'],current_full_weight_rehash_and_reload='PASS_REHASH_BEFORE_FREEZE; actual reload occurs in admitted worker'), counter_caps=COUNTERS, per_attempt_caps=ONE,
        total_activity_s=3600, persistent_bytes=2*1024**3, free_floor_bytes=1024**3,
        known_initial_hashes=sorted(known), availability_minimum=4, original_success_unchanged=True,
        scope=draft['scientific_scope'], stop='Episode boundary; no new mid-episode recovery claim; pending UNKNOWN never replayed',
        rng_encoding='ASCII pipe-separated weightSHA|PACKAGE|decimal_reset|decimal_step; SHA256 rawdigest first8bytes littleendian modulo2**31',
        source_manifest={str(p.resolve()): sha(p) for p in sorted(paths)}, created_utc=common.now_utc())
    c['contract_sha256'] = digest(c); atomic(PLAN / 'CONTRACT.json', c)
    RUN.mkdir(exist_ok=True)
    prep = ticket.get('cumulative_activity_s',ticket['activity_s']) + ticket.get('prior_failed_qualification_tool_wall_s',0.) + time.monotonic() - start
    atomic(RUN / 'BUDGET.json', dict(contract_digest=c['contract_sha256'], status='PREPARED',
        spent_s=dict(preparation=prep, collection=0.), reserved={k:0 for k in COUNTERS},
        actual={k:0 for k in COUNTERS}, units={}, pending=None, session_open=None,
        completed_episodes=[], design_time_excluded=True))
    print(json.dumps(dict(status='PREPARED', contract=c['contract_sha256'], preparation_s=prep)))


def run(resume=False):
    import torch
    from research.skill_recovery import common
    from research.deployment_efficiency.g05_teacher_cache import TeacherChunkServer
    c = read(PLAN / 'CONTRACT.json'); state = read(RUN / 'BUDGET.json')
    if (RUN / 'RESULT.json').exists() or (RUN / 'INCOMPLETE.json').exists(): raise Incomplete('Closed collection')
    if common.owner_alive(RUN): raise Incomplete('Live owner')
    expected = 'PAUSED' if resume else 'PREPARED'
    if state['status'] != expected or state['pending'] or state['session_open']: raise Incomplete('Clean explicit launch/resume required')
    if resume and (RUN / 'STOP').exists():
        history = RUN / 'control_history'; history.mkdir(exist_ok=True)
        os.replace(RUN / 'STOP', history / f'{time.time_ns()}_STOP.json')
    for p, identity in c['source_manifest'].items():
        if sha(p) != identity: raise Incomplete('Frozen source/asset drift: ' + p)
    admit_storage(c, [RUN, PLAN, REPORT], c['persistent_bytes'] - storage_bytes([RUN, PLAN, REPORT]))
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = True; torch.backends.cuda.matmul.allow_tf32 = False
    budget = Budget(RUN, c); server = meter = None; handles = []; first = None; guard = None
    result = None; old_shape = None; shape_module = None
    with common.worker_session(RUN, stage='six-same-DDPM-complete-demonstrations', device='cuda'):
        now = time.monotonic(); budget.state['spent_s']['collection'] += now - ENTRY; budget.last = now
        budget.state['session_open'] = common.now_utc(); budget.state['status'] = 'RUNNING'; budget.save()
        try:
            budget.initialize('init_sessions'); probe = [False]
            prior_probes = budget.state['actual']['constructor_backbone_forwards']
            import lerobot.policies.diffusion.modeling_diffusion as shape_module
            old_shape = shape_module.get_output_shape
            def counted_shape(module, shape):
                if tuple(shape) != (1,3,224,224): raise Incomplete('Unexpected constructor dummy shape')
                budget.initialize('constructor_backbone_forwards'); budget.initialize('constructor_image_units')
                probe[0] = True
                try: return old_shape(module, shape)
                finally: probe[0] = False
            shape_module.get_output_shape = counted_shape
            def no_constructor_forward(*args):
                if not probe[0]: raise Incomplete('Unreserved constructor/warmup model forward')
            guard = torch.nn.modules.module.register_module_forward_pre_hook(no_constructor_forward)
            server = TeacherChunkServer(read(ROOT / c['teacher']['protocol']), device='cuda'); server.load()
            guard.remove(); guard = None
            shape_module.get_output_shape = old_shape; old_shape = None
            if budget.state['actual']['constructor_backbone_forwards'] != prior_probes + 1:
                raise Incomplete('Expected one original constructor shape-probe forward')
            if (server.policy.config.n_obs_steps, server.policy.config.horizon, server.policy.config.n_action_steps,
                server.policy.diffusion.num_inference_steps) != (2,16,6,100): raise Incomplete('Teacher configuration differs')
            if server.policy.config.use_separate_rgb_encoder_per_camera: raise Incomplete('Original shared RGB encoder required')
            meter = Meter(server.backend, budget)
            def denoiser_hook(module, args): budget.count('denoiser')
            def visual_hook(module, args):
                images = args[0]
                if tuple(images.shape) != (4,3,224,224): raise Incomplete('Original four-camera-frame batch differs')
                budget.count('image_units', 4)
            handles = [server.policy.diffusion.unet.register_forward_pre_hook(denoiser_hook),
                       server.policy.diffusion.rgb_encoder.register_forward_pre_hook(visual_hook)]
            seen = set(c['known_initial_hashes'])
            seen.update(u['row']['initial_state_sha256'] for u in budget.state['units'].values())
            budget.tick()
            for item in c['attempts']:
                if str(item['reset_seed']) in budget.state['completed_episodes']: continue
                if stop_requested(): raise Paused('Episode-boundary STOP; no unfinished attempt')
                collect_one(server, budget, item, seen)
            rows = [budget.state['units'][str(i['reset_seed'])]['row'] for i in c['attempts']]
            result = dict(status='COMPLETE', contract_digest=c['contract_sha256'], rows=rows,
                usable_demonstrations=sum(r['usable_demo'] for r in rows),
                availability_pass=sum(r['usable_demo'] for r in rows)>=4,
                teacher_queries=budget.state['actual']['queries'], training_updates=0,
                student_learning_established=False, independent_confirmation=False, novelty_established=False)
            budget.tick(); budget.state['status'] = 'COLLECTION_COMPLETE_CLEANUP_PENDING'
        except Paused as exc:
            first = exc; budget.state['status'] = 'PAUSED'; atomic(RUN / 'PAUSE_REQUEST.json', dict(reason=str(exc)))
        except BaseException as exc:
            first = exc; budget.state['status'] = 'INCOMPLETE'
            atomic(RUN / 'INCOMPLETE.json', dict(status='INCOMPLETE', error=repr(exc),
                pending_unknown_preserved=budget.state['pending'], no_automatic_retry=True))
        finally:
            closers = ([guard.remove] if guard is not None else [])
            if old_shape is not None: closers.append(lambda: setattr(shape_module, 'get_output_shape', old_shape))
            closers += [h.remove for h in handles]
            closers += ([meter.close] if meter is not None else []) + ([server.close] if server is not None else [])
            first, cleanup = close_resources(closers, first)
            if cleanup: budget.state['status'] = 'INCOMPLETE'
            try: budget.tick(check_storage=False)
            except BaseException as exc:
                if first is None: first=exc; budget.state['status']='INCOMPLETE'
                else: cleanup.append(repr(exc))
            budget.state['session_open'] = None; budget.state['cleanup_errors'] = cleanup; budget.save()
            if cleanup or first is not None: atomic(RUN / 'EXCEPTIONS.json', dict(primary=repr(first), cleanup=cleanup))
        if first is None and result is not None:
            try:
                import importlib.util
                spec=importlib.util.spec_from_file_location('same_source_saved_audit',REPORT/'audit_result.py')
                audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
                checked=audit.verify(RUN,c,budget.state)
                budget.tick(); atomic(REPORT/'FINAL_SAVED_AUDIT.json',checked)
                budget.state['status'] = 'COMPLETE'; budget.save(); atomic(RUN / 'RESULT.json', result)
            except BaseException as exc:
                first=exc;budget.state['status']='INCOMPLETE';budget.save()
        if first is not None and not isinstance(first, Paused) and not (RUN / 'INCOMPLETE.json').exists():
            atomic(RUN / 'INCOMPLETE.json', dict(status='INCOMPLETE', error=repr(first),
                pending_unknown_preserved=budget.state['pending'], no_automatic_retry=True))
        if first is not None and not isinstance(first, Paused): raise first


def status():
    state = read(RUN / 'BUDGET.json') if (RUN / 'BUDGET.json').exists() else dict(status='NOT_PREPARED')
    print(json.dumps(dict(run=str(RUN),state=state.get('status'),
        completed=len(state.get('completed_episodes',[])),total=6,pending=state.get('pending'),
        spent_s=state.get('spent_s'),actual=state.get('actual'),
        pause_requested=stop_requested()),indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('command', choices=['prepare','run','resume','pause','status'])
    args = parser.parse_args()
    if args.command == 'prepare': prepare()
    elif args.command in ('run','resume'): run(resume=args.command=='resume')
    elif args.command == 'pause': atomic(RUN / 'STOP', dict(source='explicit same-source operator', requested_unix=time.time()))
    else: status()
