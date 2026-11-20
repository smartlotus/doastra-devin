"""Shared utilities for the skill-recovery cycle.

Everything here is deliberately small: bundle access, the signed yaw error the
old diagnostics lacked, a window pool that includes the legal first-frame
repeat window, train-only statistics for the new student, and the paired
development reset window. No authorization/budget framework lives here - GPU
entry points reuse the existing ``execution`` module.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys_root = ROOT  # alias kept short for imports below

BUNDLE_PATH = ROOT / 'runs/g05_data_bundle/bundle.json'
DATASET_PATH = ROOT / 'runs/campaign_20260906_133552_3b44e6f2/expert_collection/dataset.json'

#: Dev reset base for the paired development loop. Chosen disjoint from every
#: registered window already consumed on this machine: the training seeds
#: (42000+), the G04 latency window (20261102+), the G05R forensic replay
#: window and the fresh development evaluation base 20261201 (which stays the
#: final-evaluation window and must never enter training or selection).
DEV_RESET_BASE = 20261301

#: The registered G05 evaluation window; recorded so callers can assert they
#: are not touching it. It is never a default anywhere in this package.
FINAL_EVAL_RESET_BASE = 20261201

STATE_NAMES = ('Rotation', 'Pitch', 'Elbow', 'Wrist_Pitch', 'Wrist_Roll')
CACHES = ('cam_top', 'cam_side', 'joint_state', 'action_xy')

SUCCESS_DXY_M = 0.015
SUCCESS_YAW_DEG = 5.0


def write_json(path, payload, *, indent=2):
    """Atomic JSON write; floats must be finite (allow_nan=False)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8') as handle:
        handle.write(json.dumps(payload, indent=indent, ensure_ascii=False,
                                allow_nan=False) + '\n')
        handle.flush()
        os.fsync(handle.fileno())
    atomic_replace(tmp, path)


def atomic_replace(source, target):
    """Windows readers/virus scanners can briefly deny rename/delete access."""
    for attempt in range(8):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if os.name != 'nt' or attempt == 7:
                raise
            time.sleep(min(.05 * 2**attempt, .5))


def atomic_npz(path, **arrays):
    """Use a file handle: numpy otherwise appends .npz to the temporary name."""
    import numpy as np
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('wb') as handle:
        np.savez_compressed(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    with np.load(tmp, allow_pickle=False) as check:
        for key in check.files:
            check[key]
    atomic_replace(tmp, path)


def episode_unit(run, stage, key, *, row=None, arrays=None):
    """Commit arrays first, then a checksum receipt; skip only valid units."""
    folder = Path(run) / 'units' / stage
    stem = hashlib.sha256(str(key).encode('utf-8')).hexdigest()
    receipt = folder / f'{stem}.json'
    data = folder / f'{stem}.npz'
    if row is None:
        if not receipt.is_file():
            return None
        saved = read_json(receipt)
        if saved['key'] != str(key) or sha256_file(data) != saved['arrays_sha256']:
            raise ValueError(f'episode unit drift: {receipt}')
        import numpy as np
        with np.load(data, allow_pickle=False) as material:
            return saved['row'], {name: material[name] for name in material.files}
    atomic_npz(data, **(arrays or {}))
    write_json(receipt, {'key': str(key), 'row': row,
                         'arrays_sha256': sha256_file(data)})
    return row, arrays or {}


def owner_alive(run):
    """Match PID and process creation time; heartbeat age is advisory only."""
    import psutil
    path = Path(run) / 'owner.json'
    if not path.is_file():
        return False
    owner = read_json(path)
    try:
        process = psutil.Process(int(owner['pid']))
        return abs(process.create_time() - float(owner['created'])) < .01
    except psutil.NoSuchProcess:
        return False


def runtime_source_identity():
    sources = sorted((ROOT / 'research/skill_recovery').glob('*.py'))
    sources += sorted((ROOT / 'research/fte_followup').glob('*.py'))
    sources += [ROOT / 'scripts' / name for name in
                ('run.ps1', 'fte_detach.ps1', 'fte_detached_worker.ps1')]
    return {str(p.relative_to(ROOT)): sha256_file(p) for p in sources}


def verify_runtime_source(run, identity):
    """Preserve the original identity; repairs form an append-only chain."""
    run = Path(run)
    original = read_json(run / 'RUNTIME_SOURCE_IDENTITY.json')
    accepted = original
    for path in sorted((run / 'runtime_revisions').glob('*.json')):
        revision = read_json(path)
        if revision['old_sources'] != accepted or not revision['user_authorization']:
            raise SystemExit('invalid runtime revision chain')
        if sha256_file(Path(revision['verification_file'])) != revision['verification_sha256']:
            raise SystemExit('runtime revision verification drift')
        accepted = revision['new_sources']
    if identity != accepted:
        raise SystemExit('runtime source drift: resume requires a verified append-only repair')


def append_runtime_repair(run, *, reason, user_authorization, verification_file):
    """Called only after a user-authorized repair and successful verification."""
    run = Path(run)
    if owner_alive(run):
        raise SystemExit('refusing runtime repair while owner is alive')
    original = read_json(run / 'RUNTIME_SOURCE_IDENTITY.json')
    revisions = sorted((run / 'runtime_revisions').glob('*.json'))
    prior = read_json(revisions[-1])['new_sources'] if revisions else original
    current = runtime_source_identity()
    if prior == current:
        return None
    verification_file = Path(verification_file).resolve()
    revision = {'schema': 'fte-runtime-repair-v1', 'original_sources': original,
                'old_sources': prior, 'new_sources': current,
                'changed_paths': [key for key in sorted(set(prior) | set(current))
                                  if prior.get(key) != current.get(key)],
                'reason': reason, 'user_authorization': user_authorization,
                'verification_file': str(verification_file),
                'verification_sha256': sha256_file(verification_file),
                'created_utc': now_utc(), 'budget_changed': False,
                'scientific_inputs_changed': False}
    target = run / 'runtime_revisions' / f'{len(revisions)+1:03d}.json'
    if target.exists():
        raise FileExistsError(target)
    write_json(target, revision)
    return target


def detach_entry(module, args, default_run):
    """Dispatch via the project runtime and leave the launcher session."""
    if '--detach' not in args:
        return False
    import subprocess
    args = [arg for arg in args if arg != '--detach']
    run = Path(args[args.index('--run') + 1]) if '--run' in args else Path(default_run)
    if '--chain-run' in args:
        run = Path(args[args.index('--chain-run') + 1])
    run = run.resolve()
    run.relative_to(ROOT.resolve())
    if owner_alive(run):
        raise SystemExit(f'REFUSED: live owner at {run / "owner.json"}')
    log_dir = run / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f'dispatch-{time.time_ns()}.log'
    command = ['powershell.exe', '-NoProfile', '-ExecutionPolicy', 'Bypass',
               '-File', str(ROOT / 'scripts/run.ps1'), 'fte-module', module] + args
    request = run / f'DISPATCH_REQUEST_{time.time_ns()}.json'
    write_json(request, {'module': module, 'args': args, 'log': str(log)})
    dispatched = subprocess.run(['powershell.exe', '-NoProfile', '-ExecutionPolicy',
                    'Bypass', '-File', str(ROOT / 'scripts/fte_detach.ps1'),
                    '-Request', str(request)], cwd=ROOT, capture_output=True,
                    text=True, check=True)
    pid = int(dispatched.stdout.strip().splitlines()[-1])
    write_json(run / 'DISPATCH.json', {'pid': pid,
               'created_utc': now_utc(), 'command': command, 'log': str(log)})
    print(f'Worker dispatched: PID {pid}; log {log}', flush=True)
    return True


@contextmanager
def worker_session(run, *, stage, device='cpu'):
    """One run writer; GPU workers also share the existing project lock."""
    import psutil
    from contextlib import ExitStack
    run = Path(run).resolve()
    run.relative_to(ROOT.resolve())  # project is the only writable target
    run.mkdir(parents=True, exist_ok=True)
    path = run / 'owner.json'
    token = {'pid': os.getpid(), 'created': psutil.Process().create_time(),
             'run': str(run), 'stage': stage}
    try:
        with path.open('x', encoding='utf-8') as handle:
            json.dump(token, handle)
    except FileExistsError:
        if owner_alive(run):
            raise SystemExit(f'REFUSED: live owner at {path}')
        # Retain dead-owner evidence, never remove a live lock on timeout.
        history = run / 'owner_history'
        history.mkdir(exist_ok=True)
        os.replace(path, history / f'{time.time_ns()}.json')
        with path.open('x', encoding='utf-8') as handle:
            json.dump(token, handle)
    failure = None
    try:
        if (run / 'STOP').exists() or (ROOT / 'STOP').exists():
            raise SystemExit('STOP present: use the explicit resume entry')
        identity = runtime_source_identity()
        identity_path = run / 'RUNTIME_SOURCE_IDENTITY.json'
        if identity_path.is_file():
            verify_runtime_source(run, identity)
        else:
            write_json(identity_path, identity)
        with ExitStack() as stack:
            if device.startswith('cuda'):
                from spatial.runtime import ProjectLock
                stack.enter_context(ProjectLock(run))
                from research.deployment_efficiency.g05_train import admit_or_wait
                admission = admit_or_wait(0)
                telemetry = admission.get('telemetry') or {}
                if telemetry.get('free_memory_bytes') is None or telemetry.get('utilization_pct_int') is None:
                    raise SystemExit('GPU telemetry unavailable: capacity cannot be verified')
                write_json(run / 'GPU_ADMISSION.json', admission)
            write_json(run / 'heartbeat.json', dict(token, status='RUNNING',
                                                      updated_utc=now_utc()))
            yield
    except BaseException as exc:
        failure = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        status = ('FAILED' if failure else
                  'BUDGET_EXHAUSTED' if (run / 'BUDGET_EXHAUSTED.json').exists() else
                  'PAUSED' if (run / 'STOP').exists() or
                              (run / 'PAUSE_REQUEST.json').exists() else 'COMPLETE')
        previous = read_json(run / 'heartbeat.json') if (run / 'heartbeat.json').is_file() else {}
        write_json(run / 'heartbeat.json', dict(previous, status=status,
                                                last_error=failure, updated_utc=now_utc()))
        if path.is_file() and read_json(path) == token:
            path.unlink()


class StageBudget:
    """Separate stage allowances with an aggregate ledger for the shared run."""
    def __init__(self, run, stage, cap_hours, config_digest, user_note, action):
        from research.deployment_efficiency import execution
        class AtomicBudget(execution.Budget):
            def save(self):
                write_json(self.path, self.state)
        self.run = Path(run)
        self.stage = stage
        stage_dir = self.run / 'stage_budgets' / stage
        auth_path = stage_dir / 'authorization.json'
        if auth_path.is_file():
            auth = read_json(auth_path)
            if float(auth['cap_hours']) != float(cap_hours):
                raise PermissionError('stage budget is frozen; resume cannot change its cap')
        else:
            auth = {'schema': 'deployment-efficiency-authorization-v1',
                    'execution_enabled': True, 'authorized_by_user': user_note,
                    'authorized_actions': [action], 'protocol_digest': config_digest,
                    'cap_hours': float(cap_hours), 'granted_utc': now_utc()}
            write_json(auth_path, auth)
        cap_s = execution.check_authorization(auth, action=action,
                                              protocol_digest=config_digest,
                                              run_root=self.run)
        self.inner = AtomicBudget(stage_dir, cap_s)
        self.aggregate = AtomicBudget(self.run, 12 * 3600)
        self._reconcile()
        self.clock = self.inner.clock
        self.cap_seconds = cap_s
        self.state = self.aggregate.state
        # Observation index: immutable individual authorizations stay above.
        stages = sorted((self.run / 'stage_budgets').glob('*/authorization.json'))
        write_json(self.run / 'authorization.json', dict(auth, stage=stage,
                   cap_hours=sum(float(read_json(p)['cap_hours']) for p in stages)))

    def remaining(self):
        return min(self.inner.remaining(), self.aggregate.remaining())

    def exhausted(self):
        return self.remaining() <= 0

    def charge(self, label, seconds):
        self.inner.charge(label, seconds)
        self._reconcile()

    def _reconcile(self):
        # The stage ledger commits first. A crash before the observation
        # ledger write is repaired from these authoritative stage ledgers.
        ledgers = sorted((self.run / 'stage_budgets').glob('*/budget_ledger.json'))
        entries = [dict(item, stage=path.parent.name)
                   for path in ledgers for item in read_json(path)['entries']]
        self.aggregate.state = {'spent_seconds': sum(float(read_json(path)['spent_seconds'])
                                                     for path in ledgers), 'entries': entries}
        self.aggregate.save()
        self.state = self.aggregate.state


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha256_file(path):
    hasher = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def now_utc():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


# ------------------------------------------------------------------ yaw math

def wrap_angle(rad):
    """Wrap to (-pi, pi]."""
    return math.atan2(math.sin(rad), math.cos(rad))


def signed_yaw_degrees(block_yaw_rad, target_yaw_rad):
    """The *signed* angle difference ``wrap(block - target)`` in degrees.

    ``src/spatial/core.py::yaw_error`` returns the absolute value, which is why
    the old coverage audit's "sign balance" was 1.0 by construction and said
    nothing about rotation patterns. Every rotation-mode statement in this
    package must come through here instead.
    """
    return math.degrees(math.atan2(math.sin(block_yaw_rad - target_yaw_rad),
                                   math.cos(block_yaw_rad - target_yaw_rad)))


def yaw_error_degrees(block_yaw_rad, target_yaw_rad):
    """The unsigned angle error (the success predicate's quantity)."""
    return abs(signed_yaw_degrees(block_yaw_rad, target_yaw_rad))


# ------------------------------------------------------------------- bundle

#: The 2026-10-07 plan (§6.1) replaces the single-schema guard with an explicit
#: dispatch: the teacher-rollout collector writes ``rbc-extended-data-bundle-v1``
#: and training must be able to consume it, while the frozen G05 bundle keeps
#: loading unchanged. Field validation lives here so a bundle that training
#: cannot actually consume fails at load time, not mid-run.
BUNDLE_SCHEMAS = ('g05-data-bundle-v1', 'rbc-extended-data-bundle-v1')
BUNDLE_REQUIRED_CATALOG_FIELDS = ('id', 'cell', 'split', 'seed', 'frames',
                                  'cache', 'cache_hash')


def load_bundle(bundle_path=BUNDLE_PATH):
    bundle = read_json(bundle_path)
    schema = bundle.get('schema')
    if schema not in BUNDLE_SCHEMAS:
        raise ValueError(f'unexpected bundle schema {schema!r}; expected one of '
                         f'{list(BUNDLE_SCHEMAS)}')
    for field in ('catalog', 'train_ids', 'validation_ids'):
        if field not in bundle:
            raise ValueError(f'bundle {Path(bundle_path).name} lacks {field!r}')
    for episode_id, row in bundle['catalog'].items():
        missing = [field for field in BUNDLE_REQUIRED_CATALOG_FIELDS
                   if field not in row]
        if missing:
            raise ValueError(f'catalog entry {episode_id[:12]}… lacks {missing}')
    if schema == 'rbc-extended-data-bundle-v1':
        if 'extension' not in bundle:
            raise ValueError('extended bundle lacks its extension block')
        # Every entry must carry the TRUE executed-action count. The collector
        # appends one terminal frame whose last action row is a copy of the
        # final executed action (plan §6.2); ``action_frames`` is the true T
        # that keeps that pseudo label out of every training window.
        for episode_id, row in bundle['catalog'].items():
            if 'action_frames' not in row:
                raise ValueError(
                    f'extended bundle entry {episode_id[:12]}… lacks '
                    'action_frames; the true executed-action count is required '
                    'to exclude the terminal pseudo label')
            if int(row['action_frames']) > int(row['frames']):
                raise ValueError(
                    f'extended bundle entry {episode_id[:12]}… declares more '
                    'action frames than observation frames')
    return bundle


def episode_rows(dataset_path=DATASET_PATH):
    """Episode rows keyed by id: the only source for cell/seed/condition."""
    dataset = read_json(dataset_path)
    return {row['id']: row for row in dataset['episodes']}


def condition_rows():
    """The five registered spatial conditions, same definitions as G05."""
    rows = [{'id': 'home', 'kind': 'home', 'delta': [0.0, 0.0]}]
    for kind in ('target', 'object', 'joint'):
        for axis in (0, 1):
            for millimetres in (-40, -20, -10, 10, 20, 40):
                delta = [0.0, 0.0]
                delta[axis] = millimetres / 1000
                rows.append({'id': f"{kind}_{'xy'[axis]}_"
                                   f"{'m' if millimetres < 0 else 'p'}"
                                   f"{abs(millimetres):03d}",
                             'kind': kind, 'delta': delta})
    rows.append({'id': 'target_x_m0517', 'kind': 'target', 'delta': [-0.0517, 0.0]})
    return rows


def condition_for_cell(cell):
    matches = [row for row in condition_rows() if row['id'] == cell]
    if len(matches) != 1:
        raise ValueError(f'cell {cell!r} is not a registered condition id')
    return matches[0]


# ------------------------------------------------- unified error metrics

#: Quantile points reported for the per-lane/per-coordinate error
#: distributions next to the masked means (2026-10-07 plan §5.A).
ERROR_QUANTILE_POINTS = (0.5, 0.95)


def action_error_metrics(prediction_phys, expert_phys, mask=None, *,
                         executed=None):
    """Unified physical action-error metrics over masked lanes.

    Inputs are physical actions in metres: ``prediction_phys``/``expert_phys``
    shaped ``(N, lanes, 2)``, ``mask`` shaped ``(N, lanes)`` (default: every
    lane of the first ``executed`` lanes is valid). All outputs are millimetres
    except the counts. Three masked aggregates, exactly the plan's formulas:

    * ``mae_coord_mm`` - mean |e| over lanes AND coordinates
      (``sum m*|e| / (2*sum m)``);
    * ``l1_action_mm`` - mean over lanes of the per-lane SUM of |e|
      (``sum m*sum_j|e| / sum m``); the legacy per-lane
      ``executed_lane_mean_abs_error_mm`` field is this quantity lane-wise;
    * ``l2_action_mm`` - mean over lanes of the per-lane Euclidean norm.

    MAE_coord and L1_action are different metrics even though both read mm:
    per-lane errors ``[[1,3],[2,6]]`` mm give MAE_coord 3 mm but L1_action
    6 mm. Distributions (p50/p95) are reported for the per-lane L2 errors and
    the masked per-coordinate absolute errors.
    """
    import numpy as np
    prediction = np.asarray(prediction_phys, dtype=np.float64)
    expert = np.asarray(expert_phys, dtype=np.float64)
    if prediction.shape != expert.shape or prediction.ndim != 3 \
            or prediction.shape[-1] != 2:
        raise ValueError('prediction/expert must be (N, lanes, 2) with equal shapes')
    if executed is not None:
        if executed > prediction.shape[1]:
            raise ValueError('executed exceeds the available lanes')
        prediction = prediction[:, :executed]
        expert = expert[:, :executed]
    if mask is None:
        mask = np.ones(prediction.shape[:2], dtype=np.float64)
    else:
        mask = np.asarray(mask, dtype=np.float64)
        if mask.shape != prediction.shape[:2]:
            raise ValueError('mask must be (N, lanes)')
    weight_sum = float(mask.sum())
    if weight_sum <= 0.0:
        raise ValueError('mask covers no lane')
    error = np.abs(prediction - expert)                      # (N, lanes, 2)
    per_coord = error * mask[..., None]
    mae_coord = float(per_coord.sum() / (2.0 * weight_sum))
    lane_l1 = (error.sum(axis=-1) * mask)                    # (N, lanes)
    l1_action = float(lane_l1.sum() / weight_sum)
    lane_l2 = (np.sqrt((error ** 2).sum(axis=-1)) * mask)    # (N, lanes)
    l2_action = float(lane_l2.sum() / weight_sum)
    masked_coord_abs = per_coord[mask > 0]
    masked_lane_l2 = lane_l2[mask > 0]
    per_lane_l1, per_lane_count = [], []
    for lane in range(prediction.shape[1]):
        count = float(mask[:, lane].sum())
        per_lane_count.append(int(count))
        per_lane_l1.append(
            round(1000.0 * float((error[:, lane].sum(axis=-1) * mask[:, lane]).sum())
                  / count, 4) if count else None)
    return {
        'lanes': int(prediction.shape[1]),
        'masked_lanes': int(weight_sum),
        'mae_coord_mm': round(1000.0 * mae_coord, 4),
        'l1_action_mm': round(1000.0 * l1_action, 4),
        'l2_action_mm': round(1000.0 * l2_action, 4),
        'lane_l2_p50_mm': round(1000.0 * float(np.quantile(masked_lane_l2, 0.5)), 4),
        'lane_l2_p95_mm': round(1000.0 * float(np.quantile(masked_lane_l2, 0.95)), 4),
        'coord_abs_p50_mm': round(1000.0 * float(np.quantile(masked_coord_abs, 0.5)), 4),
        'coord_abs_p95_mm': round(1000.0 * float(np.quantile(masked_coord_abs, 0.95)), 4),
        'per_lane_l1_mm': per_lane_l1,
        'per_lane_count': per_lane_count,
    }


# ------------------------------------------------------------------ windows

def window_pool(bundle, ids, *, include_first_frame_repeat, horizon=16,
                min_valid_lanes=2):
    """The (episode_id, anchor) training pool over ``ids``.

    The G05 pool anchors at ``>= 1`` only. The recovery plan registers the
    first-frame repeat window (anchor 0, where the previous frame is a copy of
    the current frame - exactly what the serving contract pads at episode
    start) as *legal training material*, so it is included here behind the
    explicit flag. Windows never cross an episode boundary and the padding
    lanes stay masked in every loss.
    """
    catalog = bundle['catalog']
    pool = []
    for episode_id in sorted(ids):
        row = catalog[episode_id]
        frames = int(row['frames'])
        actions = int(row.get('action_frames') or frames)
        first_anchor = 0 if include_first_frame_repeat else 1
        for anchor in range(first_anchor, max(1, frames)):
            valid = min(horizon, max(0, actions - anchor))
            if valid >= min_valid_lanes:
                pool.append((episode_id, anchor))
    return pool


def window_id(episode_id, anchor):
    return hashlib.sha256(f'{episode_id}|{anchor}'.encode('utf-8')).hexdigest()


def replan_boundaries(action_frames, *, horizon=6):
    """Chunk-replan boundaries with a full horizon of REAL actions remaining.

    ``action_frames`` is the true executed-action count T (the terminal frame
    of a rollout repeats the last action and must not extend it). Returns
    anchors ``0, horizon, 2*horizon, ...`` such that ``anchor + horizon <= T``,
    so every window's six-step target consists entirely of actually executed
    actions (2026-10-07 plan §5.B). Anchor 0 is legal: its previous frame is
    the first-frame repeat the serving contract pads with.
    """
    action_frames = int(action_frames)
    if horizon <= 0:
        raise ValueError('horizon must be positive')
    return list(range(0, max(0, action_frames - horizon + 1), horizon))


class RecoveryWindowDataset:
    """Random-access windows over the frozen student caches.

    Differences from ``g05_data.WindowDataset``:

    * the pool may include the anchor-0 first-frame repeat window;
    * both frames' joint states are first-class (``states`` (B, 2, 5)), which
      the old student ignored and the R-BC recipe consumes;
    * no normalization is applied here - callers normalize through their own
      contract so the old teacher-contract student and the new R-BC student can
      share one dataset.
    """

    #: images, per-frame states, padded 16-lane expert actions, mask, and meta
    def __init__(self, bundle, ids, pool, *, root=ROOT):
        import numpy as np
        self.np = np
        self.bundle = bundle
        self.root = Path(root)
        self.ids = list(ids)
        catalog = bundle['catalog']
        self.rows = [catalog[key] for key in self.ids]
        self.index = {row['id']: position for position, row in enumerate(self.rows)}
        self.arrays = []
        for row in self.rows:
            folder = self.root / row['cache']
            meta = json.loads((folder / 'cache.json').read_text(encoding='utf-8-sig'))
            if sha256_file(folder / 'cache.json') != row['cache_hash']:
                raise ValueError(f'cache metadata drift: {row["id"]}')
            for name, expected in meta['files'].items():
                if sha256_file(folder / name) != expected:
                    raise ValueError(f'cache file drift: {row["id"]}/{name}')
            self.arrays.append({key: np.load(folder / f'{key}.npy', mmap_mode='r')
                                for key in CACHES})
        self.windows = list(pool)

    def __len__(self):
        return len(self.windows)

    def window_arrays(self, episode_id, anchor):
        """Raw material for one window: uint8 images, float32 states/actions."""
        position = self.index[episode_id]
        arrays = self.arrays[position]
        row = self.rows[position]
        frames = int(row['frames'])
        actions_n = int(row.get('action_frames') or frames)
        valid = min(16, max(0, actions_n - anchor))
        if valid <= 0:
            raise ValueError(f'window {episode_id}@{anchor} has no valid lane')
        images = {}
        for camera in ('cam_top', 'cam_side'):
            previous = arrays[camera][max(0, anchor - 1)]
            current = arrays[camera][anchor]
            images[camera] = self.np.stack([previous, current], axis=0)
        state_now = arrays['joint_state'][anchor].astype(self.np.float32)
        state_prev = arrays['joint_state'][max(0, anchor - 1)].astype(self.np.float32)
        states = self.np.stack([state_prev, state_now], axis=0)
        actions = arrays['action_xy'][anchor:anchor + valid].astype(self.np.float32)
        return {'images': images, 'state': state_now, 'states': states,
                'expert_actions': actions, 'valid': int(valid),
                'frame_count': frames, 'cell': row['cell'],
                'episode_id': episode_id, 'anchor': int(anchor),
                'window_id': window_id(episode_id, anchor)}

    def build_batch(self, windows, device):
        """One (B, 2, 3, 224, 224) float block per camera, in [0, 1], unnormalized."""
        import torch
        batch_size = len(windows)
        if batch_size == 0:
            raise ValueError('empty batch')
        np = self.np
        top = np.zeros((batch_size, 2, 3, 224, 224), dtype=np.float32)
        side = np.zeros_like(top)
        states = np.zeros((batch_size, 2, 5), dtype=np.float32)
        expert = np.zeros((batch_size, 16, 2), dtype=np.float32)
        mask = np.zeros((batch_size, 16), dtype=np.float32)
        cells, ids, anchors = [], [], []
        for index, (episode_id, anchor) in enumerate(windows):
            window = self.window_arrays(episode_id, anchor)
            for camera, target in (('cam_top', top), ('cam_side', side)):
                raw = window['images'][camera]
                target[index] = np.ascontiguousarray(
                    raw.transpose(0, 3, 1, 2)).astype(np.float32) / 255.0
            states[index] = window['states']
            valid = window['valid']
            expert[index, :valid] = window['expert_actions'][:valid]
            expert[index, valid:] = window['expert_actions'][valid - 1]
            mask[index, :valid] = 1.0
            cells.append(window['cell'])
            ids.append(window['window_id'])
            anchors.append(window['anchor'])
        batch = {
            'images': {'cam_top': torch.from_numpy(top).to(device),
                       'cam_side': torch.from_numpy(side).to(device)},
            'states_raw': torch.from_numpy(states).to(device),
            'expert_actions': torch.from_numpy(expert).to(device),
            'action_mask': torch.from_numpy(mask).to(device),
            'window_ids': ids, 'cells': cells, 'anchors': anchors,
        }
        return batch


# ------------------------------------------------- train-only statistics

def compute_train_statistics(bundle, *, max_frames_per_episode=None,
                             bundle_path=BUNDLE_PATH, frame_chunk=32):
    """State/action min-max and per-camera pixel mean/std over the *train* IDs.

    The old contract reused the teacher preprocessor's numbers, which came from
    a different feature pipeline; the R-BC recipe requires statistics derived
    from exactly the material the new student trains on. Pixel statistics are
    exact per-channel means and population stds over float [0, 1] images,
    accumulated in frame chunks so no episode's payload is held at once.
    """
    import numpy as np
    ids = list(bundle['train_ids'])
    catalog = bundle['catalog']
    state_rows, action_rows = [], []
    channel_sum = {cam: np.zeros(3, dtype=np.float64) for cam in CACHES[:2]}
    channel_sqsum = {cam: np.zeros(3, dtype=np.float64) for cam in CACHES[:2]}
    pixel_count = 0
    for episode_id in ids:
        folder = ROOT / catalog[episode_id]['cache']
        joint = np.load(folder / 'joint_state.npy', mmap_mode='r')
        action = np.load(folder / 'action_xy.npy', mmap_mode='r')
        take = len(joint) if max_frames_per_episode is None \
            else min(len(joint), int(max_frames_per_episode))
        state_rows.append(np.asarray(joint[:take], dtype=np.float64))
        action_rows.append(np.asarray(action[:take], dtype=np.float64))
        for cam in ('cam_top', 'cam_side'):
            images = np.load(folder / f'{cam}.npy', mmap_mode='r')
            for start in range(0, take, frame_chunk):
                stop = min(take, start + frame_chunk)
                block = np.asarray(images[start:stop], dtype=np.float32) / 255.0
                flat = block.reshape(-1, 3).astype(np.float64)
                channel_sum[cam] += flat.sum(axis=0)
                channel_sqsum[cam] += (flat ** 2).sum(axis=0)
                if cam == 'cam_top':  # both cameras share the frame count
                    pixel_count += flat.shape[0]
    state = np.concatenate(state_rows, axis=0)
    action = np.concatenate(action_rows, axis=0)
    stats = {
        'schema': 'rbc-train-statistics-v1',
        'generated_utc': now_utc(),
        'source_bundle_sha256': sha256_file(bundle_path),
        'train_episodes': len(ids),
        'state': {'min': state.min(axis=0).tolist(),
                  'max': state.max(axis=0).tolist()},
        'action': {'min': action.min(axis=0).tolist(),
                   'max': action.max(axis=0).tolist()},
        'images': {},
    }
    for cam in ('cam_top', 'cam_side'):
        mean = channel_sum[cam] / pixel_count
        var = channel_sqsum[cam] / pixel_count - mean ** 2
        stats['images'][cam] = {'mean': mean.tolist(),
                                'std': np.sqrt(np.maximum(var, 0.0)).tolist()}
    return stats


# ------------------------------------------------------- failure staging

def assert_not_running(run, *, fresh_seconds=180.0):
    """Refuse to start a second worker on a run whose heartbeat is fresh.

    The BAT launchers are the user's double-click surface; a second click on
    the same stage must not spawn a competing worker. A heartbeat written
    within ``fresh_seconds`` and still marked RUNNING means a live owner -
    refuse with the owner's last known step. A stale heartbeat (crash) or any
    other status is allowed to proceed via the normal resume path.
    """
    import time as _time
    if owner_alive(run):
        raise SystemExit(f'REFUSED: live owner at {Path(run) / "owner.json"}')
    heartbeat = Path(run) / 'heartbeat.json'
    if not heartbeat.is_file():
        return None
    age_s = _time.time() - heartbeat.stat().st_mtime
    if age_s > fresh_seconds:
        return None
    try:
        body = read_json(heartbeat)
    except (ValueError, OSError):
        return None
    if body.get('status') != 'RUNNING':
        return None
    raise SystemExit(
        f'REFUSED: {heartbeat} is {age_s:.0f}s old and marked RUNNING '
        f'(step={body.get("step", body.get("attempts_done", "?"))}); a worker '
        f'appears to own this run. Watch it via Monitor_RBC.bat or place STOP in '
        f'the run directory to pause it. If the owner actually died, wait '
        f'{int(fresh_seconds)}s for the heartbeat to go stale and click again.')


def classify_failure_stage(truth_sequence, *, contact_flags=None):
    """Coarse per-episode failure stage from the low-dim trajectory.

    Stages, in task order: ``approach`` (never got the block near the target),
    ``rotation_completion`` (position reached but the angle never closed),
    ``complete`` (the success predicate was met at the end), and ``unknown``
    when the sequence is too short to say anything. ``contact_flags`` (bool per
    step, ee-block contact observed) refines approach failures into
    ``no_contact`` / ``contact_no_progress`` when provided. This is a reporting
    bucket, not a mechanism claim.
    """
    import numpy as np
    if not truth_sequence:
        return {'stage': 'unknown', 'reached_near': None, 'closed_angle': None,
                'contact': None}
    dxy = np.asarray([item['dxy'] for item in truth_sequence], dtype=float)
    yaw = np.asarray([item['yaw_error_deg'] for item in truth_sequence], dtype=float)
    reached_near = bool((dxy < 0.030).any())
    closed_angle = bool((yaw <= SUCCESS_YAW_DEG).any())
    success = bool(dxy[-1] <= SUCCESS_DXY_M and yaw[-1] <= SUCCESS_YAW_DEG)
    contact = None
    if contact_flags is not None and len(contact_flags):
        contact = bool(np.asarray(contact_flags, dtype=bool).any())
    if success:
        stage = 'complete'
    elif not reached_near:
        stage = 'approach'
    elif not closed_angle:
        stage = 'rotation_completion'
    else:
        stage = 'endgame'
    if contact is not None and stage == 'approach':
        stage = 'approach_no_contact' if not contact else 'approach_contact_no_progress'
    return {'stage': stage, 'reached_near': reached_near,
            'closed_angle': closed_angle, 'contact': contact,
            'final_dxy_m': float(dxy[-1]), 'final_yaw_error_deg': float(yaw[-1])}
