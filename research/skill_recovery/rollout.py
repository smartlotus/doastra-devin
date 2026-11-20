"""R-BC closed-loop serving and the paired development evaluation.

Serving contract (identical in shape to the repaired G05 contract):

* the observation history is pushed every step; a planning call sees
  ``(o[k-1], o[k])`` with the first window padded by frame repetition;
* one chunk generation fills an action queue; the loop pops one action per
  environment step and replans when the queue empties;
* the R-BC student's chunk is emitted in absolute episode time, so its served
  slice is ``[0, executed_chunk_length)`` - the same rule the old student
  serves under (read from the protocol for the old checkpoint, never
  hard-coded here for it).

Execution modes (the plan registers these as a *same-checkpoint* comparison,
to be invoked only when execution frequency must be separated; the historical
A0/A2 comparison already existed and is not re-branded):

* ``h6``    - replan every 6 steps, execute the chunk's first six lanes;
* ``h1``    - replan every step, execute lane 0 only;
* ``h1_te`` - replan every step; the action is the ACT-style temporal
  ensemble of all predictions covering the same absolute step, weight
  ``exp(-coeff * age_in_replans)`` (coeff 0.01, the historical A2 value).

The development reset window is materialized from ``DEV_RESET_BASE``
(disjoint from the training seeds and from the registered fresh evaluation
base 20261201, which never enters this package) under the same
model-independent validity rule the formal evaluation uses. Candidate and
old-BC run on the *same* resets; per-reset rows and failure stages are
recorded, never only aggregate loss.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

STATE_NAMES = ('Rotation', 'Pitch', 'Elbow', 'Wrist_Pitch', 'Wrist_Roll')
EXECUTION_MODES = ('h6', 'h1', 'h1_te')
TE_COEFFICIENT = 0.01

DEV_EVAL_ACTIONS = 'dev-closed-loop'


# ------------------------------------------------------------------ serving

class RBCServer:
    """Loads one R-BC checkpoint and serves full physical action chunks."""

    def __init__(self, config, checkpoint, *, device='cuda'):
        import torch
        from research.deployment_efficiency.g05_student import load_checkpoint
        from research.skill_recovery.spatial_student import (
            StudentNormalization, build_model)
        self.torch = torch
        self.device = device
        spec = dict(config['student'])
        self.normalization = StudentNormalization({
            'schema': 'rbc-normalization-v1',
            'image_mode': config['normalization']['image_mode'],
            'eps': 1e-8,
            'stats': config['normalization']['stats'],
        })
        self.model = build_model(spec, self.normalization,
                                 backbone_path='pinned' if spec.get('backbone_weights')
                                 else None, device=device)
        state = load_checkpoint(checkpoint, self.model)
        self.checkpoint = str(checkpoint)
        self.step = int(state['step'])
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def chunk(self, window):
        """``window``: two raw frames (dict with cam_top/cam_side arrays + state
        names); returns a (16, 2) physical action chunk."""
        import numpy as np
        torch = self.torch
        top = np.stack([np.asarray(frame['cam_top']) for frame in window])
        side = np.stack([np.asarray(frame['cam_side']) for frame in window])
        states = np.stack([[float(frame[name]) for name in STATE_NAMES]
                           for frame in window]).astype(np.float32)  # (2, 5)
        images = {}
        for camera, block in (('cam_top', top), ('cam_side', side)):
            tensor = torch.from_numpy(np.ascontiguousarray(
                block.transpose(0, 3, 1, 2)).astype(np.float32) / 255.0).to(self.device)
            images[camera] = self.normalization.normalize_images(
                camera, tensor).unsqueeze(0)
        batch = {'images': images,
                 'states_raw': torch.from_numpy(states).unsqueeze(0).to(self.device)}
        with torch.inference_mode():
            prediction = self.model.forward(batch)
        physical = self.normalization.unnormalize_action(prediction)
        return physical[0].detach().cpu().numpy()

    def synchronize(self):
        if self.device == 'cuda' and self.torch.cuda.is_available():
            self.torch.cuda.synchronize()


class OldBCServer:
    """The frozen G05 BC checkpoint under its own teacher-contract pipeline."""

    def __init__(self, checkpoint, *, device='cuda'):
        from research.deployment_efficiency import g05_protocol
        from research.deployment_efficiency.g05_contract import NormalizationContract
        from research.deployment_efficiency.g05_rollout import StudentPolicyServer
        protocol_path = ROOT / 'reports/deployment_direction_20261003/G05_PROTOCOL.json'
        protocol = g05_protocol.load_protocol(protocol_path)
        contract = NormalizationContract.from_protocol(protocol)
        self.protocol = protocol
        self.server = StudentPolicyServer(protocol, contract, checkpoint,
                                          device=device)
        self.checkpoint = str(checkpoint)
        self.device = device

    def chunk(self, window):
        return self.server.chunk(window)

    def synchronize(self):
        self.server.synchronize()

    @property
    def executed_chunk_length(self):
        from research.deployment_efficiency import g05_protocol as protocol_mod
        start, end = protocol_mod.serving_slice_student(self.protocol)
        return int(end - start)


# ------------------------------------------------------- temporal ensemble

class TemporalEnsemble:
    """ACT-style ensembling over predictions for the same absolute step.

    Chunks are emitted at replan steps and cover absolute steps
    ``start .. start + horizon - 1``. The action for absolute step ``t`` is the
    weighted mean over every stored prediction covering ``t``, weight
    ``exp(-coeff * age)`` with age counted in replans (0 = newest). This is the
    original convention's weight shape, not a new low-pass filter over
    neighbouring executed actions.
    """

    def __init__(self, horizon=16, coefficient=TE_COEFFICIENT):
        self.horizon = int(horizon)
        self.coefficient = float(coefficient)
        self.chunks = []  # list of (start_step, ndarray (horizon, 2))

    def reset(self):
        self.chunks = []

    def add(self, start_step, chunk):
        import numpy as np
        chunk = np.asarray(chunk)
        if chunk.shape != (self.horizon, 2):
            raise ValueError(f'chunk shape {chunk.shape} does not match the '
                             f'horizon {self.horizon}')
        self.chunks.append((int(start_step), chunk))

    def action(self, absolute_step):
        import numpy as np
        numerator = np.zeros(2, dtype=np.float64)
        denominator = 0.0
        newest = max((start for start, _chunk in self.chunks), default=None)
        for start, chunk in self.chunks:
            lane = int(absolute_step) - start
            if 0 <= lane < self.horizon:
                age = (newest - start) if newest is not None else 0
                weight = math.exp(-self.coefficient * max(0, age))
                numerator += weight * chunk[lane].astype(np.float64)
                denominator += weight
        if denominator <= 0.0:
            raise ValueError('temporal ensemble has no prediction covering this step')
        return numerator / denominator


# ------------------------------------------------------------- trajectory

def _contact_flags(backend, block_body, ee_body):
    """One bool per current contact: does the block touch the end effector?"""
    data = backend.env.data
    model = backend.env.model
    flags = []
    for index in range(data.ncon):
        contact = data.contact[index]
        body1 = int(model.geom_bodyid[contact.geom1])
        body2 = int(model.geom_bodyid[contact.geom2])
        pair = {body1, body2}
        flags.append(block_body in pair and ee_body in pair)
    return flags


def trajectory(backend, server, *, condition, reset_seed, inference_seed,
               mode='h6', max_steps=1000, horizon=16, executed_length=6,
               record_images=False, on_replan=None):
    """One closed-loop episode with low-dim trajectory recording.

    ``executed_length`` is ignored for ``h1``/``h1_te`` (one lane per replan).
    ``horizon`` must match the server's chunk length (the FTE-6 bridge serves
    six-step chunks and runs with ``horizon=6``). Returns
    ``(row, trajectory_arrays)``; images are recorded only on request (failure
    diagnostics, subsampled) to keep storage inside the research budget.

    ``on_replan`` (optional) is called after every chunk generation with one
    dict: ``step``, ``window`` (the two frames the server saw), ``chunk`` (the
    generated physical chunk), ``contact_now``, ``had_contact`` and ``truth``
    (the current low-dim truth). The student-state relabel collector uses it
    for in-situ teacher queries; the callback must not mutate the episode.
    """
    import numpy as np
    torch = backend.torch
    if mode not in EXECUTION_MODES:
        raise ValueError(f'unknown execution mode {mode!r}')
    backend.env.max_steps = max_steps
    import random
    random.seed(inference_seed)
    np.random.seed(inference_seed)
    torch.manual_seed(inference_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(inference_seed)

    episode_begin = time.perf_counter()
    observation = backend.reset(condition, reset_seed)
    server.synchronize()

    block_body = backend.env.model.body('T_block').id
    ee_body = backend.ee

    history = []
    history.append(observation)
    ensemble = TemporalEnsemble(horizon)
    truth_sequence = [backend.truth(observation)]
    actions, replans, contact_flags = [], [], []
    image_stride = 10
    images_top = []
    success = False
    queue = []
    queue_lane_offsets = []
    replan_start = 0
    latencies = []
    queue_pops = []
    for step in range(max_steps):
        if not queue:
            window = list(history)[-2:]
            while len(window) < 2:
                window.insert(0, window[0])
            if backend.device.type == 'cuda':
                torch.cuda.synchronize()
            begin = time.perf_counter()
            chunk = server.chunk(window)
            if backend.device.type == 'cuda':
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - begin) * 1000.0)
            chunk = np.asarray(chunk)
            if chunk.shape != (horizon, 2) or not np.isfinite(chunk).all():
                raise ValueError('non-finite or mis-shaped student chunk')
            replan_start = step
            replans.append(step)
            if on_replan is not None:
                on_replan({'step': int(step), 'window': list(window),
                           'chunk': chunk.copy(),
                           'contact_now': bool(contact_flags and contact_flags[-1]),
                           'had_contact': bool(any(contact_flags[:-1])),
                           'truth': dict(truth_sequence[-1])})
            if mode == 'h6':
                queue = [np.asarray(action) for action in chunk[:executed_length]]
            elif mode == 'h1':
                queue = [np.asarray(chunk[0])]
            else:
                ensemble.add(replan_start, chunk)
                queue = [ensemble.action(step)]
        pop_begin = time.perf_counter()
        action = queue.pop(0)
        queue_pops.append((time.perf_counter() - pop_begin) * 1000.0)
        queue_lane_offsets.append(len(queue))
        observation, _reward, terminated, truncated, _info = backend.env.step(action)
        history.append(observation)
        if record_images and len(actions) % image_stride == 0 and \
                len(images_top) < 60:
            images_top.append(np.asarray(observation['cam_top']).copy())
        current = backend.truth(observation)
        truth_sequence.append(current)
        actions.append(np.asarray(action))
        contact_flags.append(any(_contact_flags(backend, block_body, ee_body)))
        success = (current['dxy'] <= 0.015 and current['yaw_error_deg'] <= 5)
        if bool(terminated) != bool(success):
            raise ValueError('truth predicate disagrees with the environment')
        if success or truncated:
            break

    from research.skill_recovery.common import classify_failure_stage
    stage = classify_failure_stage(truth_sequence, contact_flags=contact_flags)
    initial = truth_sequence[0]
    arrays = {
        'dxy': np.asarray([item['dxy'] for item in truth_sequence]),
        'yaw_error_deg': np.asarray([item['yaw_error_deg'] for item in truth_sequence]),
        'signed_yaw_error_deg': np.asarray([
            _signed(item['block_yaw'], item['target_yaw'])
            for item in truth_sequence]),
        'block_xy': np.asarray([item['block_xy'] for item in truth_sequence]),
        'target_xy': np.asarray([item['target_xy'] for item in truth_sequence]),
        'ee_xy': np.asarray([item['ee_xy'] for item in truth_sequence]),
        'joint_state': np.asarray([item['joint_state'] for item in truth_sequence]),
        'action_xy': np.asarray(actions) if actions else np.zeros((0, 2)),
        'replan_steps': np.asarray(replans),
        'ee_block_contact': np.asarray(contact_flags, dtype=bool),
    }
    if images_top:
        arrays['cam_top_subsampled'] = np.asarray(images_top)
    row = {'steps': len(actions), 'success': bool(success),
           'initial_success': bool(initial['dxy'] <= 0.015
                                   and initial['yaw_error_deg'] <= 5),
           'valid': not (initial['dxy'] <= 0.015 and initial['yaw_error_deg'] <= 5),
           'timeout': (not success) and len(actions) >= max_steps,
           'mode': mode, 'reset_seed': int(reset_seed),
           'condition': condition['id'],
           'generations': len(replans),
           'final_dxy': float(arrays['dxy'][-1]),
           'final_yaw_error_deg': float(arrays['yaw_error_deg'][-1]),
           'final_signed_yaw_error_deg': float(arrays['signed_yaw_error_deg'][-1]),
           'latency_ms_p95': float(np.percentile(latencies, 95)) if latencies else None,
           'stage': stage['stage'], 'reached_near': stage['reached_near'],
           'closed_angle': stage['closed_angle'],
           'ee_block_contact': stage['contact'],
           # F16 correction: the whole episode wall clock, not the sum of
           # network generation times (that sum stays available as
           # generation_time_s for latency analysis)
           'wall_s': round(time.perf_counter() - episode_begin, 4),
           'generation_time_s': round(float(sum(latencies)) / 1000.0, 4)}
    return row, arrays


def _signed(block_yaw, target_yaw):
    import math
    return math.degrees(math.atan2(math.sin(block_yaw - target_yaw),
                                   math.cos(block_yaw - target_yaw)))


# ------------------------------------------------------- dev reset window

def materialize_dev_resets(backend, *, count=20, condition=None, base_seed=None,
                           run=None, max_probe=200):
    """Valid development resets: same EFFECTIVE rule as the formal round.

    The written rule is "initial dxy > 15 mm, initial yaw error > 5 deg, not
    already grasped". The contact clause must mean block-END-EFFECTOR contact:
    a resting block always touches the table, so counting any contact involving
    the block rejects every seed. Measured on DEV_RESET_BASE (40 seeds): every
    seed had 8-11 block contacts with the table, so the any-contact reading
    cannot ever materialize 20 resets, while the block-EE reading rejects 1.

    This is an explicit repair of the development reset screening. Results are
    compared only on the same newly recorded resets; historical formal scores
    are not assumed comparable because their contact clause used another path.
    """
    import numpy as np
    from research.skill_recovery.common import DEV_RESET_BASE, FINAL_EVAL_RESET_BASE
    base = int(base_seed) if base_seed is not None else DEV_RESET_BASE
    if base == FINAL_EVAL_RESET_BASE:
        raise ValueError('the dev window must not reuse the final-evaluation base')
    condition = condition or {'id': 'home', 'kind': 'home', 'delta': [0.0, 0.0]}
    resets, substituted = [], []
    seed = base
    model = backend.env.model
    block = model.body('T_block').id
    ee = backend.ee
    while len(resets) < count:
        observation = backend.reset(condition, seed)
        truth = backend.truth(observation)
        # map geom -> body first (the F15 id-space fix), then require the EE to
        # be the other body: that is "already grasped", not "sitting on a table"
        contacts = 0
        table_contacts = 0
        for index in range(backend.env.data.ncon):
            contact = backend.env.data.contact[index]
            bodies = {int(model.geom_bodyid[contact.geom1]),
                      int(model.geom_bodyid[contact.geom2])}
            if block in bodies:
                if ee in bodies:
                    contacts += 1
                else:
                    table_contacts += 1
        if truth['dxy'] <= 0.015 or truth['yaw_error_deg'] <= 5 or contacts:
            substituted.append({'seed': seed, 'dxy': round(truth['dxy'], 4),
                                'yaw_error_deg': round(truth['yaw_error_deg'], 2),
                                'block_ee_contacts': contacts,
                                'block_other_contacts': table_contacts})
        else:
            resets.append({'seed': seed,
                           'initial_dxy': round(truth['dxy'], 4),
                           'initial_yaw_error_deg': round(truth['yaw_error_deg'], 2),
                           'block_other_contacts': table_contacts})
        seed += 1
        if seed > base + max_probe:
            raise RuntimeError(f'could not materialize {count} valid dev resets in '
                               f'{max_probe} seeds')
    payload = {'count': len(resets), 'base_seed': base,
               'condition': condition['id'],
               'validity_rule': 'initial dxy > 0.015 m and yaw error > 5 deg and no '
                                'block-end-effector contact; model-independent '
                                '(a block resting on the table has table contacts '
                                'by construction, so "zero block contacts" would '
                                'reject every seed - see the measured counts in '
                                'block_other_contacts)',
               'disjointness': {'final_eval_base': FINAL_EVAL_RESET_BASE,
                                'note': 'dev window; never mixed with the registered '
                                        'evaluation window'},
               'substituted': substituted, 'resets': resets}
    if run is not None:
        from research.skill_recovery.common import write_json
        write_json(Path(run) / 'RESETS_MATERIALIZED.json', payload)
    return payload


# ------------------------------------------------------------- dev eval

#: Chunk length each model kind serves under ``h6``. The R-BC student and the
#: old BC emit 16-lane chunks (six executed); the FTE-6 bridge emits exactly
#: the six executed lanes.
SERVED_HORIZON = {'rbc': 16, 'old_bc': 16, 'fte6': 6, 'teacher': 6}


class TeacherSixServer:
    """Same DDPM-100 teacher, execute its registered raw[1:7] slice."""
    def __init__(self, device):
        from research.skill_recovery.teacher_feature_bridge import load_protocol
        from research.deployment_efficiency.g05_teacher_cache import TeacherChunkServer
        self.server = TeacherChunkServer(load_protocol(), device=device)
        self.server.load()
        self.calls = 0

    def chunk(self, window):
        # trajectory resets torch's RNG for every paired reset.
        seed = int(self.server.torch.randint(0, 2**31 - 1, ()).item())
        return self.server.chunk(window, seed)[1:7]

    def synchronize(self):
        if self.server.device == 'cuda':
            self.server.torch.cuda.synchronize()

    def close(self):
        self.server.close()


def build_server(kind, *, device, config=None, checkpoint=None, run_dir=None):
    """One closed-loop server from a registered model spec.

    ``kind``: ``'rbc'`` (config + R-BC checkpoint), ``'old_bc'`` (frozen G05
    checkpoint) or ``'fte6'`` (bridge config + FTE-6 head checkpoint; the
    server lives in :mod:`research.skill_recovery.teacher_feature_bridge` and
    is imported lazily so this module stays importable without it).
    """
    if kind == 'rbc':
        if config is None or checkpoint is None:
            raise SystemExit("kind 'rbc' needs its config document and checkpoint")
        return RBCServer(config, checkpoint, device=device)
    if kind == 'old_bc':
        if checkpoint is None:
            raise SystemExit("kind 'old_bc' needs its checkpoint")
        return OldBCServer(checkpoint, device=device)
    if kind == 'fte6':
        if config is None or checkpoint is None:
            raise SystemExit("kind 'fte6' needs its bridge config and head "
                             'checkpoint')
        from research.skill_recovery.teacher_feature_bridge import FTE6Server
        return FTE6Server(config, checkpoint, device=device, run_dir=run_dir)
    if kind == 'teacher':
        return TeacherSixServer(device)
    raise ValueError(f'unknown server kind {kind!r}')


def resolve_old_bc_checkpoint(seed=5101):
    """The frozen old-BC best checkpoint via the registered amendment."""
    from research.skill_recovery.common import ROOT as _ROOT, read_json
    amendment = read_json(_ROOT / 'reports/deployment_direction_20261003/'
                          'G05_OPERATIONAL_AMENDMENT_20261004.json')
    entry = amendment['candidates'][f'BC_ONLY_seed{seed}']
    result = read_json(_ROOT / entry['run'] / 'RESULT.json')
    checkpoint = result['best']['checkpoint']
    # g05 checkpoints are directories (sharded safetensors + receipt)
    if not Path(checkpoint).is_dir():
        raise SystemExit(f'old BC checkpoint missing: {checkpoint}')
    return checkpoint


def paired_dev_eval(*, models, resets=20, condition=None, mode='h6',
                    device='cuda', run=None, base_seed=None, budget=None,
                    record_failure_images=True):
    """Candidate model(s) on the same dev resets, per-reset reporting.

    ``models`` maps a model name to its spec dict: ``{'kind': 'rbc'|'old_bc'|
    'fte6', 'checkpoint': path, 'config': document}`` (insertion order
    matters: the first name is the pairing reference). Every model runs on the
    SAME materialized resets; rows pair by the ``(condition, reset_seed)``
    key, never by list position (F16: an early break in one model's loop used
    to shift every later index-based pair by one).
    """
    from research.skill_recovery.common import write_json, episode_unit, atomic_npz
    condition = condition or {'id': 'home', 'kind': 'home', 'delta': [0.0, 0.0]}
    if not models:
        raise SystemExit('paired_dev_eval needs at least one model spec')
    for name, spec in models.items():
        if spec.get('kind') not in SERVED_HORIZON:
            raise SystemExit(f"model {name!r} has unknown kind "
                             f"{spec.get('kind')!r}")
    run = Path(run) if run else ROOT / f'runs/rbc_dev_{int(time.time())}'
    run.mkdir(parents=True, exist_ok=True)
    rows = {name: [] for name in models}
    trajectories = {}
    elapsed = None

    backend = None
    try:
        from spatial.backend import RealBackend
        backend = RealBackend(device)
        reset_payload = materialize_dev_resets(backend, count=resets,
                                               condition=condition, base_seed=base_seed,
                                               run=run)
        servers = {name: build_server(spec['kind'], device=device,
                                      config=spec.get('config'),
                                      checkpoint=spec.get('checkpoint'),
                                      run_dir=spec.get('run_dir'))
                   for name, spec in models.items()}
        started = time.monotonic()
        for reset_index, item in enumerate(reset_payload['resets']):
            if budget is not None and budget.exhausted():
                write_json(run / 'BUDGET_EXHAUSTED.json',
                           {'resets_done': len(next(iter(rows.values())))})
                break
            if run and (run / 'STOP').exists():
                write_json(run / 'PAUSE_REQUEST.json',
                           {'resets_done': len(next(iter(rows.values()))),
                            'at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
                break
            for model_name, spec in models.items():
                key = f"{model_name}|{condition['id']}|{item['seed']}|{mode}"
                saved = episode_unit(run, 'dev_eval', key)
                if saved is not None:
                    rows[model_name].append(saved[0])
                    trajectories[f'{model_name}_{item["seed"]}'] = saved[1]
                    continue
                phase_start = budget.clock() if budget is not None else 0.0
                row, arrays = trajectory(
                    backend, servers[model_name], condition=condition,
                    reset_seed=item['seed'],
                    inference_seed=1000000 + item['seed'], mode=mode,
                    executed_length=6,
                    horizon=SERVED_HORIZON[spec['kind']],
                    record_images=record_failure_images)
                if not row['success'] and not record_failure_images:
                    arrays.pop('cam_top_subsampled', None)
                if budget is not None:
                    budget.charge(f'dev:{model_name}', budget.clock() - phase_start)
                # informational only; the pairing key is (condition, reset_seed)
                row['paired_reset_index'] = reset_index
                episode_unit(run, 'dev_eval', key, row=row, arrays=arrays)
                rows[model_name].append(row)
                trajectories[f'{model_name}_{item["seed"]}'] = arrays
                write_json(run / 'heartbeat.json', {
                    'status': 'RUNNING', 'stage': 'dev_eval', 'model': model_name,
                    'reset_seed': item['seed'], 'resets_requested': resets,
                    'episodes_done': sum(len(items) for items in rows.values()),
                    'episodes_planned': resets * len(models),
                    'updated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
            print(f"dev reset {item['seed']}: " +
                  ' '.join(f"{name}={rows[name][-1]['success']}" for name in rows) +
                  f" stage={rows[next(iter(rows))][-1]['stage']}", flush=True)
        elapsed = time.monotonic() - started
    finally:
        if backend is not None:
            backend.close()

    summary = summarize_paired(rows)
    payload = {'schema': 'rbc-dev-closed-loop-v1',
               'generated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               'mode': mode, 'condition': condition['id'], 'resets_requested': resets,
               'models': {name: {'kind': spec['kind'],
                                 'checkpoint': str(spec.get('checkpoint'))}
                          for name, spec in models.items()},
               'pairing_key': ['condition', 'reset_seed'],
               'rows': rows, 'summary': summary,
               'elapsed_s': round(elapsed, 1) if elapsed is not None else None}
    write_json(run / 'DEV_CLOSED_LOOP.json', payload)
    npz_path = run / 'TRAJECTORIES.npz'
    flat = {}
    for key, arrays in trajectories.items():
        for name, value in arrays.items():
            flat[f'{key}|{name}'] = value
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    import numpy as np
    atomic_npz(npz_path, **flat)
    return payload


def models_reference(models):
    """The pairing reference: the first model name in registration order."""
    return next(iter(models))


def row_success(rows, model_name):
    """True once any completed reset of this model succeeded (image-record gate)."""
    return any(row.get('success') for row in rows.get(model_name, []))


def summarize_paired(rows):
    """Per-model success/stage counts plus paired per-reset deltas.

    Pairing matches ``(condition, reset_seed)`` keys against the reference
    model (the first name in ``rows``), so a model that stopped early cannot
    silently shift the other model's pairs (F16).
    """
    import numpy as np
    summary = {}
    for model_name, model_rows in rows.items():
        valid = [row for row in model_rows if row['valid']]
        stages = {}
        for row in valid:
            stages[row['stage']] = stages.get(row['stage'], 0) + 1
        summary[model_name] = {
            'episodes': len(model_rows), 'valid': len(valid),
            'successes': sum(1 for row in valid if row['success']),
            'success_rate': (sum(1 for row in valid if row['success']) / len(valid)
                             if valid else None),
            'stages': stages,
            'mean_final_dxy_mm': (float(np.mean([row['final_dxy'] for row in valid]))
                                  * 1000.0 if valid else None),
            'mean_final_yaw_error_deg': (float(np.mean([row['final_yaw_error_deg']
                                                        for row in valid]))
                                         if valid else None),
        }
    names = list(rows)
    if len(names) >= 2:
        reference = names[0]
        ref_by_key = {(row['condition'], row['reset_seed']): row
                      for row in rows[reference] if row['valid']}
        paired = {}
        for other in names[1:]:
            n = 0
            deltas, both, neither = [], 0, 0
            for row in rows[other]:
                if not row['valid']:
                    continue
                ref_row = ref_by_key.get((row['condition'], row['reset_seed']))
                if ref_row is None:
                    continue
                n += 1
                delta = int(row['success']) - int(ref_row['success'])
                deltas.append(delta)
                both += 1 if row['success'] and ref_row['success'] else 0
                neither += 1 if not row['success'] and not ref_row['success'] else 0
            paired[other] = {
                'reference': reference, 'n': n,
                'mean_success_delta': (float(np.mean(deltas)) if deltas else None),
                f'{other}_wins': sum(1 for value in deltas if value > 0),
                f'{reference}_wins': sum(1 for value in deltas if value < 0),
                'both_success': both, 'neither_success': neither,
            }
        summary['paired'] = paired
    return summary


def _main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command')
    dev = sub.add_parser('dev-eval',
                         help='paired development closed loop on the same dev '
                              'resets (R-BC / old BC / FTE-6, any combination)')
    dev.add_argument('--rbc-run', default=None,
                     help='R-BC training run directory (checkpoint resolved by its '
                          'selection rule)')
    dev.add_argument('--rbc-checkpoint', default=None)
    dev.add_argument('--recalibrated-rbc-checkpoint', default=None,
                     help='derived train-only BN checkpoint; compare against the original R-BC on the same resets')
    dev.add_argument('--old-bc-checkpoint', default=None)
    dev.add_argument('--old-bc-seed', type=int, default=5101)
    dev.add_argument('--skip-old-bc', action='store_true',
                     help='omit the frozen old-BC baseline from this comparison')
    dev.add_argument('--include-teacher', action='store_true')
    dev.add_argument('--fte6-run', default=None,
                     help='FTE-6 bridge run directory (BRIDGE_CONFIG.json + the '
                          'selected head checkpoint)')
    dev.add_argument('--fte6-checkpoint', default=None)
    dev.add_argument('--resets', type=int, default=20)
    dev.add_argument('--condition', default='home')
    dev.add_argument('--mode', default='h6', choices=list(EXECUTION_MODES))
    dev.add_argument('--base-seed', type=int, default=None)
    dev.add_argument('--run', default=None)
    dev.add_argument('--cap-hours', type=float, default=None,
                     help='with --user-note: mint the authorization inline for '
                          'this measurement')
    dev.add_argument('--user-note', default=None)
    dev.add_argument('--device', default='cuda')
    args = parser.parse_args(argv)

    if args.command != 'dev-eval':
        parser.print_help()
        return 0

    from research.deployment_efficiency import execution
    from research.skill_recovery import common
    from research.skill_recovery.train import run_root_for, digest

    models = {}
    config_path = None
    config_digest = None
    if args.rbc_checkpoint:
        checkpoint = args.rbc_checkpoint
        candidate = Path(checkpoint).parent.parent.parent / 'config_used.json'
        if not candidate.is_file():
            raise SystemExit('the R-BC config document is required next to the '
                             'checkpoint (config_used.json)')
        models['rbc'] = {'kind': 'rbc', 'checkpoint': checkpoint,
                         'config': common.read_json(candidate)}
        config_path = candidate
    elif args.rbc_run:
        rbc_run = Path(args.rbc_run)
        models['rbc'] = {'kind': 'rbc',
                         'checkpoint': selected_checkpoint(rbc_run),
                         'config': common.read_json(rbc_run / 'config_used.json')}
        config_path = rbc_run / 'config_used.json'
    if args.fte6_run or args.fte6_checkpoint:
        if not args.fte6_run:
            raise SystemExit('--fte6-checkpoint also needs --fte6-run so '
                             'BRIDGE_CONFIG.json can be found')
        from research.skill_recovery.teacher_feature_bridge import \
            selected_head_checkpoint, bridge_config_digest
        fte_run = Path(args.fte6_run)
        fte_checkpoint = args.fte6_checkpoint or selected_head_checkpoint(fte_run)
        fte_config = common.read_json(fte_run / 'BRIDGE_CONFIG.json')
        if bridge_config_digest(fte_config) != fte_config['config_digest']:
            raise SystemExit('BRIDGE_CONFIG digest mismatch')
        models['fte6'] = {'kind': 'fte6', 'checkpoint': fte_checkpoint,
                          'config': fte_config, 'run_dir': str(fte_run)}
    if not models:
        raise SystemExit('dev-eval needs at least one candidate: --rbc-run or '
                         '--fte6-run')
    if args.recalibrated_rbc_checkpoint:
        if 'rbc' not in models:
            raise SystemExit('BN comparison also requires the original --rbc-run')
        models['rbc_recalibrated'] = dict(models['rbc'], checkpoint=args.recalibrated_rbc_checkpoint)
    if not args.skip_old_bc:
        models['old_bc'] = {'kind': 'old_bc',
                            'checkpoint': args.old_bc_checkpoint or
                            resolve_old_bc_checkpoint(args.old_bc_seed)}
    if args.include_teacher:
        models['teacher'] = {'kind': 'teacher', 'checkpoint': 'G05 frozen DDPM-100'}
    # the authorization binds to the R-BC config digest when an R-BC model
    # participates; FTE-6-only comparisons bind to the bridge config digest
    binding = models.get('rbc') or models.get('fte6')
    if binding['kind'] == 'rbc':
        config_digest = binding['config']['config_digest']
    else:
        from research.skill_recovery.teacher_feature_bridge import bridge_config_digest
        config_digest = binding['config']['config_digest']

    run = Path(args.run) if args.run else ROOT / \
        f"runs/rbc_dev_{args.condition}_{args.mode}_{config_digest[:8]}"
    budget = None
    auth_path = run / 'authorization.json'
    if args.cap_hours is not None and args.user_note:
        auth = {'schema': 'deployment-efficiency-authorization-v1',
                'execution_enabled': True,
                'authorized_by_user': args.user_note,
                'authorized_actions': [DEV_EVAL_ACTIONS],
                'protocol_digest': config_digest,
                'cap_hours': float(args.cap_hours),
                'granted_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                'scope': 'R-BC/FTE-6 paired development closed loop on the dev '
                         'window; no final-evaluation resets, no robot hardware'}
        common.write_json(auth_path, auth)
    if not auth_path.is_file():
        raise SystemExit(f'no authorization at {auth_path}; pass --cap-hours with '
                         '--user-note (the user launch instruction) to mint one')
    auth = common.read_json(auth_path)
    cap_s = execution.check_authorization(auth, action=DEV_EVAL_ACTIONS,
                                          protocol_digest=config_digest, run_root=run)
    budget = execution.Budget(run, cap_s)

    from research.skill_recovery.common import condition_rows
    condition = next(row for row in condition_rows() if row['id'] == args.condition)
    payload = paired_dev_eval(models=models, resets=args.resets,
                              condition=condition, mode=args.mode,
                              device=args.device, run=run,
                              base_seed=args.base_seed, budget=budget)
    print(json.dumps(payload['summary'], indent=2, ensure_ascii=False))
    return 0


def selected_checkpoint(run_root):
    from research.skill_recovery.train import selected_checkpoint as resolve
    return resolve(run_root)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    from research.skill_recovery.common import detach_entry
    if detach_entry('research.skill_recovery.rollout', args,
                    ROOT / 'runs/fte_bridge_20261007_dev'):
        return 0
    if not args or '--help' in args:
        return _main(args)
    if '--run' not in args:
        raise SystemExit('explicit --run required for a resumable development evaluation')
    run = Path(args[args.index('--run') + 1])
    device = args[args.index('--device') + 1] if '--device' in args else 'cuda'
    from research.skill_recovery.common import worker_session
    with worker_session(run, stage='dev_eval', device=device):
        return _main(args)


if __name__ == '__main__':
    raise SystemExit(main())
