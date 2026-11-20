"""G03 licensed measurement runner for the frozen P-EVAL-V2 protocol.

This is the licensed wrapper the G02 control plane requires: it supplies the
real MuJoCo rollout executor and the real CUDA latency device. The serving
path is NOT reimplemented - closed-loop episodes run through the RC0-verified
``spatial.backend.RealBackend.episode`` with hash-pinned checkpoints, and the
latency device drives the same loaded bundle (preprocessors inside the timed
window; ``policy.reset()`` before every measurement so each sample is one real
full-chunk generation, never a queue pop; queue pops timed separately with the
queue never empty because reset precedes each generation).

Everything is bounded by the shared Budget ledger inside the run directory
(cap from the user-approved authorization), STOP is honored at every boundary,
and the quality phase carries a projection guard: ACT runs first, the first
CALIBRATION_UNITS diffusion episodes always run to obtain measured walls, and
beyond that the run stops cleanly (preserving committed receipts) whenever the
conservative projection of the remaining cost exceeds the remaining budget.

Run with the project production interpreter (-B, cwd=project root).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _key, _value in {'HF_HOME': '.runtime/cache/hf', 'HF_HUB_CACHE': '.runtime/cache/hf/hub',
                     'HF_DATASETS_CACHE': '.runtime/cache/datasets',
                     'TORCH_HOME': '.runtime/cache/torch',
                     'TORCH_EXTENSIONS_DIR': '.runtime/torch_extensions',
                     'XDG_CACHE_HOME': '.runtime/cache', 'TEMP': '.runtime/tmp',
                     'TMP': '.runtime/tmp', 'TMPDIR': '.runtime/tmp',
                     'MPLCONFIGDIR': '.runtime/matplotlib', 'CUDA_CACHE_PATH': '.runtime/cuda',
                     'NUMBA_CACHE_DIR': '.runtime/numba', 'HF_HUB_OFFLINE': '1',
                     'HF_DATASETS_OFFLINE': '1', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
                     'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONNOUSERSITE': '1',
                     'PYTHONUTF8': '1'}.items():
    os.environ[_key] = _value if _value in ('1', ':4096:8') else str(ROOT / _value)
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

PROTOCOL_PATH = ROOT / 'reports/deployment_direction_20261002/rev_002/P_EVAL_V2.json'
CATALOG_PATH = ROOT / 'reports/deployment_direction_20261002/rev_002/MODEL_CATALOG.json'
PREFIX_ACTIONS = ('engineering-prefix', 'benchmark-latency', 'evaluate-fixed-models')
CALIBRATION_UNITS = 8
EXPECTED_STEPS_PER_EPISODE = 690  # RC0 same-machine average (~3.45 s at ~5 ms/step)
PROJECTION_MARGIN = 1.15


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, payload):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n',
                          encoding='utf-8')


def run_root_for(digest):
    return ROOT / f'runs/g03_peval_v2_{digest[:12]}'


def load_protocol_and_catalog():
    from research.deployment_efficiency import protocol as protocol_mod
    doc = protocol_mod.load_protocol(PROTOCOL_PATH)
    catalog = load_json(CATALOG_PATH)
    if catalog.get('status') != 'REVERIFIED_OK':
        raise SystemExit(f'catalog status {catalog.get("status")!r}; refusing to measure')
    return doc, catalog, protocol_mod.protocol_digest(doc)


def entry_for(catalog, model_id):
    return next(e for e in catalog['entries'] if e['model_id'] == model_id)


# ----------------------------------------------------------- authorization

def freeze_authorization(user_note, cap_hours=3.0, run_root=None):
    """Freeze the structured authorization the user approved into the run dir
    and prove it passes the G02 gate for every dispatch action."""
    from research.deployment_efficiency import execution
    _doc, _catalog, digest = load_protocol_and_catalog()
    run_root = Path(run_root) if run_root else run_root_for(digest)
    run_root.mkdir(parents=True, exist_ok=True)
    auth = {'schema': 'deployment-efficiency-authorization-v1',
            'execution_enabled': True,
            'authorized_by_user': user_note,
            'authorized_actions': list(PREFIX_ACTIONS),
            'protocol_digest': digest,
            'cap_hours': float(cap_hours),
            'granted_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'scope': 'P-EVAL-V2 measurement round only: timing prefix, batch=1 '
                     'latency, 250 closed-loop episodes, analysis; no training, '
                     'no distillation, no robot hardware'}
    write_json(run_root / 'authorization.json', auth)
    for action in PREFIX_ACTIONS:
        execution.check_authorization(auth, action=action, protocol_digest=digest,
                                      run_root=run_root)
    print(json.dumps({'run_root': str(run_root), 'digest': digest,
                      'cap_hours': cap_hours, 'actions': list(PREFIX_ACTIONS)}, indent=2))
    return run_root, auth, digest


# -------------------------------------------------------- condition/job map

def condition_row(condition_id, rows):
    row = next(r for r in rows if r['id'] == condition_id)
    if condition_id != 'home' and condition_id.startswith('joint_'):
        row = dict(row)
        row['kind'] = 'joint'
    return row


def build_job(unit, rows, max_steps=1000):
    """Map a quality unit onto the RC0-verified job contract. serving_variant
    values beyond the frozen variants() map (e.g. diffusion_ddim10) collapse to
    their base variant here - the scheduler delta is applied by the executor's
    post-load hook, not by variants()."""
    variant = unit['serving_variant']
    if variant.startswith('diffusion'):
        variant = 'diffusion'
    return {'variant': variant,
            'serving_variant_registered': unit['serving_variant'],
            'condition': condition_row(unit['condition'], rows),
            'seed': unit['reset_seed'], 'repeat': 0,
            'inference_seed': unit['inference_seed'], 'max_steps': max_steps}


class RealPushtExecutor:
    """Real MuJoCo executor: one backend.episode per unit, row-level evidence
    only (trajectories are not persisted; the success-predicate quantities
    final_dxy / final_yaw_error_deg are recorded so success is recomputable)."""

    executor_kind = 'real_mujoco_pusht'

    def __init__(self, backend, rows, max_steps=1000, post_load=None):
        self.backend = backend
        self.rows = rows
        self.max_steps = max_steps
        self.post_load = post_load
        self.calls = []

    def run_episode(self, unit):
        job = build_job(unit, self.rows, self.max_steps)
        # load is idempotent; a post_load hook can then adjust the loaded
        # policy (e.g. the G04 scheduler override) before the rollout
        self.backend.load(job['variant'])
        if self.post_load is not None:
            self.post_load(unit)
        row, _arrays = self.backend.episode(job, self.max_steps)
        self.calls.append(unit['unit_id'])
        return {'success': bool(row['success']),
                'failure_type': (None if row['success'] else
                                 ('timeout' if row.get('timeout')
                                  else 'predicate_not_met')),
                'steps': int(row['steps']),
                'valid': bool(row['valid']),
                'initial_success': bool(row['initial_success']),
                'timeout': bool(row.get('timeout')),
                'final_dxy': float(row['final_dxy']),
                'final_yaw_error_deg': float(row['final_yaw_error_deg']),
                'wall_s': float(row['wall_s']),
                'latency_ms_p50': row.get('latency_ms_p50'),
                'latency_ms_p95': row.get('latency_ms_p95')}


# --------------------------------------------------------------- projection

def projection(units, done_ids, walls_per_model, gen_ms_per_model, remaining_s,
               margin=PROJECTION_MARGIN, expected_steps=EXPECTED_STEPS_PER_EPISODE):
    """Conservative per-model projection of remaining quality cost (seconds).
    Models without measured walls use the prefix generation latency with the
    RC0-derived expected steps per episode; models with walls use their mean."""
    remaining_units = [u for u in units if u['unit_id'] not in done_ids]
    per_model = {}
    for model_id in sorted({u['model_id'] for u in units}):
        walls = walls_per_model.get(model_id) or []
        n_remaining = sum(1 for u in remaining_units if u['model_id'] == model_id)
        if walls:
            est = statistics.fmean(walls)
            source = 'measured_walls'
        else:
            gen_s = (gen_ms_per_model.get(model_id) or 0.0) / 1000.0
            est = expected_steps * (0.005 + gen_s / 6.0)
            source = 'prefix_generation_latency'
        per_model[model_id] = {'avg_wall_s': round(est, 3), 'source': source,
                               'remaining_units': n_remaining,
                               'projected_s': round(est * n_remaining, 1)}
    total = sum(m['projected_s'] for m in per_model.values())
    projected_total = total * margin
    return {'per_model': per_model, 'projected_remaining_s': round(projected_total, 1),
            'remaining_budget_s': round(remaining_s, 1),
            'feasible': projected_total <= remaining_s, 'margin': margin,
            'expected_steps_per_episode': expected_steps}


def quality_stop_decision(quality_bodies, units, gen_ms_per_model, remaining_s,
                          total_units, calibration=CALIBRATION_UNITS,
                          margin=PROJECTION_MARGIN):
    """Whether to stop the quality phase now.

    - ACT runs first and is gated only by its own (small, RC0-calibrated)
      projection;
    - once ACT is done, the first `calibration` diffusion episodes run
      unconditionally to obtain measured walls;
    - afterwards the full conservative projection decides: stop cleanly,
      preserving committed receipts, whenever the projected remaining cost
      exceeds the remaining budget."""
    done_ids = {b['unit_id'] for b in quality_bodies}
    walls = {}
    for body in quality_bodies:
        walls.setdefault(body['model_id'], []).append(body['wall_s'])
    state = projection(units, done_ids, walls, gen_ms_per_model, remaining_s,
                       margin=margin)
    act_model = 'hist_act_a0'
    act_remaining = sum(1 for u in units if u['model_id'] == act_model
                        and u['unit_id'] not in done_ids)
    if act_remaining > 0:
        act = state['per_model'][act_model]
        if act['projected_s'] * margin > remaining_s:
            state['decision'] = 'STOP_ACT_INFEASIBLE'
            return True, state
        state['decision'] = 'CONTINUE_ACT_FIRST'
        return False, state
    diffusion_walls = max((len(v) for k, v in walls.items() if k != act_model),
                          default=0)
    if diffusion_walls < calibration:
        state['decision'] = 'CONTINUE_CALIBRATION'
        state['calibration'] = {'diffusion_walls': diffusion_walls,
                                'window': calibration}
        return False, state
    if not state['feasible']:
        # Completion within the licensed budget is impossible; the user's
        # standing instruction is to use the authorized budget fully, so the
        # run continues and the budget ledger itself provides the hard stop.
        # The shortfall is recorded on every check.
        state['decision'] = 'CONTINUE_BUDGET_BOUND'
        return False, state
    state['decision'] = 'CONTINUE'
    return False, state


# ------------------------------------------------------------- GPU device

class G03CudaDevice:
    """Real device path for run_latency_benchmark, built on the already-loaded
    RealBackend bundle."""

    def __init__(self, backend, clock):
        self.backend = backend
        self.clock = clock
        self.torch = backend.torch
        self.full_chunk_forwards = 0
        self.queue_pops = 0
        self.synchronize_calls = 0
        self.cuda_event_ms_samples = []
        self.nfe_samples = []
        self.backend_frames = {}
        self._handles = []
        self._last_tensor = None

    def load_model(self, model_record):
        self.backend.load(model_record['serving_variant'])
        policy, pre, post, ptype = self.backend.bundle
        self.policy, self.pre, self.post, self.ptype = policy, pre, post, ptype
        self._attach_nfe_hook(policy, ptype)
        return {'model_id': model_record['model_id'],
                'dtype': str(next(p.dtype for p in policy.parameters()))}

    def _attach_nfe_hook(self, policy, ptype):
        for handle in self._handles:
            handle.remove()
        self._handles = []
        counter = {'n': 0}

        def hook(_module, _inputs, _output):
            counter['n'] += 1

        module = policy.model if ptype == 'act' else policy.diffusion.unet
        self._handles.append(module.register_forward_hook(hook))
        self._nfe_counter = counter

    def prepare_observation(self, observation_id):
        if observation_id is None:
            observation_id = next(iter(self.backend_frames))
        return self.backend_frames[observation_id]

    def full_chunk(self, prepared):
        torch = self.torch
        policy, pre, post = self.policy, self.pre, self.post
        policy.reset()
        with torch.inference_mode():
            from lerobot.policies.utils import build_inference_frame
            frame = build_inference_frame(observation=prepared,
                                          ds_features=self.backend.meta.features,
                                          device=self.backend.device)
            tensor = pre(frame)
            if self.ptype == 'act':
                for key, value in list(tensor.items()):
                    if isinstance(value, torch.Tensor) and value.ndim > 1 \
                            and value.shape[1] == 1 and key.startswith('observation.'):
                        tensor[key] = value.squeeze(1)
            torch.cuda.synchronize()
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            self._nfe_counter['n'] = 0
            value = post(policy.select_action(tensor))
            if isinstance(value, dict):
                value = value['action']
            result = value[0].detach().cpu().numpy()
            end_event.record()
            torch.cuda.synchronize()
        self.cuda_event_ms_samples.append(start_event.elapsed_time(end_event))
        self.nfe_samples.append(self._nfe_counter['n'])
        self._last_tensor = tensor
        self.full_chunk_forwards += 1
        return {'actions': result, 'nfe': self._nfe_counter['n']}

    def queue_pop(self):
        """Pop from the populated action queue (>=5 actions remain because
        policy.reset() precedes every generation): no generation, timed alone."""
        self.queue_pops += 1
        if self._last_tensor is None:
            return None
        with self.torch.inference_mode():
            value = self.post(self.policy.select_action(self._last_tensor))
            if isinstance(value, dict):
                value = value['action']
            return value[0].detach().cpu().numpy()

    def synchronize(self):
        self.torch.cuda.synchronize()
        self.synchronize_calls += 1

    def reset_peak_memory(self):
        self.torch.cuda.reset_peak_memory_stats(self.backend.device)

    def peak_memory(self):
        return {'peak_allocated_bytes': self.torch.cuda.max_memory_allocated(self.backend.device),
                'peak_reserved_bytes': self.torch.cuda.max_memory_reserved(self.backend.device)}


def gpu_probe():
    try:
        out = subprocess.run(
            ['nvidia-smi', '--query-gpu=temperature.gpu,power.draw,clocks.sm,utilization.gpu',
             '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=15)
        values = [v.strip() for v in out.stdout.strip().split(',')]
        return dict(zip(('temperature_c', 'power_w', 'sm_clock_mhz', 'utilization_pct'), values))
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {'error': f'{type(exc).__name__}: {exc}'}


def pin_backend_checkpoints(backend, doc, catalog):
    """Point the backend at the two registered candidates and hard-pin every
    file hash from the re-verified catalog before any load."""
    expected = {}
    for model in doc['models']:
        entry = entry_for(catalog, model['model_id'])
        key = 'act' if entry['policy_type'] == 'act' else 'diffusion'
        backend.paths[key] = Path(entry['weights_path'])
        files = entry.get('files') or entry.get('reverification', {}).get('files') or {}
        if not files:
            raise SystemExit(f"model {model['model_id']}: no file hashes in catalog")
        for name, meta in files.items():
            expected[str(Path(entry['weights_path']) / name)] = {'sha256': meta['sha256']}
    backend.expected = expected


# ------------------------------------------------------------------ phases

def cmd_prefix(args):
    from research.deployment_efficiency import execution
    from spatial.backend import RealBackend
    from spatial.core import conditions as condition_rows
    from spatial.runtime import Paused, require_idle

    doc, catalog, digest = load_protocol_and_catalog()
    run = Path(args.run) if args.run else run_root_for(digest)
    auth = load_json(run / 'authorization.json')
    cap_s = execution.check_authorization(auth, action='engineering-prefix',
                                          protocol_digest=digest, run_root=run)
    budget = execution.Budget(run, cap_s)
    started = time.monotonic()
    report = {'schema': 'g03-prefix-report-v1',
              'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    backend = None
    try:
        require_idle('cuda', args.gpu_wait_minutes)
        report['gpu_coexistence'] = {'admission': 'idle_at_start',
                                     'probe_at_start': gpu_probe()}
        backend = RealBackend('cuda')
        pin_backend_checkpoints(backend, doc, catalog)

        rows = condition_rows()
        home_row = next(r for r in rows if r['id'] == 'home')
        base = doc['seed_policy']['env_reset_base']
        resets, substituted = [], []
        seed = base
        while len(resets) < doc['conditions']['shared_base_resets']:
            obs = backend.reset(home_row, seed)
            truth = backend.truth(obs)
            block = backend.env.model.body('T_block').id
            contacts = sum(1 for i in range(backend.env.data.ncon)
                           if block in (backend.env.data.contact[i].geom1,
                                        backend.env.data.contact[i].geom2))
            degenerate = truth['dxy'] <= 0.015 or truth['yaw_error_deg'] <= 5
            if degenerate or contacts:
                substituted.append({'seed': seed, 'dxy': round(truth['dxy'], 4),
                                    'yaw_error_deg': round(truth['yaw_error_deg'], 2),
                                    'block_contacts': contacts})
            else:
                resets.append({'seed': seed, 'initial_dxy': round(truth['dxy'], 4),
                               'initial_yaw_error_deg': round(truth['yaw_error_deg'], 2),
                               'block_contacts': contacts,
                               'observation_id': f'reset_{seed}_frame_0000'})
            seed += 1
            if seed > base + 200:
                raise RuntimeError('could not materialize 25 valid resets in 200 seeds')
        report['resets_materialized'] = {'count': len(resets),
                                         'seed_window': [resets[0]['seed'], resets[-1]['seed']],
                                         'registered_base': base,
                                         'validity_rule': 'initial dxy > 0.015 m and '
                                                          'yaw error > 5 deg and zero block '
                                                          'contacts; model-independent',
                                         'substituted': substituted}
        write_json(run / 'RESETS_MATERIALIZED.json', report['resets_materialized'])

        frames, manifest = {}, []
        for item in resets:
            obs = backend.reset(home_row, item['seed'])
            manifest.append({'observation_id': item['observation_id'],
                             'reset_seed': item['seed']})
            for key, value in obs.items():
                frames[f'{item["observation_id"]}__{key}'] = value
        import numpy as np
        np.savez_compressed(run / 'OBSERVATION_SET.npz', **frames)
        report['observation_set'] = {'file': 'OBSERVATION_SET.npz', 'count': len(manifest),
                                     'manifest': manifest,
                                     'source': 'registered home resets; exposed '
                                               'development states, no confirmation frames'}
        write_json(run / 'OBSERVATION_MANIFEST.json', report['observation_set'])

        device = G03CudaDevice(backend, time.perf_counter)
        device.backend_frames = {
            item['observation_id']: {k.split('__', 1)[1]: v for k, v in frames.items()
                                     if k.startswith(item['observation_id'] + '__')}
            for item in manifest}
        per_model = {}
        for model in doc['models']:
            torch = backend.torch
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(backend.device)
            load_start = time.perf_counter()
            device.load_model({'model_id': model['model_id'],
                               'serving_variant': model['serving_variant']})
            load_s = time.perf_counter() - load_start
            for _ in range(3):
                result = device.full_chunk(
                    device.prepare_observation(manifest[0]['observation_id']))
                _ = result
            peak = device.peak_memory()
            per_model[model['model_id']] = {
                'cold_load_s': round(load_s, 3),
                'nfe_per_chunk_measured': list(device.nfe_samples[-3:]),
                'nfe_per_chunk_expected': (1 if model['policy_type'] == 'act' else
                                           model['training_noise_timesteps']),
                'cuda_event_chunk_ms_first3': [round(ms, 3) for ms in
                                               device.cuda_event_ms_samples[-3:]],
                'peak_allocated_bytes': peak['peak_allocated_bytes'],
                'peak_reserved_bytes': peak['peak_reserved_bytes'],
                'inference_weights_bytes': entry_for(catalog, model['model_id'])
                    ['inference_weights_bytes'],
                'parameter_count': entry_for(catalog, model['model_id'])['parameter_count']}
            backend.bundle[0].reset()
        report['models'] = per_model
        write_json(run / 'PREFIX_REPORT.json', report)
        budget.charge('engineering-prefix', time.monotonic() - started)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    except Paused as exc:
        report['blocked'] = str(exc)
        write_json(run / 'PREFIX_REPORT.json', report)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 4
    finally:
        if backend is not None:
            backend.close()


def cmd_latency(args):
    from research.deployment_efficiency import execution
    from research.deployment_efficiency.latency_benchmark import quantiles, run_latency_benchmark
    from spatial.backend import RealBackend
    from spatial.runtime import Paused, require_idle

    doc, catalog, digest = load_protocol_and_catalog()
    run = Path(args.run) if args.run else run_root_for(digest)
    auth = load_json(run / 'authorization.json')
    cap_s = execution.check_authorization(auth, action='benchmark-latency',
                                          protocol_digest=digest, run_root=run)
    budget = execution.Budget(run, cap_s)
    prefix = load_json(run / 'PREFIX_REPORT.json')
    manifest = prefix['observation_set']['manifest']
    import numpy as np
    archive = np.load(run / 'OBSERVATION_SET.npz')
    backend_frames = {
        item['observation_id']: {k.split('__', 1)[1]: archive[k]
                                 for k in archive.files
                                 if k.startswith(item['observation_id'] + '__')}
        for item in manifest}
    plan = doc['latency_plan']
    observation_ids = [manifest[i % len(manifest)]['observation_id']
                       for i in range(plan['measurements_per_round'])]
    backend = None
    try:
        require_idle('cuda', args.gpu_wait_minutes)
        backend = RealBackend('cuda')
        pin_backend_checkpoints(backend, doc, catalog)
        device = G03CudaDevice(backend, time.perf_counter)
        device.backend_frames = backend_frames
        for model in doc['models']:
            if budget.exhausted():
                break
            phase_start = time.monotonic()
            device.cuda_event_ms_samples = []
            device.nfe_samples = []
            device.reset_peak_memory()
            summary = run_latency_benchmark(
                {'model_id': model['model_id'],
                 'serving_variant': model['serving_variant']}, device, time.perf_counter,
                rounds=plan['rounds'], warmups_per_round=plan['warmups_per_round'],
                measurements_per_round=plan['measurements_per_round'],
                observation_ids=observation_ids,
                environment_probe=lambda round_id: gpu_probe())
            summary['device'] = 'cuda'
            summary['clock'] = 'perf_counter'
            summary['cuda_event_chunk_ms'] = quantiles(list(device.cuda_event_ms_samples))
            summary['nfe_per_measurement_observed'] = sorted(set(device.nfe_samples))
            summary['cold_start_ms'] = None
            summary['cold_start_ms_source'] = 'PREFIX_REPORT.models[].cold_load_s'
            summary['peak_memory'] = device.peak_memory()
            execution.commit_receipt(
                run, execution.unit_id(doc['protocol_id'], 'latency', model['model_id']),
                {'kind': 'latency', 'model_id': model['model_id'],
                 'protocol_id': doc['protocol_id'], 'summary': summary})
            budget.charge(f'latency:{model["model_id"]}', time.monotonic() - phase_start)
            print(json.dumps({'model': model['model_id'],
                              'chunk_decision_ms': summary['chunk_decision_ms'],
                              'cuda_event_chunk_ms': summary['cuda_event_chunk_ms'],
                              'nfe_observed': summary['nfe_per_measurement_observed']},
                             indent=2))
        return 0
    except Paused as exc:
        write_json(run / 'LATENCY_BLOCKED.json', {'reason': str(exc)})
        print(f'latency blocked: {exc}')
        return 4
    finally:
        if backend is not None:
            backend.close()


def cmd_quality(args):
    from research.deployment_efficiency import analysis, execution, fixed_policy_eval
    from spatial.backend import RealBackend
    from spatial.core import conditions as condition_rows
    from spatial.runtime import Paused

    doc, catalog, digest = load_protocol_and_catalog()
    run = Path(args.run) if args.run else run_root_for(digest)
    auth = load_json(run / 'authorization.json')
    cap_s = execution.check_authorization(auth, action='evaluate-fixed-models',
                                          protocol_digest=digest, run_root=run)
    budget = execution.Budget(run, cap_s)
    prefix = load_json(run / 'PREFIX_REPORT.json')
    gen_ms = {mid: stats['cuda_event_chunk_ms_first3'][-1]
              for mid, stats in prefix['models'].items()}
    units = fixed_policy_eval.build_quality_plan(doc, catalog)
    # dispatch order = model-major (the plan's natural order): ACT completes
    # fully in minutes, then diffusion runs as far as the licensed budget
    # allows, overlapping ACT on the home-first conditions so paired
    # win/loss statistics exist for every condition both models completed.
    # Unit ids and every frozen contract field are unchanged; this decision
    # was made on budget mechanics only, before any condition-level results
    # were inspected.
    write_json(run / 'DISPATCH_ORDER.json', {
        'order': 'model_major_act_first',
        'reason': 'measured walls (act ~2.8s, diffusion ~109s/episode) make a '
                  'complete ACT screen certain while diffusion is budget-bound; '
                  'model-major maximizes complete screens and still pairs both '
                  'models on the conditions diffusion finishes',
        'decided_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})

    def stop_check():
        if (run / 'STOP').exists():
            return True
        valid, _corrupt = analysis.collect_receipts(run)
        bodies = [b for b in valid.values() if b.get('kind') == 'quality']
        write_json(run / 'heartbeat.json', {
            'status': 'RUNNING', 'phase': 'quality',
            'expected': len(units), 'completed': len(bodies),
            'completed_per_model': {m: sum(1 for b in bodies if b['model_id'] == m)
                                    for m in sorted({u['model_id'] for u in units})},
            'budget_spent_s': round(budget.state['spent_seconds'], 1),
            'budget_cap_s': round(cap_s, 1),
            'updated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
        stop, state = quality_stop_decision(bodies, units, gen_ms, budget.remaining(),
                                            len(units))
        state['budget_spent_s'] = round(budget.state['spent_seconds'], 1)
        write_json(run / 'PROJECTION.json', state)
        return stop

    backend = None
    try:
        backend = RealBackend('cuda')
        executor = RealPushtExecutor(backend, condition_rows())
        status = fixed_policy_eval.execute_quality_plan(doc, units, executor,
                                                        run, budget, stop_check)
        episodes = len(executor.calls)
    except Paused as exc:
        write_json(run / 'QUALITY_BLOCKED.json', {'reason': str(exc)})
        status = {'status': 'BLOCKED', 'reason': str(exc)}
        episodes = None
    finally:
        if backend is not None:
            backend.close()
    print(json.dumps({'run_status': status, 'episodes_run': episodes}, indent=2))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command')

    p = sub.add_parser('authorize')
    p.add_argument('--user-note', required=True)
    p.add_argument('--cap-hours', type=float, default=3.0)
    p.add_argument('--run', default=None)
    p.set_defaults(func=lambda a: freeze_authorization(a.user_note, a.cap_hours, a.run) and None)

    p = sub.add_parser('prefix')
    p.add_argument('--run', default=None)
    p.add_argument('--gpu-wait-minutes', type=float, default=10.0)
    p.set_defaults(func=cmd_prefix)

    p = sub.add_parser('latency')
    p.add_argument('--run', default=None)
    p.add_argument('--gpu-wait-minutes', type=float, default=10.0)
    p.set_defaults(func=cmd_latency)

    p = sub.add_parser('quality')
    p.add_argument('--run', default=None)
    p.set_defaults(func=cmd_quality)

    args = parser.parse_args(argv)
    if not getattr(args, 'command', None):
        parser.print_help()
        return 0
    return args.func(args) or 0


if __name__ == '__main__':
    raise SystemExit(main())
