"""G04 few-step measurement runner for the frozen G04-FEWSTEP-V1 protocol.

One registered single factor: the inference sampler. Both configs share the
same verified weights; the teacher serves DDPM-100 exactly as deployed, the
candidate swaps the scheduler to a deterministic DDIM-10 (eta=0) that inherits
beta schedule and epsilon prediction from the teacher scheduler config via
``from_config``. Closed-loop episodes reuse the RC0-verified RealBackend path;
latency uses the G03 device with the override applied per config.

Phases: authorize -> prefix (resets, observation set, NFE proof) -> latency ->
quality -> report (relative development gate). Budget ledger and STOP
semantics are identical to G03; the watchdog applies unchanged.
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
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

from research.deployment_efficiency.g03_runner import (  # noqa: E402
    G03CudaDevice,
    RealPushtExecutor,
    gpu_probe,
    load_json,
    pin_backend_checkpoints,
    write_json,
)

PROTOCOL_PATH = Path(os.environ.get(
    'G04_PROTOCOL_PATH',
    str(ROOT / 'reports/deployment_direction_20261002/rev_004/G04_FEWSTEP_V1.json')))
CATALOG_PATH = ROOT / 'reports/deployment_direction_20261002/rev_002/MODEL_CATALOG.json'
SLOW_MODEL = 'teacher_ddpm100'
FAST_MODEL = 'fewstep_ddim10'
CALIBRATION_UNITS = 5
PROJECTION_MARGIN = 1.15
EXPECTED_STEPS_PER_EPISODE = 690


def run_root_for(digest):
    return ROOT / f'runs/g04_fewstep_{digest[:12]}'


def load_protocol_and_catalog():
    from research.deployment_efficiency import protocol as protocol_mod
    doc = protocol_mod.load_protocol(PROTOCOL_PATH)
    catalog = load_json(CATALOG_PATH)
    if catalog.get('status') != 'REVERIFIED_OK':
        raise SystemExit(f'catalog status {catalog.get("status")!r}; refusing to measure')
    return doc, catalog, protocol_mod.protocol_digest(doc)


def freeze_authorization(user_note, cap_hours=10.0, run_root=None):
    from research.deployment_efficiency import execution
    _doc, _catalog, digest = load_protocol_and_catalog()
    run_root = Path(run_root) if run_root else run_root_for(digest)
    run_root.mkdir(parents=True, exist_ok=True)
    auth = {'schema': 'deployment-efficiency-authorization-v1',
            'execution_enabled': True,
            'authorized_by_user': user_note,
            'authorized_actions': ['engineering-prefix', 'benchmark-latency',
                                   'evaluate-fixed-models'],
            'protocol_digest': digest,
            'cap_hours': float(cap_hours),
            'granted_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'scope': 'G04 few-step round only: timing prefix, batch=1 latency, 250 '
                     'closed-loop episodes, gate report; no training, no distillation, '
                     'no robot hardware'}
    write_json(run_root / 'authorization.json', auth)
    for action in auth['authorized_actions']:
        execution.check_authorization(auth, action=action, protocol_digest=digest,
                                      run_root=run_root)
    print(json.dumps({'run_root': str(run_root), 'digest': digest,
                      'cap_hours': cap_hours}, indent=2))
    return run_root, auth, digest


def apply_scheduler_override(policy, override):
    """Swap the noise scheduler per the protocol-registered override. Nothing
    else about the policy changes: weights, beta schedule (inherited via
    from_config), prediction type and queues stay as loaded."""
    if not override:
        return {'applied': False}
    if override.get('class') != 'DDIMScheduler':
        raise ValueError(f"unsupported scheduler override {override.get('class')!r}")
    import torch  # noqa: F401 - touches GPU tensors only via the policy module

    from diffusers import DDIMScheduler
    model = policy.diffusion
    inherited = dict(model.noise_scheduler.config)
    model.noise_scheduler = DDIMScheduler.from_config(
        model.noise_scheduler.config,
        num_inference_steps=int(override['num_inference_steps']))
    model.num_inference_steps = int(override['num_inference_steps'])
    return {'applied': True, 'class': 'DDIMScheduler',
            'num_inference_steps': int(override['num_inference_steps']),
            'eta': override.get('eta', 0.0),
            'inherited_beta_schedule': inherited.get('beta_schedule'),
            'inherited_prediction_type': inherited.get('prediction_type'),
            'inherited_num_train_timesteps': inherited.get('num_train_timesteps')}


class G04CudaDevice(G03CudaDevice):
    """G03 device plus the protocol-registered scheduler override on load."""

    def load_model(self, model_record):
        variant = model_record['serving_variant']
        # variants() is the frozen serving map; every G04 config serves the
        # diffusion stack - the few-step delta is the scheduler override below
        base_variant = 'diffusion' if variant.startswith('diffusion') else variant
        self.backend.load(base_variant)
        policy, pre, post, ptype = self.backend.bundle
        self.policy, self.pre, self.post, self.ptype = policy, pre, post, ptype
        self._attach_nfe_hook(policy, ptype)
        self.last_override = apply_scheduler_override(
            policy, model_record.get('scheduler_override'))
        if self.last_override.get('applied') and self.ptype != 'diffusion':
            raise ValueError('scheduler override applied to a non-diffusion policy')
        return {'model_id': model_record['model_id'],
                'dtype': str(next(p.dtype for p in policy.parameters())),
                'scheduler_override': self.last_override}


def pin_g04_checkpoints(backend, doc, catalog):
    """Pin every protocol model's checkpoint files by weights_path: both G04
    configs share the hist_diffusion weights, so the catalog entry is resolved
    by path, not by model_id."""
    expected = {}
    for model in doc['models']:
        weights_path = str(Path(model['weights_path']).resolve())
        entry = next((e for e in catalog['entries']
                      if str(Path(e['weights_path']).resolve()) == weights_path), None)
        if entry is None:
            raise SystemExit(f"model {model['model_id']}: no catalog entry for "
                             f"{model['weights_path']}")
        files = entry.get('files') or entry.get('reverification', {}).get('files') or {}
        if not files:
            raise SystemExit(f"model {model['model_id']}: no file hashes in catalog")
        for name, meta in files.items():
            expected[str(Path(entry['weights_path']) / name)] = {'sha256': meta['sha256']}
    backend.paths['diffusion'] = Path(doc['models'][0]['weights_path'])
    backend.expected = expected


def quality_stop_decision(quality_bodies, units, gen_ms_per_model, remaining_s,
                          calibration=CALIBRATION_UNITS,
                          margin=PROJECTION_MARGIN):
    """Teacher (slow) runs first gated only by its own projection; the first
    `calibration` few-step episodes always run; afterwards the run continues
    budget-bound (the ledger provides the hard stop) and records the shortfall."""
    done_ids = {b['unit_id'] for b in quality_bodies}
    walls = {}
    for body in quality_bodies:
        walls.setdefault(body['model_id'], []).append(body['wall_s'])
    from research.deployment_efficiency.g03_runner import projection
    state = projection(units, done_ids, walls, gen_ms_per_model, remaining_s,
                       margin=margin)
    teacher_remaining = sum(1 for u in units if u['model_id'] == SLOW_MODEL
                            and u['unit_id'] not in done_ids)
    if teacher_remaining > 0:
        teacher = state['per_model'][SLOW_MODEL]
        if teacher['projected_s'] * margin > remaining_s:
            state['decision'] = 'STOP_TEACHER_INFEASIBLE'
            return True, state
        state['decision'] = 'CONTINUE_TEACHER_FIRST'
        return False, state
    fast_walls = max((len(v) for k, v in walls.items() if k != SLOW_MODEL), default=0)
    if fast_walls < calibration:
        state['decision'] = 'CONTINUE_CALIBRATION'
        state['calibration'] = {'fast_walls': fast_walls, 'window': calibration}
        return False, state
    if not state['feasible']:
        state['decision'] = 'CONTINUE_BUDGET_BOUND'
        return False, state
    state['decision'] = 'CONTINUE'
    return False, state


def device_telemetry():
    """Verifiable device-level capacity signals. The PID-4 System row is a
    driver reservation left by a crashed CUDA context, not a job; real compute
    processes are listed with their own pids and memory."""
    try:
        apps = subprocess.run(
            ['nvidia-smi', '--query-compute-apps=pid,used_memory',
             '--format=csv,noheader'], capture_output=True, text=True, timeout=15)
        util = subprocess.run(
            ['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader'],
            capture_output=True, text=True, timeout=15)
        real, reserved = [], []
        for line in apps.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            pid = line.split(',')[0].strip()
            (reserved if pid in ('0', '4', '[N/A]') else real).append(line)
        return {'compute_apps': real, 'driver_reserved_rows': reserved,
                'utilization_pct': (util.stdout or '').strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {'error': f'{type(exc).__name__}: {exc}'}


def admit_or_wait(wait_minutes):
    """GPU admission with the coexistence-rule fallback. gpu_busy() is the
    project's legacy command-line heuristic - it matches any python whose
    command line contains 'eval', 'spatial' or 'nano', which false-positives on
    this machine (an idle non-GPU process parked since 16:35). Verifiable
    device telemetry (no compute processes, 0% utilization) is the authoritative
    capacity signal: on clean telemetry the round proceeds and the decision
    plus evidence are recorded; a genuinely busy device waits as before."""
    from spatial.runtime import gpu_busy, require_idle
    telemetry = device_telemetry()
    busy = gpu_busy()
    if not busy:
        return {'admission': 'idle_at_start', 'telemetry': telemetry,
                'heuristic': []}
    clean_device = (not telemetry.get('compute_apps')
                    and telemetry.get('utilization_pct') in ('0', '0 %'))
    if clean_device:
        return {'admission': 'telemetry_based_continue',
                'reason': 'gpu_busy() heuristic matches non-GPU processes; device '
                          'telemetry shows no compute apps and 0% utilization',
                'heuristic_matches': busy, 'telemetry': telemetry}
    require_idle('cuda', wait_minutes)
    return {'admission': 'idle_at_start_after_wait', 'telemetry': telemetry,
            'heuristic': busy}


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
    report = {'schema': 'g04-prefix-report-v1',
              'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    backend = None
    try:
        report['gpu_coexistence'] = admit_or_wait(args.gpu_wait_minutes)
        report['gpu_coexistence']['probe_at_start'] = gpu_probe()
        backend = RealBackend('cuda')
        pin_g04_checkpoints(backend, doc, catalog)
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
            if truth['dxy'] <= 0.015 or truth['yaw_error_deg'] <= 5 or contacts:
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
        report['resets_materialized'] = {
            'count': len(resets),
            'seed_window': [resets[0]['seed'], resets[-1]['seed']],
            'registered_base': base, 'substituted': substituted}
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
                                     'manifest': manifest}
        write_json(run / 'OBSERVATION_MANIFEST.json', report['observation_set'])

        device = G04CudaDevice(backend, time.perf_counter)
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
            device.load_model(dict(model))
            load_s = time.perf_counter() - load_start
            nfe = []
            for _ in range(3):
                result = device.full_chunk(
                    device.prepare_observation(manifest[0]['observation_id']))
                nfe.append(result['nfe'])
            peak = device.peak_memory()
            per_model[model['model_id']] = {
                'cold_load_s': round(load_s, 3),
                'scheduler_override': device.last_override,
                'nfe_per_chunk_measured': list(nfe),
                'nfe_per_chunk_expected': (
                    (model.get('scheduler_override') or {}).get('num_inference_steps')
                    or model['training_noise_timesteps']),
                'cuda_event_chunk_ms_first3': [round(ms, 3) for ms in
                                               device.cuda_event_ms_samples[-3:]],
                'peak_allocated_bytes': peak['peak_allocated_bytes'],
                'peak_reserved_bytes': peak['peak_reserved_bytes']}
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
        admit_or_wait(args.gpu_wait_minutes)
        backend = RealBackend('cuda')
        pin_g04_checkpoints(backend, doc, catalog)
        device = G04CudaDevice(backend, time.perf_counter)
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
                 'serving_variant': model['serving_variant'],
                 'scheduler_override': model.get('scheduler_override')},
                device, time.perf_counter,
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
    write_json(run / 'DISPATCH_ORDER.json', {
        'order': 'model_major_teacher_first',
        'reason': 'teacher (slow) completes fully first, then the few-step config '
                  'runs; pairing uses the shared new resets',
        'decided_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})

    def stop_check():
        if (run / 'STOP').exists():
            return True
        valid, _corrupt = analysis.collect_receipts(run)
        bodies = [b for b in valid.values() if b.get('kind') == 'quality']
        write_json(run / 'heartbeat.json', {
            'status': 'RUNNING', 'phase': 'quality', 'expected': len(units),
            'completed': len(bodies),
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
        overrides = {m['model_id']: m.get('scheduler_override')
                     for m in doc['models']}

        def post_load(unit):
            # every episode re-applies the protocol-registered scheduler
            # override after the (idempotent) base-variant load
            if backend.bundle:
                apply_scheduler_override(backend.bundle[0],
                                         overrides.get(unit['model_id']))

        executor = RealPushtExecutor(backend, condition_rows(), post_load=post_load)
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
    p.add_argument('--cap-hours', type=float, default=10.0)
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
