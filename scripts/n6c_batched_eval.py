"""N6c: batched group-b diffusion evaluation - the same 20-episode estimator, about 8x faster.

Why this exists: `generate_actions` spends its 100 denoising steps on a tiny action-space
tensor, so wall time is dominated by kernel-launch latency, not arithmetic. Measured on this GPU
(.runtime/n6b_batch_probe.json, forward calls only): median 1.773 s at B=16, 2.163 s at B=32 and
3.047 s at B=64, i.e. 0.111 -> 0.068 -> 0.048 s per episode, so B episodes cost far less than B
times one. The batch-1 baseline this replaces is the measured single-worker episode time in
runs/n6b_diffusion_eval (293 s p50 for a 1000-step rollout, about 0.29 s per env-step), against
about 0.035 s per env-step for the 10-wide lockstep path implemented here.

What is identical to N6b (the batch-1 reference): the checkpoint set, job keys, condition,
episode count, env seeds, success predicate, per-step truth arrays, record and trace schema,
and the gate/analysis functions. What differs: the sampler's random numbers are drawn once for
the whole batch, so an individual episode is a fresh realization of the same estimator rather
than a bit-reproduction of the batch-1 run. `scripts/n6c_ab_check.py` must agree with that
claim before any N6c number is quoted.

All B slots are fed on every tick, including the ones that already finished: a finished slot
repeats its last observation and its returned action is discarded. The policy's internal
observation and action queues are built for one batch size and cannot be handed a smaller one
mid-rollout, so the batch dimension has to stay constant for the whole rollout. The wasted
compute is negligible because the measured latency curve is nearly flat in B.
"""
import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from spatial.core import (conditions, digest, file_hash, inside, read_json, stable_key,
                          write_json, yaw_error)

# The batch size is part of the run identity, so changing it below means a new run dir.
DEFAULT_RUN = ROOT / 'runs/n6c_batched_eval_b10'
CONFIG = ROOT / 'configs/n6c.json'
ROLE_STEPS = {'final': 'step_001000', 'initial': 'step_000000'}
EXIT_DONE, EXIT_PAUSED, EXIT_FAILED = 0, 3, 1


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def assert_budget_feasible(c):
    """Reject a wall-clock budget that cannot hold the cells it registers.

    Every premature stop in this campaign came from a budget guessed from a short rehearsal rather
    than derived from a measured per-episode cost, so a config that carries a measurement must be
    arithmetically feasible with 25 % headroom before it may run.
    """
    seconds = c.get('seconds_per_episode')
    if not seconds or c.get('rehearsal'):
        return
    nodes = len(c['arms']) * len(c['seeds']) * len(c.get('roles', ['final', 'initial']))
    need_node = c['eval_count'] * seconds
    if c['node_hours'] * 3600 < 1.25 * need_node:
        raise ValueError(f'node_hours {c["node_hours"]} cannot hold {c["eval_count"]} episodes at '
                         f'{seconds}s each plus 25% headroom')
    if c['total_hours'] * 3600 < 1.25 * nodes * need_node:
        raise ValueError(f'total_hours {c["total_hours"]} cannot hold {nodes} nodes at '
                         f'{c["eval_count"]} episodes each plus 25% headroom')


def assert_seed_window_free(c):
    """A seed base other than the registered one must prove it does not silently re-read
    committed cells. A deliberate paired design is allowed: name the run being paired with,
    declare exactly its window as your own, and give the reason."""
    base, count = c['eval_seed_base'], c['eval_count']
    if base == 85000:
        return
    audit = c.get('seed_audit')
    if not audit:
        raise ValueError('A new eval_seed_base requires seed_audit listing committed ranges')
    window = set(range(base, base + count))
    overlapping = False
    for used in audit:
        if not window & set(range(used['from'], used['to'] + 1)):
            continue
        overlapping = True
        paired = (c.get('paired_with') == used.get('run') and used.get('from') == base
                  and base + count - 1 <= used.get('to', base - 1) and bool(c.get('pairing_reason')))
        if paired:
            return
        # A disclosed overlap that names the run which committed it is not a silent re-read: the
        # reader can see exactly which cells share the resets. N6D, N6F, N7 and N8 all sit on
        # 86000-86149 by design, and refusing that would push configs to delete disclosures, which
        # is the opposite of what this check is for. An anonymous range is the thing to refuse.
        if used.get('run'):
            continue
        raise ValueError(f'Seed range overlaps audited {used["from"]}-{used["to"]} '
                         f'({used.get("cell", "?")}); name the run that committed it, or declare '
                         f'paired_with, the identical window and a pairing_reason')
    if overlapping:
        raise ValueError(f'{base}-{base + count - 1} overlaps committed windows; the paired entry must '
                         f'be declared with "run" equal to paired_with={c.get("paired_with")!r} and must '
                         'cover this whole range')


def validate(c):
    if c['schema'] != 'n6c-batched-eval-v1':
        raise ValueError('Wrong N6c schema')
    if c['source_run'] != 'runs/n6_coverage_diffusion':
        raise ValueError('N6c must evaluate the frozen N6 group-b checkpoints')
    base, count = c['eval_seed_base'], c['eval_count']
    roles = c.get('roles', ['final', 'initial'])
    assert_seed_window_free(c)
    assert_budget_feasible(c)
    if not c.get('rehearsal'):
        if c['arms'] != ['d8', 'd24'] or c['seeds'] != [4201, 4202]:
            raise ValueError('N6c arms/seeds must match the frozen N6 group b')
        if c['max_steps'] != 1000:
            raise ValueError('N6c must keep the registered 1000-step cells')
        if base == 85000:
            if count != 20 or roles != ['final', 'initial']:
                raise ValueError('N6c must keep the registered 20-episode final+initial cells')
        else:
            if not 21 <= count <= 500:
                raise ValueError('A high-power cell must hold 21-500 episodes')
            if roles not in (['final', 'initial'], ['final'], ['initial']):
                raise ValueError('roles must be final+initial, final only or initial only')
    if not 1 <= c['batch'] <= 20:
        raise ValueError('batch must be within 1-20 episodes')
    if not 1 <= c['node_hours'] <= 6 or not 1 <= c['total_hours'] <= 48:
        raise ValueError('node_hours must be 1-6, total_hours 1-48')
    if c['min_free_gib'] < 1:
        raise ValueError('min_free_gib must be at least 1')
    return c


def plan(c):
    src = inside(ROOT, ROOT / c['source_run'])
    nodes = []
    for arm in c['arms']:
        for seed in c['seeds']:
            # final first: sequential scheduler, so a cut-off run still leaves complete pairs.
            for role in c.get('roles', ['final', 'initial']):
                step = ROLE_STEPS[role]
                cp = src / f'train_b_{arm}_{seed}' / 'checkpoints' / step
                if not (cp / 'model.safetensors').is_file():
                    raise FileNotFoundError(f'Missing N6 checkpoint: {cp}')
                nodes.append({'id': f'eval_b_{arm}_{seed}_{role}', 'kind': 'eval', 'arm': arm,
                              'seed': seed, 'role': role, 'updates': int(step.split('_')[1]),
                              'checkpoint': str(cp.relative_to(ROOT)).replace('\\', '/')})
    return nodes


def input_identity(c):
    from spatial.runtime import code_fingerprint
    nodes = plan(c)
    checkpoints = {}
    for node in nodes:
        cp = inside(ROOT, ROOT / node['checkpoint'])
        for name in ('model.safetensors', 'config.json', 'checkpoint.json'):
            checkpoints[str((cp / name).relative_to(ROOT)).replace('\\', '/')] = file_hash(cp / name)
    return {'config': c, 'code': code_fingerprint(),
            'source': {'run': c['source_run'],
                       'manifest': file_hash(inside(ROOT, ROOT / c['source_run'] / 'manifest.json'))},
            'checkpoints': checkpoints, 'plan': nodes}


class BatchRollout:
    """B PushT envs driven by one shared DiffusionPolicy call per lockstep tick.

    Observation assembly, the discarded warmup call, the per-episode RNG seeding and the
    success predicate all follow spatial.backend.RealBackend.episode; see that file for the
    reference single-episode form.
    """

    def __init__(self, checkpoint, device='cuda'):
        from spatial.core import source_files
        from spatial.runtime import prepare_local_backbone
        check = source_files()
        prepare_local_backbone()
        import mujoco
        import numpy as np
        import torch
        sys.path.insert(0, str(check['env_source']))
        from env_gym_ee import PushT
        from helper import t_region_coverage
        from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
        from lerobot.policies.factory import make_pre_post_processors
        from spatial.student_train import verify_checkpoint

        self.np, self.torch, self.mj = np, torch, mujoco
        self.device = torch.device(device)
        self.coverage = t_region_coverage
        receipt = verify_checkpoint(inside(ROOT, checkpoint))
        self.checkpoint_hash = receipt['files']['model.safetensors']
        policy = DiffusionPolicy.from_pretrained(str(inside(ROOT, checkpoint))).to(self.device).eval()
        if policy.config.num_train_timesteps != 100 or policy.config.noise_scheduler_type != 'DDPM':
            raise ValueError('Expected the original 100-step DDPM checkpoint')
        policy.reset()
        meta = LeRobotDatasetMetadata(str(check['dataset'].absolute()))
        pre, post = make_pre_post_processors(policy.config, dataset_stats=meta.stats,
                                            pretrained_path=str(inside(ROOT, checkpoint)))
        self.bundle = (policy, pre, post)
        self.features = meta.features
        self.xml = str(check['xml'])
        self.PushT = PushT
        self.ee_names = {}
        self.envs = []

    def open_envs(self, count, max_steps):
        while len(self.envs) < count:
            env = self.PushT(self.xml, max_steps=max_steps)
            ee = self.mj.mj_name2id(env.model, self.mj.mjtObj.mjOBJ_BODY, 'Fixed_Jaw')
            if ee < 0:
                env.close()
                raise ValueError('Missing verified actual end-effector body Fixed_Jaw')
            self.envs.append((env, ee))

    def close(self):
        for env, _ in self.envs:
            env.close()
        self.envs = []
        import gc
        gc.collect()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()

    def place(self, env, condition):
        np = self.np
        delta = np.asarray(condition['delta'], dtype=float)
        if delta.shape != (2,) or not np.isfinite(delta).all() or np.linalg.norm(delta) > .15:
            raise ValueError('condition outside implementation envelope')
        if condition['kind'] in ('target', 'joint'):
            env.model.body_pos[env.sign_body, :2] = env.sign_home_xy + delta
        if condition['kind'] in ('object', 'joint'):
            env.data.qpos[env.t_qpos_adr:env.t_qpos_adr + 2] += delta
        self.mj.mj_forward(env.model, env.data)

    def reset_env(self, slot, condition, seed):
        env, _ = self.envs[slot]
        env.target_xy = None
        obs, _ = env.reset(seed=seed)
        self.place(env, condition)
        return env.get_observation()

    def truth(self, slot, obs):
        env, ee = self.envs[slot]
        np = self.np
        block = env.model.body('T_block').id
        target = env.sign_body
        b = env.data.xpos[block, :2].copy()
        g = env.data.xpos[target, :2].copy()
        by = np.arctan2(env.data.xmat[block, 3], env.data.xmat[block, 0])
        gy = np.arctan2(env.data.xmat[target, 3], env.data.xmat[target, 0])
        return {'block_xy': b, 'target_xy': g, 'block_yaw': float(by), 'target_yaw': float(gy),
                'ee_xy': env.data.xpos[ee, :2].copy(),
                'joint_state': np.asarray([obs[n] for n in env.act_names]),
                'dxy': float(np.linalg.norm(b - g)), 'yaw_error_deg': yaw_error(float(by), float(gy)),
                'coverage': float(self.coverage(env.model, env.data))}

    def frame(self, obs):
        from lerobot.policies.utils import build_inference_frame
        return build_inference_frame(observation=obs, ds_features=self.features, device=self.device)

    def batch_tensor(self, obs_list):
        """Preprocess each observation exactly as the batch-1 backend does, then join on dim 0.

        OBS_IMAGES is deliberately not built here: DiffusionPolicy.select_action stacks the
        camera keys itself, so leaving that to the policy keeps the batched path on the same
        code the reference path runs.
        """
        torch = self.torch
        _, pre, _ = self.bundle
        frames = [pre(self.frame(obs)) for obs in obs_list]
        merged = {}
        for key in frames[0]:
            values = [frame[key] for frame in frames]
            if all(isinstance(value, torch.Tensor) for value in values):
                merged[key] = torch.cat(values, dim=0)
            else:
                merged[key] = values[0]
        return merged

    def warmup(self, obs):
        """One discarded batch-1 call so cudnn/autotune cost never lands in a measured step."""
        policy, pre, post = self.bundle
        policy.reset()
        with self.torch.inference_mode():
            value = post(policy.select_action(pre(self.frame(obs))))
        value = value['action'] if isinstance(value, dict) else value
        return value.shape[-1]

    def step_batch(self, obs_list):
        torch = self.torch
        policy, _, post = self.bundle
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            value = post(policy.select_action(self.batch_tensor(obs_list)))
        value = value['action'] if isinstance(value, dict) else value
        actions = value.detach().cpu().numpy()
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        return actions, (time.perf_counter() - start) * 1000.0 / len(obs_list)

    def rollout(self, jobs, max_steps, progress=None):
        """Run len(jobs) episodes together; returns per-job (job, row, arrays) in job order."""
        import random
        np = self.np
        torch = self.torch
        count = len(jobs)
        self.open_envs(count, max_steps)
        obs = [self.reset_env(slot, job['condition'], job['seed']) for slot, job in enumerate(jobs)]
        self.warmup(obs[0])
        seed_base = min(job['inference_seed'] for job in jobs)
        random.seed(seed_base)
        np.random.seed(seed_base)
        torch.manual_seed(seed_base)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed_base)
        states, actions, latency, alive, initial, success = [], [], [], [], [], []
        for slot, job in enumerate(jobs):
            obs[slot] = self.reset_env(slot, job['condition'], job['seed'])
            truth = self.truth(slot, obs[slot])
            states.append([truth])
            actions.append([])
            latency.append([])
            alive.append(True)
            initial.append(truth['dxy'] <= .015 and truth['yaw_error_deg'] <= 5)
            success.append(False)
        self.bundle[0].reset()
        started = time.perf_counter()
        for step in range(max_steps):
            running = [slot for slot in range(count) if alive[slot]]
            if not running:
                break
            # Every slot is fed, so the batch dimension never changes: a policy whose internal
            # observation queues were built for B rows cannot accept B-1 rows mid-rollout.
            # Finished slots repeat their last observation and their action is discarded.
            batch, ms = self.step_batch(obs)
            for slot in running:
                action = batch[slot]
                obs[slot], _, terminated, truncated, _ = self.envs[slot][0].step(action)
                current = self.truth(slot, obs[slot])
                hit = current['dxy'] <= .015 and current['yaw_error_deg'] <= 5
                if bool(terminated) != bool(hit):
                    raise ValueError('New truth predicate differs from original')
                states[slot].append(current)
                actions[slot].append(action)
                latency[slot].append(ms)
                if hit or truncated:
                    alive[slot] = False
                    success[slot] = bool(hit)
            if progress and (step + 1) % 25 == 0:
                progress(step + 1, max_steps, sum(alive), count)
        wall = time.perf_counter() - started
        dim = actions[0][0].shape[-1] if actions[0] else self.bundle[0].config.action_dim
        out = []
        for slot, job in enumerate(jobs):
            n = len(actions[slot])
            final = states[slot][-1]
            arrays = {key: np.asarray([s[key] for s in states[slot]]) for key in states[slot][0]}
            arrays['t'] = np.arange(n + 1) * .1
            arrays['action_xy'] = np.asarray(actions[slot]) if n else np.zeros((0, dim))
            row = {'steps': n, 'success': bool(success[slot]),
                   'initial_success': bool(initial[slot]), 'valid': not bool(initial[slot]),
                   'timeout': not bool(success[slot]) and n >= max_steps, 'wall_s': wall,
                   'task_sim_time_s': n * .1, 'policy_calls': n, 'network_forward_count': None,
                   'latency_ms_p50': float(np.percentile(latency[slot], 50)) if n else 0.0,
                   'latency_ms_p95': float(np.percentile(latency[slot], 95)) if n else 0.0,
                   'policy_compute_ms': float(sum(latency[slot])),
                   'timing_scope': ('batched select_action+postprocessor+cpu_copy, amortized over '
                                    f'{count} concurrent episodes; excludes rendering/preprocessor'),
                   'final_dxy': final['dxy'],
                   'final_dx': float(final['block_xy'][0] - final['target_xy'][0]),
                   'final_dy': float(final['block_xy'][1] - final['target_xy'][1]),
                   'final_yaw_error_deg': final['yaw_error_deg'], 'coverage': final['coverage'],
                   'feasibility': 'confirmed_by_policy' if success[slot] and not initial[slot]
                   else 'unknown', 'ee_body': 'Fixed_Jaw', 'batch_size': count}
            out.append((job, row, arrays))
        return out


def evaluation_jobs(catalog, mode, seed_base, count, checkpoint_hash):
    jobs = []
    for cond in catalog:
        for seed in range(seed_base, seed_base + count):
            job = {'variant': mode, 'condition': cond, 'seed': seed, 'repeat': 0,
                   'inference_seed': 1000000 + seed, 'checkpoint_hash': checkpoint_hash}
            job['key'] = stable_key('student-eval-v1', mode, cond['id'], seed, checkpoint_hash)
            jobs.append(job)
    return jobs


def write_record(run, job, row, arrays):
    """Emit one episode exactly as spatial.workflow.run_jobs would, so the shared gate
    (verify_records) can audit batched and batch-1 runs interchangeably."""
    import hashlib
    import io

    import numpy as np
    from spatial.workflow import check_arrays
    record = run / 'episodes' / (job['key'] + '.json')
    if record.exists():
        return 'reused'
    check_arrays(arrays, row)
    row.update({'key': job['key'], 'job_hash': digest(job), 'variant': job['variant'],
                'condition': job['condition']['id'], 'kind': job['condition']['kind'],
                'delta': job['condition']['delta'], 'seed': job['seed'], 'repeat': job['repeat']})
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    raw = buf.getvalue()
    h = hashlib.sha256(raw).hexdigest()
    trace = run / 'traces' / (job['key'] + '_' + h + '.npz')
    if trace.exists():
        if file_hash(trace) != h:
            raise ValueError('Existing trace corrupted')
    else:
        from spatial.core import atomic_bytes
        atomic_bytes(trace, raw, root=ROOT)
    row['trace'] = str(trace.relative_to(run))
    row['trace_sha256'] = h
    write_json(record, row, root=ROOT)
    return 'written'


def evaluate_batched(run, node, c, progress=None):
    from spatial.analysis import report_stage
    from spatial.core import digest
    from spatial.workflow import verify_records
    node_dir = run / node['id']
    catalog = [x for x in conditions() if x['id'] == 'home']
    backend = BatchRollout(node['checkpoint'])
    jobs = evaluation_jobs(catalog, c['mode'], c['eval_seed_base'], c['eval_count'], backend.checkpoint_hash)
    identity = {'checkpoint': node['checkpoint'], 'checkpoint_hash': backend.checkpoint_hash,
                'jobs_hash': digest(jobs), 'max_steps': c['max_steps'], 'hours': c['node_hours'],
                'batch': c['batch'], 'evaluator': 'n6c-batched-v1'}
    manifest = node_dir / 'manifest.json'
    if manifest.exists():
        if read_json(manifest) != identity:
            raise ValueError('N6c evaluation identity drift')
    else:
        node_dir.mkdir(parents=True, exist_ok=True)
        write_json(manifest, identity)
    if (node_dir / 'gate.json').exists() and verify_records(node_dir, jobs)['verdict'] == 'PASS':
        backend.close()
        return read_json(node_dir / 'gate.json')
    jobs_path = node_dir / 'jobs.json'
    if jobs_path.exists():
        if read_json(jobs_path) != jobs:
            raise ValueError('N6c evaluation jobs drift')
    else:
        write_json(jobs_path, jobs)
    start = time.monotonic()
    prior = read_json(node_dir / 'elapsed.json')['seconds'] if (node_dir / 'elapsed.json').exists() else 0.
    if prior >= c['node_hours'] * 3600:
        backend.close()
        raise RuntimeError('Evaluation budget exhausted')
    pending = [j for j in jobs if not (node_dir / 'episodes' / (j['key'] + '.json')).exists()]
    written = 0
    committed = len(jobs) - len(pending)
    live = {'batch': 0, 'batch_start': start}

    def tick(step, limit, running, batch_size):
        write_json(node_dir / 'progress.json',
                   {'status': 'RUNNING', 'updated': now(), 'batch_number': live['batch'],
                    'batches': (len(pending) + c['batch'] - 1) // c['batch'],
                    'episodes_committed': committed, 'episodes_expected': len(jobs),
                    'tick': step, 'tick_limit': limit, 'episodes_running': running,
                    'batch_elapsed_s': round(time.monotonic() - live['batch_start'], 1),
                    'batch_size': batch_size}, overwrite=True)

    try:
        for offset in range(0, len(pending), c['batch']):
            if (ROOT / 'STOP').exists():
                raise Paused('STOP marker requested')
            if prior + (time.monotonic() - start) >= c['node_hours'] * 3600 - 60:
                raise Paused('Node wall budget nearly spent')
            group = pending[offset:offset + c['batch']]
            live['batch'] = offset // c['batch'] + 1
            live['batch_start'] = time.monotonic()
            results = backend.rollout(group, c['max_steps'], progress=tick)
            for job, row, arrays in results:
                if write_record(node_dir, job, row, arrays) == 'written':
                    written += 1
            committed += len(group)
            write_json(node_dir / 'heartbeat.json',
                       {'status': 'RUNNING', 'completed': len(jobs) - len(pending) + written,
                        'expected': len(jobs), 'seconds': round(prior + time.monotonic() - start, 1),
                        'batch_size': len(group)}, overwrite=True)
            if progress:
                progress(node['id'], written, len(pending))
    finally:
        backend.close()
        write_json(node_dir / 'elapsed.json',
                   {'seconds': prior + time.monotonic() - start}, overwrite=True)
    gate = verify_records(node_dir, jobs)
    if gate['verdict'] != 'PASS':
        raise ValueError('Student evaluation gate failed')
    rows = [read_json(node_dir / 'episodes' / (j['key'] + '.json')) for j in jobs]
    out = node_dir / ('analysis_' + uuid.uuid4().hex)
    report_stage(out, rows, root=ROOT, plots=False)
    gate.update(checkpoint=node['checkpoint'], analysis=str(out), jobs_hash=digest(jobs),
                evaluator='n6c-batched-v1', batch_size=c['batch'])
    write_json(node_dir / 'gate.json', gate)
    write_json(node_dir / 'heartbeat.json', {'status': 'COMPLETE', 'completed': len(jobs),
               'expected': len(jobs)}, overwrite=True)
    return gate


class Paused(Exception):
    pass


def node_gate(run, node):
    path = run / node['id'] / 'gate.json'
    return read_json(path).get('verdict') if path.exists() else None


def node_progress(run, node, expected):
    folder = run / node['id']
    done = len(list((folder / 'episodes').glob('*.json'))) if (folder / 'episodes').is_dir() else 0
    return {'node': node['id'], 'episodes_done': done, 'episodes_expected': expected,
            'elapsed_s': round(read_json(folder / 'elapsed.json')['seconds'], 1)
            if (folder / 'elapsed.json').exists() else 0., 'verdict': node_gate(run, node)}


def collect(run, identity):
    c = identity['config']
    rows = [dict(node_progress(run, n, c['eval_count']), arm=n['arm'], seed=n['seed'],
                 role=n['role'], updates=n['updates']) for n in identity['plan']]
    return {'generated': now(), 'scope': 'n6c_batched_eval', 'evaluator': 'n6c-batched-v1',
            'identity': c.get('identity', 'n6c-registered-20ep-final-initial'),
            'batch': c['batch'], 'source_run': c['source_run'], 'nodes': len(rows),
            'complete': sum(1 for r in rows if r['verdict'] == 'PASS'),
            'episodes_done': sum(r['episodes_done'] for r in rows),
            'episodes_expected': len(rows) * c['eval_count'],
            'per_node_hours': c['node_hours'], 'total_hours': c['total_hours'], 'rows': rows}


def report(run, identity):
    out = collect(run, identity)
    write_json(run / 'report.json', out, overwrite=True)
    return out


def reconcile(s):
    if s.get('active_since'):
        s['used_seconds'] += time.time() - s['active_since']
        s['active_since'] = None
    s['children'] = []
    return s


def write_status(run, status, node='', **extra):
    write_json(run / 'heartbeat.json', {'status': status, 'node': node, 'updated': now(), **extra},
               overwrite=True)


def evaluate_node_in_process(run, node, c):
    gate = evaluate_batched(run, node, c)
    print(f"COMPLETE {node['id']}: verdict={gate['verdict']} "
          f"successes={gate.get('successes')}/{gate.get('valid')}", flush=True)


FORMAL_PREFIXES = ('n6c', 'n6d', 'n6e', 'n6f')


def formal_run_path(run, prefixes=FORMAL_PREFIXES):
    """One rule for every entry point: formal runs live directly under runs/ with a known prefix.

    The comparison is a prefix test, not a first-token equality test, because the registered stage
    names carry a variant letter: N8 is one question with two arms, so its runs are
    ``n8a_schedule_isolated_b10`` and ``n8b_replicate_*_u_b10``. Requiring the whole first token to
    sit in the list would reject a name that is legal everywhere else -- the monitor, live_monitor's
    STAGE_PREFIXES and the chain registry all match on prefix -- and the failure only appeared as a
    refused launch after the wrapper had already been clicked.
    """
    run = inside(ROOT, run)
    if run.parent != ROOT / 'runs' or not run.name.startswith(prefixes):
        raise ValueError(f'Formal run must be one of {" ".join("runs/" + p + "_*" for p in prefixes)}')
    return run


def coordinator_tail(path, lines=6):
    try:
        with open(path, encoding='utf-8', errors='replace') as handle:
            return [x.rstrip() for x in handle.read().splitlines() if x.strip()][-lines:]
    except OSError:
        return ['(coordinator log unreadable)']


def fresh_heartbeat(path, before):
    """The coordinator's heartbeat, but only if this start actually wrote it.

    Presence alone proved nothing: after a failed attempt the file still said FAILED, and the
    launcher reported `RUNNING status=FAILED` and exited as if the stage had begun.
    """
    try:
        if path.stat().st_mtime <= before:
            return None
        return read_json(path)
    except (OSError, ValueError):
        return None


def heartbeat_alive(hb):
    """(alive, status) for a heartbeat the launcher has just read."""
    status = (hb or {}).get('status')
    return status not in (None, 'FAILED', 'PAUSED', 'TOTAL_BUDGET', 'NODE_BUDGET'), status


def start_detached(run, config, config_path, script=None, validator=None, prefixes=None):
    """Validate here, then spawn the coordinator with no console so it cannot be killed by
    closing a window and does not die when the launcher exits.

    prefixes is mandatory rather than defaulted to this module's own list: this helper is shared,
    so inheriting the batched runner's names silently rejected a stage that belongs to another
    runner, which is how the N7 start died twice after its own runner had already been fixed.
    """
    if prefixes is None:
        raise ValueError("start_detached needs the calling runner's FORMAL_PREFIXES")
    c = (validator or validate)(config)
    run = formal_run_path(run, prefixes)
    logs = run / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    logpath = logs / f"coordinator_{int(time.time())}.log"
    args = [sys.executable, '-u', '-B', str(script or Path(__file__).resolve()), '--launch',
            '--config', str(inside(ROOT, config_path)), '--run', str(run)]
    if c.get('workers', 1) != 1:
        raise ValueError('The detached launcher supports one worker per run only')
    flags = 0x00000008 | 0x00000200 if os.name == 'nt' else 0     # detached, new process group
    heartbeat_path = run / 'heartbeat.json'
    try:
        before = heartbeat_path.stat().st_mtime
    except OSError:
        before = 0.0
    with logpath.open('ab') as log:
        child = subprocess.Popen(args, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                 creationflags=flags)
    print(f'Coordinator pid {child.pid}, log {logpath.relative_to(ROOT)}', flush=True)
    deadline = time.time() + 120
    hb = None
    while True:
        hb = fresh_heartbeat(heartbeat_path, before)
        if hb is not None:
            break
        code = child.poll()
        if code is not None:
            break
        if time.time() > deadline:
            break
        time.sleep(3)
    alive, status = heartbeat_alive(hb)
    if alive:
        print(f"RUNNING status={status} node={hb.get('node', '-')} "
              f"budget={hb.get('used_seconds', 0.)/3600:.2f}/{c['total_hours']}h", flush=True)
        return EXIT_DONE
    print(f'NOT RUNNING (heartbeat status={status}, child exit={child.poll()}) within 120 s. '
          f'Last lines of {logpath.name}:', flush=True)
    for line in coordinator_tail(logpath):
        print('  ' + line, flush=True)
    return EXIT_FAILED


def execute(run, config, rehearsal=False):
    from spatial.runtime import ProjectLock, check_runtime
    import psutil
    check_runtime()
    run = inside(ROOT, run)
    if rehearsal:
        if ROOT / '.runtime' not in run.parents:
            raise ValueError('Rehearsal must remain under .runtime')
    else:
        run = formal_run_path(run)
    c = validate(config)
    with ProjectLock(run):
        identity = input_identity(c)
        run.mkdir(parents=True, exist_ok=True)
        mp = run / 'manifest.json'
        if mp.exists():
            if read_json(mp) != identity:
                raise ValueError('N6c input/code/config identity drift')
        else:
            write_json(mp, identity)
        statepath = run / 'state.json'
        s = read_json(statepath) if statepath.exists() else {'used_seconds': 0., 'active_since': None,
                                                            'children': []}
        for child in s.get('children', []):
            try:
                process = psutil.Process(child['pid'])
                alive = abs(process.create_time() - child['created']) < .01
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                alive = False
            if alive:
                raise RuntimeError(f"Stage child {child['pid']} is still alive; refuse duplicate GPU work")
        s['children'] = []
        cap = c['total_hours'] * 3600
        if s['used_seconds'] >= cap:
            raise RuntimeError('Total budget exhausted; no automatic extension')
        free = shutil.disk_usage(ROOT).free / 2 ** 30
        if free < c['min_free_gib']:
            raise RuntimeError(f'Need {c["min_free_gib"]} GiB free, found {free:.1f} GiB')
        stop = ROOT / 'STOP'
        if stop.exists():
            stop.unlink()  # explicit launch/resume, after lock and identity validation
        s['active_since'] = time.time()
        write_json(statepath, s, overwrite=True)
        pending = [n for n in identity['plan'] if node_gate(run, n) != 'PASS']
        reason = ''
        for node in pending:
            if stop.exists():
                reason = 'STOP'
                break
            if s['used_seconds'] + (time.time() - s['active_since']) >= cap:
                reason = 'TOTAL_BUDGET'
                break
            logs = run / 'logs'
            logs.mkdir(exist_ok=True)
            logpath = logs / f"{node['id']}_{int(time.time())}.log"
            with logpath.open('xb') as log:
                child = subprocess.Popen([sys.executable, '-u', '-B', str(Path(__file__).resolve()),
                                          '--stage', node['id'], '--run', str(run)],
                                         cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
                s['children'] = [{'pid': child.pid,
                                  'created': psutil.Process(child.pid).create_time(),
                                  'node': node['id'], 'log': str(logpath)}]
                write_json(statepath, s, overwrite=True)
                while child.poll() is None:
                    write_status(run, 'RUNNING', node['id'],
                                 used_seconds=round(s['used_seconds'] + (time.time() - s['active_since']), 1),
                                 cap_seconds=cap, batch=c['batch'],
                                 progress=node_progress(run, node, c['eval_count']))
                    time.sleep(5)
            code = child.returncode
            s = reconcile(s)
            s['active_since'] = time.time()
            write_json(statepath, s, overwrite=True)
            if code == EXIT_DONE and node_gate(run, node) == 'PASS':
                write_status(run, 'NODE_COMPLETE', node['id'])
                continue
            if code == EXIT_PAUSED:
                reason = 'STOP' if stop.exists() else 'NODE_BUDGET'
                write_status(run, 'PAUSED', node['id'], exit_code=code, reason=reason)
                break
            write_status(run, 'FAILED', node['id'], exit_code=code, log=str(logpath))
            return
        s = reconcile(s)
        write_json(statepath, s, overwrite=True)
        rows = report(run, identity)
        if rows['complete'] == len(identity['plan']):
            write_json(run / 'terminal.json', {'status': 'COMPLETE', 'scope': 'n6c_batched_eval',
                       'finished': now(), 'nodes': len(identity['plan'])}, overwrite=True)
            write_status(run, 'COMPLETE', '', used_seconds=round(s['used_seconds'], 1), **rows)
        else:
            write_status(run, 'PAUSED' if reason == 'STOP' else reason or 'INCOMPLETE', '',
                         used_seconds=round(s['used_seconds'], 1), reason=reason,
                         complete=rows['complete'], nodes=rows['nodes'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, default=DEFAULT_RUN)
    ap.add_argument('--config', type=Path, default=CONFIG)
    ap.add_argument('--preflight', action='store_true')
    ap.add_argument('--launch', action='store_true')
    ap.add_argument('--start-detached', action='store_true',
                    help='validate, spawn the coordinator with no console, and report whether it came up')
    ap.add_argument('--pause', action='store_true')
    ap.add_argument('--status', action='store_true')
    ap.add_argument('--node', help='evaluate a single node in this process (validation)')
    ap.add_argument('--stage')
    ap.add_argument('--rehearsal', action='store_true')
    ap.add_argument('--rehearsal-episodes', type=int, default=4)
    ap.add_argument('--rehearsal-steps', type=int, default=60)
    ap.add_argument('--rehearsal-batch', type=int, default=4)
    ap.add_argument('--rehearsal-arm', default='d8')
    ap.add_argument('--rehearsal-seed', type=int, default=4201)
    args = ap.parse_args()
    run = inside(ROOT, args.run)
    if args.pause:
        if not (ROOT / 'STOP').exists():
            write_json(ROOT / 'STOP', {'reason': 'N6c user pause', 'run': str(run)})
        print('Pause requested; the current batch finishes first.')
        return
    if args.stage or args.node:
        m = read_json(run / 'manifest.json')
        wanted = args.stage or args.node
        node = next(n for n in m['plan'] if n['id'] == wanted)
        c = validate(m['config'])
        try:
            evaluate_node_in_process(run, node, c)
        except Paused as exc:
            print(f'PAUSED: {exc}', flush=True)
            sys.exit(EXIT_PAUSED)
        except RuntimeError as exc:
            if 'budget' in str(exc).lower():
                print(f'PAUSED: {exc}', flush=True)
                sys.exit(EXIT_PAUSED)
            print(f'FAILED: {exc}', flush=True)
            sys.exit(EXIT_FAILED)
        except Exception:
            import traceback
            traceback.print_exc()
            sys.exit(EXIT_FAILED)
        return
    c = read_json(args.config)
    if args.rehearsal:
        c = dict(c, rehearsal=True, node_hours=1, arms=[args.rehearsal_arm],
                 seeds=[args.rehearsal_seed],
                 eval_count=args.rehearsal_episodes, max_steps=args.rehearsal_steps,
                 batch=args.rehearsal_batch)
    if args.preflight:
        i = input_identity(validate(c))
        cfg = i['config']
        out = {'verdict': 'PASS', 'identity': cfg.get('identity', 'n6c-registered-20ep-final-initial'),
               'nodes': len(i['plan']), 'roles': cfg.get('roles', ['final', 'initial']),
               'eval_count': cfg['eval_count'], 'batch': cfg['batch'],
               'seed_window': [cfg['eval_seed_base'], cfg['eval_seed_base'] + cfg['eval_count'] - 1],
               'seed_audit': cfg.get('seed_audit', []),
               'episodes_planned': len(i['plan']) * cfg['eval_count'],
               'checkpoint_files_hashed': len(i['checkpoints']),
               'per_node_hours': cfg['node_hours'], 'total_hours': cfg['total_hours'],
               'formal_launch': False}
        if cfg.get('seconds_per_episode'):
            out['estimated_wall_hours'] = round(len(i['plan']) * cfg['eval_count']
                                                * cfg['seconds_per_episode'] / 3600, 2)
        print(json.dumps(out, indent=2))
    elif args.status:
        print(json.dumps(collect(run, read_json(run / 'manifest.json')), indent=2))
    elif args.start_detached:
        sys.exit(start_detached(run, c, args.config, validator=validate,
                               prefixes=FORMAL_PREFIXES))
    elif args.launch:
        execute(run, c, args.rehearsal)
    else:
        ap.error('Use --preflight, --launch, --start-detached, --pause, --status, --node or --rehearsal')


if __name__ == '__main__':
    main()
