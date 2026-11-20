"""N6 coordinator: spatial-coverage arms (ACT) and a same-data Diffusion replication.

Two bounded extensions in one run, sharing one lock, one budget, one TUI and one
evaluation pool. Groups:
  * group `a` (ACT)      : arms tgt5s / tgt5f / cov13, bundles from `scripts/n6_data.py`
  * group `b` (diffusion): arms d8 / d24 over the frozen N5 bundle and N5 nested prefixes
Science scope, arm construction and reading rules live in `docs/N6_PLAN.md`.

Node kinds: `audit` (CPU source/cache verification), `train` (ACT or diffusion),
`fit` (frozen initial/final probes), `eval` (multi-condition rollout evaluation).
GPU work is serial; evaluation nodes run up to `eval_workers` concurrently.

Identity freeze before any GPU work: config, code, resources, both bundles, the
expert dataset, every referenced cache file and every prior jobs.json are hashed
into the run manifest. Evaluation uses a wrapper around the verified
`student_eval.evaluate` because that function assigns the checkpoint to
`backend.paths["act"]`; diffusion checkpoints must be assigned to
`backend.paths["diffusion"]`.
"""
import argparse
import concurrent.futures
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from spatial.core import inside, read_json, write_json, file_hash

DEFAULT_RUN = ROOT / 'runs/n6_coverage_diffusion'
CONFIG = ROOT / 'configs/n6.json'
N5_BUNDLE = 'runs/student_campaign_20260910_095428_89133ce2/prepare/bundle.json'
N6_PREPARE = 'runs/n6_prepare'
EVAL_CELLS_A = ('home', 'target_x_p020', 'target_y_m020', 'object_x_p020', 'object_y_m020',
                'joint_x_p020', 'joint_y_m020')


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def arms_of(c, spec):
    """group a: arm -> (bundle, ids selector); group b: arm -> (bundle, prefix size)."""
    if spec['group'] == 'a':
        return {arm: {'bundle': f'{N6_PREPARE}/bundle_{arm}.json'} for arm in spec['arms']}
    return {arm: {'bundle': N5_BUNDLE, 'prefix': int(arm[1:])} for arm in spec['arms']}


def plan(c):
    nodes = [{'id': 'audit', 'kind': 'cpu', 'deps': []}]
    for gi, spec in enumerate(c['groups']):
        g = spec['group']
        for arm in spec['arms']:
            for seed in spec['seeds']:
                nodes.append({'id': f'train_{g}_{arm}_{seed}', 'kind': 'train', 'group': g,
                              'arm': arm, 'seed': seed, 'deps': []})
                nodes.append({'id': f'fit_{g}_{arm}_{seed}', 'kind': 'fit', 'group': g,
                              'arm': arm, 'seed': seed, 'deps': [f'train_{g}_{arm}_{seed}']})
                for role in ('initial', 'final'):
                    nodes.append({'id': f'eval_{g}_{arm}_{seed}_{role}', 'kind': 'eval', 'group': g,
                                  'arm': arm, 'seed': seed, 'role': role,
                                  'deps': [f'fit_{g}_{arm}_{seed}']})
    return nodes


def next_launches(done, failed, running, plan_nodes, eval_workers):
    """Pure scheduler, identical policy to N5: one non-eval node at a time."""
    if failed:
        return []
    run_ids = {r['id'] for r in running}
    gpu_busy = any(r['kind'] != 'eval' for r in running)
    eval_free = eval_workers - sum(1 for r in running if r['kind'] == 'eval')
    launches = []
    if not gpu_busy:
        for n in plan_nodes:
            if n['id'] in done or n['id'] in run_ids or n['kind'] == 'eval':
                continue
            if all(d in done for d in n['deps']):
                launches.append(n)
                break
    for n in plan_nodes:
        if eval_free <= 0:
            break
        if n['kind'] != 'eval' or n['id'] in done or n['id'] in run_ids:
            continue
        if all(d in done for d in n['deps']):
            launches.append(n)
            eval_free -= 1
    return launches


def validate(c):
    if c['schema'] != 'n6-coverage-diffusion-v1' or c['gpu_workers'] != 1:
        raise ValueError('N6 requires the registered schema and serial GPU execution')
    if not 1 <= c['cpu_workers'] <= 2 or c.get('eval_workers', 1) not in (1, 2):
        raise ValueError('CPU/eval concurrency outside registration')
    if c['auto_n7']:
        raise ValueError('Downstream scope must be disabled')
    groups = c['groups']
    if len(groups) != 2 or [g['group'] for g in groups] != ['a', 'b']:
        raise ValueError('Two groups (a: ACT coverage, b: diffusion) required')
    for g in groups:
        if len(g['seeds']) != (1 if c.get('rehearsal') else 2) or len(set(g['seeds'])) != len(g['seeds']):
            raise ValueError('Two optimizer seeds per group required')
    if not c.get('rehearsal'):
        if groups[0]['arms'] != ['tgt5s', 'tgt5f', 'cov13'] or groups[1]['arms'] != ['d8', 'd24']:
            raise ValueError('Registered outcome-blind arm list differs')
        if groups[1]['doses'] != [8, 24]:
            raise ValueError('Diffusion arms must reuse the N5 dose prefixes')
    if not 1 <= c['updates'] <= 1000 or not 1 <= c['eval_count_b'] <= 40 or not 1 <= c['eval_count_a'] <= 16:
        raise ValueError('N6 budget exceeded')
    if type(c['checkpoint_every']) is not int or not 1 <= c['checkpoint_every'] <= c['updates']:
        raise ValueError('Checkpoint interval must be within the update budget')
    if not 0 < c['total_active_hours'] <= 8:
        raise ValueError('Invalid budget')
    if not 1 <= c['max_steps'] <= 1000 or not 0 < c['train_hours'] <= 3 or not 0 < c['eval_hours'] <= 1:
        raise ValueError('Stage budget exceeds registered limits')
    return c


def n5_prefix_ids(bundle, size, cells=None):
    """The N5 nested-prefix rule, recomputed for identity comparison."""
    homes = sorted(i for i in bundle['train_ids'] if bundle['catalog'][i]['cell'] == 'home')
    if len(homes) < size:
        raise ValueError(f'Need at least {size} home training demonstrations')
    return homes[:size]


def arm_ids(c, bundles):
    out = {}
    for spec in c['groups']:
        g = spec['group']
        for arm in spec['arms']:
            if g == 'a':
                out[f'{g}_{arm}'] = list(bundles[arm]['train_ids'])
            else:
                out[f'{g}_{arm}'] = n5_prefix_ids(bundles[N5_BUNDLE], int(arm[1:]))
    return out


def eval_conditions(c, group):
    from spatial.core import conditions
    allc = {x['id']: x for x in conditions()}
    cells = EVAL_CELLS_A if group == 'a' else ('home',)
    try:
        return [allc[x] for x in cells]
    except KeyError as exc:
        raise ValueError(f'Unknown evaluation condition: {exc}')


def input_identity(c):
    from spatial.runtime import code_fingerprint, resource_fingerprint
    campaign = inside(ROOT, ROOT / c['source_campaign'])
    n3 = inside(ROOT, ROOT / c['source_n3'])
    n4 = inside(ROOT, ROOT / c['source_n4'])
    n5 = inside(ROOT, ROOT / c['source_n5'])
    for run in (campaign, n3, n4, n5):
        if read_json(run / 'terminal.json')['status'] != 'COMPLETE':
            raise ValueError(f'Incomplete prerequisite: {run}')
    if not read_json(n4 / 'report.json').get('rows') or not read_json(n5 / 'report.json').get('rows'):
        raise ValueError('N4/N5 reports missing; N6 motivation is not frozen')
    bundle_n5 = inside(ROOT, ROOT / N5_BUNDLE)
    bundle_paths = {}
    for spec in c['groups']:
        if spec['group'] != 'a':
            continue
        for arm in spec['arms']:
            path = inside(ROOT, ROOT / f'{N6_PREPARE}/bundle_{arm}.json')
            if not path.exists():
                raise ValueError(f'Missing prepared arm bundle: {path} (run scripts/n6_data.py)')
            bundle_paths[arm] = path
    bundle_paths[N5_BUNDLE] = bundle_n5
    bundles = {k: read_json(v) for k, v in bundle_paths.items()}
    b5 = bundles[N5_BUNDLE]
    ids = arm_ids(c, bundles)
    # evaluation seeds: two disjoint ranges, audited against every prior jobs.json
    proposed = set(range(c['eval_seed_base_a'], c['eval_seed_base_a'] + c['eval_count_a']))
    proposed |= set(range(c['eval_seed_base_b'], c['eval_seed_base_b'] + c['eval_count_b']))
    dataset = inside(ROOT, Path(b5['dataset']))
    if any(r['seed'] in proposed for r in read_json(dataset)['episodes']):
        raise ValueError('Evaluation seeds collide with expert seeds')
    sources = {}
    n2 = ROOT / 'runs/student_campaign_n2'
    for prior in (campaign, n2, n3, n4, n5):
        for p in sorted(prior.glob('*/jobs.json')):
            if any(j['seed'] in proposed for j in read_json(p)):
                raise ValueError(f'Evaluation seed collision with {p}')
            sources[str(p.relative_to(ROOT))] = file_hash(p)
    for p in (dataset, campaign / 'terminal.json', n3 / 'terminal.json', n3 / 'report.json',
              n4 / 'terminal.json', n4 / 'report.json', n5 / 'terminal.json', n5 / 'report.json',
              bundle_n5):
        if p.exists():
            sources[str(p.relative_to(ROOT))] = file_hash(p)
    for spec in c['groups']:
        if spec['group'] != 'a':
            continue
        for arm in spec['arms']:
            p = ROOT / f'{N6_PREPARE}/bundle_{arm}.json'
            sources[str(p.relative_to(ROOT))] = file_hash(p)
            sources[str((ROOT / f'{N6_PREPARE}/arm_{arm}.json').relative_to(ROOT))] = \
                file_hash(ROOT / f'{N6_PREPARE}/arm_{arm}.json')
    need = sorted({i for v in ids.values() for i in v} | set(b5['validation_ids']))
    for i in need:
        row = b5['catalog'].get(i)
        if row is None:
            for b in bundles.values():
                if i in b['catalog']:
                    row = b['catalog'][i]
                    break
        folder = inside(ROOT, Path(row['cache']))
        meta = read_json(folder / 'cache.json')
        sources[str((folder / 'cache.json').relative_to(ROOT))] = file_hash(folder / 'cache.json')
        for name, expected in meta['files'].items():
            if file_hash(folder / name) != expected:
                raise ValueError(f'Cache drift: {i}/{name}')
            sources[str((folder / name).relative_to(ROOT))] = expected
    files = ['scripts/n6_pipeline.py', 'scripts/n6_data.py', 'scripts/n6_diffusion.py',
             'scripts/n6_monitor.py', 'scripts/n6_launch.vbs', 'configs/n6.json']
    code = code_fingerprint()
    code.update({p: file_hash(ROOT / p) for p in files})
    return {'config': c, 'code': code, 'resources': resource_fingerprint(), 'sources': sources,
            'arms': {k: v for k, v in sorted(ids.items())},
            'bundles': {k: file_hash(v) for k, v in sorted(bundle_paths.items())},
            'n5_reference': [r for r in read_json(n5 / 'report.json')['rows'] if r['role'] == 'final'],
            'n4_reference': [r['success'] for r in read_json(n4 / 'report.json')['rows'] if r['role'] == 'final'],
            'plan': plan(c)}


def arm_members(manifest, key):
    arms = manifest['arms']
    return arms[key]


def checkpoint(run, node, c):
    step = 0 if node['role'] == 'initial' else c['updates']
    return run / f"train_{node['group']}_{node['arm']}_{node['seed']}" / 'checkpoints' / f'step_{step:06d}'


def audit_one(task):
    import numpy as np
    source, row = task
    folder = inside(ROOT, Path(row['cache']))
    source_path = inside(ROOT, Path(source['path']))
    if file_hash(source_path) != source['sha256']:
        raise ValueError('Expert source hash mismatch')
    with np.load(source_path, allow_pickle=False) as raw:
        for key in ('cam_top', 'cam_side', 'joint_state', 'action_xy'):
            arr = np.load(folder / (key + '.npy'), mmap_mode='r')
            for t in (0, row['frames'] // 2, row['frames'] - 1):
                expected = raw[key][t]
                if key not in ('cam_top', 'cam_side'):
                    expected = expected.astype(np.float32)
                if not np.array_equal(arr[t], expected):
                    raise ValueError(f'Cache/source misaligned: {row["id"]}/{key}/{t}')
    return {'id': row['id'], 'scope': 'frame alignment at three positions'}


def evaluate_student(run, checkpoint_path, catalog, modes, seed_base, count, max_steps, hours):
    """Copy of student_eval.evaluate with the checkpoint assigned to the policy's own
    backend path (`act` or `diffusion`) instead of the hard-coded `act`."""
    from spatial.student_eval import evaluation_jobs
    from spatial.workflow import run_jobs, verify_records
    from spatial.analysis import report_stage
    from spatial.core import digest, variants
    from spatial.student_train import verify_checkpoint
    from spatial.backend import RealBackend
    run = inside(ROOT, run); run.mkdir(parents=True, exist_ok=True)
    checkpoint_path = inside(ROOT, checkpoint_path)
    receipt = verify_checkpoint(checkpoint_path)
    cp_hash = receipt['files']['model.safetensors']
    jobs = evaluation_jobs(catalog, modes, seed_base, count, cp_hash)
    from spatial.runtime import code_fingerprint
    identity = {'checkpoint': str(checkpoint_path), 'checkpoint_hash': cp_hash,
                'jobs_hash': digest(jobs), 'max_steps': max_steps, 'hours': hours,
                'code': code_fingerprint()}
    if (run / 'manifest.json').exists():
        if read_json(run / 'manifest.json') != identity:
            raise ValueError('Evaluation identity drift')
    else:
        write_json(run / 'manifest.json', identity)
    if (run / 'jobs.json').exists():
        if read_json(run / 'jobs.json') != jobs:
            raise ValueError('Evaluation jobs drift')
    else:
        write_json(run / 'jobs.json', jobs)
    if (run / 'gate.json').exists():
        if verify_records(run, jobs)['verdict'] != 'PASS':
            raise ValueError('Evaluation records corrupt')
        return read_json(run / 'gate.json')
    prior = read_json(run / 'elapsed.json')['seconds'] if (run / 'elapsed.json').exists() else 0.
    if prior >= hours * 3600:
        raise RuntimeError('Evaluation budget exhausted')
    start = time.monotonic()
    backend = RealBackend('cuda')
    try:
        for mode in modes:
            ptype = variants()[mode]['type']
            backend.paths[ptype] = checkpoint_path
        backend.expected = {str(checkpoint_path / name): {'sha256': h}
                            for name, h in receipt['files'].items()}
        backend.expected[str(checkpoint_path / 'checkpoint.json')] = \
            {'sha256': file_hash(checkpoint_path / 'checkpoint.json')}

        def emit(job, rows):
            seconds = prior + time.monotonic() - start
            write_json(run / 'elapsed.json', {'seconds': seconds}, overwrite=True)
            write_json(run / 'heartbeat.json',
                       {'status': 'RUNNING', 'completed': len(rows), 'expected': len(jobs),
                        'seconds': seconds, 'variant': job['variant'],
                        'condition': job['condition']['id'], 'seed': job['seed']}, overwrite=True)
            print(f"student-eval {run.name}: {len(rows)}/{len(jobs)} {job['variant']} "
                  f"{job['condition']['id']}", flush=True)

        rows = run_jobs(run, jobs, backend, max_steps, hours * 3600 - prior, root=ROOT, progress=emit)
        gate = verify_records(run, jobs)
        if gate['verdict'] != 'PASS':
            raise ValueError('Student evaluation gate failed')
        out = run / ('analysis_' + uuid.uuid4().hex)
        report_stage(out, rows, root=ROOT, plots=False)
        gate.update(checkpoint=str(checkpoint_path), analysis=str(out), jobs_hash=digest(jobs))
        write_json(run / 'gate.json', gate)
        write_json(run / 'heartbeat.json', {'status': 'COMPLETE', 'completed': len(jobs),
                   'expected': len(jobs), 'seconds': prior + time.monotonic() - start}, overwrite=True)
        return gate
    finally:
        backend.close()
        write_json(run / 'elapsed.json', {'seconds': prior + time.monotonic() - start}, overwrite=True)


def run_stage(run, node, manifest):
    from spatial.runtime import check_runtime
    check_runtime()
    c = manifest['config']
    if node['kind'] == 'cpu':
        from spatial.workflow import verify_records
        prior = ROOT / c['source_n5']
        for path in sorted(prior.glob('eval_*')):
            if verify_records(path, read_json(path / 'jobs.json'))['verdict'] != 'PASS':
                raise ValueError(f'N5 evidence corrupted: {path}')
        b5 = read_json(ROOT / N5_BUNDLE)
        sources = {r['id']: r for r in read_json(b5['dataset'])['episodes']}
        bundles = {}
        for spec in c['groups']:
            if spec['group'] != 'a':
                continue
            for arm in spec['arms']:
                bundles[arm] = read_json(ROOT / N6_PREPARE / f'bundle_{arm}.json')
        bundles[N5_BUNDLE] = b5
        ids = arm_ids(c, bundles)
        need = sorted({i for v in ids.values() for i in v} | set(b5['validation_ids']))
        tasks = []
        for i in need:
            row = sources.get(i)
            if row is None:
                raise ValueError(f'Episode not in expert dataset: {i}')
            tasks.append((row, b5['catalog'].get(i) or next(b['catalog'][i] for b in bundles.values()
                                                            if i in b['catalog'])))
        with concurrent.futures.ThreadPoolExecutor(max_workers=c['cpu_workers']) as pool:
            audit = list(pool.map(audit_one, tasks))
        write_json(run / 'audit' / 'gate.json', {'verdict': 'PASS', 'audit': audit,
                   'arms': {k: len(v) for k, v in ids.items()}})
        return
    g, arm, seed = node['group'], node['arm'], node['seed']
    bundle = ROOT / (f'{N6_PREPARE}/bundle_{arm}.json' if g == 'a' else N5_BUNDLE)
    if node['kind'] == 'train':
        if g == 'a':
            from spatial.student_train import train, train_spec
            cfg = train_spec()
            cfg.update(seed=seed, updates=c['updates'], hours=c['train_hours'],
                       checkpoint_every=min(c['checkpoint_every'], c['updates']))
            if c.get('rehearsal'):
                cfg.update(microbatch=1, accumulate=1, warmup=1)
            train(run / node['id'], bundle, arm_members(manifest, f'{g}_{arm}'), cfg)
        else:
            import n6_diffusion as nd
            cfg = nd.diffusion_spec()
            cfg.update(seed=seed, updates=c['updates'], hours=c['train_hours'],
                       checkpoint_every=min(c['checkpoint_every'], c['updates']))
            if c.get('rehearsal'):
                cfg.update(microbatch=1, accumulate=1, warmup=1)
            nd.train_diffusion(run / node['id'], bundle, arm_members(manifest, f'{g}_{arm}'), cfg)
    elif node['kind'] == 'fit':
        from spatial.student_train import seed_all, verify_checkpoint
        if g == 'a':
            from spatial.student_train import validation_l1
            from spatial.student_data import CachedDataset
            from lerobot.policies.act.modeling_act import ACTPolicy
        else:
            import n6_diffusion as nd
            from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
            # Diffusion observes two frames; the ACT single-frame batch would trip the
            # n_obs_steps assertion inside generate_actions.
            CachedDataset = nd.DiffusionBatchDataset
        from lerobot.policies.factory import make_pre_post_processors
        train_data = CachedDataset(bundle, arm_members(manifest, f'{g}_{arm}'))
        valid_data = CachedDataset(bundle, [i for i in read_json(bundle)['validation_ids']])
        rows = []
        for role in ('initial', 'final'):
            node_view = {'id': node['id'], 'group': g, 'arm': arm, 'seed': seed, 'role': role}
            cp = checkpoint(run, node_view, c)
            verify_checkpoint(cp)
            seed_all(seed)
            if g == 'a':
                policy = ACTPolicy.from_pretrained(str(cp)).to('cuda').eval()
            else:
                policy = DiffusionPolicy.from_pretrained(str(cp)).to('cuda').eval()
            pre, _ = make_pre_post_processors(policy.config, pretrained_path=str(cp))
            probe = validation_l1 if g == 'a' else nd.probe_l1
            rows.append({'role': role,
                         'train_probe_l1_normalized': probe(policy, pre, train_data),
                         'validation_probe_l1_normalized': probe(policy, pre, valid_data)})
            del policy, pre
            import gc, torch
            gc.collect(); torch.cuda.empty_cache()
        write_json(run / node['id'] / 'gate.json', {'verdict': 'PASS', 'metrics': rows,
                   'policy': 'act' if g == 'a' else 'diffusion',
                   'scope': 'four fixed observation times per trajectory'})
    else:
        node_view = {'group': g, 'arm': arm, 'seed': seed, 'role': node['role']}
        cp = checkpoint(run, node_view, c)
        if g == 'a':
            evaluate_student(run / node['id'], cp, eval_conditions(c, 'a'), ['act_a0'],
                             c['eval_seed_base_a'], c['eval_count_a'], max_steps=c['max_steps'],
                             hours=c['eval_hours'])
        else:
            evaluate_student(run / node['id'], cp, eval_conditions(c, 'b'), ['diffusion'],
                             c['eval_seed_base_b'], c['eval_count_b'], max_steps=c['max_steps'],
                             hours=c['eval_hours'])


def stage_complete(run, node):
    p = run / node['id']
    if node['kind'] == 'train':
        if not (p / 'terminal.json').exists():
            return False
        from spatial.student_train import verify_checkpoint
        t = read_json(p / 'terminal.json')
        if t['status'] != 'COMPLETE':
            return False
        verify_checkpoint(Path(t['last_checkpoint']))
        return True
    if not (p / 'gate.json').exists():
        return False
    if read_json(p / 'gate.json')['verdict'] != 'PASS':
        raise ValueError('Failed gate')
    if node['kind'] == 'eval':
        from spatial.workflow import verify_records
        if verify_records(p, read_json(p / 'jobs.json'))['verdict'] != 'PASS':
            raise ValueError(f'Corrupt committed evaluation: {p}')
    return True


def report(run, manifest):
    rows = []
    for spec in manifest['config']['groups']:
        g = spec['group']
        for arm in spec['arms']:
            for seed in spec['seeds']:
                fit = read_json(run / f'fit_{g}_{arm}_{seed}' / 'gate.json')['metrics']
                evals = {}
                for role in ('initial', 'final'):
                    evals[role] = read_json(run / f'eval_{g}_{arm}_{seed}_{role}' / 'gate.json')
                for f in fit:
                    rows.append({'group': g, 'policy': 'act' if g == 'a' else 'diffusion',
                                 'arm': arm, 'seed': seed, **f,
                                 'success': evals[f['role']]['successes'],
                                 'valid': evals[f['role']]['valid'],
                                 'cells': len({i for i in evals[f['role']].get('conditions', [])})
                                 if evals[f['role']].get('conditions') else None})
    if not (run / 'report.json').exists():
        write_json(run / 'report.json', {'rows': rows,
                   'interpretation': 'Descriptive two-group table only. Group a contrasts cell '
                   'coverage and volume at fixed recipe; group b contrasts policy class at the two '
                   'N5 dose levels that mattered. Two seeds per arm, no significance claim. '
                   'Fixed updates means effective epochs differ between arms where data volume '
                   'differs. No automatic N7.'})
    return rows


def reconcile_budget(state, current):
    if state.get('active_since') is not None:
        state['used_seconds'] += max(0, current - state['active_since'])
    state['active_since'] = None
    return state


def child_alive(state):
    children = state.get('children') or ([state['child']] if state.get('child') else [])
    for child in children:
        import psutil
        try:
            p = psutil.Process(child['pid'])
            if abs(p.create_time() - child['created']) < .01:
                return True
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied:
            return True
    return False


def execute(run, config, rehearsal=False):
    from spatial.runtime import ProjectLock, check_runtime
    check_runtime()
    run = inside(ROOT, run)
    if rehearsal:
        if ROOT / '.runtime' not in run.parents:
            raise ValueError('Rehearsal must remain under .runtime')
    elif run.parent != ROOT / 'runs' or not run.name.startswith('n6_'):
        raise ValueError('Formal run must be runs/n6_*')
    with ProjectLock(run):
        identity = input_identity(validate(config))
        run.mkdir(parents=True, exist_ok=True)
        mp = run / 'manifest.json'
        if mp.exists():
            if read_json(mp) != identity:
                raise ValueError('N6 input/code/config identity drift')
        else:
            write_json(mp, identity)
        if (run / 'terminal.json').exists():
            for node in identity['plan']:
                if not stage_complete(run, node):
                    raise ValueError('Incomplete terminal evidence')
            return
        statepath = run / 'state.json'
        s = read_json(statepath) if statepath.exists() else {'used_seconds': 0., 'active_since': None}
        if child_alive(s):
            raise RuntimeError('Previous stage child is still alive; refuse duplicate GPU work')
        reconcile_budget(s, time.time())
        cap = config['total_active_hours'] * 3600
        write_json(statepath, s, overwrite=statepath.exists())
        if s['used_seconds'] >= cap:
            raise RuntimeError('Total budget exhausted; no automatic extension')
        import shutil
        reserve = 5 if rehearsal else 20
        spent = sum(p.stat().st_size for p in run.glob('train_*/checkpoints/**/*') if p.is_file()) / 2 ** 30
        needed = max(3, reserve - spent)
        if shutil.disk_usage(ROOT).free / 2 ** 30 < needed:
            raise RuntimeError(f'Need {needed:.1f} GiB free for remaining checkpoints and reserve')
        stop = ROOT / 'STOP'
        if stop.exists():
            stop.unlink()  # explicit launch/resume, after lock and identity validation
        self = Path(__file__).resolve()
        eval_workers = config.get('eval_workers', 1)
        s['active_since'] = time.time()
        write_json(statepath, s, overwrite=True)
        running = []
        done = {n['id'] for n in identity['plan'] if stage_complete(run, n)}
        failure = None
        stop_seen = False
        import psutil

        def publish(status, stage='', **extra):
            write_json(run / 'heartbeat.json', {'status': status, 'stage': stage, 'updated': now(),
                       'used_seconds': s['used_seconds'], 'cap_seconds': cap, **extra}, overwrite=True)

        def persist_children():
            s['children'] = [{'pid': r['proc'].pid, 'created': r['created'],
                              'node': r['node']['id']} for r in running]
            write_json(statepath, s, overwrite=True)

        def spawn(node):
            logs = run / 'logs'; logs.mkdir(exist_ok=True)
            logpath = logs / (node['id'] + '_' + uuid.uuid4().hex + '.log')
            log = logpath.open('xb')
            child = subprocess.Popen([sys.executable, '-B', str(self),
                                      '--stage', node['id'], '--run', str(run)],
                                     cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
            running.append({'node': node, 'proc': child, 'log': log, 'logpath': str(logpath),
                            'created': psutil.Process(child.pid).create_time()})
            persist_children()

        def reap():
            nonlocal failure
            for r in list(running):
                if r['proc'].poll() is None:
                    continue
                running.remove(r)
                r['log'].close()
                persist_children()
                if r['proc'].returncode != 0:
                    if failure is None:
                        failure = (r['node']['id'], f'exit {r["proc"].returncode}')
                    continue
                try:
                    if stage_complete(run, r['node']):
                        done.add(r['node']['id'])
                    elif failure is None:
                        failure = (r['node']['id'], 'gate')
                except ValueError as exc:
                    if failure is None:
                        failure = (r['node']['id'], str(exc))

        try:
            while True:
                reap()
                pending_stop = stop.exists()
                if pending_stop:
                    stop_seen = True
                elapsed = max(0., time.time() - (s['active_since'] or time.time()))
                budget_out = s['used_seconds'] + elapsed >= cap
                if running and budget_out and not stop.exists():
                    from spatial.core import write_json as wj
                    wj(stop, {'reason': 'N6 active budget reached', 'run': str(run)})
                    stop_seen = True
                if failure is not None and not running:
                    reconcile_budget(s, time.time()); write_json(statepath, s, overwrite=True)
                    publish('FAILED', failure[0], exit_code=str(failure[1]), active=[])
                    return
                if not running and stop_seen:
                    reconcile_budget(s, time.time()); write_json(statepath, s, overwrite=True)
                    publish('BUDGET_EXHAUSTED' if budget_out else 'PAUSED', '', active=[])
                    return
                if not running and budget_out:
                    reconcile_budget(s, time.time()); write_json(statepath, s, overwrite=True)
                    publish('BUDGET_EXHAUSTED', '', active=[])
                    return
                if not running and all(n['id'] in done for n in identity['plan']):
                    break
                launched = 0
                for node in next_launches(done, failure is not None,
                                          [r['node'] for r in running], identity['plan'], eval_workers):
                    if stop_seen or pending_stop or budget_out:
                        break
                    spawn(node); launched += 1
                if not running and not launched and failure is None and not stop_seen and not budget_out:
                    reconcile_budget(s, time.time()); write_json(statepath, s, overwrite=True)
                    publish('BLOCKED', '', active=[], note='dependency deadlock')
                    return
                gpu_node = next((r['node']['id'] for r in running if r['node']['kind'] != 'eval'), '')
                publish('PAUSE_REQUESTED' if stop.exists() else 'RUNNING', gpu_node,
                        active=[r['node']['id'] for r in running],
                        active_seconds=s['used_seconds'] + elapsed)
                time.sleep(1)
        except KeyboardInterrupt:
            if not stop.exists():
                from spatial.core import write_json as wj
                wj(stop, {'reason': 'N6 coordinator interrupt'})
            for r in running:
                r['proc'].wait()
            reconcile_budget(s, time.time()); write_json(statepath, s, overwrite=True)
            publish('PAUSED', '', active=[])
            return
        reconcile_budget(s, time.time()); write_json(statepath, s, overwrite=True)
        rows = report(run, identity)
        write_json(run / 'terminal.json', {'status': 'COMPLETE',
                   'scope': 'engineering_rehearsal' if rehearsal else 'n6_coverage_diffusion',
                   'finished': now(), 'nodes': len(identity['plan']), 'auto_n7': False,
                   'eval_workers': eval_workers})
        publish('COMPLETE', 'report', rows=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, default=DEFAULT_RUN)
    ap.add_argument('--preflight', action='store_true')
    ap.add_argument('--launch', action='store_true')
    ap.add_argument('--pause', action='store_true')
    ap.add_argument('--rehearsal', action='store_true')
    ap.add_argument('--stage')
    args = ap.parse_args()
    run = inside(ROOT, args.run)
    if args.pause:
        from spatial.control import process_alive
        lock = ROOT / '.runtime/campaign.lock'
        owner = read_json(lock) if lock.exists() else {}
        if owner.get('run') != str(run) or not process_alive(owner):
            raise RuntimeError('No active coordinator for this exact N6 run; no STOP written')
        if not (ROOT / 'STOP').exists():
            write_json(ROOT / 'STOP', {'reason': 'N6 user pause', 'run': str(run)})
        print('Pause requested; waiting for optimizer/episode boundary.')
        return
    if args.stage:
        m = read_json(run / 'manifest.json')
        node = next(n for n in m['plan'] if n['id'] == args.stage)
        run_stage(run, node, m)
        return
    c = read_json(CONFIG)
    if args.rehearsal:
        c.update(rehearsal=True, updates=2, eval_count_a=1, eval_count_b=1,
                 eval_seed_base_a=99410, eval_seed_base_b=99510, max_steps=3,
                 checkpoint_every=2,
                 groups=[{'group': 'a', 'arms': ['tgt5s'], 'seeds': [4199]},
                         {'group': 'b', 'arms': ['d8'], 'seeds': [4299], 'doses': [8]}])
    if args.preflight:
        i = input_identity(validate(c))
        print(json.dumps({'verdict': 'PASS', 'nodes': len(i['plan']),
                          'arms': {k: len(v) for k, v in i['arms'].items()},
                          'eval_workers': c.get('eval_workers', 1),
                          'episodes_planned_a': sum(1 for n in i['plan'] if n['kind'] == 'eval' and n['group'] == 'a') * c['eval_count_a'] * len(EVAL_CELLS_A),
                          'episodes_planned_b': sum(1 for n in i['plan'] if n['kind'] == 'eval' and n['group'] == 'b') * c['eval_count_b'],
                          'formal_launch': False}, indent=2))
    elif args.launch:
        execute(run, c, args.rehearsal)
    else:
        ap.error('Use --preflight, --launch, --pause or --rehearsal')


if __name__ == '__main__':
    main()
