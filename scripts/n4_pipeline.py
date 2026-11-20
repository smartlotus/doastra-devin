"""Bounded N4: disjoint demonstration subsets crossed with optimizer seeds.

Implements the first N4 option of reports/final_review_20260917/FINAL_REVIEW_AND_NEXT_PLAN.md,
selected because N3 (terminal COMPLETE) showed good fitting of two home
demonstrations (train probe L1 ~0.08) with poor closed-loop home success
(5/39 and 3/39). The revised research question asks under which data
realizations learning works; this experiment separates WHICH two
demonstrations (cohort) from optimizer noise (seed).

Design constraints, per the plan and OpsPipeline profile:
  * Three disjoint two-demonstration home cohorts from the frozen bundle,
    fixed by index, never selected by any evaluation outcome.
  * Two optimizer seeds per cohort, identical registered recipe.
  * A0 only, home only, fresh development seeds 83000-83039 shared across all
    runs (within-subject comparison of cohort effects).
  * CPU audit threads = 2; GPU training/evaluation strictly serial = 1.
  * 6 training runs x 1000 updates; 12 evaluations x 40 episodes = 480 episodes.
  * 8 active-hour cumulative budget; N5 and further extensions disabled.
  * Root runs/ directory only; completed N3/N2 evidence is read-only.

Cohort rotation rule (frozen here, not outcome-based): with H the
lexicographically sorted home train IDs from the bundle, cohort k takes
H[(2k) % len], H[(2k+1) % len] for k=0,1,2. This yields three pairwise
disjoint cohorts when len(H) >= 6; the launcher verifies disjointness.

Single-writer coordinator, same protection set as N3: project lock,
child pid+creation-time liveness, cumulative active budget, identity drift
refusal, STOP cleared only after validation on explicit launch/resume.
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

DEFAULT_RUN = ROOT / 'runs/n4_cohort_crossing'
CONFIG = ROOT / 'configs/n4.json'


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def plan(c):
    nodes = [{'id': 'audit', 'kind': 'cpu'}]
    for ci, cohort in enumerate(c['cohorts']):
        tag = f'c{ci}'
        for seed in c['train_seeds']:
            nodes.extend([{'id': f'train_{tag}_{seed}', 'kind': 'train', 'seed': seed, 'cohort': ci},
                          {'id': f'fit_{tag}_{seed}', 'kind': 'fit', 'seed': seed}])
            for role in ('initial', 'final'):
                nodes.append({'id': f'eval_{tag}_{seed}_{role}', 'kind': 'eval',
                              'seed': seed, 'role': role, 'cohort': ci})
    return nodes


def validate(c):
    if c['schema'] != 'n4-cohort-crossing-v1' or c['gpu_workers'] != 1:
        raise ValueError('N4 requires the registered schema and serial GPU execution')
    if c['mode'] != 'act_a0' or c['auto_n5'] or not 1 <= c['cpu_workers'] <= 2:
        raise ValueError('Mode, CPU concurrency or downstream scope differs')
    if len(c['cohorts']) != 3 or any(len(x) != 2 for x in c['cohorts']):
        raise ValueError('Three two-demonstration cohorts required')
    flat = [i for cohort in c['cohorts'] for i in cohort]
    if c['cohorts'] != [[0, 1], [2, 3], [4, 5]]:
        raise ValueError('Registered outcome-blind cohort indices differ')
    if len(set(flat)) != len(flat):
        raise ValueError('Cohorts must be disjoint subsets')
    if len(c['train_seeds']) != (1 if c.get('rehearsal') else 2) or len(set(c['train_seeds'])) != len(c['train_seeds']):
        raise ValueError('Two optimizer seeds required')
    if not 1 <= c['updates'] <= 1000 or not 1 <= c['eval_count'] <= 40:
        raise ValueError('N4 budget exceeded')
    if not 0 < c['total_active_hours'] <= 8:
        raise ValueError('Invalid budget')
    if not 1 <= c['max_steps'] <= 1000 or not 0 < c['train_hours'] <= 2 or not 0 < c['eval_hours'] <= .5:
        raise ValueError('Stage budget exceeds registered limits')
    return c


def cohort_ids(c, bundle):
    """Deterministic, outcome-blind cohort assignment from sorted home train IDs."""
    homes = sorted(i for i in bundle['train_ids'] if bundle['catalog'][i]['cell'] == 'home')
    if len(homes) < 6:
        raise ValueError('Need at least six home training demonstrations for three cohorts')
    cohorts = []
    for k, pair in enumerate(c['cohorts']):
        ids = [homes[j] for j in pair]
        if len(set(ids)) != 2:
            raise ValueError(f'Cohort {k} does not span two demonstrations')
        cohorts.append(ids)
    flat = [i for x in cohorts for i in x]
    if len(set(flat)) != len(flat):
        raise ValueError('Cohort rotation produced overlapping members')
    return cohorts


def input_identity(c):
    from spatial.runtime import code_fingerprint, resource_fingerprint
    campaign = inside(ROOT, ROOT / c['source_campaign'])
    n3 = inside(ROOT, ROOT / c['source_n3'])
    for run in (campaign, n3):
        if read_json(run / 'terminal.json')['status'] != 'COMPLETE':
            raise ValueError(f'Incomplete prerequisite: {run}')
    n3rep = read_json(n3 / 'report.json')
    if not n3rep.get('rows'):
        raise ValueError('N3 report missing; N4 motivation is not frozen')
    bundle = campaign / 'prepare/bundle.json'
    b = read_json(bundle)
    cohorts = cohort_ids(c, b)
    validation = [i for i in b['validation_ids'] if b['catalog'][i]['cell'] == 'home']
    if not validation:
        raise ValueError('Missing independent home validation')
    proposed = set(range(c['eval_seed_base'], c['eval_seed_base'] + c['eval_count']))
    dataset = inside(ROOT, Path(b['dataset']))
    if any(r['seed'] in proposed for r in read_json(dataset)['episodes']):
        raise ValueError('Evaluation seeds collide with expert seeds')
    sources = {}
    n2 = ROOT / 'runs/student_campaign_n2'
    for prior in (campaign, n2, n3):
        for p in sorted(prior.glob('*/jobs.json')):
            if any(j['seed'] in proposed for j in read_json(p)):
                raise ValueError(f'Evaluation seed collision with {p}')
            sources[str(p.relative_to(ROOT))] = file_hash(p)
    for p in (bundle, dataset, campaign / 'terminal.json', n3 / 'terminal.json',
              n3 / 'report.json'):
        sources[str(p.relative_to(ROOT))] = file_hash(p)
    need = sorted({i for x in cohorts for i in x} | set(validation))
    for i in need:
        row = b['catalog'][i]
        folder = inside(ROOT, Path(row['cache']))
        meta = read_json(folder / 'cache.json')
        sources[str((folder / 'cache.json').relative_to(ROOT))] = file_hash(folder / 'cache.json')
        for name, expected in meta['files'].items():
            if file_hash(folder / name) != expected:
                raise ValueError(f'Cache drift: {i}/{name}')
            sources[str((folder / name).relative_to(ROOT))] = expected
    files = ['scripts/n4_pipeline.py', 'scripts/n4_monitor.py', 'scripts/n4_launch.vbs',
             'configs/n4.json']
    code = code_fingerprint()
    code.update({p: file_hash(ROOT / p) for p in files})
    return {'config': c, 'code': code, 'resources': resource_fingerprint(), 'sources': sources,
            'cohorts': cohorts, 'validation_ids': validation, 'bundle': str(bundle),
            'n3_reference': {'final_train_probe_l1': [r['train_probe_l1_normalized'] for r in n3rep['rows'] if r['role'] == 'final'],
                             'home_success': [r['success'] for r in n3rep['rows'] if r['role'] == 'final']},
            'plan': plan(c)}


def checkpoint(run, tag, seed, role, c):
    step = 0 if role == 'initial' else c['updates']
    return run / f'train_{tag}_{seed}' / 'checkpoints' / f'step_{step:06d}'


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


def run_stage(run, node, manifest):
    from spatial.runtime import check_runtime
    check_runtime()
    c = manifest['config']; bundle = Path(manifest['bundle'])
    if node['kind'] == 'cpu':
        from spatial.workflow import verify_records
        prior = ROOT / c['source_n3']
        for path in sorted(prior.glob('eval_*')):
            gate = verify_records(path, read_json(path / 'jobs.json'))
            if gate['verdict'] != 'PASS':
                raise ValueError(f'N3 evidence corrupted: {path}')
        b = read_json(bundle)
        sources = {r['id']: r for r in read_json(b['dataset'])['episodes']}
        need = sorted({i for x in manifest['cohorts'] for i in x} | set(manifest['validation_ids']))
        with concurrent.futures.ThreadPoolExecutor(max_workers=c['cpu_workers']) as pool:
            audit = list(pool.map(audit_one, [(sources[i], b['catalog'][i]) for i in need]))
        write_json(run / 'audit' / 'gate.json', {'verdict': 'PASS', 'audit': audit,
                   'cohorts': manifest['cohorts']})
    elif node['kind'] == 'train':
        from spatial.student_train import train, train_spec
        cfg = train_spec()
        cfg.update(seed=node['seed'], updates=c['updates'], hours=c['train_hours'],
                   checkpoint_every=min(100, c['updates']))
        if c.get('rehearsal'):
            cfg.update(microbatch=1, accumulate=1, warmup=1)
        train(run / node['id'], bundle, manifest['cohorts'][node['cohort']], cfg,
              validation_cells=['home'])
    elif node['kind'] == 'fit':
        from spatial.student_data import CachedDataset
        from spatial.student_train import validation_l1, seed_all, verify_checkpoint
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.policies.factory import make_pre_post_processors
        tag = node['id'].split('_')[1]
        cohort = manifest['cohorts'][int(tag[1:])]
        train_data = CachedDataset(bundle, cohort)
        valid_data = CachedDataset(bundle, manifest['validation_ids'])
        rows = []
        for role in ('initial', 'final'):
            cp = checkpoint(run, tag, node['seed'], role, c); verify_checkpoint(cp)
            seed_all(node['seed'])
            policy = ACTPolicy.from_pretrained(str(cp)).to('cuda').eval()
            pre, _ = make_pre_post_processors(policy.config, pretrained_path=str(cp))
            rows.append({'role': role,
                         'train_probe_l1_normalized': validation_l1(policy, pre, train_data),
                         'validation_probe_l1_normalized': validation_l1(policy, pre, valid_data)})
            del policy, pre
            import gc, torch
            gc.collect(); torch.cuda.empty_cache()
        write_json(run / node['id'] / 'gate.json', {'verdict': 'PASS', 'metrics': rows,
                   'scope': 'four fixed observation times per trajectory'})
    else:
        from spatial.student_eval import evaluate
        from spatial.core import conditions
        evaluate(run / node['id'], checkpoint(run, node['id'].split('_')[1], node['seed'],
                 node['role'], c), conditions()[:1], [c['mode']], c['eval_seed_base'],
                 c['eval_count'], max_steps=c['max_steps'], hours=c['eval_hours'])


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
    for ci, cohort in enumerate(manifest['cohorts']):
        for seed in manifest['config']['train_seeds']:
            fit = read_json(run / f'fit_c{ci}_{seed}' / 'gate.json')['metrics']
            for f in fit:
                g = read_json(run / f'eval_c{ci}_{seed}_{f["role"]}' / 'gate.json')
                rows.append({'cohort': ci, 'cohort_ids': cohort, 'seed': seed, **f,
                             'success': g['successes'], 'valid': g['valid']})
    if not (run / 'report.json').exists():
        write_json(run / 'report.json', {'rows': rows,
                   'interpretation': 'Descriptive cohort-by-seed table only. Six runs share one '
                   'demonstration pool; cohort membership is the only manipulated factor. '
                   'No automatic N5, no significance claim from six replicates.'})
    return rows


def reconcile_budget(state, current):
    if state.get('active_since') is not None:
        state['used_seconds'] += max(0, current - state['active_since'])
    state['active_since'] = None
    return state


def child_alive(state):
    child = state.get('child')
    if not child:
        return False
    import psutil
    try:
        p = psutil.Process(child['pid'])
        return abs(p.create_time() - child['created']) < .01
    except psutil.NoSuchProcess:
        return False
    except psutil.AccessDenied:
        return True


def execute(run, config, rehearsal=False):
    from spatial.runtime import ProjectLock, check_runtime
    check_runtime()
    run = inside(ROOT, run)
    if rehearsal:
        if ROOT / '.runtime' not in run.parents:
            raise ValueError('Rehearsal must remain under .runtime')
    elif run.parent != ROOT / 'runs' or not run.name.startswith('n4_'):
        raise ValueError('Formal run must be runs/n4_*')
    with ProjectLock(run):
        identity = input_identity(validate(config))
        run.mkdir(parents=True, exist_ok=True)
        mp = run / 'manifest.json'
        if mp.exists():
            if read_json(mp) != identity:
                raise ValueError('N4 input/code/config identity drift')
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
        reserve = 5 if rehearsal else 42
        spent_disk = sum(p.stat().st_size for p in run.glob('train_*/checkpoints/**/*') if p.is_file()) / 2**30
        needed = max(3, reserve-spent_disk)
        if shutil.disk_usage(ROOT).free / 2**30 < needed:
            raise RuntimeError(f'Need {needed:.1f} GiB free for remaining checkpoints and reserve')
        stop = ROOT / 'STOP'
        if stop.exists():
            stop.unlink()  # explicit launch/resume, after lock and identity validation
        self = Path(__file__).resolve()

        def publish(status, stage='', **extra):
            write_json(run / 'heartbeat.json', {'status': status, 'stage': stage, 'updated': now(),
                       'used_seconds': s['used_seconds'], 'cap_seconds': cap, **extra}, overwrite=True)

        for node in identity['plan']:
            if stage_complete(run, node):
                continue
            if stop.exists():
                publish('PAUSED', node['id'])
                return
            if s['used_seconds'] >= cap:
                publish('BUDGET_EXHAUSTED', node['id'])
                return
            s['active_since'] = time.time()
            write_json(statepath, s, overwrite=True)
            logs = run / 'logs'; logs.mkdir(exist_ok=True)
            logpath = logs / (node['id'] + '_' + uuid.uuid4().hex + '.log')
            requested = False
            with logpath.open('xb') as log:
                child = subprocess.Popen([sys.executable, '-B', str(self),
                                          '--stage', node['id'], '--run', str(run)],
                                         cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
                import psutil
                s['child'] = {'pid': child.pid, 'created': psutil.Process(child.pid).create_time()}
                write_json(statepath, s, overwrite=True)
                try:
                    while child.poll() is None:
                        elapsed = time.time() - s['active_since']
                        if s['used_seconds'] + elapsed >= cap and not stop.exists():
                            from spatial.core import write_json as wj
                            wj(stop, {'reason': 'N4 active budget reached', 'run': str(run)})
                            requested = True
                        publish('PAUSE_REQUESTED' if stop.exists() else 'RUNNING', node['id'],
                                child_pid=child.pid, log=str(logpath),
                                active_seconds=s['used_seconds'] + elapsed)
                        time.sleep(1)
                except KeyboardInterrupt:
                    if not stop.exists():
                        from spatial.core import write_json as wj
                        wj(stop, {'reason': 'N4 coordinator interrupt'})
                    child.wait()
                finally:
                    reconcile_budget(s, time.time())
                    write_json(statepath, s, overwrite=True)
            if child.returncode != 0 or stop.exists():
                status = 'BUDGET_EXHAUSTED' if requested else 'PAUSED' if stop.exists() else 'FAILED'
                publish(status, node['id'], exit_code=child.returncode, log=str(logpath))
                return
        rows = report(run, identity)
        write_json(run / 'terminal.json', {'status': 'COMPLETE',
                   'scope': 'engineering_rehearsal' if rehearsal else 'n4_cohort_crossing',
                   'finished': now(), 'nodes': len(identity['plan']), 'auto_n5': False})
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
            raise RuntimeError('No active coordinator for this exact N4 run; no STOP written')
        if not (ROOT / 'STOP').exists():
            write_json(ROOT / 'STOP', {'reason': 'N4 user pause', 'run': str(run)})
        print('Pause requested; waiting for optimizer/episode boundary.')
        return
    if args.stage:
        m = read_json(run / 'manifest.json')
        node = next(n for n in m['plan'] if n['id'] == args.stage)
        run_stage(run, node, m)
        return
    c = read_json(CONFIG)
    if args.rehearsal:
        c.update(rehearsal=True, train_seeds=[2199], updates=2, eval_count=1,
                 eval_seed_base=99210, max_steps=3,
                 cohorts=[[0, 1], [2, 3], [4, 5]])
    if args.preflight:
        i = input_identity(validate(c))
        print(json.dumps({'verdict': 'PASS', 'nodes': len(i['plan']),
                          'cohorts': i['cohorts'], 'formal_launch': False,
                          'episodes_planned': sum(n['kind'] == 'eval' for n in i['plan']) * c['eval_count'],
                          'cpu_workers': c['cpu_workers'], 'gpu_workers': c['gpu_workers']}, indent=2))
    elif args.launch:
        execute(run, c, args.rehearsal)
    else:
        ap.error('Use --preflight, --launch, --pause or --rehearsal')


if __name__ == '__main__':
    main()
