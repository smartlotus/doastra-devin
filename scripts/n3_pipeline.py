"""Bounded N3 calibration; one coordinator owns state, GPU stages are serial."""
import argparse
import concurrent.futures
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from spatial.core import inside, read_json, write_json, file_hash, digest

DEFAULT_RUN = ROOT / 'runs/n3_learning_calibration'
CONFIG = ROOT / 'configs/n3.json'


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def plan(c):
    nodes = [{'id': 'audit', 'kind': 'cpu'}]
    for seed in c['train_seeds']:
        nodes.extend([{'id': f'train_{seed}', 'kind': 'train', 'seed': seed},
                      {'id': f'fit_{seed}', 'kind': 'fit', 'seed': seed}])
        for role in ('initial', 'final'):
            nodes.append({'id': f'eval_{seed}_{role}', 'kind': 'eval', 'seed': seed, 'role': role})
    return nodes


def validate(c):
    if c['schema'] != 'n3-learning-calibration-v1' or c['gpu_workers'] != 1:
        raise ValueError('N3 requires the registered schema and serial GPU execution')
    if c['mode'] != 'act_a0' or c['auto_n4'] or not 1 <= c['cpu_workers'] <= 2:
        raise ValueError('Mode, CPU concurrency or downstream scope differs')
    if len(c['train_seeds']) not in (1, 2) or len(set(c['train_seeds'])) != len(c['train_seeds']):
        raise ValueError('Invalid optimizer seeds')
    if not 1 <= c['updates'] <= 1000 or not 1 <= c['eval_count'] <= 40:
        raise ValueError('Calibration budget exceeded')
    if not 0 < c['total_active_hours'] <= 8 or not 1 <= c['max_steps'] <= 1000:
        raise ValueError('Invalid budget')
    return c


def input_identity(c):
    from spatial.runtime import code_fingerprint, resource_fingerprint
    campaign = inside(ROOT, ROOT / c['source_campaign'])
    n2 = inside(ROOT, ROOT / c['source_n2'])
    for run in (campaign, n2):
        if read_json(run / 'terminal.json')['status'] != 'COMPLETE':
            raise ValueError(f'Incomplete prerequisite: {run}')
    bundle = campaign / 'prepare/bundle.json'
    b = read_json(bundle)
    ids = sorted(i for i in b['train_ids'] if b['catalog'][i]['cell'] == 'home')[:c['home_demonstrations']]
    if len(ids) != c['home_demonstrations'] or len(ids) != 2:
        raise ValueError('Two home training demonstrations required')
    validations = [i for i in b['validation_ids'] if b['catalog'][i]['cell'] == 'home']
    if not validations:
        raise ValueError('Missing independent home validation')
    proposed = set(range(c['eval_seed_base'], c['eval_seed_base'] + c['eval_count']))
    sources = {}
    for run in (campaign, n2):
        for p in sorted(run.glob('*/jobs.json')):
            jobs = read_json(p)
            if any(j['seed'] in proposed for j in jobs):
                raise ValueError(f'Evaluation seed collision with {p}')
            sources[str(p.relative_to(ROOT))] = file_hash(p)
    dataset = inside(ROOT, Path(b['dataset']))
    episodes = read_json(dataset)['episodes']
    if any(r['seed'] in proposed for r in episodes):
        raise ValueError('Evaluation seeds collide with expert seeds')
    for p in (bundle, dataset, campaign/'terminal.json', n2/'terminal.json', n2/'n2_contrasts.csv'):
        sources[str(p.relative_to(ROOT))] = file_hash(p)
    for i in ids + validations:
        row = b['catalog'][i]
        folder = inside(ROOT, Path(row['cache']))
        meta = read_json(folder/'cache.json')
        sources[str((folder/'cache.json').relative_to(ROOT))] = file_hash(folder/'cache.json')
        for name, expected in meta['files'].items():
            if file_hash(folder/name) != expected:
                raise ValueError(f'Cache drift: {i}/{name}')
            sources[str((folder/name).relative_to(ROOT))] = expected
    files = ['scripts/n3_pipeline.py', 'scripts/n3_monitor.py', 'scripts/n3_launch.vbs', 'configs/n3.json']
    code = code_fingerprint()
    code.update({p: file_hash(ROOT/p) for p in files})
    return {'config': c, 'code': code, 'resources': resource_fingerprint(), 'sources': sources, 'ids': ids,
            'validation_ids': validations, 'bundle': str(bundle), 'plan': plan(c)}


def checkpoint(run, seed, role, c):
    step = 0 if role == 'initial' else c['updates']
    return run/f'train_{seed}/checkpoints/step_{step:06d}'


def audit_one(task):
    import numpy as np
    source, row = task
    folder = inside(ROOT, Path(row['cache']))
    with np.load(source['path'], allow_pickle=False) as raw:
        for key in ('cam_top', 'cam_side', 'joint_state', 'action_xy'):
            arr = np.load(folder/(key+'.npy'), mmap_mode='r')
            for t in (0, row['frames']//2, row['frames']-1):
                expected = raw[key][t]
                if key not in ('cam_top', 'cam_side'):
                    expected = expected.astype(np.float32)
                if not np.array_equal(arr[t], expected):
                    raise ValueError(f'Cache/source alignment differs: {row["id"]}/{key}/{t}')
    return {'id': row['id'], 'samples': [0, row['frames']//2, row['frames']-1],
            'scope': 'source-to-cache frame alignment; not physical timing proof'}


def run_stage(run, node, manifest):
    from spatial.runtime import check_runtime
    check_runtime()
    c = manifest['config']; bundle = Path(manifest['bundle'])
    if node['kind'] == 'cpu':
        from spatial.workflow import verify_records
        n2 = ROOT/c['source_n2']
        for path in sorted(n2.glob('eval_*')):
            gate = verify_records(path, read_json(path/'jobs.json'))
            if gate['verdict'] != 'PASS' or gate['observed'] != 100:
                raise ValueError(f'N2 evidence verification failed: {path}')
        b = read_json(bundle)
        sources = {r['id']: r for r in read_json(b['dataset'])['episodes']}
        ids = manifest['ids'] + manifest['validation_ids']
        with concurrent.futures.ThreadPoolExecutor(max_workers=c['cpu_workers']) as pool:
            audit = list(pool.map(audit_one, [(sources[i], b['catalog'][i]) for i in ids]))
        from spatial.student_data import CachedDataset
        dataset = CachedDataset(bundle, manifest['ids'])
        batch = dataset.batch([(0, dataset.rows[0]['frames']-1)], 'cpu')
        if batch['action_is_pad'][0].tolist() != [False] + [True]*15:
            raise ValueError('Trailing action mask differs')
        write_json(run/'audit/gate.json', {'verdict': 'PASS', 'audit': audit,
                   'n2_traces_verified': 1800, 'padding_last_frame': 'PASS'})
    elif node['kind'] == 'train':
        from spatial.student_train import train, train_spec
        cfg = train_spec()
        cfg.update(seed=node['seed'], updates=c['updates'], hours=c['train_hours'],
                   checkpoint_every=min(100, c['updates']))
        if c.get('rehearsal'):
            cfg.update(microbatch=1, accumulate=1, warmup=1)
        train(run/node['id'], bundle, manifest['ids'], cfg, validation_cells=['home'])
    elif node['kind'] == 'fit':
        from spatial.student_data import CachedDataset
        from spatial.student_train import validation_l1, seed_all, verify_checkpoint
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.policies.factory import make_pre_post_processors
        train_data = CachedDataset(bundle, manifest['ids'])
        valid_data = CachedDataset(bundle, manifest['validation_ids'])
        rows = []
        for role in ('initial', 'final'):
            cp = checkpoint(run, node['seed'], role, c); verify_checkpoint(cp)
            seed_all(node['seed'])
            policy = ACTPolicy.from_pretrained(str(cp)).to('cuda').eval()
            pre, _ = make_pre_post_processors(policy.config, pretrained_path=str(cp))
            rows.append({'role': role, 'train_probe_l1_normalized': validation_l1(policy, pre, train_data),
                         'validation_probe_l1_normalized': validation_l1(policy, pre, valid_data)})
            del policy, pre
            import gc, torch
            gc.collect(); torch.cuda.empty_cache()
        write_json(run/node['id']/'gate.json', {'verdict': 'PASS', 'metrics': rows,
                   'scope': 'four fixed observation times per trajectory; not exhaustive fitting proof'})
    else:
        from spatial.student_eval import evaluate
        from spatial.core import conditions
        evaluate(run/node['id'], checkpoint(run, node['seed'], node['role'], c),
                 conditions()[:1], [c['mode']], c['eval_seed_base'], c['eval_count'],
                 max_steps=c['max_steps'], hours=c['eval_hours'])


def stage_complete(run, node):
    p = run/node['id']
    if node['kind'] == 'train':
        if not (p/'terminal.json').exists(): return False
        from spatial.student_train import verify_checkpoint
        t = read_json(p/'terminal.json')
        if t['status'] != 'COMPLETE': return False
        verify_checkpoint(Path(t['last_checkpoint']))
        return True
    if not (p/'gate.json').exists(): return False
    if read_json(p/'gate.json')['verdict'] != 'PASS': raise ValueError('Failed gate')
    if node['kind'] == 'eval':
        from spatial.workflow import verify_records
        if verify_records(p, read_json(p/'jobs.json'))['verdict'] != 'PASS':
            raise ValueError(f'Corrupt committed evaluation: {p}')
    return True


def report(run, manifest):
    rows = []
    for seed in manifest['config']['train_seeds']:
        fit = read_json(run/f'fit_{seed}/gate.json')['metrics']
        for f in fit:
            g = read_json(run/f'eval_{seed}_{f["role"]}/gate.json')
            rows.append({'seed': seed, **f, 'success': g['successes'], 'valid': g['valid']})
    if not (run/'report.json').exists():
        write_json(run/'report.json', {'rows': rows, 'interpretation': 'Descriptive calibration only. No automatic N4 or threshold-based retraining.'})
    return rows


def reconcile_budget(state, current):
    # A crashed coordinator conservatively charges the whole unaccounted interval.
    if state.get('active_since') is not None:
        state['used_seconds'] += max(0, current-state['active_since'])
    state['active_since'] = None
    return state


def child_alive(state):
    child = state.get('child')
    if not child: return False
    import psutil
    try:
        p = psutil.Process(child['pid'])
        return abs(p.create_time()-child['created']) < .01
    except psutil.NoSuchProcess: return False
    except psutil.AccessDenied: return True


def execute(run, config, rehearsal=False):
    from spatial.runtime import ProjectLock, check_runtime
    check_runtime()
    run = inside(ROOT, run)
    if rehearsal:
        if ROOT/'.runtime' not in run.parents: raise ValueError('Rehearsal must remain under .runtime')
    elif run.parent != ROOT/'runs' or not run.name.startswith('n3_'):
        raise ValueError('Formal run must be runs/n3_*')
    with ProjectLock(run):
        identity = input_identity(validate(config))
        run.mkdir(parents=True, exist_ok=True)
        mp = run/'manifest.json'
        if mp.exists():
            if read_json(mp) != identity: raise ValueError('N3 input/code/config identity drift')
        else: write_json(mp, identity)
        if (run/'terminal.json').exists():
            for node in identity['plan']:
                if not stage_complete(run, node): raise ValueError('Incomplete terminal evidence')
            return
        statepath = run/'state.json'
        s = read_json(statepath) if statepath.exists() else {'used_seconds': 0., 'active_since': None}
        if child_alive(s):
            raise RuntimeError('Previous stage child is still alive; refuse duplicate GPU work')
        reconcile_budget(s, time.time())
        cap = config['total_active_hours']*3600
        write_json(statepath, s, overwrite=statepath.exists())
        if s['used_seconds'] >= cap: raise RuntimeError('Total budget exhausted; no automatic extension')
        stop = ROOT/'STOP'
        if stop.exists(): stop.unlink()  # explicit launch/resume, after lock and identity validation
        def publish(status, stage='', **extra):
            write_json(run/'heartbeat.json', {'status': status, 'stage': stage, 'updated': now(),
                       'used_seconds': s['used_seconds'], 'cap_seconds': cap, **extra}, overwrite=True)
        for node in identity['plan']:
            if stage_complete(run, node): continue
            if stop.exists(): publish('PAUSED', node['id']); return
            if s['used_seconds'] >= cap: publish('BUDGET_EXHAUSTED', node['id']); return
            s['active_since'] = time.time(); write_json(statepath, s, overwrite=True)
            logs = run/'logs'; logs.mkdir(exist_ok=True)
            logpath = logs/(node['id']+'_'+uuid.uuid4().hex+'.log')
            requested = False
            with logpath.open('xb') as log:
                child = subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()),
                         '--stage', node['id'], '--run', str(run)], cwd=ROOT,
                         stdin=subprocess.DEVNULL, stdout=log, stderr=log)
                import psutil
                s['child'] = {'pid': child.pid, 'created': psutil.Process(child.pid).create_time()}
                write_json(statepath, s, overwrite=True)
                try:
                    while child.poll() is None:
                        elapsed = time.time()-s['active_since']
                        if s['used_seconds']+elapsed >= cap and not stop.exists():
                            write_json(stop, {'reason': 'N3 active budget reached', 'run': str(run)})
                            requested = True
                        publish('PAUSE_REQUESTED' if stop.exists() else 'RUNNING', node['id'],
                                child_pid=child.pid, log=str(logpath), active_seconds=s['used_seconds']+elapsed)
                        time.sleep(1)
                except KeyboardInterrupt:
                    if not stop.exists(): write_json(stop, {'reason': 'N3 coordinator interrupt'})
                    child.wait()
                finally:
                    reconcile_budget(s, time.time()); write_json(statepath, s, overwrite=True)
            if child.returncode != 0 or stop.exists():
                status = 'BUDGET_EXHAUSTED' if requested else 'PAUSED' if stop.exists() else 'FAILED'
                publish(status, node['id'], exit_code=child.returncode, log=str(logpath))
                return
        rows = report(run, identity)
        write_json(run/'terminal.json', {'status': 'COMPLETE', 'scope': 'engineering_rehearsal' if rehearsal else 'n3_calibration',
                   'finished': now(), 'nodes': len(identity['plan']), 'auto_n4': False})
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
        lock = ROOT/'.runtime/campaign.lock'
        owner = read_json(lock) if lock.exists() else {}
        if owner.get('run') != str(run) or not process_alive(owner):
            raise RuntimeError('No active coordinator for this exact N3 run; no STOP written')
        if not (ROOT/'STOP').exists(): write_json(ROOT/'STOP', {'reason': 'N3 user pause', 'run': str(run)})
        print('Pause requested; waiting for optimizer/episode boundary.'); return
    if args.stage:
        m = read_json(run/'manifest.json')
        node = next(n for n in m['plan'] if n['id'] == args.stage)
        run_stage(run, node, m); return
    c = read_json(CONFIG)
    if args.rehearsal:
        c.update(rehearsal=True, train_seeds=[1199], updates=2, eval_count=1,
                 eval_seed_base=99120, max_steps=3)
    if args.preflight:
        i = input_identity(validate(c))
        print(json.dumps({'verdict': 'PASS', 'nodes': len(i['plan']), 'ids': i['ids'],
                         'formal_launch': False, 'cpu_workers': c['cpu_workers'], 'gpu_workers': c['gpu_workers']}, indent=2))
    elif args.launch: execute(run, c, args.rehearsal)
    else: ap.error('Use --preflight or --launch')


if __name__ == '__main__':
    main()
