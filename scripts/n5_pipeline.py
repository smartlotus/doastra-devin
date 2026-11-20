"""Bounded N5: nested demonstration-dose ladder under the frozen recipe.

Motivation frozen from completed evidence:
  * N3 (runs/n3_learning_calibration, terminal COMPLETE): two home
    demonstrations are fitted well (final train probe L1 ~0.08) yet
    closed-loop home success stays low (5/39 and 3/39).
  * N4 (runs/n4_cohort_crossing, terminal COMPLETE): WHICH two home
    demonstrations (cohort membership crossed with optimizer seeds) has no
    detectable effect; final successes are 1,2 / 2,0 / 2,0 out of 40
    (7/240 pooled), all classified evidence_below_threshold.

N5 therefore manipulates the remaining dose factor: HOW MANY home
demonstrations. Four nested arms of sizes 2, 4, 8, 24 take prefixes of the
lexicographically sorted home train IDs from the frozen bundle (outcome-
blind); 24 is the full home train split because one home demonstration is
reserved as the independent validation sample. The size-2 arm is exactly
N4 cohort c0, giving a cross-run consistency reference. Two optimizer
seeds per arm yield eight students.

Design constraints, per the OpsPipeline profile:
  * Nested prefixes only; membership frozen by index, never selected by any
    evaluation outcome.
  * Identical registered recipe for every arm: 1000 updates, act_a0, home
    only. Because updates are fixed while the dataset grows, effective
    epochs shrink with dose; the result is a fixed-compute dose-response,
    not an epochs-matched one. This is stated in the report.
  * A0 only, home only, fresh development seeds 84000-84039 shared across
    all runs (within-subject comparison of dose effects). The launcher
    audits that this range collides with no prior evaluation seeds.
  * CPU audit threads = 2; GPU training/evaluation strictly serial = 1.
  * 8 training runs x 1000 updates; 16 evaluations x 40 episodes = 640
    episodes.
  * 8 active-hour cumulative budget; N6 and further extensions disabled.

Single-writer coordinator, same protection set as N3/N4: project lock,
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

DEFAULT_RUN = ROOT / 'runs/n5_dose_response'
CONFIG = ROOT / 'configs/n5.json'


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def plan(c):
    workers = c.get('eval_workers', 1)
    nodes = [{'id': 'audit', 'kind': 'cpu', 'deps': []}]
    for size in c['arms']:
        tag = f'd{size}'
        for seed in c['train_seeds']:
            nodes.append({'id': f'train_{tag}_{seed}', 'kind': 'train', 'seed': seed,
                          'arm': size, 'deps': []})
            nodes.append({'id': f'fit_{tag}_{seed}', 'kind': 'fit', 'seed': seed,
                          'deps': [f'train_{tag}_{seed}']})
            for role in ('initial', 'final'):
                nodes.append({'id': f'eval_{tag}_{seed}_{role}', 'kind': 'eval',
                              'seed': seed, 'role': role, 'arm': size,
                              'deps': [f'fit_{tag}_{seed}']})
    return nodes


def next_launches(done, failed, running, plan_nodes, eval_workers):
    """Pure parallel scheduler. At most one non-eval node (audit/train/fit)
    runs at a time (serial GPU); at most eval_workers eval nodes run
    concurrently. Eval nodes depend only on their own fit. Returns the node
    dicts to launch now, in plan order. Nothing new is launched after a
    failure or while a stop is honoured by the caller clearing `running`."""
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
    if c['schema'] != 'n5-dose-response-v1' or c['gpu_workers'] != 1:
        raise ValueError('N5 requires the registered schema and serial GPU execution')
    if c['mode'] != 'act_a0' or c['auto_n6'] or not 1 <= c['cpu_workers'] <= 2:
        raise ValueError('Mode, CPU concurrency or downstream scope differs')
    if c.get('eval_workers', 1) not in (1, 2):
        raise ValueError('Eval parallelism is capped at two workers')
    if type(c.get('checkpoint_every', 500)) is not int or not 1 <= c.get('checkpoint_every', 500) <= c['updates']:
        raise ValueError('Checkpoint interval must be within the update budget')
    arms = c['arms']
    if not arms or arms != sorted(set(arms)) or len(arms) > 4:
        raise ValueError('Arms must be strictly increasing sizes')
    if not c.get('rehearsal') and arms != [2, 4, 8, 24]:
        raise ValueError('Registered outcome-blind dose ladder differs')
    if len(c['train_seeds']) != (1 if c.get('rehearsal') else 2) or len(set(c['train_seeds'])) != len(c['train_seeds']):
        raise ValueError('Two optimizer seeds required')
    if not 1 <= c['updates'] <= 1000 or not 1 <= c['eval_count'] <= 40:
        raise ValueError('N5 budget exceeded')
    if not 0 < c['total_active_hours'] <= 8:
        raise ValueError('Invalid budget')
    if not 1 <= c['max_steps'] <= 1000 or not 0 < c['train_hours'] <= 3 or not 0 < c['eval_hours'] <= 1:
        raise ValueError('Stage budget exceeds registered limits')
    return c


def arm_ids(c, bundle):
    """Deterministic, outcome-blind nested prefixes of sorted home train IDs."""
    homes = sorted(i for i in bundle['train_ids'] if bundle['catalog'][i]['cell'] == 'home')
    if len(homes) < max(c['arms']):
        raise ValueError(f'Need at least {max(c["arms"])} home training demonstrations')
    return {size: homes[:size] for size in c['arms']}


def input_identity(c):
    from spatial.runtime import code_fingerprint, resource_fingerprint
    campaign = inside(ROOT, ROOT / c['source_campaign'])
    n3 = inside(ROOT, ROOT / c['source_n3'])
    n4 = inside(ROOT, ROOT / c['source_n4'])
    for run in (campaign, n3, n4):
        if read_json(run / 'terminal.json')['status'] != 'COMPLETE':
            raise ValueError(f'Incomplete prerequisite: {run}')
    n3rep = read_json(n3 / 'report.json')
    n4rep = read_json(n4 / 'report.json')
    if not n3rep.get('rows') or not n4rep.get('rows'):
        raise ValueError('N3/N4 reports missing; N5 motivation is not frozen')
    bundle = campaign / 'prepare/bundle.json'
    b = read_json(bundle)
    arms = arm_ids(c, b)
    flat = [i for x in arms.values() for i in x]
    if len(set(flat)) != max(c['arms']):
        raise ValueError('Nested prefixes produced unexpected membership')
    validation = [i for i in b['validation_ids'] if b['catalog'][i]['cell'] == 'home']
    if not validation:
        raise ValueError('Missing independent home validation')
    proposed = set(range(c['eval_seed_base'], c['eval_seed_base'] + c['eval_count']))
    dataset = inside(ROOT, Path(b['dataset']))
    if any(r['seed'] in proposed for r in read_json(dataset)['episodes']):
        raise ValueError('Evaluation seeds collide with expert seeds')
    sources = {}
    n2 = ROOT / 'runs/student_campaign_n2'
    for prior in (campaign, n2, n3, n4):
        for p in sorted(prior.glob('*/jobs.json')):
            if any(j['seed'] in proposed for j in read_json(p)):
                raise ValueError(f'Evaluation seed collision with {p}')
            sources[str(p.relative_to(ROOT))] = file_hash(p)
    for p in (bundle, dataset, campaign / 'terminal.json', n3 / 'terminal.json',
              n3 / 'report.json', n4 / 'terminal.json', n4 / 'report.json'):
        sources[str(p.relative_to(ROOT))] = file_hash(p)
    need = sorted(set(flat) | set(validation))
    for i in need:
        row = b['catalog'][i]
        folder = inside(ROOT, Path(row['cache']))
        meta = read_json(folder / 'cache.json')
        sources[str((folder / 'cache.json').relative_to(ROOT))] = file_hash(folder / 'cache.json')
        for name, expected in meta['files'].items():
            if file_hash(folder / name) != expected:
                raise ValueError(f'Cache drift: {i}/{name}')
            sources[str((folder / name).relative_to(ROOT))] = expected
    files = ['scripts/n5_pipeline.py', 'scripts/n5_monitor.py', 'scripts/n5_launch.vbs',
             'configs/n5.json']
    code = code_fingerprint()
    code.update({p: file_hash(ROOT / p) for p in files})
    return {'config': c, 'code': code, 'resources': resource_fingerprint(), 'sources': sources,
            # JSON round-trips turn int dict keys into strings; freeze the
            # manifest representation now so resume recomputation compares equal.
            'arms': {str(k): v for k, v in arms.items()},
            'validation_ids': validation, 'bundle': str(bundle),
            'n3_reference': {'final_train_probe_l1': [r['train_probe_l1_normalized'] for r in n3rep['rows'] if r['role'] == 'final'],
                             'home_success': [r['success'] for r in n3rep['rows'] if r['role'] == 'final']},
            'n4_reference': {'final_home_success': [r['success'] for r in n4rep['rows'] if r['role'] == 'final']},
            'plan': plan(c)}


def checkpoint(run, tag, seed, role, c):
    step = 0 if role == 'initial' else c['updates']
    return run / f'train_{tag}_{seed}' / 'checkpoints' / f'step_{step:06d}'


def arm_members(manifest, size):
    """Manifest dict keys are strings after the JSON round-trip."""
    arms = manifest['arms']
    return arms[size if size in arms else str(size)]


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
        need = sorted({i for x in manifest['arms'].values() for i in x} | set(manifest['validation_ids']))
        with concurrent.futures.ThreadPoolExecutor(max_workers=c['cpu_workers']) as pool:
            audit = list(pool.map(audit_one, [(sources[i], b['catalog'][i]) for i in need]))
        write_json(run / 'audit' / 'gate.json', {'verdict': 'PASS', 'audit': audit,
                   'arms': {str(k): v for k, v in manifest['arms'].items()}})
    elif node['kind'] == 'train':
        from spatial.student_train import train, train_spec
        cfg = train_spec()
        cfg.update(seed=node['seed'], updates=c['updates'], hours=c['train_hours'],
                   checkpoint_every=min(c.get('checkpoint_every', 100), c['updates']))
        if c.get('rehearsal'):
            cfg.update(microbatch=1, accumulate=1, warmup=1)
        train(run / node['id'], bundle, arm_members(manifest, node['arm']), cfg,
              validation_cells=['home'])
    elif node['kind'] == 'fit':
        from spatial.student_data import CachedDataset
        from spatial.student_train import validation_l1, seed_all, verify_checkpoint
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.policies.factory import make_pre_post_processors
        tag = node['id'].split('_')[1]
        arm = arm_members(manifest, int(tag[1:]))
        train_data = CachedDataset(bundle, arm)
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
    for size in manifest['config']['arms']:
        for seed in manifest['config']['train_seeds']:
            fit = read_json(run / f'fit_d{size}_{seed}' / 'gate.json')['metrics']
            for f in fit:
                g = read_json(run / f'eval_d{size}_{seed}_{f["role"]}' / 'gate.json')
                rows.append({'arm_size': size, 'arm_ids': arm_members(manifest, size), 'seed': seed,
                             **f, 'success': g['successes'], 'valid': g['valid']})
    if not (run / 'report.json').exists():
        write_json(run / 'report.json', {'rows': rows,
                   'interpretation': 'Descriptive dose-by-seed table only. Eight runs share one '
                   'frozen recipe and one evaluation set; demonstration count is the only '
                   'manipulated factor via nested prefixes. Updates are fixed, so effective '
                   'epochs shrink with dose (fixed-compute dose-response). No automatic N6, '
                   'no significance claim from two seeds per arm.'})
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
    elif run.parent != ROOT / 'runs' or not run.name.startswith('n5_'):
        raise ValueError('Formal run must be runs/n5_*')
    with ProjectLock(run):
        identity = input_identity(validate(config))
        run.mkdir(parents=True, exist_ok=True)
        mp = run / 'manifest.json'
        if mp.exists():
            if read_json(mp) != identity:
                raise ValueError('N5 input/code/config identity drift')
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
        reserve = 5 if rehearsal else 24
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

        node_map = {n['id']: n for n in identity['plan']}
        eval_workers = config.get('eval_workers', 1)
        s['active_since'] = time.time()
        write_json(statepath, s, overwrite=True)
        running = []          # [{'node','proc','log','logpath','created'}]
        # Resume correctness: nodes already committed by an earlier coordinator
        # are verified once and counted as done, never re-executed.
        done = {n['id'] for n in identity['plan'] if stage_complete(run, n)}
        failure = None        # (node_id, reason)
        stop_seen = False
        import psutil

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
            """Collect exited children once; verify their committed artifacts."""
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
                    wj(stop, {'reason': 'N5 active budget reached', 'run': str(run)})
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
                                          [r['node'] for r in running], identity['plan'],
                                          eval_workers):
                    if stop_seen or pending_stop or budget_out:
                        break
                    spawn(node); launched += 1
                if not running and not launched and failure is None and not stop_seen and not budget_out:
                    reconcile_budget(s, time.time()); write_json(statepath, s, overwrite=True)
                    publish('BLOCKED', '', active=[],
                            note='no runnable node and nothing running; dependency deadlock')
                    return
                gpu_node = next((r['node']['id'] for r in running
                                 if r['node']['kind'] != 'eval'), '')
                publish('PAUSE_REQUESTED' if stop.exists() else 'RUNNING', gpu_node,
                        active=[r['node']['id'] for r in running],
                        active_seconds=s['used_seconds'] + elapsed)
                time.sleep(1)
        except KeyboardInterrupt:
            if not stop.exists():
                from spatial.core import write_json as wj
                wj(stop, {'reason': 'N5 coordinator interrupt'})
            for r in running:
                r['proc'].wait()
            reconcile_budget(s, time.time()); write_json(statepath, s, overwrite=True)
            publish('PAUSED', '', active=[])
            return

        reconcile_budget(s, time.time()); write_json(statepath, s, overwrite=True)
        rows = report(run, identity)
        write_json(run / 'terminal.json', {'status': 'COMPLETE',
                   'scope': 'engineering_rehearsal' if rehearsal else 'n5_dose_response',
                   'finished': now(), 'nodes': len(identity['plan']), 'auto_n6': False,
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
            raise RuntimeError('No active coordinator for this exact N5 run; no STOP written')
        if not (ROOT / 'STOP').exists():
            write_json(ROOT / 'STOP', {'reason': 'N5 user pause', 'run': str(run)})
        print('Pause requested; waiting for optimizer/episode boundary.')
        return
    if args.stage:
        m = read_json(run / 'manifest.json')
        node = next(n for n in m['plan'] if n['id'] == args.stage)
        run_stage(run, node, m)
        return
    c = read_json(CONFIG)
    if args.rehearsal:
        c.update(rehearsal=True, train_seeds=[3199], updates=2, eval_count=1,
                 eval_seed_base=99310, max_steps=3, arms=[2, 4], checkpoint_every=2)
    if args.preflight:
        i = input_identity(validate(c))
        print(json.dumps({'verdict': 'PASS', 'nodes': len(i['plan']),
                          'arms': {str(k): [x[:8] for x in v] for k, v in i['arms'].items()},
                          'formal_launch': False,
                          'episodes_planned': sum(n['kind'] == 'eval' for n in i['plan']) * c['eval_count'],
                          'cpu_workers': c['cpu_workers'], 'gpu_workers': c['gpu_workers'],
                          'eval_workers': c.get('eval_workers', 1)}, indent=2))
    elif args.launch:
        execute(run, c, args.rehearsal)
    else:
        ap.error('Use --preflight, --launch, --pause or --rehearsal')


if __name__ == '__main__':
    main()
