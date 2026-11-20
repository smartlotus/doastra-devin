"""N6b: finish the group-b diffusion evaluations that N6 could not fit in its budget.

N6 froze a 1 h per-node evaluation wall clock (configs/n6.json `eval_hours`), while a group-b
episode measures 556-622 s, so every group-b node stopped at 5-6 of 20 episodes and the frozen
run is now FAILED. That run and its evidence are read-only here: this tool only loads its
checkpoints and writes into its own run directory.

The measurement itself is inherited unchanged from N6 group b by calling
`n6_pipeline.evaluate_student` (mode `diffusion`, condition `home`, seed base 85000, 20
episodes, 1000 env steps). Only the wall-clock budget and the worker count differ, so the
numbers stay comparable with the registered protocol.
"""
import argparse
import datetime
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from spatial.core import inside, read_json, write_json, file_hash
from n6c_batched_eval import (ROLE_STEPS, assert_budget_feasible, assert_seed_window_free,
                          formal_run_path, start_detached)

# The run names this runner is allowed to write into. N7 is the ACT anchor on the N6D window and
# shares the N6E schema, so it runs through here; adding a stage without adding it here fails at
# launch, which is why a test now walks the chain registry against these lists.
FORMAL_PREFIXES = ('n6b', 'n6e', 'n7')
DEFAULT_RUN = ROOT / 'runs/n6b_diffusion_eval'
CONFIG = ROOT / 'configs/n6b.json'
WEIGHT_FILES = ('model.safetensors', 'config.json', 'checkpoint.json')
EXIT_DONE, EXIT_PAUSED, EXIT_FAILED = 0, 3, 1

# Registered measurements this runner may execute. The policy/condition pins always apply; the
# cell-shape pins apply to non-rehearsal runs, so a rehearsal can shrink a cell without becoming
# a different experiment.
SCHEMAS = {
    'n6b-diffusion-eval-v1': {'policy': 'diffusion', 'mode': 'diffusion', 'condition': 'home',
                              'seeds': [4201, 4202], 'arms': ['d8', 'd24'], 'max_steps': 1000,
                              'eval_seed_base': 85000, 'eval_count': 20},
    'n6e-act-eval-v1': {'policy': 'act', 'mode': 'act_a0', 'condition': 'home',
                        'seeds': [3101, 3102], 'arms': ['d8', 'd24'], 'max_steps': 1000},
}


def assert_variant_matches_policy(c):
    """Resolve the measurement mode against the registry instead of discovering a bad name on the GPU.

    A mode is a named variant in `spatial.core.variants`, and its `type` selects the backend
    slot that `policy` names; both stages that evaluate through here must agree.
    """
    from spatial.core import variants
    options = variants()
    if c['mode'] not in options:
        raise ValueError('unknown mode {}; registered: {}'.format(c['mode'], sorted(options)))
    if options[c['mode']]['type'] != c['policy']:
        raise ValueError('mode {} is type {}, not {}'.format(
            c['mode'], options[c['mode']]['type'], c['policy']))


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def validate(c):
    spec = SCHEMAS.get(c['schema'])
    if spec is None:
        raise ValueError('Wrong N6b/N6e schema')
    for key in ('policy', 'mode', 'condition'):
        if c.get(key) != spec[key]:
            raise ValueError(f'{c["schema"]} must keep {key}={spec[key]}')
    assert_variant_matches_policy(c)
    high_power = c['schema'] == 'n6e-act-eval-v1'
    if not c.get('rehearsal'):
        for key in ('seeds', 'arms', 'max_steps', 'eval_seed_base'):
            if key in spec and c.get(key) != spec[key]:
                raise ValueError(f'{c["schema"]} must keep {key}={spec[key]}')
        assert_seed_window_free(c)
        assert_budget_feasible(c)
        if high_power:
            if not 21 <= c['eval_count'] <= 500:
                raise ValueError('N6e cells must hold 21-500 episodes; smaller cells already exist')
            if c.get('roles', ['final']) not in (['final'], ['initial'], ['final', 'initial']):
                raise ValueError('roles must be final, initial or final+initial')
        elif c['eval_count'] != spec['eval_count']:
            raise ValueError(f'{c["schema"]} keeps {spec["eval_count"]} episodes per cell')
    if c['workers'] != 1:
        raise ValueError('N6b runs one evaluation process at a time by design')
    if not 1 <= c['node_hours'] <= 6 or not 1 <= c['total_hours'] <= 48:
        raise ValueError('node_hours must be 1-6, total_hours 1-48')
    if c['min_free_gib'] < 1:
        raise ValueError('min_free_gib must be at least 1')
    return c


def plan(c):
    src = inside(ROOT, ROOT / c['source_run'])
    template = c.get('checkpoint_dir', 'train_b_{arm}_{seed}')
    prefix = c.get('node_prefix', 'eval_b_')
    nodes = []
    for arm in c['arms']:
        for seed in c['seeds']:
            # final first: the scheduler is sequential, so a cut-off run still leaves complete
            # initial/final pairs for the arms it reached.
            for role in c.get('roles', ['final', 'initial']):
                step = ROLE_STEPS[role]
                cp = src / template.format(arm=arm, seed=seed) / 'checkpoints' / step
                if not (cp / 'model.safetensors').is_file():
                    raise FileNotFoundError(f'Missing checkpoint: {cp}')
                nodes.append({'id': f'{prefix}{arm}_{seed}_{role}', 'kind': 'eval', 'arm': arm,
                              'seed': seed, 'role': role, 'updates': int(step.split('_')[1]),
                              'checkpoint': str(cp.relative_to(ROOT)).replace('\\', '/')})
    return nodes


def input_identity(c):
    from spatial.runtime import code_fingerprint
    checkpoints = {}
    for node in plan(c):
        cp = inside(ROOT, ROOT / node['checkpoint'])
        for name in WEIGHT_FILES:
            path = cp / name
            if not path.is_file():
                raise FileNotFoundError(f'Checkpoint envelope incomplete: {path}')
            checkpoints[str(path.relative_to(ROOT)).replace('\\', '/')] = file_hash(path)
    return {'config': c, 'code': code_fingerprint(),
            'source': {'run': c['source_run'],
                       'manifest': file_hash(inside(ROOT, ROOT / c['source_run'] / 'manifest.json'))},
            'checkpoints': checkpoints, 'plan': plan(c)}


def node_gate(run, node):
    path = run / node['id'] / 'gate.json'
    if not path.exists():
        return None
    return read_json(path).get('verdict')


def node_progress(run, node):
    folder = run / node['id']
    episodes = list((folder / 'episodes').glob('*.json')) if (folder / 'episodes').is_dir() else []
    walls = []
    for path in episodes:
        try:
            walls.append(float(read_json(path).get('wall_s', 0.)))
        except (ValueError, json.JSONDecodeError):
            continue
    elapsed = read_json(folder / 'elapsed.json')['seconds'] if (folder / 'elapsed.json').exists() else 0.
    return {'node': node['id'], 'episodes_done': len(episodes), 'episodes_expected': None,
            'elapsed_s': round(elapsed, 1),
            'wall_s_p50': round(sorted(walls)[len(walls) // 2], 1) if walls else None,
            'wall_s_max': round(max(walls), 1) if walls else None,
            'verdict': node_gate(run, node)}


def run_node(run, node, c):
    """Delegate to N6's own evaluation path so jobs, records and gates are identical."""
    import n6_pipeline as n6
    from spatial.core import conditions
    catalog = [x for x in conditions() if x['id'] == c['condition']]
    checkpoint = inside(ROOT, ROOT / node['checkpoint'])
    return n6.evaluate_student(run / node['id'], checkpoint, catalog, [c['mode']],
                              c['eval_seed_base'], c['eval_count'], max_steps=c['max_steps'],
                              hours=c['node_hours'])


def collect(run, identity):
    c = identity['config']
    rows = [dict(node_progress(run, n), arm=n['arm'], seed=n['seed'], role=n['role'],
                 updates=n['updates']) for n in identity['plan']]
    return {'generated': now(), 'scope': 'n6b_diffusion_eval',
            'source_run': c['source_run'], 'nodes': len(rows),
            'complete': sum(1 for r in rows if r['verdict'] == 'PASS'),
            'episodes_done': sum(r['episodes_done'] for r in rows),
            'episodes_expected': len(rows) * c['eval_count'],
            'per_node_hours': c['node_hours'], 'total_hours': c['total_hours'], 'rows': rows}


def report(run, identity):
    out = collect(run, identity)
    write_json(run / 'report.json', out, overwrite=True)
    return out


def spawn(run, node):
    logs = run / 'logs'
    logs.mkdir(exist_ok=True)
    logpath = logs / f"{node['id']}_{int(time.time())}.log"
    with logpath.open('xb') as log:
        child = subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()),
                                  '--stage', node['id'], '--run', str(run)],
                                 cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
    return child, logpath


def write_status(run, status, node='', **extra):
    write_json(run / 'heartbeat.json', {'status': status, 'node': node, 'updated': now(), **extra},
               overwrite=True)


def execute(run, config, rehearsal=False):
    """Sequential single-worker scheduler: one evaluation process at a time, one node per
    process, so a pause or a budget stop never leaves a half-used CUDA context behind."""
    from spatial.runtime import ProjectLock, Paused, check_runtime
    import psutil
    check_runtime()
    run = inside(ROOT, run)
    if rehearsal:
        if ROOT / '.runtime' not in run.parents:
            raise ValueError('Rehearsal must remain under .runtime')
    else:
        run = formal_run_path(run, FORMAL_PREFIXES)
    c = validate(config)
    with ProjectLock(run):
        identity = input_identity(c)
        run.mkdir(parents=True, exist_ok=True)
        mp = run / 'manifest.json'
        if mp.exists():
            if read_json(mp) != identity:
                raise ValueError('N6b input/code/config identity drift')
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
        import shutil
        free = shutil.disk_usage(ROOT).free / 2 ** 30
        if free < c['min_free_gib']:
            raise RuntimeError(f'Need {c["min_free_gib"]} GiB free, found {free:.1f} GiB')
        stop = ROOT / 'STOP'
        if stop.exists():
            stop.unlink()  # explicit launch/resume, after lock and identity validation
        s['active_since'] = time.time()
        write_json(statepath, s, overwrite=True)
        nodes = identity['plan']
        pending = [n for n in nodes if node_gate(run, n) != 'PASS']
        reason = ''
        for node in pending:
            if stop.exists():
                reason = 'PAUSE_REQUESTED'
                break
            elapsed = s['used_seconds'] + (time.time() - s['active_since'])
            if elapsed >= cap:
                reason = 'TOTAL_BUDGET'
                break
            child, logpath = spawn(run, node)
            s['children'] = [{'pid': child.pid, 'created': psutil.Process(child.pid).create_time(),
                              'node': node['id'], 'log': str(logpath)}]
            write_json(statepath, s, overwrite=True)
            while child.poll() is None:
                write_status(run, 'RUNNING', node['id'], used_seconds=round(
                    s['used_seconds'] + (time.time() - s['active_since']), 1), cap_seconds=cap,
                    progress=node_progress(run, node))
                if stop.exists():
                    write_status(run, 'PAUSE_REQUESTED', node['id'])
                time.sleep(2)
            code = child.returncode
            s = reconcile(s)
            s['active_since'] = time.time()
            write_json(statepath, s, overwrite=True)
            if code == EXIT_DONE:
                if node_gate(run, node) != 'PASS':
                    reason = f"node {node['id']} exited 0 without a PASS gate"
                    write_status(run, 'FAILED', node['id'], exit_code=code, reason=reason)
                    return
                write_status(run, 'NODE_COMPLETE', node['id'], progress=node_progress(run, node))
                continue
            if code == EXIT_PAUSED:
                reason = 'STOP' if stop.exists() else 'NODE_BUDGET'
                write_status(run, 'PAUSED', node['id'], exit_code=code,
                             reason='pause marker' if stop.exists() else 'node wall budget spent')
                break
            reason = f"exit {code}"
            write_status(run, 'FAILED', node['id'], exit_code=code, log=str(logpath))
            return
        s = reconcile(s)
        write_json(statepath, s, overwrite=True)
        rows = report(run, identity)
        if rows['complete'] == len(nodes):
            write_json(run / 'terminal.json', {'status': 'COMPLETE', 'scope': 'n6b_diffusion_eval',
                       'finished': now(), 'nodes': len(nodes)}, overwrite=True)
            write_status(run, 'COMPLETE', '', used_seconds=round(s['used_seconds'], 1),
                         cap_seconds=cap, **rows)
        else:
            write_status(run, 'PAUSED' if reason in ('STOP', 'PAUSE_REQUESTED') else reason or 'INCOMPLETE',
                         '', used_seconds=round(s['used_seconds'], 1), cap_seconds=cap,
                         reason=reason, complete=rows['complete'], nodes=len(nodes))


def reconcile(s):
    if s.get('active_since'):
        s['used_seconds'] = s['used_seconds'] + (time.time() - s['active_since'])
        s['active_since'] = None
    s['children'] = []
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, default=DEFAULT_RUN)
    ap.add_argument('--config', type=Path, default=CONFIG)
    ap.add_argument('--start-detached', action='store_true',
                    help='validate, spawn the coordinator with no console, and report the verdict')
    ap.add_argument('--preflight', action='store_true')
    ap.add_argument('--launch', action='store_true')
    ap.add_argument('--pause', action='store_true')
    ap.add_argument('--status', action='store_true')
    ap.add_argument('--watch', action='store_true')
    ap.add_argument('--rehearsal', action='store_true')
    ap.add_argument('--stage')
    args = ap.parse_args()
    run = inside(ROOT, args.run)
    if args.pause:
        if not (ROOT / 'STOP').exists():
            write_json(ROOT / 'STOP', {'reason': 'N6b user pause', 'run': str(run)})
        print('Pause requested; the running episode finishes first.')
        return
    if args.stage:
        from spatial.runtime import Paused
        m = read_json(run / 'manifest.json')
        node = next(n for n in m['plan'] if n['id'] == args.stage)
        c = validate(m['config'])
        try:
            gate = run_node(run, node, c)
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
            traceback.print_exc()
            sys.exit(EXIT_FAILED)
        print(f"COMPLETE {node['id']}: verdict={gate['verdict']}", flush=True)
        return
    c = read_json(args.config)
    if args.rehearsal:
        c = dict(c, rehearsal=True, eval_count=1, max_steps=50, node_hours=1,
                 arms=['d8'], seeds=[4201])
    if args.preflight:
        i = input_identity(validate(c))
        cfg = i['config']
        out = {'verdict': 'PASS', 'identity': cfg.get('identity', cfg['schema']),
               'nodes': len(i['plan']), 'roles': cfg.get('roles', ['final', 'initial']),
               'eval_count': cfg['eval_count'],
               'seed_window': [cfg['eval_seed_base'], cfg['eval_seed_base'] + cfg['eval_count'] - 1],
               'seed_audit': cfg.get('seed_audit', []),
               'episodes_planned': len(i['plan']) * cfg['eval_count'],
               'checkpoint_files_hashed': len(i['checkpoints']),
               'per_node_hours': cfg['node_hours'], 'total_hours': cfg['total_hours'],
               'rehearsal': bool(args.rehearsal), 'formal_launch': False}
        if cfg.get('seconds_per_episode'):
            out['estimated_wall_hours'] = round(len(i['plan']) * cfg['eval_count']
                                                * cfg['seconds_per_episode'] / 3600, 2)
        print(json.dumps(out, indent=2))
    elif args.status:
        m = read_json(run / 'manifest.json')
        out = collect(run, m)
        heartbeat = read_json(run / 'heartbeat.json') if (run / 'heartbeat.json').exists() else None
        state = read_json(run / 'state.json') if (run / 'state.json').exists() else None
        print(json.dumps({'heartbeat': heartbeat,
                          'used_seconds': state and round(state['used_seconds'], 1),
                          'children': state and state.get('children'),
                          'summary': {k: out[k] for k in ('nodes', 'complete', 'episodes_done',
                                                          'episodes_expected', 'per_node_hours',
                                                          'total_hours')},
                          'rows': out['rows']}, indent=2))
    elif args.watch:
        while True:
            if not (run / 'manifest.json').exists():
                print(f'{now()} waiting for {run.name}/manifest.json', flush=True)
                time.sleep(5)
                continue
            m = read_json(run / 'manifest.json')
            out = collect(run, m)
            hb = read_json(run / 'heartbeat.json') if (run / 'heartbeat.json').exists() else {}
            active = [r for r in out['rows'] if r['episodes_done'] and r['verdict'] != 'PASS']
            live = active[-1] if active else None
            print(f"{now()} {hb.get('status', '-'):>16} "
                  f"{live['node'] if live else '-':<26} "
                  f"eps {out['episodes_done']}/{out['episodes_expected']} "
                  f"nodes {out['complete']}/{out['nodes']} "
                  f"used {round(hb.get('used_seconds', 0.) / 3600, 2)}/{out['total_hours']}h "
                  + (f"episode p50 {live['wall_s_p50']}s max {live['wall_s_max']}s " if live else '')
                  + (f"| {hb.get('reason', '')}" if hb.get('status') not in ('RUNNING', 'NODE_COMPLETE') else ''),
                  flush=True)
            if hb.get('status') in ('COMPLETE', 'FAILED', 'TOTAL_BUDGET'):
                break
            time.sleep(10)
    elif args.start_detached:
        sys.exit(start_detached(run, c, args.config, script=Path(__file__).resolve(),
                             validator=validate, prefixes=FORMAL_PREFIXES))
    elif args.launch:
        execute(run, c, args.rehearsal)
    else:
        ap.error('Use --preflight, --launch, --pause, --status, --watch or --rehearsal')


if __name__ == '__main__':
    main()
