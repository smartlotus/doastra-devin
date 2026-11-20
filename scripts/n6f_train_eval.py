"""N6F: is the group-b Diffusion result an architecture finding, or a training-budget artifact?

The registered group-b recipe trained 1000 updates and every committed cell sits below the
capability bar. Before anything is claimed about Diffusion, the undertraining explanation has to be
ruled out: this identity trains the same arm bundles, with the same member split, seeds,
hyper-recipe and data hashes taken from the frozen N6 manifest, at a multiple of that update
count, and then evaluates the new checkpoints.

The comparison is paired rather than independent. Each evaluation cell re-uses the episode seed
window of `runs/n6d_highpower_b10` - same environment initial states, same condition, same count -
so a 1000-update and a 4000-update cell differ only by the checkpoint. `assert_seed_window_free`
refuses an overlapping window by default; this config satisfies its explicit paired-design
declaration, and `assert_paired_cell` additionally checks that the paired run registered that seed
base and committed that many episodes per cell.

Reuse is deliberate: training goes through `n6_diffusion.train_diffusion`, the function the N6
campaign itself used, and evaluation through `n6c_batched_eval.evaluate_batched`, so no new
rollout, predicate, record or gate code enters the comparison. What is new here is only the plan
(train then evaluate, per cell), its mixed node kinds, and a coordinator that follows the same
identity, lock, budget, disk and STOP rules as n6c/n6d/n6e.

Preparing this file starts nothing: a formal run needs an explicit user instruction, and the GPU is
serial, so N6F may only run once N6D and N6E have finished.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
import n6c_batched_eval as batched
from n6b_diffusion_eval import assert_variant_matches_policy
from spatial.core import digest, file_hash, inside, read_json, write_json
from spatial.runtime import Paused, ProjectLock, check_runtime, code_fingerprint

DEFAULT_RUN = ROOT / 'runs/n6f_d4000_b10'
CONFIG = ROOT / 'configs/n6f_d4000.json'
SCHEMA = 'n6f-train-eval-v1'
SCHEDULE_SCHEMA = 'n8-schedule-train-eval-v1'
REPLICATE_SCHEMA = 'n8-replicate-train-eval-v1'
FORMAL_PREFIXES = ('n6f', 'n8')
EXIT_DONE, EXIT_PAUSED, EXIT_FAILED = 0, 3, 1
HEADROOM = 1.25
PAUSED_CLASSES = (Paused, batched.Paused)
# The seeds N6D and N6F already trained. A replication stage must add runs, not repeat them.
EXISTING_SEEDS = frozenset({4201, 4202})
# Which registered run owns the evaluation window for each training length, so a replicated
# checkpoint is always re-measured against a committed baseline on the same resets.
WINDOW_OWNERS = {1000: 'runs/n6d_highpower_b10', 4000: 'runs/n6f_d4000_b10'}
EVAL_PREFIX = {SCHEMA: 'eval_f_', SCHEDULE_SCHEMA: 'eval_h_', REPLICATE_SCHEMA: 'eval_i_'}


def cell_labels(c):
    """Node names per schema. The finished N6F names are untouched, so its frozen identity stands."""
    updates = c['updates']
    if c['schema'] == SCHEMA:
        return f'train_b_{{arm}}_{{seed}}_u{updates}', f'{EVAL_PREFIX[SCHEMA]}{{arm}}_{{seed}}_u{updates}'
    if c['schema'] == SCHEDULE_SCHEMA:
        tag = f'u{updates}s{c["schedule_updates"]}'
    else:
        tag = f'r{updates}'
    return (f'train_b_{{arm}}_{{seed}}_{tag}', f'{EVAL_PREFIX[c["schema"]]}{{arm}}_{{seed}}_{tag}')


def pin_training_recipe(c):
    """What each schema is allowed to vary. This is the point of the stage, not bookkeeping."""
    if c.get('rehearsal'):
        return
    if c['schema'] == SCHEMA:
        if c['updates'] % c['baseline_updates'] or c['updates'] <= c['baseline_updates']:
            raise ValueError('N6F updates must be an exact multiple above the baseline 1000')
        if c.get('schedule_updates'):
            raise ValueError('the N6F scope keeps the coupled cosine, where the schedule was part of '
                             'the intervention; use the schedule-isolation schema to vary them apart')
        if c['updates'] > 40000 or c.get('microbatch', 4) > 16:
            raise ValueError('training budget beyond the registered cap')
        return
    if c['schema'] == SCHEDULE_SCHEMA:
        if c['updates'] != c['baseline_updates']:
            raise ValueError('the schedule-isolation stage must keep the update count equal to the '
                             'baseline; only the cosine denominator may differ')
        if not c.get('schedule_updates') or c['schedule_updates'] == c['updates']:
            raise ValueError('the schedule-isolation stage requires schedule_updates different from '
                             'updates, otherwise nothing is isolated')
        if set(c['seeds']) - EXISTING_SEEDS:
            raise ValueError('the schedule-isolation stage must reuse the baseline seeds, so the '
                             'checkpoint differs from N6D by the learning-rate curve alone')
        return
    if c['schema'] == REPLICATE_SCHEMA:
        if set(c['seeds']) & EXISTING_SEEDS:
            raise ValueError('a replication stage must use new optimizer seeds; 4201/4202 already '
                             'exist as trained checkpoints')
        if c.get('schedule_updates'):
            raise ValueError('replication copies the registered recipe, whose cosine is coupled to '
                             'updates; set schedule_updates to null')
        owner = WINDOW_OWNERS.get(c['updates'])
        if owner is None:
            raise ValueError(f'replication is registered for update counts {sorted(WINDOW_OWNERS)}, '
                             f'not {c["updates"]}')
        if c['paired_with'] != owner:
            raise ValueError(f'a {c["updates"]}-update replication must be paired with {owner}, '
                             'which committed that window')
        return
    raise ValueError('unknown schema ' + c['schema'])


def validate(c):
    if c['schema'] not in (SCHEMA, SCHEDULE_SCHEMA, REPLICATE_SCHEMA):
        raise ValueError(f'schema must be one of {SCHEMA}, {SCHEDULE_SCHEMA}, {REPLICATE_SCHEMA}')
    if c['policy'] != 'diffusion' or c['mode'] != 'diffusion' or c['condition'] != 'home':
        raise ValueError('this runner trains a Diffusion home-condition control')
    assert_variant_matches_policy(c)
    if c['bundle'] != 'runs/student_campaign_20260910_095428_89133ce2/prepare/bundle.json':
        raise ValueError('must train on the bundle that group b was trained on')
    if c['frozen_manifest'] != 'runs/n6_coverage_diffusion/manifest.json':
        raise ValueError('must take its member split from the frozen N6 manifest')
    if not c['arms'] or set(c['arms']) - {'d8', 'd24'}:
        raise ValueError('arms must be a subset of d8/d24')
    if c['schema'] == SCHEMA and c['seeds'] != [4201, 4202]:
        raise ValueError('the finished N6F scope keeps the group-b seeds')
    if not 1 <= c['batch'] <= 20:
        raise ValueError('batch must be within 1-20 episodes')
    if not 1 <= c['train_hours'] <= 6 or not 1 <= c['node_hours'] <= 6:
        raise ValueError('train_hours and node_hours must each be 1-6')
    if not 1 <= c['total_hours'] <= 48:
        raise ValueError('total_hours must be 1-48')
    if c['min_free_gib'] < 1:
        raise ValueError('min_free_gib must be at least 1')
    if not 1 <= c['checkpoint_every'] <= c['updates']:
        raise ValueError('checkpoint_every must be within 1..updates')
    if not c.get('rehearsal') and c['max_steps'] != 1000:
        # A rehearsal may shrink a cell to a few steps; a formal stage may not.
        raise ValueError('the registered 1000-step cells stay')
    pin_training_recipe(c)
    assert_paired_cell(c)
    if not c.get('rehearsal'):
        assert_budgets(c)
    return c


def assert_paired_cell(c):
    """The evaluation window must be the paired run's window, and that run must have committed it."""
    base, count = c['eval_seed_base'], c['eval_count']
    batched.assert_seed_window_free(c)
    allowed = {'runs/n6d_highpower_b10'}
    owner = WINDOW_OWNERS.get(c['updates'])
    if owner:
        allowed.add(owner)
    if c.get('paired_with') not in allowed:
        raise ValueError(f'evaluation must be paired with one of {sorted(allowed)}, the runs that '
                         'committed this window')
    if not c.get('pairing_reason'):
        raise ValueError('a paired design must state pairing_reason')
    paired_path = ROOT / c['paired_with'] / 'manifest.json'
    if not paired_path.exists():
        raise ValueError('the paired run has no manifest; it must have been launched first')
    paired = read_json(paired_path)['config']
    if paired['eval_seed_base'] != base:
        raise ValueError('this stage must reuse the paired run seed base')
    if paired['condition'] != c['condition']:
        raise ValueError('this stage must pair cells of the same condition')
    if not c.get('rehearsal') and paired['eval_count'] != count:
        raise ValueError('this stage must reuse the paired run episode count exactly')
    audit = [used for used in c['seed_audit'] if used.get('run') == c['paired_with']]
    if len(audit) != 1 or audit[0]['from'] != base:
        raise ValueError('seed_audit must declare the paired window explicitly')


def assert_budgets(c):
    """Refuse an infeasible wall clock before it can waste a GPU day; both node kinds count."""
    cells = len(c['arms']) * len(c['seeds'])
    train_seconds = c['updates'] * c['seconds_per_update']
    eval_seconds = c['eval_count'] * c['seconds_per_episode']
    if c['train_hours'] * 3600 < HEADROOM * train_seconds:
        raise ValueError(f'train_hours {c["train_hours"]} cannot hold {c["updates"]} updates '
                         f'at {c["seconds_per_update"]}s each plus 25% headroom')
    if c['node_hours'] * 3600 < HEADROOM * eval_seconds:
        raise ValueError(f'node_hours {c["node_hours"]} cannot hold {c["eval_count"]} episodes '
                         f'at {c["seconds_per_episode"]}s each plus 25% headroom')
    need = cells * (train_seconds + eval_seconds)
    if c['total_hours'] * 3600 < HEADROOM * need:
        raise ValueError(f'total_hours {c["total_hours"]} cannot hold {cells} train+eval cells')


def plan(c):
    """Train then evaluate per cell, so an interrupted run never leaves an evaluated cell without
    the training receipt its checkpoint came from."""
    nodes = []
    train_label, eval_label = cell_labels(c)
    for arm in c['arms']:
        for seed in c['seeds']:
            train_dir = train_label.format(arm=arm, seed=seed)
            nodes.append({'id': train_dir, 'kind': 'train', 'arm': arm, 'seed': seed,
                          'updates': c['updates'],
                          'schedule_updates': c.get('schedule_updates') or c['updates']})
            nodes.append({'id': eval_label.format(arm=arm, seed=seed), 'kind': 'eval',
                          'arm': arm, 'seed': seed, 'role': 'final', 'updates': c['updates'],
                          'schedule_updates': c.get('schedule_updates') or c['updates'],
                          'depends': train_dir})
    return nodes


def input_identity(c):
    """Everything the cells depend on, hashed: recipe, bundle, member split, source manifest."""
    manifest = read_json(ROOT / c['frozen_manifest'])
    members = {arm: manifest['arms'][f'b_{arm}'] for arm in c['arms']}
    return {'config': c, 'code': code_fingerprint(),
            'bundle_hash': file_hash(inside(ROOT, ROOT / c['bundle'])),
            'frozen_manifest_hash': file_hash(inside(ROOT, ROOT / c['frozen_manifest'])),
            'members_hash': digest(members), 'paired_run': c['paired_with'], 'plan': plan(c)}


def run_train(run, node, c):
    import n6_diffusion as nd
    import n6_pipeline as n6
    manifest = read_json(ROOT / c['frozen_manifest'])
    cfg = nd.diffusion_spec()
    cfg.update(seed=node['seed'], updates=node['updates'], hours=c['train_hours'],
               checkpoint_every=min(c['checkpoint_every'], node['updates']),
               schedule_updates=c.get('schedule_updates'))
    return nd.train_diffusion(run / node['id'], inside(ROOT, ROOT / c['bundle']),
                              n6.arm_members(manifest, f'b_{node["arm"]}'), cfg)


def run_eval(run, node, c):
    target = run / node['depends'] / 'checkpoints' / f"step_{node['updates']:06d}"
    if not (target / 'model.safetensors').is_file():
        raise ValueError(f'N6F checkpoint missing; the train node did not produce it: {target}')
    view = dict(node, checkpoint=str(target.relative_to(ROOT)).replace('\\', '/'))
    return batched.evaluate_batched(run, view, c)


def node_done(run, node, c):
    if node['kind'] == 'eval':
        return batched.node_gate(run, node) == 'PASS'
    terminal = run / node['id'] / 'terminal.json'
    if not terminal.exists():
        return False
    receipt = read_json(terminal)
    # train_diffusion writes updates/status/trained in terminal.json and adds total_updates only to
    # heartbeat.json, so either key proves the same thing here.
    reached = receipt.get('updates', receipt.get('total_updates'))
    return (receipt.get('status') == 'COMPLETE' and receipt.get('trained') is True
            and reached == node['updates'])


def node_progress(run, node, c):
    base = {'node': node['id'], 'kind': node['kind'], 'arm': node['arm'], 'seed': node['seed']}
    if node['kind'] == 'train':
        path = run / node['id'] / 'heartbeat.json'
        hb = read_json(path) if path.exists() else {}
        return dict(base, updates_done=hb.get('updates', 0), updates_expected=node['updates'],
                    status=hb.get('status', ''),
                    verdict='PASS' if node_done(run, node, c) else None)
    return dict(base, **batched.node_progress(run, node, c['eval_count']))


def stage_node(run, node, c):
    if node['kind'] == 'train':
        result = run_train(run, node, c)
        print(f"COMPLETE {node['id']}: updates={result.get('updates', result.get('total_updates'))} "
              f"checkpoint={result.get('checkpoint')}", flush=True)
        return result
    gate = run_eval(run, node, c)
    print(f"COMPLETE {node['id']}: verdict={gate['verdict']} "
          f"successes={gate.get('successes')}/{gate.get('valid')}", flush=True)
    return gate


def summary_of(run, identity, c):
    nodes = identity['plan']
    trains = [n for n in nodes if n['kind'] == 'train']
    evaluations = [n for n in nodes if n['kind'] == 'eval']
    return {'identity': c['identity'], 'nodes': len(nodes),
            'complete': sum(1 for n in nodes if node_done(run, n, c)),
            'trains_complete': sum(1 for n in trains if node_done(run, n, c)), 'trains': len(trains),
            'evals_complete': sum(1 for n in evaluations if node_done(run, n, c)),
            'evals': len(evaluations), 'updates': c['updates'],
            'baseline_updates': c['baseline_updates'], 'eval_count': c['eval_count'],
            'paired_with': c['paired_with'], 'episodes_planned': len(evaluations) * c['eval_count']}


def execute(run, config, rehearsal=False):
    import psutil
    check_runtime()
    run = inside(ROOT, run)
    if rehearsal:
        if ROOT / '.runtime' not in run.parents:
            raise ValueError('Rehearsal must remain under .runtime')
        config = dict(config, rehearsal=True, updates=2000, train_hours=1, node_hours=1,
                      eval_count=4, max_steps=60, total_hours=2)
    else:
        run = batched.formal_run_path(run, FORMAL_PREFIXES)
    c = validate(config)
    with ProjectLock(run):
        identity = input_identity(c)
        run.mkdir(parents=True, exist_ok=True)
        path = run / 'manifest.json'
        if path.exists():
            if read_json(path) != identity:
                raise ValueError('N6F input/code/config identity drift')
        else:
            write_json(path, identity)
        state_path = run / 'state.json'
        s = read_json(state_path) if state_path.exists() else {
            'used_seconds': 0., 'active_since': None, 'children': []}
        for child in s.get('children', []):
            try:
                alive = abs(psutil.Process(child['pid']).create_time() - child['created']) < .01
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
            stop.unlink()
        s['active_since'] = time.time()
        write_json(state_path, s, overwrite=True)
        reason = ''
        for node in identity['plan']:
            if stop.exists():
                reason = 'STOP'
                break
            if s['used_seconds'] + (time.time() - s['active_since']) >= cap:
                reason = 'TOTAL_BUDGET'
                break
            if node_done(run, node, c):
                continue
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
                write_json(state_path, s, overwrite=True)
                while child.poll() is None:
                    batched.write_status(run, 'RUNNING', node['id'],
                                         used_seconds=round(s['used_seconds'] +
                                                            (time.time() - s['active_since']), 1),
                                         cap_seconds=cap, batch=c['batch'], kind=node['kind'],
                                         progress=node_progress(run, node, c))
                    time.sleep(10)
            code = child.returncode
            s = batched.reconcile(s)
            s['active_since'] = time.time()
            write_json(state_path, s, overwrite=True)
            if code == EXIT_DONE and node_done(run, node, c):
                batched.write_status(run, 'NODE_COMPLETE', node['id'])
                continue
            if code == EXIT_PAUSED:
                reason = 'STOP' if stop.exists() else 'NODE_BUDGET'
                batched.write_status(run, 'PAUSED', node['id'], exit_code=code, reason=reason)
                break
            batched.write_status(run, 'FAILED', node['id'], exit_code=code, log=str(logpath))
            return
        s = batched.reconcile(s)
        write_json(state_path, s, overwrite=True)
        summary = summary_of(run, identity, c)
        write_json(run / 'report.json', dict(summary, used_seconds=round(s['used_seconds'], 1)),
                   overwrite=True)
        if summary['complete'] == summary['nodes']:
            write_json(run / 'terminal.json', dict(summary, status='COMPLETE',
                                                   finished=batched.now()), overwrite=True)
            batched.write_status(run, 'COMPLETE', '', used_seconds=round(s['used_seconds'], 1),
                                 **summary)
        else:
            batched.write_status(run, 'PAUSED' if reason == 'STOP' else reason or 'INCOMPLETE', '',
                                 used_seconds=round(s['used_seconds'], 1), reason=reason, **summary)


def preflight_view(c):
    nodes = plan(c)
    trains = [n for n in nodes if n['kind'] == 'train']
    evaluations = [n for n in nodes if n['kind'] == 'eval']
    return {'verdict': 'PASS', 'identity': c['identity'], 'updates': c['updates'],
            'baseline_updates': c['baseline_updates'],
            'schedule_updates': c.get('schedule_updates') or c['updates'],
            'nodes': [n['id'] for n in nodes],
            'episodes_planned': len(evaluations) * c['eval_count'],
            'seed_window': [c['eval_seed_base'], c['eval_seed_base'] + c['eval_count'] - 1],
            'paired_with': c['paired_with'], 'pairing_reason': c['pairing_reason'],
            'estimated_wall_hours': round(len(trains) * c['updates'] * c['seconds_per_update'] / 3600
                                          + len(evaluations) * c['eval_count']
                                          * c['seconds_per_episode'] / 3600, 2),
            'train_hours_per_node': c['train_hours'], 'node_hours': c['node_hours'],
            'total_hours': c['total_hours'], 'formal_launch': False}


def main():
    ap = argparse.ArgumentParser(description='N6F training-budget control: train then evaluate')
    ap.add_argument('--run', type=Path, default=DEFAULT_RUN)
    ap.add_argument('--config', type=Path, default=CONFIG)
    ap.add_argument('--preflight', action='store_true')
    ap.add_argument('--launch', action='store_true')
    ap.add_argument('--start-detached', action='store_true')
    ap.add_argument('--pause', action='store_true')
    ap.add_argument('--status', action='store_true')
    ap.add_argument('--stage')
    ap.add_argument('--rehearsal', action='store_true')
    args = ap.parse_args()
    run = inside(ROOT, args.run)
    if args.pause:
        if not (ROOT / 'STOP').exists():
            write_json(ROOT / 'STOP', {'reason': 'N6F user pause', 'run': str(run)})
        print('Pause requested; the current node boundary decides when it takes effect.')
        return
    if args.stage:
        m = read_json(run / 'manifest.json')
        node = next(n for n in m['plan'] if n['id'] == args.stage)
        c = validate(m['config'])
        try:
            stage_node(run, node, c)
        except PAUSED_CLASSES as exc:
            print(f'PAUSED: {exc}', flush=True)
            sys.exit(EXIT_PAUSED)
        except RuntimeError as exc:
            stalled = 'budget' in str(exc).lower()
            print(f'PAUSED: {exc}' if stalled else f'FAILED: {exc}', flush=True)
            sys.exit(EXIT_PAUSED if stalled else EXIT_FAILED)
        except Exception:
            import traceback
            traceback.print_exc()
            sys.exit(EXIT_FAILED)
        return
    c = read_json(args.config)
    if args.rehearsal:
        c = dict(c, rehearsal=True, updates=2000, train_hours=1, node_hours=1, eval_count=4,
                 max_steps=60, total_hours=2)
    if args.preflight:
        print(json.dumps(preflight_view(validate(c)), indent=2))
    elif args.status:
        m = read_json(run / 'manifest.json')
        rows = [node_progress(run, n, m['config']) for n in m['plan']]
        print(json.dumps(dict(summary_of(run, m, m['config']), rows=rows), indent=2))
    elif args.start_detached:
        sys.exit(batched.start_detached(run, c, args.config, script=Path(__file__).resolve(),
                                        validator=validate, prefixes=FORMAL_PREFIXES))
    elif args.launch:
        execute(run, c, args.rehearsal)
    else:
        ap.error('Use --preflight, --launch, --start-detached, --pause, --status or --stage')


if __name__ == '__main__':
    main()
