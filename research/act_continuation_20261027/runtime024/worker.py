"""ACT019 cloud worker; provider admission and credential injection belong to Root.

No retry/resume: a prior output directory is refused, including partial runs.
The supervisor owns only its spawned child, not provider resource release.
"""
import argparse
import importlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import time

MAP_SHA = '675878da4254c3533ecd85c2594f8bb1527900abaf7e15c1f42d9edfae26b4a4'


def append(path, value):
    with Path(path).open('a', encoding='utf8') as f:
        f.write(json.dumps(value, allow_nan=False) + '\n'); f.flush(); os.fsync(f.fileno())


def save(path, value):
    path = Path(path)
    with path.with_suffix(path.suffix + '.pending').open('x', encoding='utf8') as f:
        json.dump(value, f, indent=2, allow_nan=False); f.flush(); os.fsync(f.fileno())
    os.replace(path.with_suffix(path.suffix + '.pending'), path)


def symbol(spec):
    module, name = spec.split(':')
    return getattr(importlib.import_module(module), name)


class Boundary:
    def __init__(self, stop, deadline):
        self.stop, self.deadline, self.inflight = stop, deadline, False

    def ensure(self):
        if self.stop(): raise RuntimeError('STOP_REQUESTED')
        if time.monotonic() >= self.deadline: raise RuntimeError('SETUP_DEADLINE')


def extract_arrays(archive, rows, target, boundary):
    """Select only registered regular members; verify bytes before commit."""
    import hashlib
    import tarfile
    target = Path(target).resolve(); target.mkdir()
    wanted = {r['relative_path']: r for r in rows}
    if len(wanted) != len(rows): raise ValueError('Duplicate requested members')
    seen = set()
    with tarfile.open(archive) as stream:
        for member in stream:
            boundary.ensure()
            if member.name not in wanted: continue
            row = wanted[member.name]
            if member.name in seen or not member.isfile() or member.size != row['size_bytes']:
                raise ValueError('Invalid/duplicate selected archive member')
            path = (target / member.name).resolve(); path.relative_to(target)
            path.parent.mkdir(parents=True, exist_ok=True)
            pending = path.with_suffix(path.suffix + '.pending'); h = hashlib.sha256()
            with stream.extractfile(member) as src, pending.open('xb') as dst:
                for chunk in iter(lambda: src.read(1024**2), b''):
                    boundary.ensure(); h.update(chunk); dst.write(chunk)
                dst.flush(); os.fsync(dst.fileno())
            if h.hexdigest() != row['sha256']: raise ValueError('Selected array SHA differs')
            os.replace(pending, path); seen.add(member.name)
    if seen != set(wanted): raise ValueError('Missing selected array members')


def production(config, event, stop, phase):
    from research.act_continuation_20261027.resume_science_20261028 import assets, audit
    from research.act_time_20261021.formal_data_transport import restore
    from research.pusht_formal_eval_20261024.restore_model import restore as restore_model
    from research.pusht_formal_eval_20261024.models import load
    from research.pusht_formal_act_20261024.portable_unit.dataset_adapter import Dataset
    source = Path(config['source_root']).resolve(); work = Path(config['output']).resolve()
    audit.require(source == audit.ROOT.resolve(), 'Execute packet imports from the specified source root')
    mapping_path = source/'reports/project_status_20261028/act_resume_science019/ASSET_MAP001.json'
    audit.require(audit.sha(mapping_path) == MAP_SHA, 'Exact asset map')
    audit.require(audit.sha(audit.OUT/'PLAN.json') == assets.PLAN_SHA, 'Exact plan')
    mapping = audit.read(mapping_path)
    # The factory returns the original API exposing verify_bytes(id,sha,size,sink).
    # No credential paths or secrets are copied into config/receipts.
    api_factory = symbol(config['api_factory'])
    boundary = Boundary(stop, config['_started'] + config['setup_seconds'])
    payload = work/'payload'; payload.mkdir()
    archive = payload/'DATA192.tar'
    boundary.ensure(); event('data_restore_entered', {})
    receipt = restore(mapping['dataset']['provider'], api_factory, boundary, archive)
    save(work/'DATA_RESTORE.json', receipt)
    extract_arrays(archive, mapping['dataset']['arrays'], payload/'data', boundary)
    def get(ref, path):
        boundary.ensure()
        with Path(path).open('xb') as f:
            count = api_factory().verify_bytes(ref['file_id'], ref['sha256'], ref['bytes'], f)
            f.flush(); os.fsync(f.fileno())
        boundary.ensure()
        audit.require(count == ref['bytes'] and assets.verify(Path(path), ref), 'Provider GET bytes')
    (payload/'shared').mkdir()
    get(mapping['backbone']['provider'], payload/'shared/resnet18-f37072fd.pth')
    training = audit.read(source/mapping['training']['path'])
    common = Path(os.path.commonpath([str(source), str(work)]))
    shared = {key:(source/value['path']).relative_to(common).as_posix() for key,value in mapping['shared'].items()}
    shared['backbone'] = (payload/'shared/resnet18-f37072fd.pth').relative_to(common).as_posix()
    for name in audit.MODELS:
        boundary.ensure(); item = mapping['models'][name]; event('model_restore_entered', {'model': name})
        restore_model(common, (payload/'models'/name).relative_to(common).as_posix(),
                      source/item['metadata']['model_manifest']['path'],
                      source/item['metadata']['model_provider_ref']['path'], shared, training, name, get)
    metadata = source/'.runtime/act_eval_suffix_20261024/packet002/cold'
    boundary.ensure()
    resolution = assets.resolve(mapping, common, payload/'data', payload, metadata)
    save(work/'INPUT_RESOLUTION.json', resolution)
    audit.require(not resolution['missing'], 'Complete original mounts')
    models = {}
    os.environ['TORCH_HOME'] = str(work/'torch_cache')
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    os.environ['HF_HUB_OFFLINE'] = '1'
    try:
        dataset = Dataset(payload/'data', audit.read(source/mapping['shared']['data_manifest']['path']),
                          audit.read(source/mapping['shared']['data_manifest']['path'])['data']['small_episode_ids'])
        for name in audit.MODELS:
            boundary.ensure(); models[name] = load(common, resolution['model_bindings'][name], training, name, event)
        boundary.ensure(); phase.value = time.monotonic(); event('inference_started', {'cap_seconds': 900})
        yield from audit.run_loaded(audit.read(audit.OUT/'PLAN.json'), dataset, models, stop=stop, deadline_seconds=900)
    finally:
        models.clear()


def child(config, stopped, phase, implementation):
    output = Path(config['output'])
    def event(kind, value): append(output/'EVENTS.jsonl', dict(kind=kind, value=value, monotonic=time.monotonic()))
    try:
        for row in symbol(implementation)(config, event, stopped.is_set, phase):
            append(output/'ROWS.jsonl', row)
        save(output/'CHILD_RETURN.json', {'status': 'CLEAN_EXHAUSTION'})
    except BaseException as exc:
        # Do not serialize exception text: transports can include credential URLs.
        append(output/'ERRORS.jsonl', {'type': type(exc).__name__, 'reason': 'WORKER_EXCEPTION', 'monotonic': time.monotonic()})
        save(output/'CHILD_RETURN.json', {'status': 'ERROR', 'type': type(exc).__name__})


def stop_owned_child(proc, stopped):
    """Bounded cleanup of precisely this process; no descendant/release claim."""
    stopped.set()
    for action in (None, 'terminate', 'kill'):
        if not proc.is_alive(): return True
        if action:
            try: getattr(proc, action)()
            except (OSError, ValueError): pass
        proc.join(0.25 if action is None else 5)
    return not proc.is_alive()


def run(config, *, implementation=__name__ + ':production'):
    """Finite fresh run. setup_seconds and total_seconds are Root-frozen caps.

    api_factory is an importable module:callable using Root-injected credentials.
    stop_path must be the explicit owner STOP file. No automatic replay.
    """
    config = dict(config)
    for key in ('setup_seconds', 'total_seconds'):
        if not isinstance(config[key], (int, float)) or not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError('Explicit finite Root budget required')
    output = Path(config['output']).resolve(); output.mkdir(parents=True, exist_ok=False)
    config['output'] = str(output); config['_started'] = time.monotonic()
    ctx = mp.get_context('spawn'); stopped = ctx.Event(); phase = ctx.Value('d', 0)
    proc = ctx.Process(target=child, args=(config, stopped, phase, implementation))
    reason = None
    cleanup_attempted = False
    save(output/'INTENT.json', {k:v for k,v in config.items() if k != 'api_factory'})
    try:
        if Path(config['stop_path']).exists(): reason = 'STOP_BEFORE_START'
        else:
            proc.start()
            while proc.is_alive():
                now = time.monotonic()
                if Path(config['stop_path']).exists(): reason = 'STOP_REQUESTED'
                elif now-config['_started'] >= config['total_seconds']: reason = 'TOTAL_DEADLINE'
                elif phase.value and now-phase.value >= 900: reason = 'INFERENCE_DEADLINE'
                elif not phase.value and now-config['_started'] >= config['setup_seconds']: reason = 'SETUP_DEADLINE'
                if reason:
                    cleanup_attempted = True
                    stop_owned_child(proc, stopped)
                    break
                proc.join(0.1)
    except BaseException as exc:
        reason = 'SUPERVISOR_' + type(exc).__name__
    finally:
        if proc.pid and proc.is_alive() and not cleanup_attempted:
            stop_owned_child(proc, stopped)
    if proc.pid and proc.is_alive():
        # This is an unresolved owner incident, NOT a terminal or release proof.
        incident=dict(status='CHILD_EXIT_UNCONFIRMED', reason=reason, child_pid=proc.pid,
                      child_alive=True, provider_release_verified=False,
                      descendants_verified=False, automatic_replay_allowed=False)
        save(output/'EXIT_UNCONFIRMED.json', incident)
        return incident
    rows = []; torn = False
    path = output/'ROWS.jsonl'
    if path.exists():
        for line in path.read_text(encoding='utf8', errors='replace').splitlines():
            try: rows.append(json.loads(line))
            except (ValueError, UnicodeError): torn = True
    returned = output/'CHILD_RETURN.json'
    result = json.loads(returned.read_text()) if returned.exists() else {}
    # Require exactly the registered ordered keys, not merely a count.
    from research.act_continuation_20261027.resume_science_20261028 import audit
    plan = audit.read(audit.OUT/'PLAN.json')
    expected = [(m,q['root'],q['quarter'],q['t']) for m in audit.MODELS for q in plan['queries']]
    actual = [(r.get('model'),r.get('root'),r.get('quarter'),r.get('t')) for r in rows]
    complete = not reason and not torn and proc.exitcode == 0 and result.get('status') == 'CLEAN_EXHAUSTION' and actual == expected
    if not complete:
        append(output/'ERRORS.jsonl', dict(type='OwnerTerminal', reason=reason or result.get('status','CHILD_EXIT_WITHOUT_RECEIPT'), persisted_rows=len(rows)))
    terminal = dict(status='COMPLETE_FIXED_384' if complete else 'PARTIAL_OR_ERROR', reason=reason or result.get('status','CHILD_EXIT_WITHOUT_RECEIPT'),
                    persisted_rows=len(rows), torn_row=torn, child_exitcode=proc.exitcode,
                    child_alive=bool(proc.pid and proc.is_alive()), elapsed_seconds=time.monotonic()-config['_started'],
                    plan_sha256=audit.sha(audit.OUT/'PLAN.json'), scientific_aggregate_emitted=False,
                    provider_release_verified=False, automatic_replay_allowed=False)
    save(output/'TERMINAL.json', terminal)
    return terminal


if __name__ == '__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--config', required=True)
    args=parser.parse_args(); result=run(json.loads(Path(args.config).read_text()))
    print(json.dumps(result)); raise SystemExit(0 if result['status']=='COMPLETE_FIXED_384' else 2)
