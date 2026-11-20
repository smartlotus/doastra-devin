"""Finite missing-only successor. Root binds a fresh original grant at dispatch.

Only pinned Drive GET media reads and original numeric extraction are reachable.
No automatic replay, accepted31 re-read, raw-tar write or geometry revision.
"""
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import time

INDEX_SHA = '899dc3afd6cc204875abe1cf4ac62670323fa053feb565f865e3f824bf9c73af'
PLAN_SHA = '5fa075c1aeaff3cf63b54dbc9c6584b6fcc7e4899c6514e415167dc6b2d4b462'
ACCEPTANCE_SHA = '2fc70b4dc816c5e2c63209e9a17c2962a455ff9edd6656987540d2b46ccc5251'
EXTRACT_SHA = 'c5ce70010b307b692b748ffd73ae67bd66a22e9944d7ecbb903e3bbb0af15dbc'
TRANSPORT_SHA = '442887732886fdaa2477aee965194407ab91d961fcb87fa8c7f4e73a9e360bb1'
OLD_GRANT_SHA = '134c4024b6a906aa9442191ba94ec45cdfa6c6871acf5faa2acbaf317ca54180'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_pinned(path, expected):
    raw = Path(path).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, 'Exact source SHA required')
    return json.loads(raw)


def load(path, name, expected):
    require(sha(path) == expected, 'Exact source SHA required')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def publish(path, raw):
    """No overwrite, bounded metadata; preserve pending bytes on interruption."""
    path = Path(path)
    require(len(raw) <= 2*1024**2, 'Metadata output cap')
    pending = path.with_suffix(path.suffix+'.pending')
    require(not path.exists() and not pending.exists(), 'Existing output/pending preserved')
    with pending.open('xb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    os.link(pending, path)
    pending.unlink()


def write(path, value):
    publish(path, (json.dumps(value, indent=2, allow_nan=False)+'\n').encode())


def select_records(source, shard_id):
    """Validate the fixed partition before touching a grant or transport."""
    source = Path(source)
    plan = read_pinned(source/'PLAN.json', PLAN_SHA)
    index = read_pinned(source/'SOURCE_INDEX.json', INDEX_SHA)
    episodes = index['episodes']
    all_roots = [r['root'] for r in episodes]
    done, missing = plan['accepted_roots'], plan['missing_roots']
    require(plan['source_index_sha256'] == INDEX_SHA and plan['prior_acceptance_sha256'] == ACCEPTANCE_SHA,
            'Prior evidence identity differs')
    require(len(all_roots) == len(set(all_roots)) == 96 and len(done) == len(set(done)) == 31
            and len(missing) == len(set(missing)) == 65 and not set(done) & set(missing)
            and set(done) | set(missing) == set(all_roots), 'Exact31/65 partition differs')
    require(sum(r['raw']['bytes'] for r in episodes) == 2495887360, 'Original96 byte scope differs')
    flat = [r for s in plan['shards'] for r in s['roots']]
    require(len(plan['shards']) == 4 and len(flat) == len(set(flat)) == 65 and set(flat) == set(missing),
            'Disjoint complete missing65 shards required')
    matches = [s for s in plan['shards'] if s['shard_id'] == shard_id]
    require(len(matches) == 1, 'Unknown fixed shard')
    shard = matches[0]
    records = [r for r in episodes if r['root'] in set(shard['roots'])]
    require([r['root'] for r in records] == shard['roots'] and len(records) == shard['root_count']
            and sum(r['raw']['bytes'] for r in records) == shard['original_tar_bytes'], 'Exact shard identity differs')
    return plan, shard, records


def validate_config(cfg, source, now):
    require(cfg['schema'] == 'act.expert96.missing65-cpu-read.v2' and cfg['status'] == 'ROOT_BOUND',
            'Root must late-bind the unbound draft')
    require(cfg['plan_sha256'] == PLAN_SHA and cfg['source_index_sha256'] == INDEX_SHA,
            'Frozen input identity differs')
    require(cfg['authorization'] == 'USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016'
            and cfg['worker_seconds'] == 900 and cfg['subprocess_seconds'] == 990
            and cfg['provider_seconds'] == 1200 and cfg['gpu'] is False
            and cfg['model_calls'] == cfg['native_calls'] == cfg['training_updates'] == 0
            and cfg['automatic_replay'] is False and cfg['grant_is_original'] is True,
            'Finite read-only scope differs')
    plan, shard, records = select_records(source, cfg['shard_id'])
    require(cfg['roots'] == shard['roots'] and cfg['original_tar_bytes'] == shard['original_tar_bytes'],
            'Configuration cannot add/reorder accepted roots or expand shard')
    numbers = [cfg[k] for k in ('bound_epoch', 'dispatch_not_after_epoch', 'grant_issued_epoch', 'grant_expires_epoch')]
    require(all(type(x) in (int, float) and math.isfinite(x) for x in numbers), 'Finite binding times required')
    require(now-360 <= cfg['bound_epoch'] <= now
            and cfg['bound_epoch'] <= cfg['dispatch_not_after_epoch'] <= cfg['bound_epoch']+360
            and now <= cfg['dispatch_not_after_epoch'], 'Fresh dispatch window exhausted')
    require(0 < cfg['grant_issued_epoch'] <= cfg['bound_epoch']
            and cfg['grant_expires_epoch'] >= now+1020, 'Fresh original grant must cover900s plus120s reserve')
    grant_sha = cfg['grant_sha256']
    require(isinstance(grant_sha, str) and len(grant_sha) == 64
            and all(c in '0123456789abcdef' for c in grant_sha)
            and grant_sha not in (OLD_GRANT_SHA, '0'*64), 'New original grant SHA required')
    paths = cfg['grant_paths']
    require(isinstance(paths, list) and 1 <= len(paths) <= 2 and len(set(paths)) == len(paths)
            and all(isinstance(p, str) and Path(p).is_absolute() for p in paths), 'One original mounted grant required')
    return plan, shard, records


def deadline(signum, frame):
    raise TimeoutError('Finite missing-only CPU deadline')


def execute(config, source, output):
    source, output = Path(source), Path(output)
    cfg = json.loads(Path(config).read_bytes())
    now = time.time()
    plan, shard, records = validate_config(cfg, source, now)
    # Refuse reuse before any credential open or GET; output is a new run, never CPU001.
    require(not output.exists() and 'cpu001' not in output.parts, 'New successor output required')
    require(not (output.parent/'STOP').exists(), 'Read STOP requested before dispatch')
    require(hasattr(signal, 'SIGALRM') and hasattr(signal, 'setitimer'), 'Linux finite-signal worker required')
    ex = load(source/'extract.py', 'act_fixed96_original_extract', EXTRACT_SHA)
    tr = load(source/'drive_transport.py', 'act_pinned_missing65_transport', TRANSPORT_SHA)
    candidates = [Path(p) for p in cfg['grant_paths'] if Path(p).is_file()]
    require(len(candidates) == 1 and sha(candidates[0]) == cfg['grant_sha256'], 'Exact one original grant required')
    grant = json.loads(candidates[0].read_bytes())
    require(set(grant) == {'access_token', 'expires_at_epoch', 'scopes'}
            and grant['expires_at_epoch'] == cfg['grant_expires_epoch']
            and grant['expires_at_epoch'] >= time.time()+1020, 'Original short grant expiry differs')
    del grant
    output.mkdir(parents=True, exist_ok=False)
    publish(output/'SOURCE_INDEX.json', (source/'SOURCE_INDEX.json').read_bytes())
    publish(output/'PLAN.json', (source/'PLAN.json').read_bytes())
    write(output/'INTENT.json', dict(config_sha256=sha(config), plan_sha256=PLAN_SHA,
          source_index_sha256=INDEX_SHA, prior_acceptance_sha256=ACCEPTANCE_SHA,
          shard_id=shard['shard_id'], roots=shard['roots'], original_tar_bytes=shard['original_tar_bytes'],
          worker_seconds=900, subprocess_seconds=990, provider_seconds=1200))
    ex.HERE = output
    result = dict(schema='act.expert96.missing65-cpu-result.v2', status='READING',
                  source_index_sha256=INDEX_SHA, plan_sha256=PLAN_SHA, prior_acceptance_sha256=ACCEPTANCE_SHA,
                  shard_id=shard['shard_id'], intended_roots=shard['roots'], verified=[], failed_root=None,
                  gpu=False, new_model_calls=0, new_native_calls=0, new_training_updates=0,
                  raw_archives_saved=0, automatic_replay=False, started_epoch=now)
    api = None
    old_handler = signal.signal(signal.SIGALRM, deadline)
    signal.setitimer(signal.ITIMER_REAL, max(.001, 900-(time.time()-now)))
    try:
        api = tr.DriveAPI(tr.ShortAuth(candidates[0]))
        for row in records:
            result['failed_root'] = row['root']
            if (output.parent/'STOP').exists():
                raise InterruptedError('Read STOP requested')
            # Only exact pinned media GET; requests have no retries or redirects.
            response = api.request('GET', tr.API+'files/'+tr.identifier(row['raw']['file_id']),
                                   params={'alt':'media'}, headers={'Cache-Control':'no-cache', 'Accept-Encoding':'identity'},
                                   stream=True)
            try:
                response.raw.decode_content = False
                projection = ex.extract_stream(response.raw, row)
            finally:
                response.close()
            committed = ex.commit(projection)
            result['verified'].append(dict(root=row['root'], bytes=committed['bytes'], sha256=committed['sha256'],
                 states=len(projection['states']), actions=row['steps'], original_tar_sha256=row['raw']['sha256'],
                 original_tar_bytes=row['raw']['bytes']))
            print(json.dumps(dict(event='MISSING_EXPERT_ROOT_VERIFIED', root=row['root'],
                                  verified=len(result['verified']), total=len(records))), flush=True)
        result.update(status='ALL_SHARD_ORIGINAL_BYTES_VERIFIED', failed_root=None)
    except BaseException as error:
        # Never print transport exceptions, URLs, tokens or grant contents.
        result.update(status='PARTIAL_OR_FAILED_NO_AUTOMATIC_REPLAY', error_type=type(error).__name__)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)
        if api is not None:
            api.session.close()
        result.update(finished_epoch=time.time(), verified_count=len(result['verified']))
        write(output/'RESULT.json', result)
    print(json.dumps(dict(event='MISSING_EXPERT_READ_TERMINAL', status=result['status'], verified=result['verified_count'])), flush=True)
    return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--source', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    value = execute(args.config, args.source, args.output)
    raise SystemExit(0 if value['status'] == 'ALL_SHARD_ORIGINAL_BYTES_VERIFIED' else 2)
