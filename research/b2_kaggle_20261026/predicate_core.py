"""B2 R2: read parent Truth only; write separate, atomic diagnostic batches.

No model, controller, simulator, browser, cloud or parent-state writes occur here.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import time
import uuid

HERE = Path(__file__).resolve().parent
FIELDS = ('object_pose', 'goal_pose', 'ee_pose', 'linear_speed', 'angular_speed',
          'fixed_contact', 'moving_contact', 'table_contact', 'jaw_open')
METRICS = ('contact', 'historical_lifted', 'stable_lift5', 'planar_after_lift',
           'release', 'retreat', 'place_first_hit', 'full_success')
UNKNOWN = 'UNKNOWN'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def packed(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(',', ':')).encode('utf-8')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, value):
    data = packed(value)
    with Path(path).open('xb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def replace_json(path, value):
    temp = path.with_name('.' + path.name + '.' + uuid.uuid4().hex)
    save(temp, value)
    os.replace(temp, path)


def inside(root, relative):
    if not isinstance(relative, str) or not relative or '\\' in relative or ':' in relative:
        raise ValueError('Unsafe relative path')
    p = Path(relative)
    if p.is_absolute() or '..' in p.parts:
        raise ValueError('Path traversal')
    resolved = (root / p).resolve()
    resolved.relative_to(root.resolve())
    current = root / p
    while current != root:
        if current.is_symlink():
            raise ValueError('Symlink input')
        current = current.parent
    return resolved


def checked(root, ref, check):
    check()
    path = inside(root, ref['path'])
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            check()
            h.update(block)
    if h.hexdigest() != ref['sha256']:
        raise ValueError('Parent hash mismatch: ' + ref['path'])
    return path


def digest_string(value, nullable=False):
    if nullable and value is None:
        return
    if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError('Expected lowercase SHA256')


def unknown(reason, n):
    return dict(status='UNKNOWN', reason=reason, steps=n, **{k: UNKNOWN for k in METRICS},
                max_lift_ready_streak=UNKNOWN, lift_witness_frames=[],
                first_drop='UNKNOWN_NO_FROZEN_UNINTENTIONAL_DROP_DEFINITION')


def predicates(arrays, n, spec):
    """Full episode only. frame0 never contributes history/events/streaks."""
    if type(n) is not int or not 0 <= n <= spec['max_steps']:
        raise ValueError('Invalid accepted steps')
    if not isinstance(arrays, dict):
        return unknown('MALFORMED_TRUTH_CONTAINER', n)
    if any(k not in arrays for k in (*FIELDS, 'time')):
        return unknown('MISSING_TRUTH_OR_TIME_FIELD', n)
    try:
        if any(not isinstance(arrays[k], (list, tuple)) for k in (*FIELDS, 'time')):
            return unknown('MALFORMED_TRUTH_FIELD_CONTAINER', n)
        if any(len(arrays[k]) != n + 1 for k in (*FIELDS, 'time')):
            return unknown('N_ACTIONS_REQUIRE_N_PLUS_ONE_STATES', n)
        def numeric(value):
            # Reject strings and booleans; never validate a converted value then
            # operate on the original incompatible object later in the tracker.
            return type(value) in (int, float) and math.isfinite(value)
        for i in range(n + 1):
            if not numeric(arrays['time'][i]) or abs(arrays['time'][i] - i / spec['control_hz']) > 1e-12:
                return unknown('INVALID_OR_NON_ORIGINAL_TIME', n)
            for name in FIELDS[:3]:
                v = arrays[name][i]
                if not isinstance(v, (list, tuple)) or len(v) < 3 or any(not numeric(x) for x in v[:3]):
                    return unknown('MISSING_NONFINITE_TRUTH', n)
            if any(not numeric(arrays[k][i]) or arrays[k][i] < 0 for k in FIELDS[3:5]):
                return unknown('INVALID_SPEED', n)
            if any(type(arrays[k][i]) is not bool for k in FIELDS[5:]):
                return unknown('CONTACT_FIELDS_MUST_BE_BOOLEAN', n)
    except (TypeError, ValueError, IndexError, OverflowError):
        return unknown('MALFORMED_TRUTH', n)
    lifted = False
    ls = ps = max_lift = 0
    first_lift5 = first_place = None
    events = {k: None for k in ('contact', 'historical_lifted', 'planar_after_lift', 'release', 'retreat')}
    for i in range(1, n + 1):
        xyz, goal, ee = (arrays[k][i][:3] for k in FIELDS[:3])
        grasped = arrays['fixed_contact'][i] and arrays['moving_contact'][i]
        elevated = xyz[2] >= spec['cube_half_size'] + spec['lift_height']
        lifted = lifted or (grasped and elevated and not arrays['table_contact'][i])
        stable = arrays['linear_speed'][i] <= spec['max_linear_speed'] and arrays['angular_speed'][i] <= spec['max_angular_speed']
        planar = math.hypot(xyz[0]-goal[0], xyz[1]-goal[1]) <= spec['place_tolerance']
        supported = arrays['table_contact'][i] and abs(xyz[2]-spec['cube_half_size']) < .004
        released = arrays['jaw_open'][i] and not arrays['fixed_contact'][i] and not arrays['moving_contact'][i]
        retreat = math.dist(xyz, ee) >= spec['retreat_distance']
        for k, flag in dict(contact=grasped, historical_lifted=lifted, planar_after_lift=lifted and planar,
                            release=lifted and released, retreat=(events['release'] is not None or (lifted and released)) and retreat).items():
            if flag and events[k] is None:
                events[k] = i
        ls = ls + 1 if lifted and elevated and grasped and stable else 0
        ps = ps + 1 if lifted and planar and supported and released and retreat and stable else 0
        max_lift = max(max_lift, ls)
        if ls >= 5 and first_lift5 is None:
            first_lift5 = i
        if ps >= 5 and first_place is None:
            first_place = i
    result = dict(status='VALID', reason='', steps=n, historical_lifted=lifted,
                  stable_lift5=first_lift5 is not None, full_success=ps >= 5,
                  place_first_hit=first_place is not None, max_lift_ready_streak=max_lift,
                  first_lift5_frame=first_lift5, first_place_frame=first_place,
                  lift_witness_frames=list(range(first_lift5-4, first_lift5+1)) if first_lift5 else [],
                  first_drop='UNKNOWN_NO_FROZEN_UNINTENTIONAL_DROP_DEFINITION')
    for k, v in events.items():
        result[k] = v is not None
        result['first_' + k + '_frame'] = v
        result['first_' + k + '_time'] = arrays['time'][v] if v is not None else 'NOT_OBSERVED'
    return result


def identity(unit):
    return sha(packed([unit['checkpoint_sha256'], unit['root'], unit['parent_episode']]))


def validate_unit(unit, contract):
    for k in ('parent_run', 'parent_episode', 'root', 'parent_trace_sha256', 'task_spec_hash',
              'observation_contract_hash', 'checkpoint_sha256', 'split', 'dose', 'optimizer_seed',
              'termination', 'source_kind', 'parent_line', 'task', 'role', 'initial_state_sha256'):
        if k not in unit:
            raise ValueError('Missing parent identity: ' + k)
    for k in ('parent_trace_sha256', 'task_spec_hash', 'observation_contract_hash', 'initial_state_sha256'):
        digest_string(unit[k])
    digest_string(unit['checkpoint_sha256'], nullable=unit['role'] == 'training_demonstration')
    if unit['role'] == 'training_demonstration' and unit['checkpoint_sha256'] is None:
        digest_string(unit.get('teacher_source_sha256'))
    if unit['split'] not in contract['splits'] or unit['source_kind'] != 'parent_diagnostic':
        raise ValueError('Illegal split/source kind')
    if unit['parent_line'] != 'branch1_cubeplace' or unit['task'] != 'cube_place':
        raise ValueError('Not a B1 CubePlace parent')
    if type(unit['root']) is not int or unit['root'] < 0 or not isinstance(unit['parent_episode'], str) or not unit['parent_episode']:
        raise ValueError('Invalid root/episode')
    if unit['dose'] not in (30, 120) or unit['role'] not in ('evaluation', 'training_demonstration'):
        raise ValueError('Unsupported R2 role/dose')
    if unit['role'] == 'evaluation' and (type(unit['optimizer_seed']) is not int or unit['split'] not in ('development', 'confirmation')):
        raise ValueError('Evaluation requires seed and evaluation split')
    if unit['role'] == 'training_demonstration' and (unit['split'] != 'train' or unit['optimizer_seed'] is not None):
        raise ValueError('Demonstration is not a trained-model evaluation')
    if unit['task_spec_hash'] != sha(packed(contract['task_spec'])):
        raise ValueError('TaskSpec changed')
    if any(t in unit['parent_run'].lower() for t in contract['excluded_run_markers']):
        raise ValueError('Archived parent is not new R2 evidence')
    if unit['parent_trace_sha256'] in contract.get('archived_development_trace_hashes', []):
        raise ValueError('Archived trace bytes cannot become new parent evidence')


def load_truth(path):
    if path.suffix == '.json':
        return read(path)
    if path.suffix != '.npz':
        raise ValueError('Only declared JSON/NPZ Truth adapters')
    import numpy as np  # Lazy array decode, no model/simulator imports.
    with np.load(path, allow_pickle=False) as blob:
        return {k: blob[k].tolist() for k in (*FIELDS, 'time') if k in blob.files}


def tables(rows):
    groups = {}
    for row in rows:
        group = groups.setdefault((row['role'], row['split'], row['dose'], row['optimizer_seed']), [])
        group.append(row)
    cross = []
    for (role, split, dose, seed), group in groups.items():
        counts = {f'lift_{a}_place_{b}': sum(r['stable_lift5'] is a and r['full_success'] is b for r in group)
                  for a in (False, True) for b in (False, True)}
        cross.append(dict(role=role, split=split, dose=dose, optimizer_seed=seed, denominator=len(group),
                          unknown=sum(r['status'] != 'VALID' for r in group), **counts))
    return cross


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r)) or ['root', 'status']
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()})


def process(root, manifest_path, output, contract_path, admission_path, fixture=False, fault=None):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output == root or output.is_relative_to(root):
        raise ValueError('Diagnostic output must be outside immutable parent input root')
    contract = read(contract_path)
    if not fixture and output != Path(contract_path).resolve().parent / contract['output_directory']:
        raise ValueError('Use the sole contract-bound output/CPU ledger')
    if contract['processor_sha256'] != sha(Path(__file__).read_bytes()):
        raise ValueError('Processor changed after freeze')
    admission = read(admission_path)
    if admission.get('contract_sha256') != sha(Path(contract_path).read_bytes()):
        raise ValueError('Admission/contract mismatch')
    if fixture != (admission.get('mode') == 'FIXTURE_ONLY'):
        raise ValueError('Fixtures never enter scientific output')
    if not fixture and admission.get('status') != 'B1_OWNER_BATCH_ADMITTED':
        raise ValueError('Correct B1 owner artifact admission required')
    output.mkdir(parents=True, exist_ok=True)
    lock = output / 'WRITER.lock'
    save(lock, dict(pid=os.getpid(), started=time.time()))
    start, cpu = time.monotonic(), time.process_time()
    attempt_path = None
    try:
        attempts = sorted(output.glob('ATTEMPT_*.json'))
        used = contract['preparation_cpu_reservation_seconds'] + sum(read(p).get('charged_cpu_seconds', contract['cpu_seconds_cap']) for p in attempts)
        remaining = contract['cpu_seconds_cap'] - used
        if remaining <= 0:
            raise RuntimeError('Cumulative CPU budget exhausted')
        attempt_path = output / ('ATTEMPT_' + uuid.uuid4().hex + '.json')
        save(attempt_path, dict(status='STARTED', charged_cpu_seconds=remaining))
        def check():
            if time.process_time()-cpu >= remaining or time.monotonic()-start >= contract['max_batch_wall_seconds']:
                raise RuntimeError('Cumulative CPU/batch wall budget exhausted')
        rows, history = [], []
        if list(output.glob('.pending_*')):
            raise ValueError('Partial diagnostic commit requires explicit audit; no automatic retry')
        for directory in sorted(output.glob('batch_*')):
            receipt = read(directory / 'COMMITTED.json')
            if receipt['parent_commit'] != (history[-1] if history else None):
                raise ValueError('Broken commit chain')
            for name, h in receipt['files'].items():
                if sha((directory / name).read_bytes()) != h:
                    raise ValueError('Damaged previous commit')
            rows = read(directory / 'PARENT_MAP.json')
            history.append(sha((directory / 'COMMITTED.json').read_bytes()))
        manifest_bytes = Path(manifest_path).read_bytes()
        manifest_hash = sha(manifest_bytes)
        if manifest_hash != admission['manifest_sha256']:
            raise ValueError('Batch changed after owner admission')
        batch = json.loads(manifest_bytes.decode('utf-8-sig'))
        if batch['owner'] != contract['b1_owner'] or batch['line'] != 'branch1_cubeplace' or batch['status'] != 'SEALED':
            raise ValueError('Unsealed/wrong-owner parent batch')
        if batch['campaign'] != admission['campaign'] or batch['campaign'] != contract['parent_campaign']:
            raise ValueError('Parent campaign mismatch')
        digest_string(batch['parent_campaign_contract_sha256'])
        if batch['parent_campaign_contract_sha256'] != admission['parent_campaign_contract_sha256']:
            raise ValueError('Parent campaign contract mismatch')
        if batch['schema'] != 'doastra.b1.r2.parent_batch.v1':
            raise ValueError('Unsupported parent batch schema')
        seeds = batch['optimizer_seeds']
        if (len(seeds) != 3 or len(set(seeds)) != 3 or any(type(s) is not int for s in seeds)
                or seeds != admission['optimizer_seeds']):
            raise ValueError('Default three-seed registration mismatch; reduced design needs separate contract')
        by_id = {r['stable_id']: r for r in rows}
        new_rows = []
        for unit in batch['units']:
            check()
            validate_unit(unit, contract)
            if unit['role'] == 'evaluation' and unit['optimizer_seed'] not in seeds:
                raise ValueError('Unregistered optimizer seed')
            key = identity(unit)
            fingerprint = sha(packed(unit))
            if key in by_id:
                if by_id[key]['parent_record_sha256'] != fingerprint:
                    raise ValueError('Existing identity hash/metadata changed')
                continue
            for old in [*rows, *new_rows]:
                if old['root'] == unit['root'] and old['split'] != unit['split']:
                    raise ValueError('Cross-split parent root')
                if old['root'] == unit['root'] and old['initial_state_sha256'] != unit['initial_state_sha256']:
                    raise ValueError('Paired physical initial state differs')
                if old['parent_episode'] == unit['parent_episode'] and old['split'] != unit['split']:
                    raise ValueError('Parent episode split changed')
            trace = checked(root, unit['trace'], check)
            if unit['trace']['sha256'] != unit['parent_trace_sha256']:
                raise ValueError('Trace identity mismatch')
            receipt_path = checked(root, unit['receipt'], check)
            parent = read(receipt_path)
            for k in ('parent_run', 'root', 'parent_episode', 'checkpoint_sha256', 'split', 'dose', 'optimizer_seed',
                      'parent_trace_sha256', 'task_spec_hash', 'observation_contract_hash', 'termination',
                      'initial_state_sha256', 'role', 'source_kind', 'parent_line', 'task'):
                if parent.get(k) != unit[k]:
                    raise ValueError('Parent receipt identity mismatch: ' + k)
            n = parent['steps']
            if parent.get('accepted_actions') != n:
                raise ValueError('Parent action count/accepted steps mismatch')
            if unit.get('accepted_frame_range') != [1, n]:
                raise ValueError('Only complete parent episode; slices are not new units')
            result = predicates(load_truth(trace), n, contract['task_spec'])
            check()
            if result['status'] == 'VALID' and (type(parent.get('success')) is not bool or parent['success'] != result['full_success']):
                result = unknown('PARENT_RECEIPT_SUCCESS_MISMATCH', n)
            if parent.get('status') != 'COMPLETE':
                result = unknown('PARENT_TECHNICAL_MISSING:' + str(parent.get('status')), n)
            row = {**unit, **result, 'stable_id': key, 'parent_record_sha256': fingerprint,
                   'line': 'branch2_cube_lift_diagnostic', 'processed_version': contract['predicate_version'],
                   'processor_sha256': contract['processor_sha256'], 'receipt_sha256': unit['receipt']['sha256']}
            new_rows.append(row)
            by_id[key] = row
        all_rows = rows + new_rows
        if sum(r['role'] == 'evaluation' for r in all_rows) > contract['max_evaluation_parent_units']:
            raise RuntimeError('Round evaluation unit cap')
        if len({r['root'] for r in all_rows if r['role'] == 'training_demonstration'}) > contract['max_training_parent_roots']:
            raise RuntimeError('Round training root cap')
        if not new_rows:
            return dict(status='NO_NEW_PARENT_UNITS', total=len(rows), added=0)
        check()
        stage = output / ('.pending_' + uuid.uuid4().hex)
        stage.mkdir()
        save(stage / 'PARENT_MAP.json', all_rows)
        write_csv(stage / 'STAGE_TABLE.csv', all_rows)
        save(stage / 'CROSS_TAB.json', tables(all_rows))
        save(stage / 'COSTS.json', dict(batch_cpu_seconds=time.process_time()-cpu, batch_wall_seconds=time.monotonic()-start,
                                      cumulative_cpu_seconds=used+time.process_time()-cpu, added=len(new_rows), total=len(all_rows),
                                      model_forward=0, training=0, physics=0, renders=0))
        receipt = dict(status='COMMITTED_FIXTURE_ONLY' if fixture else 'COMMITTED_PARENT_DIAGNOSTIC',
                       parent_commit=history[-1] if history else None, manifest_sha256=manifest_hash,
                       contract_sha256=sha(Path(contract_path).read_bytes()),
                       files={p.name: sha(p.read_bytes()) for p in stage.iterdir()})
        save(stage / 'COMMITTED.json', receipt)
        if sum(p.stat().st_size for p in output.rglob('*') if p.is_file()) > contract['output_cap_bytes']:
            raise RuntimeError('Round diagnostic output cap')
        check()
        if fault == 'before_commit':
            raise RuntimeError('Injected fixture interruption before commit')
        final = output / f'batch_{len(history)+1:04d}'
        os.replace(stage, final)  # Complete immutable receipt precedes index visibility.
        return dict(status=receipt['status'], added=len(new_rows), total=len(all_rows), output=str(final))
    finally:
        if attempt_path is not None:
            replace_json(attempt_path, dict(status='RETURNED', charged_cpu_seconds=time.process_time()-cpu,
                                           wall_seconds=time.monotonic()-start))
        lock.unlink()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-root', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--admission', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--contract', type=Path, default=HERE / 'PARENT_CONTRACT.json')
    a = p.parse_args()
    print(json.dumps(process(a.input_root, a.manifest, a.output, a.contract, a.admission)))


if __name__ == '__main__':
    main()
