"""Independent, read-only array audit. No replay/native/model/provider imports.

Call audit(source_bytes, recovered_bytes, compact_result, frozen_spec,
           frozen_serving_prepare_history). Only compact proofs are returned.
"""
from contextlib import contextmanager
from hashlib import sha256
import io
import json
import math
from pathlib import PurePosixPath
import stat
import tarfile
import zipfile

import numpy as np


SOURCE_CONTRACT = '719a61bdda7e91cae410911e37113521b3cc3aaa5e31d23b6f394b37b90e2f30'
SOURCE_BYTES = 25047040
SOURCE_SHA = 'a84f1e04d1a1683a2ef72f1ce6e2d7263056505eb2362045f8864d2e4ad88e97'
ROOTS = (('b02ag-r02', 940021202, 234, 'SUCCESS', 531, 49, 3),
         ('b02ag-r19', 940021219, 120, 'SUCCESS', 718, 99, 4),
         ('b02ag-r20', 940021220, 120, 'SUCCESS', 899, 129, 5),
         ('b02ag-r21', 940021221, 534, 'TIMEOUT', 1000, 77, 4))
COUNTS = dict(controls=2140, physics_steps=107000, resets=4, restores=4,
              teacher_queries=0, teacher_nfe=0, teacher_preparation_nfe=0,
              fte_queries=0, optimizer_updates=0)
CAMERAS = ('cam_top', 'cam_side')
JOINTS = ('Rotation', 'Pitch', 'Elbow', 'Wrist_Pitch', 'Wrist_Roll')
ARRAY_NAMES = {*CAMERAS, 'joints', 'actions', 'steps', 'input_sha256'}
MIB = 1024**2
CUT_COMPRESSED_CAP = 8*MIB
CUT_ARRAY_CAP = 24*MIB


class InvalidAudit(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise InvalidAudit(message)


def proof(raw):
    return dict(bytes=len(raw), sha256=sha256(raw).hexdigest())


def array_sha(value):
    return sha256(memoryview(np.ascontiguousarray(value)).cast('B')).hexdigest()


def hex_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def safe_name(name):
    return (isinstance(name, str) and name not in ('', '.', '..')
            and PurePosixPath(name).name == name and '\\' not in name and ':' not in name)


def read_json(raw):
    def unique_pairs(pairs):
        obj = {}
        for key, value in pairs:
            require(key not in obj, 'duplicate JSON field')
            obj[key] = value
        return obj
    def invalid_constant(_):
        raise InvalidAudit('nonfinite JSON scalar')
    return json.loads(raw, object_pairs_hook=unique_pairs, parse_constant=invalid_constant)


def member_bytes(tar, name, *, cap):
    member = tar.getmember(name)
    require(member.size <= cap, 'member read capacity exceeded: '+name)
    with tar.extractfile(member) as stream:
        raw = stream.read(cap+1)
    require(len(raw) == member.size, 'short archive member: '+name)
    return raw


@contextmanager
def verified_tar(raw, manifest, inventory, cap):
    """Hash members in chunks without retaining all member bodies."""
    require(len(raw) <= cap and proof(raw) == {k: manifest[k] for k in ('bytes', 'sha256')},
            'archive full-byte proof differs')
    expected = {}
    for row in manifest['members']:
        name = row['path']
        require(safe_name(name) and name not in expected and type(row['bytes']) is int
                and 0 <= row['bytes'] <= cap and hex_digest(row['sha256']), 'unsafe or duplicate manifest member')
        expected[name] = row
    require(set(expected) == inventory and sum(row['bytes'] for row in expected.values()) <= cap,
            'archive manifest inventory or expansion differs')
    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:') as tar:
        seen = set()
        for member in tar:
            require(member.isfile() and safe_name(member.name) and member.name in expected
                    and member.name not in seen and member.size == expected[member.name]['bytes'],
                    'unsafe, missing, extra or duplicate tar member')
            digest = sha256()
            total = 0
            with tar.extractfile(member) as stream:
                while chunk := stream.read(1024*1024):
                    digest.update(chunk)
                    total += len(chunk)
            require(total == member.size and digest.hexdigest() == expected[member.name]['sha256'],
                    'archive member hash differs: '+member.name)
            seen.add(member.name)
        require(seen == inventory, 'archive member missing')
        yield tar


def load_npz(raw, layouts, *, cap):
    """Validate uncompressed NPY headers before NumPy can allocate arrays."""
    require(len(raw) <= 48*MIB, 'NPZ compressed capacity exceeded')
    expected = {name+'.npy': layout for name, layout in layouts.items()}
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        infos = archive.infolist()
        require(len(infos) == len(expected) and {i.filename for i in infos} == set(expected)
                and sum(i.file_size for i in infos) <= cap, 'NPZ member inventory or expansion differs')
        for info in infos:
            require(safe_name(info.filename) and not info.is_dir()
                    and not stat.S_ISLNK(info.external_attr >> 16)
                    and not info.flag_bits & 1
                    and info.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED), 'unsafe NPZ member')
            with archive.open(info) as stream:
                version = np.lib.format.read_magic(stream)
                require(version in ((1, 0), (2, 0)), 'unsupported NPY header')
                reader = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                          else np.lib.format.read_array_header_2_0)
                shape, fortran, dtype = reader(stream, max_header_size=4096)
                require(not dtype.hasobject and not fortran and all(type(n) is int and n >= 0 for n in shape),
                        'object, Fortran or invalid NPY layout')
                payload = math.prod(shape)*dtype.itemsize
                require(payload <= cap and stream.tell()+payload == info.file_size,
                        'NPY header payload/capacity differs')
                expected_shape, expected_dtype = expected[info.filename]
                require((expected_shape is None or shape == expected_shape)
                        and (expected_dtype is None or dtype == np.dtype(expected_dtype)), 'NPY shape or dtype differs')
    with np.load(io.BytesIO(raw), allow_pickle=False, max_header_size=4096) as archive:
        arrays = {name: archive[name] for name in layouts}
    require(sum(a.nbytes for a in arrays.values()) <= cap, 'loaded array capacity exceeded')
    return arrays


def source_rows(tar):
    compact, terminal, ledger = [read_json(member_bytes(tar, n, cap=2*MIB))
                               for n in ('SHARD_RESULT.json', 'TERMINAL.json', 'LEDGER.json')]
    require(compact['contract_id'] == terminal['contract_id'] == ledger['contract_id'] == SOURCE_CONTRACT
            and compact['shard'] == terminal['shard'] == 1
            and compact['episodes'] == terminal['episodes'] and len(compact['episodes']) == 4
            and compact['counts'] == terminal['counts'] == ledger['counts']
            and compact['pending'] is terminal['pending'] is ledger['pending'] is None
            and terminal['failure'] is None and terminal['automatic_replay'] is False
            and terminal['diagnostic_type'] == 'student_state_correction'
            and terminal['planned_root_ids'] == [x[0] for x in ROOTS]
            and terminal['started_uncommitted_roots'] == terminal['not_run_roots'] == [], 'incomplete original source')
    return compact['episodes']


def audit_portability_rows(original, recovered, result, spec):
    """Check every observed proof against the original reset and teacher trace."""
    summary = read_json(member_bytes(recovered, 'PORTABILITY_READOUT.json', cap=16*1024))
    log = member_bytes(recovered, 'PORTABILITY_COMPARISONS.jsonl', cap=2*MIB)
    policy = dict(dxy_abs_m=1e-12, yaw_abs_deg=1e-10, max_comparisons=2144)
    require(summary == result['portability_readout'] and summary['contract_id'] == spec['contract_id']
            and summary['schema'] == 'ab-b-replay-portability-readout-v1'
            and summary['portability'] == spec['portability'] == policy
            and summary['status'] == 'COMPLETE' and summary['failure'] is None
            and summary['sequence_complete'] is True
            and summary['comparisons'] == summary['successful_comparisons'] == summary['exact_primary_comparisons'] == 2144
            and summary['comparison_log'] == dict(path='PORTABILITY_COMPARISONS.jsonl', **proof(log)),
            'portability compact and member identities differ')
    metrics = dict(dxy_m=policy['dxy_abs_m'], yaw_deg=policy['yaw_abs_deg'])
    totals = {key: dict(nonzero_count=0, nonfinite_pairs=0, max_abs_error=0.) for key in metrics}
    coverage, index = [], 0
    lines = iter(log.splitlines())
    for root, _, cut, _, end, *_ in ROOTS:
        path = root+'_DIAGNOSTIC_TRACE.jsonl'
        original_rows = [read_json(line) for line in member_bytes(original, path, cap=8*MIB).splitlines()]
        branch = next(i for i, row in enumerate(original_rows) if row['kind'] == 'branch' and row['arm'] == 'ddim25')
        expected_rows = [original_rows[0], *[row for row in original_rows[branch+1:] if row['kind'] == 'control']]
        require(len(expected_rows) == end-cut+1, 'original portability sequence length differs')
        for expected in expected_rows:
            row = read_json(next(lines, b'null'))
            index += 1
            reset = expected['kind'] == 'reset'
            hashes = ['observation_sha256', 'integration_sha256']
            if reset:
                hashes += ['physical_root_sha256']
            flags = ['initially_successful'] if reset else ['action', 'success', 'truncated']
            fields = ['kind', 'step', *hashes, *flags]
            require(isinstance(row, dict) and row['index'] == index and row['root_id'] == root
                    and row['kind'] == expected['kind'] and row['step'] == expected['step']
                    and row['primary'] == {key: True for key in fields} and row['differences'] == {}
                    and row['exact_primary'] is row['in_sequence'] is row['accepted'] is True
                    and row['hashes'] == {key: [expected[key], expected[key]] for key in hashes},
                    f'recovery proof differs at {root} {expected["step"]}')
            require(set(row['scalars']) == set(metrics), 'recovery scalar inventory differs')
            for key, limit in metrics.items():
                values = row['scalars'][key]
                actual = values['actual']
                require(type(actual) in (int, float) and math.isfinite(actual)
                        and values['expected'] == expected[key], 'invalid portability scalar')
                residual = abs(actual-expected[key])
                require(values['abs_error'] == residual and residual <= limit
                        and values['within_tolerance'] is True, 'recovery scalar tolerance exceeded')
                totals[key]['nonzero_count'] += int(residual > 0)
                totals[key]['max_abs_error'] = max(totals[key]['max_abs_error'], residual)
        coverage.append(dict(root_id=root, expected_resets=1, expected_controls=end-cut,
            compared_resets=1, compared_controls=end-cut, accepted_resets=1, accepted_controls=end-cut,
            comparison_complete=True, root_committed=True))
    require(index == 2144 and next(lines, None) is None and summary['root_coverage'] == coverage
            and summary['committed_root_ids'] == [row['root_id'] for row in coverage]
            and summary['scalar_diagnostics'] == totals, 'portability summary totals differ')
    return dict(comparisons=index, comparison_log=proof(log), scalar_diagnostics=totals)


def load_cut_npz(raw):
    """Original compressed member and expanded arrays have distinct budgets."""
    require(len(raw) <= CUT_COMPRESSED_CAP, 'original cut compressed capacity exceeded')
    return load_npz(raw, {
        'metadata': ((), None), 'mjdata': (None, np.uint8), 'integration': (None, np.float64),
        'body_pos': (None, np.float64), 'body_quat': (None, np.float64),
        'pending': ((0, 2), np.float32), 'joints': ((2, 5), np.float64),
        **{c: ((2, 224, 224, 3), np.uint8) for c in CAMERAS}}, cap=CUT_ARRAY_CAP)


def original_windows(tar, root, row, expected):
    name, seed, cut, status, end, full_count, partial_count = expected
    cut_raw = member_bytes(tar, name+'_CUT.npz', cap=CUT_COMPRESSED_CAP)
    trace_raw = member_bytes(tar, name+'_DIAGNOSTIC_TRACE.jsonl', cap=8*MIB)
    diagnostic = read_json(member_bytes(tar, name+'_DIAGNOSTIC.json', cap=MIB))
    require(diagnostic == row and row['root_id'] == name and row['cut_after_executed_control'] == cut
            and row['physical_root_sha256'] == root['physical_root_sha256']
            and row['teacher_status'] == status and row['teacher_last_control'] == end
            and row['fte_replay_status'] == 'EXACT_ARCHIVED_REPLAY'
            and row['failure'] is row['pending'] is None
            and row['cut_sha256'] == proof(cut_raw)['sha256']
            and row['trace_sha256'] == proof(trace_raw)['sha256'], 'original diagnostic/cut/trace links differ')
    cut_arrays = load_cut_npz(cut_raw)
    require(cut_arrays['metadata'].dtype.kind == 'U' and cut_arrays['metadata'].nbytes <= 65536
            and cut_arrays['mjdata'].ndim == cut_arrays['integration'].ndim == 1
            and cut_arrays['mjdata'].size > 0 and cut_arrays['integration'].size > 0
            and cut_arrays['body_pos'].ndim == cut_arrays['body_quat'].ndim == 2
            and cut_arrays['body_pos'].shape[1] == 3 and cut_arrays['body_quat'].shape[1] == 4
            and cut_arrays['body_pos'].shape[0] == cut_arrays['body_quat'].shape[0]
            and all(np.isfinite(cut_arrays[n]).all() for n in ('integration', 'body_pos', 'body_quat', 'joints')),
            'original cut array layout differs')
    metadata = read_json(cut_arrays['metadata'].item())
    require(metadata['schema'] == 'ab-b-so100-native-cut-v1' and metadata['binding'] == SOURCE_CONTRACT
            and metadata['step'] == cut and metadata['horizon'] == 1000
            and metadata['query_rng'] == root['teacher_query_seed']
            and metadata['input_sha256'] == row['cut_input_sha256']
            and metadata['native_sha256'] == array_sha(cut_arrays['mjdata']), 'original cut metadata differs')
    events = [read_json(line) for line in trace_raw.splitlines()]
    branches = [i for i, e in enumerate(events) if e['kind'] == 'branch']
    terminals = [i for i, e in enumerate(events) if e['kind'] == 'terminal']
    require(len(branches) == len(terminals) == 2 and 0 < branches[0] < terminals[0]
            and terminals[0]+1 == branches[1] < terminals[1] == len(events)-1, 'original trace branch order differs')
    require(events[0]['kind'] == 'reset' and events[0]['step'] == 0
            and events[0]['physical_root_sha256'] == root['physical_root_sha256']
            and events[0]['initially_successful'] is False, 'original reset differs')
    fte = [e for e in events[:terminals[0]] if e['kind'] == 'control']
    require([e['step'] for e in fte] == list(range(1, 1001))
            and events[terminals[0]] == dict(kind='terminal', arm='fte6', step=1000, status='TIMEOUT'),
            'original FTE clock differs')
    anchor = fte[cut-1]
    require(anchor['observation_sha256'] == metadata['input_sha256']
            and anchor['integration_sha256'] == array_sha(cut_arrays['integration'])
            and anchor['success'] is anchor['truncated'] is False, 'original cut anchor differs')
    for index, arm in zip(branches, ('fte6', 'ddim25')):
        require(events[index] == dict(kind='branch', arm=arm, step=cut,
            cut_sha256=row['cut_sha256'], input_sha256=row['cut_input_sha256']), 'original branch links differ')
    require(events[-1] == dict(kind='terminal', arm='ddim25', step=end, status=status), 'original teacher terminal differs')
    body = events[branches[1]+1:-1]
    windows, partials, cursor, index, previous_hash = [], [], cut, 0, metadata['input_sha256']
    while index < len(body):
        query = body[index]
        require(query['kind'] == 'query' and query['step'] == cursor and type(query['seed']) is int
                and type(query['eligible_lanes']) is int and query['eligible_lanes'] == min(6, 1000-cursor)
                and query['observation_sha256'] == previous_hash and hex_digest(previous_hash), 'original query clock/history differs')
        raw = np.asarray(query['raw'], dtype=np.float32)
        require(raw.shape == (16, 2) and np.isfinite(raw).all() and raw.tolist() == query['raw']
                and array_sha(raw) == query['raw_sha256'] and array_sha(raw[1:7]) == query['served_sha256'],
                'original float32 proposal/served proof differs')
        index += 1
        controls = []
        while index < len(body) and body[index]['kind'] == 'control':
            control = body[index]
            lane = len(controls)
            require(lane < query['eligible_lanes'] and control['step'] == cursor+lane+1
                    and control['action'] == raw[lane+1].tolist()
                    and np.all(raw[lane+1] >= [.075, -.17]) and np.all(raw[lane+1] <= [.39, .17]),
                    'original executed action/clock differs')
            require(type(control['success']) is type(control['truncated']) is bool
                    and math.isfinite(control['dxy_m']) and control['dxy_m'] >= 0
                    and math.isfinite(control['yaw_deg'])
                    and control['success'] == (control['dxy_m'] <= .015 and abs(control['yaw_deg']) <= 5.)
                    and control['truncated'] == (control['step'] == 1000)
                    and hex_digest(control['observation_sha256']) and hex_digest(control['integration_sha256'])
                    and (not controls or not (controls[-1]['success'] or controls[-1]['truncated'])),
                    'original control terminal/proof differs')
            controls.append(control)
            index += 1
        require(0 < len(controls) <= 6, 'empty or oversized original teacher queue')
        last = controls[-1]
        terminal = last['success'] or last['truncated']
        require((index < len(body) and len(controls) == 6 and not terminal)
                or (index == len(body) and terminal and last['step'] == end
                    and ('SUCCESS' if last['success'] else 'TIMEOUT') == status), 'partial/nonterminal original queue differs')
        block = dict(step=cursor, input_sha256=query['observation_sha256'],
                     actions=np.asarray([c['action'] for c in controls], dtype=np.float32))
        if len(controls) == query['eligible_lanes'] == 6:
            require(np.array_equal(block['actions'], raw[1:7]), 'original executed H6 differs from served H6')
            windows.append(block)
        else:
            partials.append(dict(step=cursor, controls=len(controls), terminal_step=last['step']))
        cursor, previous_hash = last['step'], last['observation_sha256']
    require(cursor == end and len(windows) == full_count and len(partials) == 1
            and partials[0]['controls'] == partial_count, 'original full/partial inventory differs')
    return cut_arrays, metadata, windows, partials, anchor


def audit(source_archive_bytes, recovered_archive_bytes, result, spec, prepare_history):
    """Return compact PASS evidence or raise at the first discrepancy; never write."""
    canonical = json.dumps({k: v for k, v in spec.items()
                            if k not in ('contract_id', 'latest_compute_start_utc', 'active_shard')},
                           sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    require(sha256(canonical).hexdigest() == spec['contract_id'] and spec['contract_id'] != SOURCE_CONTRACT,
            'frozen recovery contract digest differs')
    source = spec['recovery_source']
    require(source['contract_id'] == SOURCE_CONTRACT
            and (source['archive']['bytes'], source['archive']['sha256']) == (SOURCE_BYTES, SOURCE_SHA)
            and source['compute']['kernel_id'] == 144438237 and source['compute']['version'] == 1
            and spec['limits'] == COUNTS and spec['action_bounds_m'] == [[.075, -.17], [.39, .17]]
            and len(spec['roots']) == 4, 'frozen original source/roster/dose differs')
    for root, expected in zip(spec['roots'], ROOTS):
        require((root['root_id'], root['reset_seed'], root['cut_after_executed_control']) == expected[:3]
                and hex_digest(root['physical_root_sha256']) and type(root['teacher_query_seed']) is int,
                'frozen root identity differs')
    require(result['contract_id'] == spec['contract_id'] and result['status'] == 'COMPLETE'
            and result['failure'] is result['pending'] is None and result['automatic_replay'] is False
            and result['diagnostic_type'] == 'historical_teacher_observation_recovery'
            and result['source_compute'] == source['compute'] and result['episodes'] == result['samples'] == []
            and result['teacher_queries'] == result['policy_queries'] == result['optimizer_updates'] == 0
            and result['training_data_admitted'] is result['new_policy_outcomes'] is False,
            'incomplete or misclassified recovery result')
    source_inventory = {'LEDGER.json', 'SHARD_RESULT.json', 'TERMINAL.json'} | {
        name+'_'+suffix for name, *_ in ROOTS for suffix in ('CUT.npz', 'DIAGNOSTIC.json', 'DIAGNOSTIC_TRACE.jsonl')}
    new_inventory = {'LEDGER.json', 'RECOVERY_RESULT.json', 'NATIVE_RUNTIME.json', 'TERMINAL.json'} | {
        name+'_'+suffix for name, *_ in ROOTS for suffix in ('RECOVERED.npz', 'RECOVERY.json')}
    portability = None
    if 'portability' in spec:
        new_inventory.update({'PORTABILITY_COMPARISONS.jsonl', 'PORTABILITY_READOUT.json'})
    with verified_tar(source_archive_bytes, source['archive'], source_inventory, 64*MIB) as original, \
            verified_tar(recovered_archive_bytes, result['archive'], new_inventory, 48*MIB) as recovered:
        terminal = read_json(member_bytes(recovered, 'TERMINAL.json', cap=256*1024))
        worker = read_json(member_bytes(recovered, 'RECOVERY_RESULT.json', cap=256*1024))
        ledger = read_json(member_bytes(recovered, 'LEDGER.json', cap=MIB))
        native = read_json(member_bytes(recovered, 'NATIVE_RUNTIME.json', cap=MIB))
        require(terminal == {k: v for k, v in result.items() if k != 'archive'}
                and worker == result['worker'] and ledger == result['ledger'] and native == result['native_runtime'],
                'compact result/archive records differ')
        if 'portability' in spec:
            portability = audit_portability_rows(original, recovered, result, spec)
        require(worker['schema'] == 'ab-b-action-only-recovered-observations-v1'
                and worker['contract_id'] == ledger['contract_id'] == native['contract_id'] == spec['contract_id']
                and worker['status'] == 'COMPLETE' and worker['failure'] is worker['pending'] is ledger['pending'] is None
                and worker['episodes'] == worker['samples'] == [] and worker['original_source'] == source
                and worker['automatic_replay'] is False and worker['training_qualified'] is worker['new_policy_outcome_claim'] is False
                and worker['model_calls'] == worker['optimizer_updates'] == 0
                and (worker['full_windows'], worker['original_queries'], worker['partial_terminal_queries']) == (354, 358, 4)
                and len(worker['roots']) == 4, 'worker inventory/identity differs')
        for record in (worker, ledger, result):
            require(record['counts'] == record['returned_counts'] == record['attempted_counts'] == COUNTS,
                    'complete recovery counts differ')
        require(worker['committed_root_ids'] == ledger['committed_root_ids'] == [x[0] for x in ROOTS]
                and worker['committed_controls'] == ledger['committed_controls'] == 2140,
                'complete committed-root ledger differs')
        require(native['model_instances'] == native['teacher_queries'] == native['policy_queries'] == native['optimizer_updates'] == 0
                and native['numpy_version'] == '2.2.6'
                and native['mujoco_library']['sha256'] == spec['environment']['mujoco_library_sha256']
                and spec['environment']['render_vendor'] in native['renderer']['vendor'], 'native provenance differs')
        rows = source_rows(original)
        audited, accumulated = [], dict.fromkeys(COUNTS, 0)
        for index, (root, expected, source_row, receipt) in enumerate(zip(spec['roots'], ROOTS, rows, worker['roots'])):
            name, seed, cut, status, end, count, partial = expected
            if 'original_cells' in spec:
                require(all(source_row[k] == v for k, v in spec['original_cells'][index].items()), 'frozen source row differs')
            cut_arrays, metadata, windows, partials, anchor = original_windows(original, root, source_row, expected)
            npz_raw = member_bytes(recovered, name+'_RECOVERED.npz', cap=48*MIB)
            layouts = {**{c: ((count, 2, 224, 224, 3), np.uint8) for c in CAMERAS},
                       'joints': ((count, 2, 5), np.float64), 'actions': ((count, 6, 2), np.float32),
                       'steps': ((count,), np.int64), 'input_sha256': ((count,), '<U64')}
            arrays = load_npz(npz_raw, layouts, cap=96*MIB)
            accumulated['controls'] += end-cut
            accumulated['physics_steps'] += (end-cut)*50
            accumulated['resets'] += 1
            accumulated['restores'] += 1
            require(read_json(member_bytes(recovered, name+'_RECOVERY.json', cap=MIB)) == receipt
                    and receipt['root_id'] == name and receipt['reset_seed'] == seed
                    and receipt['status'] == 'EXACT_ORIGINAL_ACTION_REPLAY'
                    and receipt['original_teacher_status'] == status and receipt['original_teacher_last_control'] == end
                    and receipt['cut_after_executed_control'] == cut and receipt['physical_root_sha256'] == root['physical_root_sha256']
                    and receipt['source_cut'] == proof(member_bytes(original, name+'_CUT.npz', cap=8*MIB))
                    and receipt['source_trace'] == proof(member_bytes(original, name+'_DIAGNOSTIC_TRACE.jsonl', cap=8*MIB))
                    and receipt['cut_input_sha256'] == metadata['input_sha256']
                    and receipt['cut_native_sha256'] == metadata['native_sha256']
                    and receipt['cut_integration_sha256'] == anchor['integration_sha256']
                    and receipt['verified_controls'] == end-cut and receipt['physics_steps'] == (end-cut)*50
                    and receipt['queries'] == count+1 and receipt['full_windows'] == count
                    and receipt['partial_terminal_queries'] == 1 and receipt['partial_terminal_controls'] == partial
                    and receipt['first_query_prefix_controls_checked'] == 6
                    and receipt['artifact'] == dict(path=name+'_RECOVERED.npz', **proof(npz_raw))
                    and receipt['shapes'] == {k: list(v.shape) for k, v in arrays.items()}
                    and receipt['counts_after'] == receipt['returned_counts_after'] == receipt['attempted_counts_after'] == accumulated
                    and receipt['pending'] is None
                    and receipt['new_teacher_queries'] == receipt['new_model_calls'] == receipt['optimizer_updates'] == 0,
                    'root receipt/artifact/source/dose differs: '+name)
            require(np.isfinite(arrays['joints']).all() and np.isfinite(arrays['actions']).all(), 'nonfinite recovered learner array')
            for field in (*CAMERAS, 'joints'):
                require(array_sha(arrays[field][0]) == array_sha(cut_arrays[field]), 'first window differs directly from CUT: '+field)
            for wi, window in enumerate(windows):
                step = int(arrays['steps'][wi])
                require(step == window['step'] and str(arrays['input_sha256'][wi]) == window['input_sha256']
                        and array_sha(arrays['actions'][wi]) == array_sha(window['actions']),
                        'window step/input/actual H6 labels differ: '+name+':'+str(wi))
                frames = []
                for ti in range(2):
                    observation = {c: arrays[c][wi, ti] for c in CAMERAS}
                    observation.update(zip(JOINTS, arrays['joints'][wi, ti]))
                    frames.append(observation)
                _, history_sha = prepare_history(*frames, previous_step=step-1, current_step=step)
                require(history_sha == window['input_sha256'], 'recovered image/joint history proof differs: '+name+':'+str(wi))
            audited.append(dict(root_id=name, original_teacher_status=status, first_cut_arrays_equal=True,
                full_windows=count, original_queries=count+1, terminal_partial=partials[0],
                archive_npz=proof(npz_raw), source_cut_sha256=source_row['cut_sha256'], source_trace_sha256=source_row['trace_sha256'],
                arrays={k: dict(sha256=array_sha(v), bytes=v.nbytes, dtype=str(v.dtype), shape=list(v.shape)) for k, v in arrays.items()}))
            del arrays, cut_arrays, npz_raw, windows
    return dict(schema='ab-b-independent-recovered-array-audit-v1', status='ARRAYS_MATCH_ORIGINAL_INPUT_AND_ACTION_PROOFS',
                recovery_contract_id=spec['contract_id'], source_contract_id=SOURCE_CONTRACT,
                source_archive=proof(source_archive_bytes), recovered_archive=proof(recovered_archive_bytes), roots=audited,
                full_windows=354, history_proofs_checked=354, original_queries=358, terminal_partial_queries=4,
                first_cut_windows_compared=4, arrays_per_root=6, physics_controls=0, teacher_queries=0, model_calls=0,
                optimizer_updates=0, raw_written_to_host=False, training_data_admitted=False,
                independent_confirmation=False, demonstration_quality_qualified=False, new_behavior_claim=False,
                portability=portability,
                scope='Historical input/action identity only; four post-hoc selected development cuts, including original timeout.')
