"""Action-only recovery of archived teacher-visited development observations.

No policy, teacher, model or native-runtime imports. The caller supplies the
already qualified env/mj/pose_match and a zero-argument raising deadline guard.
"""
from __future__ import annotations

from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import tarfile
import zipfile

import numpy as np

from .native_state import integration, restore
from .serving import CAMERAS, STATE_NAMES, prepare_history

SOURCE_CONTRACT = '719a61bdda7e91cae410911e37113521b3cc3aaa5e31d23b6f394b37b90e2f30'
SOURCE_SHA = 'a84f1e04d1a1683a2ef72f1ce6e2d7263056505eb2362045f8864d2e4ad88e97'
SOURCE_BYTES = 25047040
ROOTS = (('b02ag-r02', 940021202, 234, 'SUCCESS', 531, 49, 3),
         ('b02ag-r19', 940021219, 120, 'SUCCESS', 718, 99, 4),
         ('b02ag-r20', 940021220, 120, 'SUCCESS', 899, 129, 5),
         ('b02ag-r21', 940021221, 534, 'TIMEOUT', 1000, 77, 4))
LIMITS = dict(controls=2140, physics_steps=107000, resets=4, restores=4,
              teacher_queries=0, teacher_nfe=0, teacher_preparation_nfe=0,
              fte_queries=0, optimizer_updates=0)
BOUNDS = [[.075, -.17], [.39, .17]]
CONTROL_FIELDS = ('kind', 'step', 'action', 'success', 'truncated', 'dxy_m', 'yaw_deg',
                  'observation_sha256', 'integration_sha256')


class InvalidEvidence(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise InvalidEvidence(message)


def array_sha(value):
    return sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def proof(raw):
    return dict(bytes=len(raw), sha256=sha256(raw).hexdigest())


def atomic_json(path, value, *, new=False):
    if new and path.exists():
        raise FileExistsError(path)
    temporary = path.with_suffix(path.suffix+'.pending')
    with temporary.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def physical_reset_sha(env):
    """Byte-identical pure hash copied from the original qualification source."""
    fields = ('qpos', 'qvel', 'act', 'ctrl', 'mocap_pos', 'mocap_quat', 'qacc_warmstart')
    values = {name: np.asarray(getattr(env.data, name)) for name in fields}
    values.update(time=np.asarray(env.data.time, dtype=np.float64),
                  target_body_position=env.model.body_pos[env.sign_body],
                  wrapper_step=np.asarray(env.current_step, dtype=np.int64))
    digest = sha256()
    for key, value in sorted(values.items()):
        for field in (key, str(value.dtype), repr(value.shape)):
            digest.update(field.encode())
        digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()


def compare(actual, expected, fields):
    for field in fields:
        require(actual[field] == expected[field],
                f"first mismatch {actual.get('kind')} at step{actual.get('step')}: {field}; "
                f"expected={expected[field]!r}, actual={actual[field]!r}")


def validate_spec(spec):
    require(spec['contract_id'] != SOURCE_CONTRACT and spec.get('execution_enabled') is True,
            'new frozen observation-recovery authority required')
    require(spec['action_bounds_m'] == BOUNDS and len(spec['roots']) == 4,
            'original bounds or full root denominator differs')
    require(all(spec['limits'].get(key, 0) == value for key, value in LIMITS.items()), 'fixed replay budget differs')
    source = spec['recovery_source']
    require(source['contract_id'] == SOURCE_CONTRACT
            and (source['archive']['bytes'], source['archive']['sha256']) == (SOURCE_BYTES, SOURCE_SHA)
            and source['compute']['kernel_id'] == 144438237 and source['compute']['version'] == 1,
            'original accepted recovery source differs')
    for root, expected in zip(spec['roots'], ROOTS, strict=True):
        require((root['root_id'], root['reset_seed'], root['cut_after_executed_control']) == expected[:3]
                and isinstance(root['physical_root_sha256'], str) and len(root['physical_root_sha256']) == 64
                and type(root['teacher_query_seed']) is int, 'original root identity differs')


def read_archive(archive_bytes, archive):
    """Verify all fifteen flat members without extracting any paths."""
    require(proof(archive_bytes) == {key: archive[key] for key in ('bytes', 'sha256')}, 'full archive bytes differ')
    inventory = {'LEDGER.json', 'SHARD_RESULT.json', 'TERMINAL.json'} | {
        f'{name}_{suffix}' for name, *_ in ROOTS
        for suffix in ('CUT.npz', 'DIAGNOSTIC.json', 'DIAGNOSTIC_TRACE.jsonl')}
    expected = {row['path']: row for row in archive['members']}
    require(set(expected) == inventory and len(expected) == len(archive['members']) == 15,
            'exact original member inventory differs')
    require(all(PurePosixPath(name).name == name and '\\' not in name for name in expected), 'unsafe member path')
    require(sum(row['bytes'] for row in expected.values()) <= 32*1024**2, 'source expansion exceeds bound')
    contents = {}
    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode='r:') as tar:
        for member in tar:
            name = member.name
            require(member.isfile() and name in expected and name not in contents
                    and member.size == expected[name]['bytes'], 'unsafe, duplicate or substituted recovery member')
            with tar.extractfile(member) as stream:
                raw = stream.read(expected[name]['bytes']+1)
            require(proof(raw) == {key: expected[name][key] for key in ('bytes', 'sha256')},
                    f'original member digest differs: {name}')
            contents[name] = raw
    require(set(contents) == inventory, 'original members missing')
    return contents


def source_summary(members):
    compact, terminal, ledger = (json.loads(members[name]) for name in ('SHARD_RESULT.json', 'TERMINAL.json', 'LEDGER.json'))
    require(compact['contract_id'] == terminal['contract_id'] == ledger['contract_id'] == SOURCE_CONTRACT
            and compact['shard'] == terminal['shard'] == 1
            and compact['episodes'] == terminal['episodes'] and len(compact['episodes']) == 4
            and compact['counts'] == terminal['counts'] == ledger['counts']
            and compact['pending'] is terminal['pending'] is ledger['pending'] is None
            and terminal['diagnostic_type'] == 'student_state_correction'
            and terminal['planned_root_ids'] == [row[0] for row in ROOTS]
            and terminal['started_uncommitted_roots'] == terminal['not_run_roots'] == []
            and terminal['failure'] is None and terminal['automatic_replay'] is False,
            'original terminal/ledger is not the complete accepted four-root source')
    return compact['episodes']


def teacher_blocks(events, *, cut, end, status, bounds=BOUNDS):
    """Validate archived queue/clock/float32 bytes, retaining terminal partials."""
    require(events and events[-1] == dict(kind='terminal', arm='ddim25', step=end, status=status),
            'teacher terminal differs')
    body, blocks, cursor, previous_control = events[:-1], [], cut, None
    i = 0
    lower, upper = map(np.asarray, bounds)
    while i < len(body):
        query = body[i]
        require(query['kind'] == 'query' and query['step'] == cursor
                and type(query['seed']) is int and type(query['eligible_lanes']) is int
                and query['eligible_lanes'] == min(6, 1000-cursor), 'teacher query clock or eligible queue differs')
        value = query['raw']
        raw = np.asarray(value) if isinstance(value, np.ndarray) else np.asarray(value, dtype=np.float32)
        require(raw.shape == (16, 2) and raw.dtype == np.float32 and np.isfinite(raw).all()
                and raw.tolist() == (value.tolist() if isinstance(value, np.ndarray) else value), 'teacher raw must be exact finite float32[16,2]')
        actions = raw[1:7].copy()
        require(array_sha(raw) == query['raw_sha256'] and array_sha(actions) == query['served_sha256'],
                'teacher raw/served digest differs')
        if previous_control is not None:
            require(query['observation_sha256'] == previous_control['observation_sha256'], 'teacher input/action clock differs')
        i += 1
        controls = []
        while i < len(body) and body[i]['kind'] == 'control':
            control = body[i]
            lane = len(controls)
            require(lane < query['eligible_lanes'] and control['step'] == cursor+lane+1
                    and control['action'] == actions[lane].tolist()
                    and np.all((actions[lane] >= lower) & (actions[lane] <= upper)), 'teacher executed queue/action differs')
            require(type(control['success']) is bool and type(control['truncated']) is bool
                    and math.isfinite(control['dxy_m']) and math.isfinite(control['yaw_deg'])
                    and control['dxy_m'] >= 0
                    and control['success'] == (control['dxy_m'] <= .015 and abs(control['yaw_deg']) <= 5)
                    and (not control['truncated'] or control['step'] == 1000), 'source terminal predicate differs')
            require(not controls or not (controls[-1]['success'] or controls[-1]['truncated']), 'action after original terminal')
            controls.append(control)
            i += 1
        require(controls and len(controls) <= 6, 'teacher query has no executed controls')
        last = controls[-1]
        terminal = bool(last['success'] or last['truncated'])
        if i < len(body):
            require(len(controls) == 6 and not terminal, 'incomplete nonterminal teacher queue')
        else:
            require(terminal and last['step'] == end and (('SUCCESS' if last['success'] else 'TIMEOUT') == status),
                    'last teacher queue does not reach original terminal')
        blocks.append(dict(query=query, actions=actions, controls=controls,
                           full=len(controls) == query['eligible_lanes'] == 6))
        cursor, previous_control = last['step'], last
    require(cursor == end and sum(len(b['controls']) for b in blocks) == end-cut, 'teacher control inventory differs')
    return blocks


def cut_packet(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        require(len(archive.infolist()) == 9 and sum(i.file_size for i in archive.infolist()) <= 24*1024**2
                and all(i.filename == Path(i.filename).name and '\\' not in i.filename for i in archive.infolist()),
                'cut NPZ expansion or paths differ')
    with np.load(io.BytesIO(raw), allow_pickle=False) as source:
        require(set(source.files) == {'metadata', 'mjdata', 'integration', 'body_pos', 'body_quat',
                                      'pending', 'joints', *CAMERAS}, 'cut fields differ')
        packet = {key: source[key] for key in source.files}
    require(packet['metadata'].shape == () and packet['metadata'].dtype.kind == 'U', 'cut metadata scalar differs')
    for name, shape in (('joints', (2, 5)), ('pending', (0, 2))):
        require(packet[name].shape == shape and packet[name].dtype == (np.float64 if name == 'joints' else np.float32)
                and np.isfinite(packet[name]).all(), 'cut joints/empty queue differs')
    require(packet['mjdata'].ndim == 1 and packet['mjdata'].dtype == np.uint8, 'native byte codec differs')
    for name in ('integration', 'body_pos', 'body_quat'):
        require(packet[name].dtype == np.float64 and np.isfinite(packet[name]).all(), 'cut physical arrays differ')
    require(packet['integration'].ndim == 1 and packet['body_pos'].ndim == packet['body_quat'].ndim == 2
            and packet['body_pos'].shape[1] == 3 and packet['body_quat'].shape[1] == 4, 'cut physical shapes differ')
    frames = []
    for i in range(2):
        frame = {name: packet[name][i] for name in CAMERAS}
        frame.update(zip(STATE_NAMES, packet['joints'][i], strict=True))
        frames.append(frame)
    for name in CAMERAS:
        require(packet[name].shape == (2, 224, 224, 3) and packet[name].dtype == np.uint8, 'cut RGB layout differs')
    return packet, frames, json.loads(packet['metadata'].item())


def archived_root(members, root, row, expected):
    name, _, cut, status, end, full, partial = expected
    npz_name, trace_name = name+'_CUT.npz', name+'_DIAGNOSTIC_TRACE.jsonl'
    require(json.loads(members[name+'_DIAGNOSTIC.json']) == row
            and row['root_id'] == name and row['cut_after_executed_control'] == cut
            and row['physical_root_sha256'] == root['physical_root_sha256']
            and row['fte_replay_status'] == 'EXACT_ARCHIVED_REPLAY'
            and row['teacher_status'] == status and row['teacher_last_control'] == end
            and row['pending'] is row['failure'] is None
            and row['cut_sha256'] == sha256(members[npz_name]).hexdigest()
            and row['trace_sha256'] == sha256(members[trace_name]).hexdigest(), 'original root links differ')
    events = [json.loads(line) for line in members[trace_name].splitlines()]
    branches = [i for i, event in enumerate(events) if event['kind'] == 'branch']
    terminals = [i for i, event in enumerate(events) if event['kind'] == 'terminal']
    require(len(branches) == len(terminals) == 2 and branches[0] > 0
            and branches[0] < terminals[0] and terminals[0]+1 == branches[1] < terminals[1] == len(events)-1,
            'original branch/terminal order differs')
    reset = events[0]
    require(reset['kind'] == 'reset' and reset['step'] == 0
            and reset['physical_root_sha256'] == root['physical_root_sha256']
            and not reset['initially_successful'], 'original physical reset differs')
    fte_controls = [event for event in events[:terminals[0]] if event['kind'] == 'control']
    require([event['step'] for event in fte_controls] == list(range(1, 1001))
            and events[terminals[0]] == dict(kind='terminal', arm='fte6', step=1000, status='TIMEOUT'),
            'original FTE clock/terminal differs')
    anchor = fte_controls[cut-1]
    for index, arm in zip(branches, ('fte6', 'ddim25'), strict=True):
        require(events[index] == dict(kind='branch', arm=arm, step=cut, cut_sha256=row['cut_sha256'],
                                      input_sha256=row['cut_input_sha256']), 'original branch cut differs')
    packet, frames, metadata = cut_packet(members[npz_name])
    _, identity = prepare_history(*frames, previous_step=cut-1, current_step=cut)
    require(metadata['schema'] == 'ab-b-so100-native-cut-v1' and metadata['binding'] == SOURCE_CONTRACT
            and metadata['step'] == cut and metadata['horizon'] == 1000
            and metadata['query_rng'] == root['teacher_query_seed']
            and metadata['input_sha256'] == identity == row['cut_input_sha256'] == anchor['observation_sha256']
            and metadata['native_sha256'] == array_sha(packet['mjdata'])
            and array_sha(packet['integration']) == anchor['integration_sha256']
            and not anchor['success'] and not anchor['truncated'], 'original native/input/queue binding differs')
    blocks = teacher_blocks(events[branches[1]+1:], cut=cut, end=end, status=status)
    require(blocks[0]['query']['observation_sha256'] == identity
            and sum(b['full'] for b in blocks) == full and len(blocks) == full+1
            and len(blocks[-1]['controls']) == partial and not blocks[-1]['full'], 'fixed full/partial teacher inventory differs')
    return dict(packet=packet, metadata=metadata, reset=reset, anchor=anchor, blocks=blocks, original=row,
                source_cut=proof(members[npz_name]), source_trace=proof(members[trace_name]))


class ReplayLedger:
    """Separate verified work, returned work, and conservative reservations."""
    def __init__(self, output, spec, guard):
        self.output, self.spec, self.external_guard = output, spec, guard
        self.counts = dict.fromkeys(LIMITS, 0)
        self.returned_counts = dict.fromkeys(LIMITS, 0)
        self.attempted_counts = dict.fromkeys(LIMITS, 0)
        self.pending = None
        self.committed_roots = []
        self.path = output/'LEDGER.json'
        require(not self.path.exists(), 'existing writer/prefix requires explicit reconciliation; no automatic replay')
        self.write()

    def write(self):
        atomic_json(self.path, dict(contract_id=self.spec['contract_id'], counts=self.counts,
            counts_semantics='verified native operations; root artifacts require a committed receipt', returned_counts=self.returned_counts,
            attempted_counts=self.attempted_counts, pending=self.pending,
            committed_root_ids=[row['root_id'] for row in self.committed_roots],
            committed_controls=sum(row['verified_controls'] for row in self.committed_roots),
            reservation_semantics='attempted_counts and pending are conservative charged work; never reset on mismatch'))

    def guard(self):
        self.external_guard()
        require(not (self.output/'STOP.json').exists(), 'scoped STOP before next operation')

    def reserve(self, label, **increments):
        self.guard()
        require(self.pending is None, 'outstanding operation cannot be replayed')
        require(all(self.attempted_counts[key]+value <= self.spec['limits'].get(key, 0)
                    for key, value in increments.items()), 'conservative replay budget exhausted')
        for key, value in increments.items():
            self.attempted_counts[key] += value
        self.pending = dict(operation=label, increments=increments, returned=False)
        self.write()

    def returned(self):
        require(self.pending is not None and not self.pending['returned'], 'invalid operation return')
        for key, value in self.pending['increments'].items():
            self.returned_counts[key] += value
        self.pending['returned'] = True
        self.write()

    def finish(self):
        require(self.pending is not None and self.pending['returned'], 'unreturned operation cannot be committed')
        for key, value in self.pending['increments'].items():
            self.counts[key] += value
        self.pending = None
        self.write()


def replay_blocks(env, mj, ledger, window, blocks, *, expected_windows):
    """Recover inputs at query time, before executing any label in that window."""
    require(type(expected_windows) is int and 0 <= expected_windows <= max(root[5] for root in ROOTS),
            'one-root observation window capacity exceeded')
    arrays = dict(cam_top=np.empty((expected_windows, 2, 224, 224, 3), np.uint8),
                  cam_side=np.empty((expected_windows, 2, 224, 224, 3), np.uint8),
                  joints=np.empty((expected_windows, 2, 5), np.float64),
                  actions=np.empty((expected_windows, 6, 2), np.float32),
                  steps=np.empty(expected_windows, np.int64), input_sha256=np.empty(expected_windows, dtype='<U64'))
    require(sum(array.nbytes for array in arrays.values()) <= 96*1024**2, 'one-root observation array cap exceeded')
    n = verified = 0
    for block in blocks:
        ledger.guard()
        query = block['query']
        require(env.current_step == query['step'], 'live teacher query clock differs')
        window, identity = prepare_history(*window, previous_step=max(0, env.current_step-1), current_step=env.current_step)
        require(identity == query['observation_sha256'], 'live teacher history differs before next action')
        if block['full']:
            require(n < expected_windows, 'extra full query window')
            for camera in CAMERAS:
                for t in range(2):
                    arrays[camera][n, t] = window[t][camera]
            arrays['joints'][n] = [[frame[name] for name in STATE_NAMES] for frame in window]
            arrays['actions'][n] = block['actions']
            arrays['steps'][n], arrays['input_sha256'][n] = env.current_step, identity
            n += 1
        for action, expected in zip(block['actions'], block['controls']):
            step = expected['step']
            ledger.reserve(f'absolute control {step}', controls=1, physics_steps=50)
            before_time = float(env.data.time)
            frame, _, terminated, truncated, info = env.step(action.copy())
            ledger.returned()
            require(env.current_step == step and env.max_steps == 1000
                    and math.isclose(float(env.data.time)-before_time, .1, rel_tol=0, abs_tol=1e-10)
                    and bool(terminated) == (info['dxy'] <= .015 and abs(info['dyaw']) <= 5.)
                    and np.array_equal(action, env.data.mocap_pos[env.mocap_id, :2].astype(np.float32)),
                    'live native step, predicate or executed mocap target differs')
            window, identity = prepare_history(window[-1], frame, previous_step=step-1, current_step=step)
            actual = dict(kind='control', step=step, action=action.tolist(), success=bool(terminated),
                truncated=bool(truncated), dxy_m=float(info['dxy']), yaw_deg=float(info['dyaw']),
                observation_sha256=identity, integration_sha256=array_sha(integration(env, mj)))
            compare(actual, expected, CONTROL_FIELDS)
            ledger.finish()
            verified += 1
    require(n == expected_windows, 'full query-window count differs')
    return arrays, verified


def recover_root(env, mj, pose_match, ledger, root, archived, expected):
    name, _, cut, status, end, windows, partial = expected
    ledger.reserve(name+' reset', resets=1)
    frame, _ = env.reset(seed=root['reset_seed'])
    ledger.returned()
    _, observation = prepare_history(frame, frame, previous_step=0, current_step=0)
    success, dxy, yaw = pose_match(env.model, env.data, 'T_sign_anchor', 'T_block_anchor', pos_tol=.015, yaw_tol_deg=5.)
    actual = dict(kind='reset', step=0, physical_root_sha256=physical_reset_sha(env),
        observation_sha256=observation, integration_sha256=array_sha(integration(env, mj)),
        dxy_m=float(dxy), yaw_deg=float(yaw), initially_successful=bool(success))
    compare(actual, archived['reset'], tuple(actual))
    ledger.finish()
    ledger.reserve(name+' original native restore', restores=1)
    window, pending, metadata = restore(env, mj, archived['packet'], binding=SOURCE_CONTRACT)
    ledger.returned()
    _, identity = prepare_history(*window, previous_step=cut-1, current_step=cut)
    require(pending.shape == (0, 2) and pending.dtype == np.float32 and env.current_step == cut
            and metadata == archived['metadata'] and identity == archived['anchor']['observation_sha256']
            and array_sha(integration(env, mj)) == archived['anchor']['integration_sha256'], 'live original cut restore differs')
    ledger.finish()
    arrays, controls = replay_blocks(env, mj, ledger, window, archived['blocks'], expected_windows=windows)
    require(env.current_step == end and controls == end-cut, 'exact original terminal clock differs')
    ledger.guard()
    path = ledger.output/(name+'_RECOVERED.npz')
    temporary = path.with_suffix('.npz.pending')
    require(not path.exists() and not temporary.exists(), 'existing root observations cannot be overwritten')
    with temporary.open('xb') as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    artifact = proof(temporary.read_bytes())
    used = sum(p.stat().st_size for p in ledger.output.iterdir() if p.is_file())
    require(used+1024**2 <= ledger.spec.get('output_cap_bytes', 48*1024**2), 'recovered observation output cap exceeded')
    ledger.guard()
    os.replace(temporary, path)
    row = dict(root_id=name, reset_seed=root['reset_seed'], status='EXACT_ORIGINAL_ACTION_REPLAY',
        original_teacher_status=status, original_teacher_last_control=end, cut_after_executed_control=cut,
        source_cut=archived['source_cut'], source_trace=archived['source_trace'],
        cut_input_sha256=metadata['input_sha256'], cut_native_sha256=metadata['native_sha256'],
        cut_integration_sha256=archived['anchor']['integration_sha256'],
        physical_root_sha256=root['physical_root_sha256'], verified_controls=controls, physics_steps=controls*50,
        queries=len(archived['blocks']), full_windows=windows, partial_terminal_queries=1,
        partial_terminal_controls=partial, first_query_prefix_controls_checked=6,
        artifact=dict(path=path.name, **artifact), shapes={key: list(value.shape) for key, value in arrays.items()},
        counts_after=ledger.counts.copy(), returned_counts_after=ledger.returned_counts.copy(),
        attempted_counts_after=ledger.attempted_counts.copy(), pending=None,
        classification='development_only; post-hoc selected cuts; includes original timeout; no training qualification',
        new_teacher_queries=0, new_model_calls=0, optimizer_updates=0)
    atomic_json(ledger.output/(name+'_RECOVERY.json'), row, new=True)
    # The receipt is the root commit marker. A lone NPZ or pending receipt
    # is never an accepted root, even when every native operation verified.
    ledger.committed_roots.append(row)
    ledger.write()
    return row


def run(spec, archive_bytes, output, env, mj, pose_match, guard):
    """Single fresh attempt over all four roots; never auto-resume/replay work."""
    output = Path(output)
    validate_spec(spec)
    ledger = ReplayLedger(output, spec, guard)
    # Share the receipt-backed list so a failure while refreshing LEDGER after
    # a root commit cannot hide that already committed root from the result.
    rows, failure, current_root = ledger.committed_roots, None, None
    try:
        ledger.guard()
        members = read_archive(archive_bytes, spec['recovery_source']['archive'])
        originals = source_summary(members)
        require(env.model.opt.timestep == .002 and env.max_steps == 1000, 'original native timestep/horizon differs')
        for index, (root, expected) in enumerate(zip(spec['roots'], ROOTS, strict=True)):
            current_root = root['root_id']
            ledger.guard()
            original = originals[index]
            if 'original_cells' in spec:
                require(all(original[key] == value for key, value in spec['original_cells'][index].items()), 'frozen original root links differ')
            archived = archived_root(members, root, original, expected)
            recover_root(env, mj, pose_match, ledger, root, archived, expected)
            del archived
        require(ledger.counts == ledger.returned_counts == ledger.attempted_counts == LIMITS
                and ledger.pending is None and sum(row['full_windows'] for row in rows) == 354
                and sum(row['queries'] for row in rows) == 358, 'complete replay dose or window inventory differs')
    except Exception as error:
        failure = dict(root_id=current_root, type=type(error).__name__, message=str(error)[:1500])
        atomic_json(output/'REPLAY_FAILURE.json', dict(failure=failure, counts=ledger.counts,
            returned_counts=ledger.returned_counts, attempted_counts=ledger.attempted_counts,
            pending=ledger.pending, accepted_root_ids=[row['root_id'] for row in rows]), new=True)
    result = dict(schema='ab-b-action-only-recovered-observations-v1', contract_id=spec['contract_id'],
        status='COMPLETE' if failure is None else 'INCOMPLETE', roots=rows, episodes=[], samples=[],
        counts=ledger.counts, counts_semantics='verified native operations; root artifacts require a committed receipt', returned_counts=ledger.returned_counts,
        attempted_counts=ledger.attempted_counts, pending=ledger.pending, failure=failure,
        committed_root_ids=[row['root_id'] for row in rows],
        committed_controls=sum(row['verified_controls'] for row in rows),
        full_windows=sum(row['full_windows'] for row in rows),
        original_queries=sum(row['queries'] for row in rows),
        partial_terminal_queries=sum(row['partial_terminal_queries'] for row in rows),
        original_source=spec['recovery_source'], automatic_replay=False,
        model_calls=0, optimizer_updates=0, training_qualified=False, new_policy_outcome_claim=False,
        scope='Exact action-only observation recovery on all four opened development cuts; original outcomes retained, no new student behavior or method result.')
    atomic_json(output/'RECOVERY_RESULT.json', result, new=True)
    return result
