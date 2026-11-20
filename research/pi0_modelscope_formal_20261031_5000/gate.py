"""Gate pins, update profiles, schedules and the local plan record.

Everything here is standard library only, so ``plan`` can run before torch or
lerobot exist.  A 5000 request can only resolve against the 5000 contract bytes;
there is no fallback to the 250 line.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from . import (CONTRACT_250_BYTES, CONTRACT_250_SHA, CONTRACT_5000_BYTES, CONTRACT_5000_SHA,
               DATA_BINDING_BYTES, DATA_BINDING_SHA, DISK_MINIMUM_FREE_BYTES, LABELS_250,
               LABELS_5000, SCHEMA_PLAN, SCHEMA_V2, SCHEDULE_250, SCHEDULE_5000,
               SOURCE_MANIFEST_BYTES, SOURCE_MANIFEST_CANONICAL_SHA, SOURCE_MANIFEST_SHA,
               UPDATES_5000)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def sha_path(path, chunk=16 * 1024 ** 2):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(chunk), b''):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return sha_bytes(canonical_json_bytes(value))


def source_manifest_canonical_sha(path):
    """The rule declared in SOURCE_MANIFEST.self_reference, reproduced literally."""
    value = read_json(path)
    value['self_reference'] = {}
    text = json.dumps(value, indent=2, ensure_ascii=False) + '\n'
    return sha_bytes(text.encode())


def write_json_once(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, indent=2, ensure_ascii=False) + '\n').encode()
    with path.open('xb') as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    return path


def write_json_replace(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.pending')
    payload = (json.dumps(value, indent=2, ensure_ascii=False) + '\n').encode()
    with temp.open('wb') as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)
    return path


def git_state(root):
    """Read-only identity of the code actually run; never invented when absent."""
    root = Path(root)
    result = dict(commit='UNAVAILABLE', dirty='UNAVAILABLE', source='git_rev_parse')
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=root, capture_output=True,
                                text=True, timeout=10)
        if commit.returncode == 0 and commit.stdout.strip():
            result['commit'] = commit.stdout.strip()
        status = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'],
                                cwd=root, capture_output=True, text=True, timeout=10)
        if status.returncode == 0:
            result['dirty'] = bool(status.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return result


@dataclass(frozen=True)
class GateBundle:
    contract_path: Path
    data_binding_path: Path
    source_manifest_path: Path
    contract_sha: str
    data_binding_sha: str
    source_manifest_sha: str
    source_manifest_canonical_sha: str
    contract: dict
    data_binding: dict
    source_manifest: dict
    updates: int
    hard_cap: int
    schedule: tuple
    labels: tuple
    reserve_seconds: int
    disk_minimum_free_bytes: int
    data_manifest_sha: str
    stats_sha: str
    base_sha: str
    base_bytes: int
    native_backend_sha: str
    observation_contract_sha: str
    roots: tuple
    conditions: dict
    max_controls: int
    max_queries: int
    max_physics: int
    lr_max: float
    lr_min: float
    warmup_updates: int
    decay_horizon: int

    def source_entries(self):
        return {entry['path']: dict(bytes=entry['bytes'], sha256=entry['sha256'])
                for entry in self.source_manifest['sources']}


def load_gate(contract_path, data_binding_path, source_manifest_path, *, verify_pins=True):
    contract_path = Path(contract_path).resolve()
    data_binding_path = Path(data_binding_path).resolve()
    source_manifest_path = Path(source_manifest_path).resolve()
    contract_sha = sha_path(contract_path)
    data_binding_sha = sha_path(data_binding_path)
    source_manifest_sha = sha_path(source_manifest_path)
    if verify_pins:
        if contract_sha != CONTRACT_5000_SHA or contract_path.stat().st_size != CONTRACT_5000_BYTES:
            raise ValueError('5000 contract bytes differ from the pinned SHA/bytes: measured '
                             + contract_sha + ' / ' + str(contract_path.stat().st_size))
        if data_binding_sha != DATA_BINDING_SHA or data_binding_path.stat().st_size != DATA_BINDING_BYTES:
            raise ValueError('DATA_BINDING bytes differ from the pinned SHA/bytes: measured '
                             + data_binding_sha + ' / ' + str(data_binding_path.stat().st_size))
        if source_manifest_sha != SOURCE_MANIFEST_SHA or \
                source_manifest_path.stat().st_size != SOURCE_MANIFEST_BYTES:
            raise ValueError('SOURCE_MANIFEST bytes differ from the pinned SHA/bytes: measured '
                             + source_manifest_sha + ' / ' + str(source_manifest_path.stat().st_size))
    canonical = source_manifest_canonical_sha(source_manifest_path)
    contract = read_json(contract_path)
    binding = read_json(data_binding_path)
    manifest = read_json(source_manifest_path)
    if verify_pins and canonical != SOURCE_MANIFEST_CANONICAL_SHA:
        raise ValueError('SOURCE_MANIFEST canonical self-reference differs: measured ' + canonical)
    if manifest.get('self_reference', {}).get('sha256') not in (None, canonical):
        raise ValueError('SOURCE_MANIFEST declares a different canonical hash')
    if contract.get('schema') != 'pi0.common96.contract5000.v1':
        raise ValueError('Not a 5000 contract')
    dose = contract.get('design', {}).get('dose', {})
    updates = dose.get('updates')
    hard_cap = dose.get('hard_cap')
    if updates != UPDATES_5000 or hard_cap != UPDATES_5000:
        raise ValueError('The 5000 contract must declare updates=hard_cap=5000')
    schedule = tuple(int(x) for x in contract['checkpoint_schedule']['steps'])
    labels = tuple(contract['checkpoint_schedule']['labels'])
    if schedule != SCHEDULE_5000 or labels != LABELS_5000:
        raise ValueError('The 5000 contract checkpoint schedule differs from the frozen schedule')
    if len(labels) != len(schedule):
        raise ValueError('Checkpoint schedule and labels differ in length')
    eval_schedule = tuple(int(x) for x in contract['evaluation']['schedule'])
    if eval_schedule != schedule:
        raise ValueError('Evaluation schedule and checkpoint schedule differ')
    if contract['checkpoint_selection']['rule'] != 'FINAL_5000_ONLY':
        raise ValueError('Checkpoint selection must stay FINAL_5000_ONLY')
    reserve = int(contract['shutdown_reserve']['seconds'])
    if reserve < 1200:
        raise ValueError('Shutdown reserve below 1200 s')
    disk = int(contract['checkpoint_schedule']['disk_requirement']['minimum_free_bytes'])
    if disk < DISK_MINIMUM_FREE_BYTES:
        raise ValueError('Contract disk floor is below the 46,000,000,000 B requirement')
    data_expected = contract['data_binding']
    if (int(data_expected['bytes']), data_expected['sha256']) != \
            (data_binding_path.stat().st_size, data_binding_sha):
        raise ValueError('Contract names different DATA_BINDING bytes')
    common = binding['inputs']['common96']
    data_manifest_sha = common['manifest']['sha256']
    stats_sha = common['normalization']['stats_canonical_sha256']
    base = binding['inputs']['base_weights']
    base_sha = base['recorded_claim']['sha256']
    base_bytes = int(base['recorded_claim']['bytes'])
    if (data_manifest_sha, stats_sha) != (
            'b20b551eadb3f385c5a3a00e83deec553a913a8ce64a2cd8b4f1fb2fb0ed4304',
            '0745c569c973e2bff5335c6a67f13658190d1ca90e5c008e6f65b59fc0183fad'):
        raise ValueError('DATA_BINDING names different common96 manifest/statistics')
    env_files = binding['inputs']['environment']['files']
    native_backend_sha = env_files['SCIENCE_BACKEND_BINDING_002.json']['sha256']
    observation_sha = env_files['OBSERVATION_CONTRACT.json']['sha256']
    validation = contract['evaluation']['validation_set']
    roots = tuple(int(x) for x in validation['roots'])
    conditions = {name: list(values) for name, values in validation['conditions'].items()}
    if roots != (2036306000, 2036306001, 2036306002, 2036306003, 2036306004, 2036306005):
        raise ValueError('Validation roots differ from the frozen twelve-episode slice')
    if conditions != {'home': [0.0, 0.0], 'target_x_p030': [0.03, 0.0]}:
        raise ValueError('Validation conditions differ from the frozen pairs')
    caps = contract['evaluation']['per_episode_caps']
    lr = contract['training']['lr_schedule']
    if int(lr['decay_horizon']) != updates:
        raise ValueError('LR decay horizon must equal the 5000 updates')
    seed = contract['design']['seed']
    if any(int(seed[key]) != 7101 for key in
           ('optimizer_seed', 'sampler_seed', 'python_random_seed', 'numpy_seed',
            'torch_seed', 'cuda_seed_all')):
        raise ValueError('The contract seed is not the frozen 7101')
    return GateBundle(
        contract_path=contract_path, data_binding_path=data_binding_path,
        source_manifest_path=source_manifest_path, contract_sha=contract_sha,
        data_binding_sha=data_binding_sha, source_manifest_sha=source_manifest_sha,
        source_manifest_canonical_sha=canonical, contract=contract, data_binding=binding,
        source_manifest=manifest, updates=updates, hard_cap=hard_cap, schedule=schedule,
        labels=labels, reserve_seconds=reserve, disk_minimum_free_bytes=disk,
        data_manifest_sha=data_manifest_sha, stats_sha=stats_sha, base_sha=base_sha,
        base_bytes=base_bytes, native_backend_sha=native_backend_sha,
        observation_contract_sha=observation_sha, roots=roots, conditions=conditions,
        max_controls=int(caps['max_controls']), max_queries=int(caps['max_queries']),
        max_physics=int(caps['max_physics']), lr_max=float(lr['lr_max']),
        lr_min=float(lr['lr_min']), warmup_updates=int(lr['warmup_updates']),
        decay_horizon=int(lr['decay_horizon']))


@dataclass(frozen=True)
class Profile:
    kind: str
    updates: int
    schedule: tuple
    labels: tuple
    schema: str
    resume_supported: bool
    contract_sha: str
    contract_bytes: int
    gate: GateBundle | None


def profile_250(contract_path):
    contract_path = Path(contract_path).resolve()
    contract_sha = sha_path(contract_path)
    if contract_sha != CONTRACT_250_SHA or contract_path.stat().st_size != CONTRACT_250_BYTES:
        raise ValueError('The 250 profile requires the frozen SCIENCE_NEXT_004 contract bytes')
    contract = read_json(contract_path)
    if int(contract['training']['updates']) != 250:
        raise ValueError('The 250 contract does not declare 250 updates')
    if tuple(int(x) for x in contract['training']['checkpoint_updates']) != SCHEDULE_250:
        raise ValueError('The 250 contract checkpoint schedule differs from 0/125/250')
    return Profile('LEGACY_250', 250, SCHEDULE_250, LABELS_250, 'pi0.common96.fullstate.v1',
                   False, contract_sha, contract_path.stat().st_size, None)


def profile_5000(gate):
    if gate.updates != UPDATES_5000:
        raise ValueError('Not a 5000 gate')
    return Profile('PARAM_5000', UPDATES_5000, gate.schedule, gate.labels, SCHEMA_V2, True,
                   gate.contract_sha, gate.contract_path.stat().st_size, gate)


def resolve_profile(updates, contract_path, *, gate=None):
    if type(updates) is not int:
        raise ValueError('--updates must be an integer')
    if updates == 250:
        if gate is not None:
            raise ValueError('A 250 request cannot carry a 5000 gate bundle')
        return profile_250(contract_path)
    if updates == 5000:
        if gate is None:
            raise ValueError('A 5000 request requires CONTRACT_5000/DATA_BINDING/SOURCE_MANIFEST')
        if sha_path(contract_path) != gate.contract_sha:
            raise ValueError('The 5000 contract path is not the pinned 5000 contract')
        return profile_5000(gate)
    raise ValueError('Unregistered update budget ' + str(updates)
                     + '; this revision supports exactly 250 and 5000')


def parse_schedule(text, profile):
    if text is None or str(text).strip() == '':
        return tuple(profile.schedule)
    pieces = [piece.strip() for piece in str(text).split(',')]
    if any(not piece for piece in pieces):
        raise ValueError('Checkpoint schedule contains an empty step')
    try:
        steps = tuple(int(piece) for piece in pieces)
    except ValueError:
        raise ValueError('Checkpoint schedule must be comma-separated integers') from None
    if any(step < 0 for step in steps):
        raise ValueError('Checkpoint schedule steps must be non-negative')
    if len(set(steps)) != len(steps):
        raise ValueError('Checkpoint schedule contains a duplicate step')
    if tuple(sorted(steps)) != steps:
        raise ValueError('Checkpoint schedule must be strictly increasing')
    if not steps or steps[0] != 0 or steps[-1] != profile.updates:
        raise ValueError('Checkpoint schedule must start at 0 and end at ' + str(profile.updates))
    if steps != tuple(profile.schedule):
        raise ValueError('Checkpoint schedule ' + ','.join(map(str, steps))
                         + ' differs from the frozen schedule '
                         + ','.join(map(str, profile.schedule))
                         + '; the contract forbids off-schedule or dropped saves')
    if len(profile.labels) != len(steps):
        raise ValueError('No single label set for this schedule')
    return steps


def labels_for(profile):
    return dict(zip(profile.schedule, profile.labels))


def scheduled_label(step, profile):
    labels = labels_for(profile)
    if step not in labels:
        raise ValueError('Step ' + str(step) + ' is not a scheduled checkpoint')
    return labels[step]


def plan(updates, contract_path, *, data_binding_path=None, source_manifest_path=None,
         schedule_text=None, root=None):
    gate = None
    if updates == 5000:
        if data_binding_path is None or source_manifest_path is None:
            raise ValueError('A 5000 plan requires --data-binding and --source-manifest')
        gate = load_gate(contract_path, data_binding_path, source_manifest_path)
    profile = resolve_profile(updates, contract_path, gate=gate)
    schedule = parse_schedule(schedule_text, profile)
    engine = None
    if gate is not None:
        from .engine_integrity import check_engine
        engine = check_engine(root or Path(contract_path).resolve().parents[2],
                              source_manifest_path=gate.source_manifest_path)
    preview = dict(scientific_contract_sha256=profile.contract_sha,
                   data_binding_sha256=gate.data_binding_sha if gate else 'UNAVAILABLE',
                   source_manifest_sha256=gate.source_manifest_sha if gate else 'UNAVAILABLE',
                   data_manifest_sha256=gate.data_manifest_sha if gate else 'UNAVAILABLE',
                   stats_sha256=gate.stats_sha if gate else 'UNAVAILABLE',
                   base_sha256=gate.base_sha if gate else 'UNAVAILABLE',
                   updates=profile.updates, checkpoint_schema=profile.schema)
    return dict(
        schema=SCHEMA_PLAN, generated_epoch=time.time(),
        requested_updates=updates, effective_updates=profile.updates,
        profile=profile.kind, contract_updates=profile.updates,
        contract=dict(path=str(Path(contract_path).resolve()),
                      bytes=profile.contract_bytes, sha256=profile.contract_sha),
        data_binding=dict(path=str(gate.data_binding_path), bytes=DATA_BINDING_BYTES,
                          sha256=gate.data_binding_sha) if gate else 'UNAVAILABLE',
        source_manifest=dict(path=str(gate.source_manifest_path), bytes=SOURCE_MANIFEST_BYTES,
                             sha256=gate.source_manifest_sha,
                             canonical_sha256=gate.source_manifest_canonical_sha)
        if gate else 'UNAVAILABLE',
        updates=profile.updates, hard_cap=profile.updates,
        checkpoint_schedule=list(schedule), checkpoint_labels=list(profile.labels),
        checkpoint_schema=profile.schema, resume_supported=profile.resume_supported,
        identity_preview=preview, engine=engine,
        training_started=False, provider_calls=0,
        note='plan only; no admission, no model, no provider, no training')


def assert_not_downgraded(plan_record):
    """The one assertion every consumed plan must pass."""
    if plan_record['requested_updates'] != plan_record['effective_updates']:
        raise ValueError('Update budget downgraded: requested '
                         + str(plan_record['requested_updates']) + ', effective '
                         + str(plan_record['effective_updates']))
    if plan_record['contract_updates'] != plan_record['effective_updates']:
        raise ValueError('Contract/effective update budget differ')
    if plan_record['effective_updates'] not in (250, 5000):
        raise ValueError('Unregistered effective update budget')
    return plan_record
