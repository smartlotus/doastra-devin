"""Extract conditional veto configurations from the accepted v18 capture archive."""

import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile
import time

import numpy as np


RUN_ID = 'ab_a_next_capture_20261115_002'
ARCHIVE_SHA256 = '1ec63db3b1d4248e240df3f31745302a8fc526460368e1c1992351712abe55af'
ARCHIVE_BYTES = 1815648
ARCHIVE_NAME = f'doastra_{RUN_ID}_{ARCHIVE_SHA256[:16]}.tar.gz'
MEMBER_COUNT = 74
ROW_PREFIX = 'worker/capture_compatibility/rows/'
ROLE = 'CONDITIONAL_PINNED_RECONSTRUCTION_VETO_ONLY'
SCHEMA = 'ab-a-next-capture-conditional-configurations-v1'
UNKNOWN_IDS = ('2036103200/home/24_7101', '2036103204/home/24_7101')
COHORT_COUNTS = {'G03': 25, 'G04': 25}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _check_deadline(deadline):
    if not time.monotonic() < deadline:
        raise TimeoutError('Capture projection deadline reached')


def _safe_name(name):
    return (isinstance(name, str) and '\\' not in name and ':' not in name
            and all(part not in ('', '.', '..') for part in name.split('/'))
            and PurePosixPath(name).as_posix() == name)


def _verified_members(body, archive, wanted, deadline):
    pins = {row['name']: row for row in archive['files']}
    _require(len(pins) == len(archive['files']) == MEMBER_COUNT
             and all(_safe_name(name) for name in pins) and wanted <= pins.keys(),
             'Exact safe capture archive manifest required')
    seen = set()
    retained = {}
    with tarfile.open(fileobj=io.BytesIO(body), mode='r|gz') as stream:
        for member in stream:
            _check_deadline(deadline)
            name = member.name
            _require(member.type in (tarfile.REGTYPE, tarfile.AREGTYPE)
                     and name in pins and name not in seen
                     and member.size == pins[name]['bytes'] <= ARCHIVE_BYTES,
                     f'Capture archive member inventory differs: {name}')
            with stream.extractfile(member) as reader:
                member_body = reader.read()
            _require(len(member_body) == member.size
                     and hashlib.sha256(member_body).hexdigest() == pins[name]['sha256'],
                     f'Capture archive member bytes differ: {name}')
            seen.add(name)
            if name in wanted:
                retained[name] = member_body
    _require(seen == pins.keys(), 'Capture archive member inventory incomplete')
    return pins, retained


def _configuration(body, seed):
    with np.load(io.BytesIO(body), allow_pickle=False) as fields:
        qpos = fields['native__qpos']
        target = fields['native__target_body_pos']
        step = fields['wrapper__step']
        reset = fields['reset__seed']
    _require(step.shape == reset.shape == () and step.dtype.kind in 'iu' and reset.dtype.kind in 'iu'
             and step.item() == 0 and reset.item() == seed, f'Capture reset identity differs for {seed}')
    _require(qpos.shape == (13,) and target.shape == (3,)
             and all(value.dtype.kind in 'ifu' and value.dtype.itemsize <= 8 and np.isfinite(value).all()
                     for value in (qpos, target)), f'Invalid capture configuration for {seed}')
    quaternion_norm = np.linalg.norm(qpos[9:13].astype(np.float64))
    _require(np.isfinite(quaternion_norm) and quaternion_norm > 0, f'Invalid capture block quaternion for {seed}')
    return dict(qpos=qpos.tolist(), target_body_position=target.tolist())


def project(source_archive, source, deadline):
    """Verify the archive, then return the compact audit and ordered veto table.

    The wrapper supplies the frozen admission context and a monotonic deadline.
    Only the four necessary arrays in each selected capture are decoded.
    """
    _check_deadline(deadline)
    archive = source['archive']
    _require(source['run_id'] == RUN_ID and archive['name'] == ARCHIVE_NAME
             and archive['bytes'] == ARCHIVE_BYTES and archive['sha256'] == ARCHIVE_SHA256,
             'Expected the accepted v18 capture archive pin')
    with Path(source_archive).open('rb') as reader:
        body = reader.read(ARCHIVE_BYTES + 1)
    _require(len(body) == ARCHIVE_BYTES and hashlib.sha256(body).hexdigest() == ARCHIVE_SHA256,
             'Accepted v18 capture archive bytes differ')

    ordered = source['ordered_rows']
    _require(isinstance(ordered, list) and len(ordered) == sum(COHORT_COUNTS.values()),
             'Exactly 50 ordered capture rows required')
    observation_manifests = {cohort: f'observations/{cohort}_OBSERVATION_MANIFEST.json'
                             for cohort in COHORT_COUNTS}
    wanted_rows = {row['member'] for row in ordered}
    _require(len(wanted_rows) == len(ordered) and all(name.startswith(ROW_PREFIX) for name in wanted_rows),
             'Capture row members must be distinct')
    pins, retained = _verified_members(body, archive, wanted_rows | set(observation_manifests.values()), deadline)
    _require(wanted_rows == {name for name in pins if name.startswith(ROW_PREFIX)},
             'Exact capture row member inventory required')

    registered = []
    for cohort, manifest in observation_manifests.items():
        capture_rows = json.loads(retained[manifest])['manifest']
        _require(len(capture_rows) == COHORT_COUNTS[cohort], 'Capture observation cohort count differs')
        for row in capture_rows:
            seed = row['reset_seed']
            registered.append(dict(cohort=cohort, reset_seed=seed, observation_id=row['observation_id'],
                                   member=f'{ROW_PREFIX}{len(registered):03d}_{cohort}_{seed}.npz'))
    _require(ordered == registered, 'Capture row identity or original observation order differs')

    rows = []
    for order, row in enumerate(ordered):
        _check_deadline(deadline)
        name = row['member']
        seed = row['reset_seed']
        _require(type(seed) is int and 0 <= seed < 2**32, 'Invalid capture reset seed')
        rows.append(dict(order=order, cohort=row['cohort'], reset_seed=seed, observation_id=row['observation_id'],
                         configuration=_configuration(retained[name], seed), role=ROLE, original_native_state='UNKNOWN',
                         source_pin=dict(run_id=RUN_ID, archive_sha256=ARCHIVE_SHA256, member=name,
                                         member_bytes=pins[name]['bytes'], member_sha256=pins[name]['sha256'])))
    _check_deadline(deadline)
    scope = dict(role=ROLE, original_native_state='UNKNOWN', preserved_UNKNOWN_ids=list(UNKNOWN_IDS),
                 formal_A2_execution_enabled=False, physical_exclusions_admitted=False)
    table = dict(schema=SCHEMA, context=dict(source['context']), rows=rows, **scope)
    audit = dict(status='CAPTURE_RECONSTRUCTION_VETO_ROWS_EXTRACTED', row_count=len(rows),
                 cohort_counts=dict(COHORT_COUNTS), archive_bytes=ARCHIVE_BYTES, archive_sha256=ARCHIVE_SHA256,
                 archive_members=len(pins), source_run_id=RUN_ID, native_calls=0, model_loads=0, policy_queries=0,
                 optimizer_updates=0, new_Y_labels=0, automatic_replay=False, **scope)
    return audit, table
