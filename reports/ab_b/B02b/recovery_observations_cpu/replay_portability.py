"""Record exact replay proofs before applying fixed derived-scalar tolerances."""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from threading import current_thread, main_thread
from types import FunctionType

from . import recovery_replay_base as base


PORTABILITY = dict(dxy_abs_m=1e-12, yaw_abs_deg=1e-10, max_comparisons=2144)
SCALAR_LIMITS = dict(dxy_m=PORTABILITY['dxy_abs_m'], yaw_deg=PORTABILITY['yaw_abs_deg'])
HASH_FIELDS = ('observation_sha256', 'integration_sha256')
RESET_FIELDS = ('kind', 'step', 'physical_root_sha256', *HASH_FIELDS, 'initially_successful', *SCALAR_LIMITS)
CONTROL_FIELDS = ('kind', 'step', 'action', 'success', 'truncated', *HASH_FIELDS, *SCALAR_LIMITS)
LOG_NAME = 'PORTABILITY_COMPARISONS.jsonl'
READOUT_NAME = 'PORTABILITY_READOUT.json'
MAX_LOG_BYTES = 2 * 1024**2
MAX_READOUT_BYTES = 16 * 1024


def json_line(value):
    return (json.dumps(value, separators=(',', ':'), allow_nan=False) + '\n').encode('ascii')


def same(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(left, list):
        return len(left) == len(right) and all(same(a, b) for a, b in zip(left, right))
    if isinstance(left, float):
        return math.isfinite(left) and left.hex() == right.hex()
    return left == right


def diagnostic_scalar(expected, actual, tolerance):
    finite = all(type(value) in (int, float) and math.isfinite(value) for value in (expected, actual))
    error = abs(actual-expected) if finite else None
    return dict(expected=expected if type(expected) in (float, int) and math.isfinite(expected) else repr(expected)[:128],
                actual=actual if type(actual) in (float, int) and math.isfinite(actual) else repr(actual)[:128],
                abs_error=error if error is not None and math.isfinite(error) else None,
                within_tolerance=error is not None and error <= tolerance)


def comparison_sequence():
    for name, _, cut, _, end, *_ in base.ROOTS:
        yield name, 'reset', 0
        for step in range(cut+1, end+1):
            yield name, 'control', step


class ComparisonLog:
    def __init__(self, stream):
        self.stream = stream
        self.sequence = tuple(comparison_sequence())
        base.require(len(self.sequence) == PORTABILITY['max_comparisons'], 'comparison denominator differs')
        self.coverage = [dict(root_id=name, expected_resets=1, expected_controls=end-cut,
                              compared_resets=0, compared_controls=0, accepted_resets=0, accepted_controls=0)
                         for name, _, cut, _, end, *_ in base.ROOTS]
        self.by_id = {row['root_id']: row for row in self.coverage}
        self.comparisons = self.successful = self.exact_primary = self.bytes_written = 0
        self.digest = sha256()
        self.failure = None
        self.scalar_diagnostics = {field: dict(nonzero_count=0, nonfinite_pairs=0, max_abs_error=0.)
                                   for field in SCALAR_LIMITS}

    def compare(self, actual, expected, fields):
        base.require(self.failure is None and self.comparisons < len(self.sequence), 'comparison cannot continue')
        name, kind, step = self.sequence[self.comparisons]
        exact_fields = RESET_FIELDS if kind == 'reset' else CONTROL_FIELDS
        base.require(set(fields) == set(exact_fields), 'replay comparison fields differ')
        keys = [field for field in exact_fields if field not in SCALAR_LIMITS]
        primary = {field: same(actual[field], expected[field]) for field in keys}
        exact_primary = all(primary.values())
        hash_fields = (*HASH_FIELDS, 'physical_root_sha256') if kind == 'reset' else HASH_FIELDS
        hashes = {field: [expected[field], actual[field]] for field in hash_fields}
        differences = {field: [expected[field], actual[field]] for field in keys if not primary[field]}
        in_sequence = all(event['kind'] == kind and type(event['step']) is int and event['step'] == step
                          for event in (actual, expected))
        # Always record scalar diagnostics on a returned row, even if a primary proof rejects it.
        # The scalar condition cannot accept an inexact primary comparison.
        scalars = {field: diagnostic_scalar(expected[field], actual[field], cap)
                   for field, cap in SCALAR_LIMITS.items()}
        accepted = exact_primary and in_sequence and all(row['within_tolerance'] for row in scalars.values())
        row = dict(index=self.comparisons+1, root_id=name, kind=kind, step=step, primary=primary,
                   hashes=hashes, differences=differences, scalars=scalars, exact_primary=exact_primary,
                   in_sequence=in_sequence, accepted=accepted)
        if not in_sequence:
            row['observed_order'] = [[event['kind'], event['step']] for event in (expected, actual)]
        data = json_line(row)
        base.require(self.bytes_written+len(data) <= MAX_LOG_BYTES, 'portability comparison log exceeds 2 MiB')
        if not accepted:
            self.failure = row
        if self.stream.write(data) != len(data):
            raise OSError('partial portability comparison evidence write')
        self.digest.update(data)
        self.bytes_written += len(data)
        self.comparisons += 1
        self.successful += int(accepted)
        self.exact_primary += int(exact_primary)
        counter = 'resets' if kind == 'reset' else 'controls'
        self.by_id[name]['compared_'+counter] += 1
        self.by_id[name]['accepted_'+counter] += int(accepted)
        for field, details in scalars.items():
            entry, error = self.scalar_diagnostics[field], details['abs_error']
            if error is None:
                entry['nonfinite_pairs'] += 1
            else:
                entry['nonzero_count'] += int(error != 0.)
                entry['max_abs_error'] = max(entry['max_abs_error'], error)
        if not accepted:
            reason = ('sequence' if not in_sequence else 'exact '+','.join(differences) if not exact_primary
                      else 'derived '+','.join(k for k, v in scalars.items() if not v['within_tolerance']))
            raise base.InvalidEvidence(f'portability mismatch {name} {kind} step{step}: {reason}')

    def readout(self, contract_id, result, interrupted):
        committed = result['committed_root_ids'] if result is not None else None
        complete = (self.comparisons == self.successful == self.exact_primary == len(self.sequence)
                    and self.failure is None and committed == list(self.by_id)
                    and result['status'] == 'COMPLETE' and interrupted is None)
        for row in self.coverage:
            row['comparison_complete'] = (row['expected_resets'] == row['accepted_resets']
                                          and row['expected_controls'] == row['accepted_controls'])
            row['root_committed'] = row['root_id'] in committed if committed is not None else None
        engine_failure = result['failure'] if result is not None else interrupted
        if not complete and engine_failure is None and self.failure is None:
            engine_failure = dict(type='InvalidEvidence', message='incomplete portability comparison sequence')
        return dict(schema='ab-b-replay-portability-readout-v1', contract_id=contract_id,
                    portability=PORTABILITY, status='COMPLETE' if complete else 'INCOMPLETE',
                    comparisons=self.comparisons, successful_comparisons=self.successful,
                    exact_primary_comparisons=self.exact_primary,
                    root_coverage=self.coverage, committed_root_ids=committed,
                    sequence_complete=self.comparisons == len(self.sequence),
                    scalar_diagnostics=self.scalar_diagnostics,
                    failure=None if complete else dict(replay=engine_failure, comparison=self.failure),
                    comparison_log=dict(path=LOG_NAME, bytes=self.bytes_written, sha256=self.digest.hexdigest()))


def scoped_replay(comparator):
    # Bind only the frozen call path that dispatches compare. No new module is
    # loaded, and no attributes on the shared original are patched.
    namespace = vars(base).copy()
    namespace['compare'] = comparator
    for name in ('replay_blocks', 'recover_root', 'run'):
        original = namespace[name]
        namespace[name] = FunctionType(original.__code__, namespace, name, original.__defaults__)
        namespace[name].__kwdefaults__ = original.__kwdefaults__
    return namespace['run']


def run(spec, archive_bytes, output, env, mj, pose_match, guard):
    """Run the unchanged replay once, with independent bounded evidence files."""
    output = Path(output)
    base.require(current_thread() is main_thread(), 'portability requires one standalone main-thread writer')
    policy = spec.get('portability')
    base.require(isinstance(policy, dict) and policy == PORTABILITY
                 and type(policy['max_comparisons']) is int, 'frozen portability contract differs')
    base.validate_spec(spec)
    base.require(not any((output/name).exists() for name in
                     ('LEDGER.json', 'RECOVERY_RESULT.json', READOUT_NAME, READOUT_NAME+'.pending')),
                 'existing writer/prefix requires explicit reconciliation; no automatic replay')
    result = interruption = None
    with (output/LOG_NAME).open('xb', buffering=0) as stream:
        log = ComparisonLog(stream)
        try:
            result = scoped_replay(log.compare)(spec, archive_bytes, output, env, mj, pose_match, guard)
        except BaseException as error:
            interruption = dict(type=type(error).__name__, message=str(error)[:1500])
            raise
        finally:
            os.fsync(stream.fileno())
            readout = log.readout(spec['contract_id'], result, interruption)
            # The same compact encoding is used to measure the upper bound;
            # the base writer adds whitespace, so account for its real encoding.
            base.require(len((json.dumps(readout, allow_nan=False)+'\n').encode('ascii')) <= MAX_READOUT_BYTES,
                         'portability readout exceeds 16 KiB')
            base.atomic_json(output/READOUT_NAME, readout, new=True)
    base.require(result['status'] != 'COMPLETE' or readout['status'] == 'COMPLETE',
                 'base replay completed without full portability evidence')
    return result
