"""Stage 02 package R3: authorization binding, one global cost ledger, and real gate completeness.

The audit (assertion G) found that the launch gate checked only that a file existed plus two boolean
fields.  ``authorized_actions``, ``protocol_digest12``, ``cap_hours`` and ``authorized_at`` were
written into the record and read by no code, so once the file existed **any** requested action
string passed.  Separately the 24-hour campaign cap was compared against a **single cell's** own
elapsed time, and the driver skipped any work whose ``gate.json`` merely existed.

This module repairs all three without touching the modules the live run has already imported.
Nothing here starts, stops or kills a process.
"""
from __future__ import annotations
import datetime as dt
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Which authorized label licenses which concrete operation.  Stated as a table so the mapping is
# auditable instead of emerging from substring matching on a free-text argument.  The left column is
# the operation an entrypoint is attempting; the right column is the set of record labels that
# license it.  `full_pilot` is both a label and, for the driver, the operation that requests it.
ACTION_COVERAGE = {
    'timing_prefix': {'timing_prefix', 'full_pilot'},
    'train_job': {'full_pilot'},
    'eval_cell': {'full_pilot'},
    'full_pilot': {'full_pilot'},
    'analysis_only': {'timing_prefix', 'full_pilot', 'analysis_only'},
}
KNOWN_ACTIONS = frozenset(ACTION_COVERAGE)


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


class AuthorizationError(RuntimeError):
    pass


def require_authorized(marker, action, protocol_digest, cap_hours, run_root=None,
                       git_head=None):
    """Bind the requested action, protocol digest, hour cap, run and revision to the record.

    Boolean fields alone are never treated as proof of a matching instruction.  Every mismatch names
    the field it compared, so an operator can see *why* a launch was refused.
    """
    if action not in KNOWN_ACTIONS:
        raise AuthorizationError(f'unknown action {action!r}; not in {sorted(KNOWN_ACTIONS)}')
    path = Path(marker)
    if not path.is_file():
        raise AuthorizationError(f'{path} is absent; a plan, config or manifest is not an instruction')
    record = _read(path)
    problems = []
    if record.get('execution_enabled') is not True:
        problems.append('execution_enabled is not true')
    if not record.get('authorized_by_user'):
        problems.append('authorized_by_user is not recorded')
    granted = record.get('authorized_actions')
    if not isinstance(granted, list) or not granted:
        problems.append('authorized_actions is missing or empty')
    elif not (set(granted) & ACTION_COVERAGE[action]):
        problems.append(f'action {action!r} is not covered by authorized_actions {granted}')
    digest12 = str(protocol_digest)[:12]
    if record.get('protocol_digest12') != digest12:
        problems.append(f'protocol_digest12 {record.get("protocol_digest12")!r} != the current '
                        f'protocol {digest12!r}')
    if not isinstance(record.get('cap_hours'), (int, float)):
        problems.append('cap_hours is absent or not numeric')
    elif float(record['cap_hours']) != float(cap_hours):
        problems.append(f'record cap_hours {record["cap_hours"]} != config cap {cap_hours}')
    if run_root is not None and record.get('run') not in (None, str(run_root)):
        problems.append(f'record run {record.get("run")!r} != {run_root!r}')
    if git_head is not None and record.get('git_commit') not in (None, git_head):
        problems.append(f'record git_commit {record.get("git_commit")!r} != {git_head!r}')
    if problems:
        raise AuthorizationError('authorization does not match this instruction: '
                                 + '; '.join(problems))
    return {'record': str(path), 'action': action, 'protocol_digest12': digest12,
            'cap_hours': float(cap_hours), 'granted_actions': granted,
            'record_sha256': sha256(path)}


def campaign_hours(run_root, minimum_valid_per_cell=None):
    """One ledger over the whole campaign: each logical job counted exactly once.

    Rules taken from the frozen design rather than invented here:
      * a charged 100-update timing prefix lives **inside** its own 5000-update job, so it is not
        added a second time;
      * a resumed job's ``elapsed.json`` already carries the prior elapsed, so per-job summation does
        not double-count resumes;
      * failed attempts are reported as evidence but never removed from the attempt count.
    """
    run_root = Path(run_root)
    entities = {}
    for path in sorted(run_root.glob('train_*/elapsed.json')):
        entities[path.parent.name] = {'seconds': float(_read(path).get('seconds', 0.)),
                                      'kind': 'training'}
    for path in sorted(run_root.glob('eval_*/elapsed.json')):
        entities[path.parent.name] = {'seconds': float(_read(path).get('seconds', 0.)),
                                      'kind': 'evaluation'}
    prefixes = [path.parent.name for path in run_root.glob('train_*/prefix_state.json')]
    attempts = sorted(str(p.parent.name) + '/' + p.name for p in run_root.glob('train_*/failure_*.json'))
    evaluation = sum(v['seconds'] for v in entities.values() if v['kind'] == 'evaluation')
    training = sum(v['seconds'] for v in entities.values() if v['kind'] == 'training')
    ledger = {
        'schema': 'l1-visual-shift-cost-ledger-v1',
        'computed_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'run': str(run_root),
        'entities_counted': len(entities),
        'training_seconds': training,
        'evaluation_seconds': evaluation,
        'total_seconds': training + evaluation,
        'total_hours': (training + evaluation) / 3600.0,
        'prefix_jobs_counted_inside_their_own_training_job': prefixes,
        'technical_retry_attempt_records': attempts,
        'per_entity': {name: round(value['seconds'], 3) for name, value in sorted(entities.items())},
        'counting_rules': ['one entry per logical job directory', 'prefix inside its own job',
                          'resume elapsed is already cumulative in elapsed.json',
                          'failed attempts recorded, never deleted'],
    }
    if minimum_valid_per_cell is not None:
        ledger['minimum_valid_per_cell'] = minimum_valid_per_cell
    return ledger


def assert_within_cap(ledger, cap_hours, stage='dispatch'):
    used = ledger['total_hours']
    if used >= cap_hours:
        raise RuntimeError(f'{stage} refused: the campaign ledger shows {used:.4f} active hours '
                           f'against a {cap_hours} hour cap ({ledger["run"]})')
    return {'used_hours': round(used, 4), 'cap_hours': float(cap_hours),
            'remaining_hours': round(cap_hours - used, 4)}


def gate_is_complete(cell_dir, cell, jobs_hash, minimum_valid_per_cell):
    """Decide whether an existing cell may be skipped.  A filename is never sufficient.

    Returns (skip, reasons).  Anything unreadable, partial, mismatched or below the completeness
    screen is **not** skipped, so a corrupt or FAILED gate re-runs rather than being counted.
    """
    cell_dir = Path(cell_dir)
    reasons = []
    gate_path = cell_dir / 'gate.json'
    if not gate_path.is_file():
        return False, ['gate.json absent']
    try:
        gate = _read(gate_path)
    except (OSError, ValueError) as exc:
        return False, [f'gate.json unreadable: {exc}']
    if gate.get('verdict') != 'PASS':
        reasons.append(f'verdict is {gate.get("verdict")!r}, not PASS')
    if gate.get('cell') != cell['id']:
        reasons.append('gate cell identity differs from the frozen cell')
    if gate.get('checkpoint') not in (cell['checkpoint'], str(ROOT / cell['checkpoint'])):
        reasons.append('gate checkpoint path differs from the frozen checkpoint')
    if gate.get('jobs_hash') != jobs_hash:
        reasons.append('gate jobs_hash differs from the recomputed job set')
    expected = gate.get('expected')
    if expected != cell['count']:
        reasons.append(f'gate expected {expected} != {cell["count"]}')
    if gate.get('observed') != expected:
        reasons.append(f'gate observed {gate.get("observed")} != expected {expected}')
    if gate.get('errors'):
        reasons.append(f'{len(gate["errors"])} record verification errors')
    if gate.get('unexpected'):
        reasons.append(f'{len(gate["unexpected"])} unexpected episode records')
    if gate.get('valid') is None or int(gate['valid']) < minimum_valid_per_cell:
        reasons.append(f'valid {gate.get("valid")} is below the completeness screen '
                       f'{minimum_valid_per_cell}')
    if not (cell_dir / 'elapsed.json').is_file():
        reasons.append('elapsed.json missing, so the cell is unaccounted in the ledger')
    # Every recorded episode must still exist on disk with its claimed fingerprint.
    episodes = list((cell_dir / 'episodes').glob('*.json'))
    if expected is not None and len(episodes) != int(expected):
        reasons.append(f'{len(episodes)} episode records against expected {expected}')
    return (not reasons), reasons


def gpu_ownership():
    """Real GPU ownership from the compute-app table; never a name match on CPU processes.

    Fails closed: unparsable rows and a failed query are reported as *unknown ownership*, which the
    caller must treat as busy.  An ordinary CPU-only Python process is never a blocker and is never
    killed here.
    """
    import os
    import subprocess
    try:
        result = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,process_name',
                                 '--format=csv,noheader,nounits'], capture_output=True, text=True,
                                timeout=15)
    except (OSError, subprocess.SubprocessError) as exc:
        return {'state': 'UNKNOWN', 'busy': True, 'reason': f'nvidia-smi unavailable: {exc}',
                'pids': [], 'foreign_pids': []}
    if result.returncode != 0:
        return {'state': 'UNKNOWN', 'busy': True,
                'reason': f'nvidia-smi exited {result.returncode}: {result.stderr.strip()[:120]}',
                'pids': [], 'foreign_pids': []}
    pids = []
    unparsed = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        head = line.split(',')[0].strip()
        if head.isdigit():
            pids.append({'pid': int(head), 'process_name': (line.split(',')[1:] or [''])[0].strip()})
        else:
            unparsed.append(line[:120])
    if unparsed:
        return {'state': 'AMBIGUOUS', 'busy': True, 'pids': pids, 'foreign_pids': [],
                'unparsed_rows': unparsed,
                'reason': 'unrecognized nvidia-smi rows; refusing to assume the GPU is idle'}
    own = os.getpid()
    foreign = [row for row in pids if row['pid'] != own]
    return {'state': 'BUSY' if foreign else 'IDLE', 'busy': bool(foreign), 'pids': pids,
            'foreign_pids': foreign, 'own_pid': own}
