"""Publish descriptive ACT results after the complete original-evidence audit.

Install beside common.py and closeout.py. Calling finalize(last) performs no
provider operations and never changes acceptance records or original evidence.
"""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import os
from pathlib import Path

import closeout
from common import ACT, CONTRACT, OLD025, ROOT, UNKNOWN, acceptance_chain, acceptance_path, lock, proof, read


def require_closed(audit):
    expected = dict(accepted=382, unknown_no_replay=2, known_unexecuted=0)
    if (audit.get('status') != 'ACT_EXECUTABLE_QUEUE_CLOSED_REHASH_VERIFIED'
            or audit.get('partition') != expected
            or audit.get('original_denominator') != 384
            or audit.get('contract_sha256') != CONTRACT
            or audit.get('unknown_no_replay') != UNKNOWN
            or audit.get('known_unexecuted') != []
            or audit.get('confirmatory_statistics_allowed') is not False):
        raise RuntimeError('Final publication requires audited 382 accepted, two original UNKNOWNs, and zero unexecuted units')


def _counter(row, key):
    value = row.get('counters', {}).get(key)
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError(f'Invalid exact counter {key}: {row["id"]}')
    return value


def normalize(row, unit, source, trajectory_available, revision=None):
    """Retain recorded counters; never infer queries from executed-prefix length."""
    if row['id'] != unit['id']:
        raise ValueError('Result ID differs from contract unit')
    for key in ('root', 'condition', 'model_id', 'dose', 'optimization_seed'):
        if row[key] != unit[key]:
            raise ValueError(f'Result {key} differs from contract: {row["id"]}')
    outcome = row['outcome']
    if outcome not in ('SUCCESS', 'FAILURE', 'INVALID_INITIAL') or type(row['success']) is not bool:
        raise ValueError('Invalid recorded outcome')
    if row['success'] != (outcome == 'SUCCESS'):
        raise ValueError('Inconsistent success flag')
    steps = row['steps']
    if type(steps) is not int or not 0 <= steps <= 1000:
        raise ValueError('Invalid exact control count')
    controls = _counter(row, 'control_returned')
    if controls is not None and controls != steps:
        raise ValueError('Control counter differs from recorded steps')
    return dict(id=row['id'], root=unit['root'], condition=unit['condition'],
                model_id=unit['model_id'], dose=unit['dose'], optimization_seed=unit['optimization_seed'],
                outcome=outcome, success=row['success'], controls=steps,
                physics_steps=_counter(row, 'physics_returned'),
                neural_queries=_counter(row, 'query_entered'),
                trajectory_available=trajectory_available, source=source, native_revision=revision)


def load_rows(chain, cloud_rehashed=None):
    """Read only originals already rehashed by closeout.audit, plus RAW48 metadata."""
    first_home = Path(chain[0][1]['source_output_root'])
    contract = read(first_home / 'formal_work/evaluation/CONTRACT.json')
    if hashlib.sha256(json.dumps(contract, sort_keys=True, allow_nan=False).encode()).hexdigest() != CONTRACT:
        raise ValueError('Original contract changed')
    units = {u['id']: u for u in contract['units']}
    historical_path = ACT / 'RAW48_ANALYSIS.json'
    historical = read(historical_path)
    metadata = {row['id']: row for row in historical['episodes']}
    inheritance = read(closeout.checked(ROOT / historical['inherited31_ref']['path'], historical['inherited31_ref']))
    rows = {}
    cloud_rehashed = cloud_rehashed or {}

    def add(raw, source, trajectory, revision=None):
        unit = raw['id']
        if unit in rows or unit in UNKNOWN:
            raise ValueError(f'Duplicate or forbidden replay: {unit}')
        if revision is None:
            old = metadata[unit]
            for key in ('success', 'outcome', 'steps', 'root', 'condition'):
                if old[key] != raw[key]:
                    raise ValueError(f'RAW48 metadata disagrees with original {unit}/{key}')
        rows[unit] = normalize(raw, units[unit], source, trajectory, revision)

    for entry in inheritance['inherited']:
        original = closeout.checked(ROOT / entry['original']['path'], entry['original'])
        raw = read(original)['row'] if entry['kind'] == 'ORIGINAL_COMMIT' else closeout.result_member(original)
        add(raw, str(original), metadata[entry['unit']]['trajectory_available'])
    legacy = read(OLD025 / 'FRONTIER.json')
    for entry in legacy['committed']:
        ref = entry['result']['object']
        original = closeout.checked(OLD025 / ref['path'], ref)
        add(closeout.result_member(original), str(original), metadata[entry['unit']]['trajectory_available'])
    for revision, record in chain:
        home = Path(record['source_output_root'])
        new_rows = []
        for commit in record['native_commits']:
            unit = commit['unit']
            key = hashlib.sha256(json.dumps(unit, sort_keys=True, allow_nan=False).encode()).hexdigest()
            folder = home / 'formal_work/evaluation/episodes' / key
            result_path = folder / 'RESULT.json'
            accepted = dict(commit['row'])
            # The worker annotates its summary row with status after RESULT.json.
            accepted.pop('status', None)
            cloud = record.get('cloud_storage')
            historical_cloud = cloud_rehashed.get(revision)
            if cloud or historical_cloud:
                raw = accepted
                if cloud:
                    origin = f'drive:{cloud["archive"]["file_id"]}'
                else:
                    assert historical_cloud['identity'] == record['identity']
                    assert historical_cloud['acceptance'] == proof(acceptance_path(revision))
                    origin = f'kaggle:{record["identity"]["ref"]}/{record["identity"]["version"]}'
                locator = f'{origin}#{result_path.relative_to(home.parent).as_posix()}'
            else:
                raw = read(result_path)
                original = dict(raw)
                original.pop('status', None)
                if original != accepted:
                    raise ValueError(f'Original native result differs from accepted row: {unit}')
                locator = str(result_path)
            for name in ('RESULT.json', 'TRAJECTORY.json'):
                path = folder / name
                expected = record['raw_files'][path.relative_to(home.parent).as_posix()]
                if not (cloud or historical_cloud):
                    closeout.checked(path, expected)
                if expected['sha256'] != commit['files'][name]:
                    raise ValueError(f'Native commit file identity differs: {path}')
            add(raw, locator, True, revision)
            new_rows.append(rows[unit])
        actual = dict(controls=sum(r['controls'] for r in new_rows),
                      physics_steps=sum(r['physics_steps'] for r in new_rows),
                      neural_queries=sum(r['neural_queries'] for r in new_rows))
        if actual != record['costs_new']:
            raise ValueError(f'Exact counters differ from accepted costs: ACT{revision:03}')
    if len(rows) != 382 or set(rows) != set(units) - set(UNKNOWN):
        raise ValueError(f'Final rows require 382 accepted originals; loaded {len(rows)}')
    ordered = []
    for unit in contract['units']:
        if unit['id'] in UNKNOWN:
            ordered.append(dict(id=unit['id'], root=unit['root'], condition=unit['condition'],
                                model_id=unit['model_id'], dose=unit['dose'],
                                optimization_seed=unit['optimization_seed'], outcome='UNKNOWN_OPEN_NO_REPLAY',
                                success=None, controls=None, physics_steps=None, neural_queries=None,
                                trajectory_available=False, source='ORIGINAL_UNKNOWN_NO_REPLAY', native_revision=None))
        else:
            ordered.append(rows[unit['id']])
    if len(ordered) != 384:
        raise ValueError('Final rows do not cover exactly the executable contract')
    return contract, ordered, proof(historical_path)


def group_counts(rows):
    groups = {}
    selectors = [('model', lambda r: r['model_id']), ('condition', lambda r: r['condition']),
                 ('model_condition', lambda r: r['model_id'] + '/' + r['condition'])]
    for kind, select in selectors:
        for label in dict.fromkeys(select(r) for r in rows):
            selected = [r for r in rows if select(r) == label]
            counts = Counter(r['outcome'] for r in selected)
            accepted = len(selected) - counts['UNKNOWN_OPEN_NO_REPLAY']
            groups[kind + ':' + label] = dict(registered_n=len(selected), accepted_n=accepted,
                success=counts['SUCCESS'], failure=counts['FAILURE'], invalid_initial=counts['INVALID_INITIAL'],
                unknown_no_replay=counts['UNKNOWN_OPEN_NO_REPLAY'],
                descriptive_success_fraction_accepted=counts['SUCCESS'] / accepted if accepted else None)
    return groups


def exact_totals(rows):
    accepted = [r for r in rows if r['success'] is not None]
    return {key: dict(recorded_total=sum(r[key] for r in accepted if r[key] is not None),
                      recorded_episodes=sum(r[key] is not None for r in accepted),
                      missing_episode_ids=[r['id'] for r in accepted if r[key] is None])
            for key in ('controls', 'physics_steps', 'neural_queries')}


def render(audit, contract, rows, chain, historical_proof):
    require_closed(audit)
    outcomes = dict(Counter(r['outcome'] for r in rows if r['success'] is not None))
    if len(rows) != 384 or len({r['id'] for r in rows}) != 384 or outcomes != audit['outcomes']:
        raise ValueError('Final data and audited outcomes disagree')
    summary = dict(schema='ACT_FINAL_DESCRIPTIVE_RESULTS_V1',
        status='ALL_EXECUTABLE_ACT_UNITS_ACCEPTED_TWO_ORIGINAL_UNKNOWNS_RETAINED',
        contract_sha256=CONTRACT, original_denominator=384, partition=audit['partition'], outcomes=outcomes,
        unknown_no_replay=UNKNOWN, confirmatory_statistics_allowed=False,
        registered_confirmation='UNAVAILABLE_REQUIRES_ALL_384_VALID_OUTCOMES',
        groups=group_counts(rows), exact_recorded_costs=exact_totals(rows),
        native_spend_since_029=audit['native_spend_since_029'],
        qualification_queries=dict(known_cumulative_after_last=chain[-1][1].get('known_qualification_queries_after'),
            scope='Recorded qualification queries, separate from formal episode neural queries; earlier unrecorded work is not estimated.'),
        missing_historical_trajectory_ids=[r['id'] for r in rows if r['success'] is not None and not r['trajectory_available']],
        raw48_analysis=historical_proof, last_accepted=audit['last_accepted'], audit=audit,
        experimental_controls={key: contract[key] for key in ('max_controls', 'serving', 'success_rule',
            'metric_scope', 'paired_initial_state', 'statistical_unit', 'training_seed_scope',
            'primary_contrast', 'secondary_contrasts', 'incomplete_policy')})
    output = io.StringIO(newline='')
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    report = ['# ACT final descriptive results', '',
        'All 382 executable units of the original 384-unit contract have been accepted after a full original-evidence rehash. '
        'The two original UNKNOWN units remain UNKNOWN and were not replayed. No known units remain unexecuted.', '',
        '**Registered confirmation is unavailable: it requires all 384 valid outcomes.** '
        'The following counts and fractions are descriptive. No confirmatory intervals or hypothesis-test claims are produced.', '',
        f'Accepted outcomes: {json.dumps(outcomes, sort_keys=True)}.', '',
        '| Group | Registered | Accepted | Success | Failure | Invalid initial | UNKNOWN |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for label, g in summary['groups'].items():
        report.append(f'| {label} | {g["registered_n"]} | {g["accepted_n"]} | {g["success"]} | {g["failure"]} | {g["invalid_initial"]} | {g["unknown_no_replay"]} |')
    report += ['', '## Recorded costs and evidence limits', '',
        f'Native formal episode costs from ACT029 onward: `{json.dumps(summary["native_spend_since_029"], sort_keys=True)}`.',
        f'Known cumulative qualification queries through ACT{audit["last_accepted"]:03}: '
        f'{summary["qualification_queries"]["known_cumulative_after_last"]}. These are separate from formal episode queries.', '',
        'CSV controls are the exact recorded result steps. Physics and query counts are copied from recorded counters. '
        'Empty cells mean unavailable; missing queries are never estimated from the serving prefix. '
        'The JSON records totals, the number of contributing episodes, and every missing counter ID.', '',
        'Historical accepted episodes without retained trajectories: '
        + (', '.join(summary['missing_historical_trajectory_ids']) or 'none') + '. '
        'Their original outcomes and available exact counters are retained; trajectory mechanisms cannot be reconstructed for them.', '',
        '## Frozen experimental controls', '',
        '```json', json.dumps(summary['experimental_controls'], indent=2, sort_keys=True), '```', '',
        'The CSV follows the original contract order and includes both UNKNOWN rows. '
        'The JSON embeds the byte-proof audit and terminal provider identities. '
        'This delivery establishes executable-queue completion and descriptive behavior only; '
        'it does not establish a new method, causal mechanism, registered confirmation, or population-level training-seed generalization.', '']
    remote = audit.get('cloud_rehashed_collections', [])
    if remote:
        revisions = ', '.join(f'ACT{item["revision"]:03}' for item in remote)
        report += ['## Cloud verification of historical originals', '',
            f'The complete original output inventories for {revisions} were rehashed in a private Kaggle CPU runtime. '
            'The compact audit binds their original provider versions, accepted manifests, native results and trajectory hashes. '
            'The summary JSON retains the audit identity and receipt proofs.', '']
    return {'ACT_RESULTS.csv': output.getvalue().encode('utf8'),
            'ACT_SUMMARY.json': (json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + '\n').encode('utf8'),
            'ACT_RESULT_REPORT.md': '\n'.join(report).encode('utf8')}


def publish(payload, destination):
    """Resume incomplete staging and commit the complete directory by one rename."""
    destination = Path(destination)
    stage = destination.with_name('.' + destination.name + '.pending')
    with lock(destination.with_name('.' + destination.name + '.publish.lock')):
        if destination.exists():
            if set(p.name for p in destination.iterdir()) != set(payload):
                raise RuntimeError('Existing final result directory has unexpected members')
            for name, content in payload.items():
                if (destination / name).read_bytes() != content:
                    raise RuntimeError(f'Existing immutable final result differs: {name}')
            return destination
        stage.mkdir(exist_ok=True)
        if set(p.name for p in stage.iterdir()) - set(payload) - {'.writing'}:
            raise RuntimeError('Staged final results contain unexpected members')
        for name, content in payload.items():
            path = stage / name
            if path.exists():
                if path.read_bytes() != content:
                    raise RuntimeError(f'Existing staged result differs: {name}')
                continue
            temporary = stage / '.writing'
            with temporary.open('wb') as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        # A crash before replacing a matching member can leave this temporary.
        temporary = stage / '.writing'
        if temporary.exists():
            temporary.unlink()
        os.rename(stage, destination)
    return destination


def finalize(last):
    """Audit actual originals first, then publish/resume ACT/final_results."""
    audit = closeout.audit(last)
    require_closed(audit)
    chain = acceptance_chain(last)
    for (revision, record), receipt in zip(chain, audit['terminal_receipts'], strict=True):
        if (receipt['revision'] != revision or receipt['identity'] != record['identity']
                or receipt['acceptance'] != proof(acceptance_path(revision))):
            raise RuntimeError('Acceptance chain changed after original-evidence audit')
    remote = {item['revision']: item for item in audit.get('cloud_rehashed_collections', [])}
    contract, rows, historical_proof = load_rows(chain, cloud_rehashed=remote)
    payload = render(audit, contract, rows, chain, historical_proof)
    path = publish(payload, ACT / 'final_results')
    return dict(status='ACT_FINAL_RESULTS_PUBLISHED', path=str(path), partition=audit['partition'],
                files={name: proof(path / name) for name in payload}, confirmatory_statistics_allowed=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('last', type=int, help='Last accepted ACT revision; all originals are rehashed')
    print(json.dumps(finalize(parser.parse_args().last), indent=2))
