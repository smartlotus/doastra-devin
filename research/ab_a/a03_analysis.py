"""Descriptive A03 analysis from frozen contract and Drive-accepted compacts.

No provider, model, archive or scientific runtime imports. CLI inputs are
ci_publisher/ACCEPTANCE.json wrappers, never an unaccepted worker RESULT.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re


ARMS = ('H6', 'H1', 'TE', 'RDE', 'PACE', 'H6_shadow')
HEADS = (6101, 6102)
STATUSES = ('SUCCESS', 'VALID_POLICY_FAILURE', 'INVALID_INITIAL', 'TECHNICAL_UNKNOWN', 'NOT_RUN')
KNOWN = frozenset(STATUSES[:3])
EVENTS = ('continue_old', 'replace', 'forced', 'shadow', 'invalid')
SIGNATURE = ('root_id', 'reset_seed', 'condition', 'physical_root_sha256',
             'initial_observation_sha256', 'initial_rgb_sha256', 'initial_success')
HASH = re.compile(r'[a-f0-9]{64}')
RESULT_LIMIT = 256*1024
ACCEPTANCE_LIMIT = 768*1024  # Publisher indents the wrapper around the compact result.


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def check_contract(contract):
    unsigned = {key: value for key, value in contract.items() if key != 'contract_id'}
    if canonical(unsigned) != contract.get('contract_id'):
        raise ValueError('Frozen A03 contract digest differs')
    roots, units = contract['roots'], contract['units']
    ids = [root['root_id'] for root in roots]
    cells = {(u['root_id'], u['head'], u['arm']) for u in units}
    expected = {(root, head, arm) for root in ids for head in HEADS for arm in ARMS}
    if (len(roots) != 24 or len(set(ids)) != 24 or len(units) != 288 or cells != expected
            or len({u['unit_id'] for u in units}) != 288
            or [u['order'] for u in units] != list(range(288))):
        raise ValueError('Frozen A03 24-root, two-head, six-arm denominator differs')


def require_hash(value):
    if not isinstance(value, str) or not HASH.fullmatch(value):
        raise ValueError('Missing A03 evidence digest')


def root_signatures(contract, roots):
    if not roots:
        return None
    if len(roots) != 24:
        raise ValueError('A03 materialized root population must contain all24 roots')
    result = []
    for root, frozen in zip(roots, contract['roots'], strict=True):
        if any(root.get(key) != frozen[key] for key in ('root_id', 'reset_seed', 'condition')):
            raise ValueError('A03 root order, seed or condition differs')
        for key in ('physical_root_sha256', 'initial_observation_sha256'):
            require_hash(root.get(key))
        if root['physical_root_sha256'] in contract.get('forbidden_root_sha256', []):
            raise ValueError('A03 root intersects the exposed physical population')
        if set(root.get('initial_rgb_sha256', {})) != {'cam_top', 'cam_side'}:
            raise ValueError('A03 initial pixel signature is incomplete')
        for digest in root['initial_rgb_sha256'].values():
            require_hash(digest)
        if type(root.get('initial_success')) is not bool:
            raise ValueError('A03 initial success disposition missing')
        result.append({key: root[key] for key in SIGNATURE})
    if len({root['physical_root_sha256'] for root in result}) != 24:
        raise ValueError('A03 duplicate physical roots')
    return result


def accepted_shard(contract, accepted):
    """Validate the small durable acceptance wrapper, not remote storage itself."""
    result, archive, compute = accepted['result'], accepted['archive'], accepted['compute']
    if len(json.dumps(result, allow_nan=False, separators=(',', ':')).encode())+1 > RESULT_LIMIT:
        raise ValueError('Accepted A03 result exceeds the compact result bound')
    run_id = result['run_id']
    match = re.fullmatch(r'(.+)_00([1-4])', run_id)
    if not match:
        raise ValueError('A03 run must identify one of the four frozen shards')
    shard = int(match[2])
    if (accepted.get('automatic_replay') is not False
            or result.get('automatic_replay') is not False
            or archive.get('provider_readback') != 'FULL_BYTE_SHA256_PASS'
            or not archive.get('file_id') or type(archive.get('bytes')) is not int or archive['bytes'] <= 0
            or compute.get('provider_status') != 'COMPLETE' or compute.get('version') != 1
            or compute.get('run_id') != run_id or result.get('contract_id') != contract['contract_id']
            or result.get('shard', shard) != shard or not result.get('binding')
            or accepted.get('status') != result.get('status')
            or result.get('status') not in {'A03_MECHANISM_SHARD_COMPUTED', 'A03_MECHANISM_SHARD_INCOMPLETE'}):
        raise ValueError('A03 input lacks matching full-byte Drive acceptance')
    require_hash(archive.get('sha256'))
    require_hash(compute.get('source_sha256'))
    if compute.get('archive') != {key: archive[key] for key in ('name', 'bytes', 'sha256')}:
        raise ValueError('A03 accepted archive differs from the compute archive')
    roots_in_shard = {r['root_id'] for r in contract['roots'][(shard-1)*6:shard*6]}
    planned = [u for u in contract['units'] if u['root_id'] in roots_in_shard]
    rows = result.get('episodes', [])
    if [r['unit_id'] for r in rows] != [u['unit_id'] for u in planned]:
        raise ValueError('A03 shard denominator or order differs')
    signatures = root_signatures(contract, result.get('roots', []))
    signatures_by_id = {r['root_id']: r for r in signatures or []}
    for row, unit in zip(rows, planned, strict=True):
        if any(row.get(key) != value for key, value in unit.items()) or row.get('status') not in STATUSES:
            raise ValueError('A03 unit source, order, seed or disposition differs')
        if row['status'] in KNOWN:
            if type(row.get('full_success')) is not bool or row['full_success'] != (row['status'] == 'SUCCESS'):
                raise ValueError('A03 full success and outcome disposition differ')
            if signatures is None or row.get('physical_root_sha256') != signatures_by_id[row['root_id']]['physical_root_sha256']:
                raise ValueError('A03 episode physical root differs from its frozen population')
        for key in ('controls', 'policy_queries', 'shadow_queries'):
            value = row.get(key)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError('A03 numeric episode cost is invalid')
        if row.get('controls') is not None and row['controls'] > contract['max_controls']:
            raise ValueError('A03 episode control cap exceeded')
        if row.get('component_events') is not None:
            if (set(row['component_events']) != set(EVENTS)
                    or any(type(v) is not int or v < 0 for v in row['component_events'].values())):
                raise ValueError('A03 component event counts invalid')
    expected_sources = dict(heads=contract['head_pins'], processors=contract['processor_pins'],
                            modules=contract['modules'], runtime=contract['runtime'])
    source_verified = result.get('source_hashes') == expected_sources
    if result.get('source_hashes') is not None and not source_verified:
        raise ValueError('A03 source hashes differ from the frozen contract')
    if result['status'] == 'A03_MECHANISM_SHARD_COMPUTED' and (
            not source_verified or signatures is None or any(r['status'] not in KNOWN for r in rows)):
        raise ValueError('A03 computed shard lacks complete source and outcome identity')
    budget = result.get('counts')
    if budget is not None and (budget.get('run_id') != run_id or budget.get('binding') != result['binding']):
        raise ValueError('A03 budget identity differs')
    return shard, match[1], result, signatures, source_verified


def describe(rows):
    counts = Counter(r['status'] for r in rows)
    costs = {}
    for key in ('controls', 'policy_queries', 'shadow_queries'):
        values = [None if r['status'] == 'TECHNICAL_UNKNOWN' else
                  r.get(key, 0 if r['status'] == 'NOT_RUN' else None) for r in rows]
        costs[key] = dict(known_total=sum(v for v in values if v is not None),
                          units_with_unknown_cost=sum(v is None for v in values))
    events = {key: sum((r.get('component_events') or {}).get(key, 0)
                       for r in rows if r['status'] in KNOWN) for key in EVENTS}
    return dict(planned=len(rows), statuses={status: counts[status] for status in STATUSES},
        successes=counts['SUCCESS'], valid_policy_failures=counts['VALID_POLICY_FAILURE'],
        success_fraction_of_planned=counts['SUCCESS']/len(rows) if rows else None,
        committed_episode_cost_subtotals=costs, component_events_known_totals=events,
        attempted_units_without_event_counts=sum(r['status'] != 'NOT_RUN' and
            (r['status'] == 'TECHNICAL_UNKNOWN' or r.get('component_events') is None) for r in rows))


def analyze(contract, acceptances):
    check_contract(contract)
    rows = {u['unit_id']: dict(**u, status='NOT_RUN', controls=0, full_success=None) for u in contract['units']}
    runs, shards, root_reference, source_missing = set(), {}, None, []
    prefix = None
    for accepted in acceptances:
        shard, run_prefix, result, signatures, verified = accepted_shard(contract, accepted)
        if result['run_id'] in runs or shard in shards:
            raise ValueError('Duplicate A03 run or shard; never count it twice')
        if prefix is not None and prefix != run_prefix:
            raise ValueError('A03 shard run namespaces differ')
        prefix = run_prefix
        runs.add(result['run_id'])
        if signatures is not None:
            if root_reference is not None and signatures != root_reference:
                raise ValueError('Cross-shard A03 physical or pixel root drift')
            root_reference = signatures
        if not verified:
            source_missing.append(result['run_id'])
        for row in result['episodes']:
            rows[row['unit_id']] = row
        shards[shard] = result
    ordered = [rows[u['unit_id']] for u in contract['units']]
    by_cell = {(r['root_id'], r['head'], r['arm']): r for r in ordered}
    groups = [dict(head=head, arm=arm, **describe([r for r in ordered if r['head'] == head and r['arm'] == arm]))
              for head in HEADS for arm in ARMS]
    paired, shadow = [], []
    for head in HEADS:
        cells = {key: [] for key in ('both_success', 'h6_rescue', 'h6_loss', 'both_failure', 'invalid_initial', 'unresolved')}
        for root in contract['roots']:
            a, b = (by_cell[(root['root_id'], head, arm)] for arm in ('H6', 'H1'))
            if a['status'] in {'TECHNICAL_UNKNOWN', 'NOT_RUN'} or b['status'] in {'TECHNICAL_UNKNOWN', 'NOT_RUN'}:
                cell = 'unresolved'
            elif 'INVALID_INITIAL' in (a['status'], b['status']):
                cell = 'invalid_initial'
            elif a['status'] == 'SUCCESS':
                cell = 'both_success' if b['status'] == 'SUCCESS' else 'h6_rescue'
            else:
                cell = 'h6_loss' if b['status'] == 'SUCCESS' else 'both_failure'
            cells[cell].append(root['root_id'])
            natural, extra = (by_cell[(root['root_id'], head, arm)] for arm in ('H6', 'H6_shadow'))
            available = natural['status'] in KNOWN and extra['status'] in KNOWN
            equal = None
            if available:
                for row in (natural, extra):
                    require_hash(row.get('active_trace_sha256'))
                equal = all(natural.get(key) == extra.get(key) for key in (
                    'active_trace_sha256', 'status', 'controls', 'policy_queries', 'termination_reason', 'first_success_control'))
            shadow.append(dict(root_id=root['root_id'], head=head,
                               status='EQUAL' if equal else ('CONTAMINATED' if available else 'UNRESOLVED')))
        paired.append(dict(head=head, planned_pairs=24, counts={key: len(value) for key, value in cells.items()}, roots=cells))
    # Reconcile the worker's declared shadow comparisons against actual paired
    # outcome/digest fields, rather than trusting a boolean alone.
    shadow_by_cell = {(r['root_id'], r['head']): r['status'] for r in shadow}
    for result in shards.values():
        seen = set()
        result_cells = {(r['root_id'], r['head'], r['arm']): r for r in result['episodes']}
        for declared in result.get('shadow_parity', []):
            cell = (declared['root_id'], declared['head'])
            if cell in seen or cell not in shadow_by_cell:
                raise ValueError('Duplicate or foreign A03 shadow comparison')
            seen.add(cell)
            actual = shadow_by_cell[cell]
            if (actual == 'UNRESOLVED' or declared.get('equal') != (actual == 'EQUAL')
                    or declared.get('h6_active_sha256') != result_cells[(*cell, 'H6')]['active_trace_sha256']
                    or declared.get('shadow_active_sha256') != result_cells[(*cell, 'H6_shadow')]['active_trace_sha256']):
                raise ValueError('Declared A03 shadow parity differs from the episodes')
        if result['status'] == 'A03_MECHANISM_SHARD_COMPUTED' and len(seen) != 12:
            raise ValueError('A03 computed shard lacks its12 shadow comparisons')
    complete = (len(shards) == 4 and all(r['status'] in KNOWN for r in ordered)
                and all(r['status'] == 'A03_MECHANISM_SHARD_COMPUTED' for r in shards.values())
                and not source_missing)
    contaminated = any(r['status'] == 'CONTAMINATED' for r in shadow)
    signals = []
    for head in HEADS:
        h6 = next(g for g in groups if g['head'] == head and g['arm'] == 'H6')
        pair = next(p for p in paired if p['head'] == head)
        signals.append(dict(head=head, h6_successes=h6['successes'],
            h6_valid_failures=h6['valid_policy_failures'], paired_h6_success_h1_failure=pair['counts']['h6_rescue'],
            necessary_numeric_signal=h6['successes'] > 0 and h6['valid_policy_failures'] > 0 and pair['counts']['h6_rescue'] > 0))
    if contaminated:
        gate = 'SHADOW_CONTAMINATION_REQUIRES_DIAGNOSIS'
    elif not complete:
        gate = 'INCOMPLETE'
    elif any(s['necessary_numeric_signal'] for s in signals):
        gate = 'NECESSARY_SIGNAL_PRESENT_TRAJECTORY_REVIEW_REQUIRED'
    else:
        gate = 'NECESSARY_SIGNAL_ABSENT_STOP_CANDIDATE_AT_THIS_VERSION'
    return dict(schema='ab-a-a03-descriptive-analysis-v1', contract_id=contract['contract_id'],
        status='COMPLETE_DESCRIPTIVE' if complete else 'INCOMPLETE',
        accepted_shards=sorted(shards), accepted_runs=sorted(runs), source_identity_missing=source_missing,
        matrix=describe(ordered), heads=[dict(head=h, **describe([r for r in ordered if r['head'] == h])) for h in HEADS],
        head_arms=groups, h6_h1_pairs=paired, shadow_pairs=shadow,
        shard_reserved_or_charged_budget_ledgers=[dict(shard=s, run_id=r['run_id'], counts=r.get('counts')) for s, r in sorted(shards.items())],
        unit_dispositions={r['unit_id']: r['status'] for r in ordered},
        root_signatures_sha256=canonical(root_reference) if root_reference else None,
        gate=dict(disposition=gate, frozen_scientific_gate=contract['scientific_gate'], sources=signals,
            a04_admitted=False,
            remaining_requirement='Inspect raw chunk/selection trajectories against TE, RDE and PACE before spending on paired training cuts; this compact analysis does not establish the trajectory mechanism.'),
        interpretation='Descriptive natural-schedule comparison. Query schedules differ; paired outcome differences are not a causal effect of plan adoption. No significance tests or new thresholds were added.',
        cost_scope='Episode known subtotals may omit uncertain work. The unchanged shard budget ledgers retain reserved costs and pending effects.',
        automatic_replay=False)


def load_json(path, limit):
    with Path(path).open('rb') as stream:
        body = stream.read(limit+1)
    if len(body) > limit:
        raise ValueError('A03 compact input exceeds its byte limit')
    return json.loads(body)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('contract', type=Path)
    parser.add_argument('--acceptance', action='append', type=Path, default=[])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    inputs = [args.contract, *args.acceptance]
    if args.output.resolve() in {p.resolve() for p in inputs}:
        raise ValueError('Analysis output cannot overwrite immutable inputs')
    result = analyze(load_json(args.contract, 1024**2), [load_json(p, ACCEPTANCE_LIMIT) for p in args.acceptance])
    payload = (json.dumps(result, allow_nan=False, separators=(',', ':'))+'\n').encode()
    if len(payload) > RESULT_LIMIT:
        raise ValueError('A03 analysis output exceeds compact bound')
    # New independent output only; never overwrite a prior analysis or evidence.
    with args.output.open('xb') as stream:
        stream.write(payload)
    print(json.dumps(dict(status=result['status'], contract_id=result['contract_id'], output_bytes=len(payload))))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
