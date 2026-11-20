#!/usr/bin/env python3
"""Reproduce A2 mechanism diagnostics from the vendored a2s journal archive.

Reads devin/evidence/a_runtime/a2s_journals/EVIDENCE.tar.gz (the PROCESS.tar.gz
members of the eight closed A2 shards) and re-runs the *frozen* derivation
functions from research/ab_a_next/ on every journal row, asserting equality
with the registered artifacts (MECHANISM_RESULT / FINAL_ANALYSIS / COST_REPORT)
and emitting derived tables consumed by the prospective-signal scaffold.

Offline, stdlib only. Exit 0 PASS / 2 FAIL.
"""
import json
import sys
import tarfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'research' / 'ab_a_next'))
import a2_commitment_diagnostic as diag  # noqa: E402
import scoped_pilot_analysis as spa  # noqa: E402
from scoped_pilot_audit import records, require  # noqa: E402

TAR = ROOT / 'devin' / 'evidence' / 'a_runtime' / 'a2s_journals' / 'EVIDENCE.tar.gz'
OUT = Path(__file__).resolve().parent / 'reproduction'
INPUTS = ROOT / 'plans' / '20261112_ab_a_next' / 'commitment_diagnostic_cpu_001' / 'INPUTS.json'
PROTOCOL = ROOT / 'plans' / '20261112_ab_a_next' / 'A2_SCOPED_PILOT_PROTOCOL_001.json'
MECH = ROOT / 'reports' / 'ab_a_next' / 'commitment_diagnostic_cpu_001' / 'MECHANISM_RESULT.json'
FINAL = ROOT / 'reports' / 'ab_a_next' / 'scoped_analysis_cpu_001' / 'FINAL_ANALYSIS.json'
COST = ROOT / 'reports' / 'ab_a_next' / 'scoped_analysis_cpu_001' / 'COST_REPORT.json'

NEW, FIRST, OLD = diag.NEW, diag.FIRST, diag.OLD
checks = []


def check(name, condition):
    checks.append((name, bool(condition)))
    return condition


def member_map():
    """Stream the archive once; keep the members the reproduction needs."""
    wanted_suffixes = (
        '/HEAD_RESULT.json', '/ROOT_RESULT.json', '/BUDGET.json',
        '.jsonl.gz',
    )
    keep = {}
    with tarfile.open(TAR, 'r|gz') as archive:
        for item in archive:
            if item.isfile() and item.name.endswith(wanted_suffixes):
                keep[item.name.lstrip('./')] = archive.extractfile(item).read()
    return keep


def main():
    inputs = json.loads(INPUTS.read_text())
    geometry = inputs['pose_geometry']
    protocol = json.loads(PROTOCOL.read_text())
    registered_mech = json.loads(MECH.read_text())
    registered_final = json.loads(FINAL.read_text())
    registered_cost = json.loads(COST.read_text())
    plan_roots = {r['root_id']: r for r in protocol['roots']}

    members = member_map()
    check('vendored member inventory complete',
          len(members) == 361)  # 129 branch + 64 capture + 64 timing + 64 HEAD + 32 ROOT + 8 BUDGET

    def read(name):
        body = members.get(name)
        require(body is not None, f'vendored member missing: {name}')
        return body

    # ---- rebuild findings rows exactly as a2_commitment_diagnostic.load_shard
    rows = []
    per_head = {}          # (root, head) -> HEAD_RESULT dict
    branch_journals = {}   # (root, head, arm) -> journal rows
    budgets = {}
    root_results = {}
    for shard in range(1, 9):
        shard_key = f's{shard:02d}'
        budgets[shard_key] = json.loads(read(f'{shard_key}/BUDGET.json'))
        for name in members:
            prefix = f'{shard_key}/'
            if not name.startswith(prefix):
                continue
            parts = name.split('/')
            if len(parts) == 3 and parts[2] == 'ROOT_RESULT.json':
                root_results[parts[1]] = json.loads(read(name))

    check('32 vendored ROOT_RESULT files', len(root_results) == 32)
    check('root universe matches protocol',
          sorted(root_results) == sorted(plan_roots))

    for root_id, root_result in sorted(root_results.items(),
                                       key=lambda kv: kv[1]['order']):
        frozen = plan_roots[root_id]
        cut = root_result['cut_control']
        shard_dir = next(name.split('/')[0] for name in members
                         if name.endswith(f'{root_id}/ROOT_RESULT.json'))
        for head in root_result['heads']:
            h = head['head']
            head_result = json.loads(
                read(f'{shard_dir}/{root_id}/head_{h}/HEAD_RESULT.json'))
            require(head_result['cut_status'] == head['cut_status']
                    and head_result['branches'] == head['branches'],
                    'HEAD_RESULT differs from ROOT_RESULT row')
            per_head[root_id, h] = head_result
            eligible = head['cut_status'] == 'ELIGIBLE'
            arms = {}
            for branch in head['branches']:
                arm = branch['arm']
                path = (f'{shard_dir}/{root_id}/head_{h}/'
                        f'A2_BRANCH_{root_id}-h{h}-t{cut:03d}_{arm}.jsonl.gz')
                journal = records(read(path))
                branch_journals[root_id, h, arm] = journal
                restore, = (r for r in journal if r['kind'] == 'a2_restore')
                terminal, = (r for r in journal if r['kind'] == 'terminal')
                require(terminal == branch
                        and restore['arm'] == arm
                        and restore['schedule_digest'] == branch['schedule_digest'],
                        'Native branch identity differs')
                steps = [r for r in journal if r['kind'] == 'control'][:max(diag.HORIZONS)]
                arms[arm] = restore, steps, branch['status']
            require(set(arms) == (set(diag.ARMS) if eligible else set()),
                    'Unexpected native treatment inventory')
            comparisons = ([diag.compare(arms[NEW], arms[arm], cut, geometry, arm)
                            for arm in (FIRST, OLD)] if eligible else [])
            rows.append(dict(root_id=root_id, head=h, cut_control=cut,
                             stratum=f"{frozen['nominal_time_epoch']}/{frozen['old_age']}",
                             primary=frozen['primary_eligible'],
                             cut_status=head['cut_status'],
                             comparisons=comparisons))

    check('64 head-cut rows reproduced', len(rows) == 64)
    check('129 branch journals reproduced', len(branch_journals) == 129)

    # ---- item 1: per-head cut dispositions
    cut_counter = Counter(r['cut_status'] for r in rows)
    check('cut dispositions reproduce',
          cut_counter == Counter(registered_mech['cut_dispositions']))
    check('observed branch journals == 129',
          sum(3 for r in rows if r['comparisons']) == 129)
    dispositions = {f'{r["root_id"]}/h{r["head"]}': r['cut_status'] for r in rows}
    per_stratum = {}
    branch_per_stratum = {}
    rename = {'CAPTURE_ORIGINAL_NATIVE_FULL_SUCCESS': 'PARENT_SUCCESS'}
    for r in rows:
        s = per_stratum.setdefault(r['stratum'], Counter())
        s[rename.get(r['cut_status'], r['cut_status'])] += 1
        b = branch_per_stratum.setdefault(r['stratum'], Counter())
        branches = per_head[r['root_id'], r['head']]['branches']
        if branches:
            for branch in branches:
                b[branch['status']] += 1
        else:
            # Non-normalized cells are registered under the cut status, one per arm.
            b[rename.get(r['cut_status'], r['cut_status'])] += 3
    reg_strata = {s['stratum'] if 'stratum' in s else f"{s['nominal_time_epoch']}/{s['old_age']}": s
                  for s in registered_final['statistics']['strata']}
    for key, s in per_stratum.items():
        row = reg_strata[key]
        check(f'stratum {key} cut_dispositions from HEAD_RESULT',
              dict(s) == row['cut_dispositions'])
        check(f'stratum {key} branch_dispositions from journals',
              dict(branch_per_stratum[key]) == row['branch_dispositions'])
    non_normalized = sorted(
        f'{rid}/h{h}/{arm}' for (rid, h), head in per_head.items()
        if not head['branches'] for arm in diag.ARMS)
    check('63 non-normalized cell identities', len(non_normalized) == 63)
    (OUT / 'CUT_DISPOSITIONS.json').write_text(json.dumps(dict(
        per_head=dispositions,
        per_stratum={k: dict(v) for k, v in per_stratum.items()},
        non_normalized_cells=non_normalized), indent=1) + '\n')

    # ---- items 2+3: re-run frozen summarize() on reproduced findings
    recomputed = dict(
        cut_dispositions=dict(cut_counter),
        all_strata=diag.summarize(rows),
        primary=diag.summarize([r for r in rows if r['primary']]),
        strata={k: diag.summarize([r for r in rows if r['stratum'] == k])
                for k in dict.fromkeys(r['stratum'] for r in rows)})
    check('all_strata mechanism block identical',
          json.dumps(recomputed['all_strata'], sort_keys=True)
          == json.dumps(registered_mech['all_strata'], sort_keys=True))
    check('primary mechanism block identical',
          json.dumps(recomputed['primary'], sort_keys=True)
          == json.dumps(registered_mech['primary'], sort_keys=True))
    check('per-stratum mechanism blocks identical',
          json.dumps(recomputed['strata'], sort_keys=True)
          == json.dumps(registered_mech['strata'], sort_keys=True))

    # ---- item 2: shared-control counts + short-before-six pair identity
    short_pairs = sorted(
        (dict(root_id=r['root_id'], head=r['head'], comparator=p['comparator'],
              shared_controls_up_to_48=p['shared_controls_up_to_48'],
              statuses=list(p['statuses']))
         for r in rows for p in r['comparisons']
         if p['shared_controls_up_to_48'] < 6),
        key=lambda d: (d['root_id'], d['head'], d['comparator']))
    (OUT / 'SHORT_BEFORE_SIX_PAIRS.json').write_text(
        json.dumps(short_pairs, indent=1) + '\n')

    # ---- items 3+6: signal journals + pose band counts
    signal = []
    pose_rows = []
    for (rid, h, arm), journal in branch_journals.items():
        controls = [r for r in journal if r['kind'] == 'control']
        pose_rows.append((rid, h, arm, spa.pose_endpoints(controls, geometry)))
    pose_summary = dict(
        branches_with_controls=sum(p['recorded_samples'] > 0 for _, _, _, p in pose_rows),
        first_position_band_recorded=sum(
            p['first_position_band_control'] is not None for _, _, _, p in pose_rows),
        first_yaw_band_recorded=sum(
            p['first_yaw_band_control'] is not None for _, _, _, p in pose_rows),
        first_simultaneous_band_recorded=sum(
            p['first_simultaneous_band_control'] is not None for _, _, _, p in pose_rows),
        native_flag_disagreements=sum(
            p['native_flag_disagreements'] for _, _, _, p in pose_rows))
    check('pose_diagnostics reproduce',
          {k: v for k, v in pose_summary.items()}
          == {k: v for k, v in registered_final['pose_diagnostics'].items()
              if k != 'limitation'})

    for r in rows:
        for pair in r['comparisons']:
            if pair['comparator'] != FIRST:
                continue
            frozen = plan_roots[r['root_id']]
            cut = r['cut_control']
            steps_new = [x for x in branch_journals[r['root_id'], r['head'], NEW]
                         if x['kind'] == 'control'][:48]
            steps_first = [x for x in branch_journals[r['root_id'], r['head'], FIRST]
                           if x['kind'] == 'control'][:48]
            gaps = [diag.gap(diag.pose(a['truth_after'], cut + i + 1, geometry),
                             diag.pose(b['truth_after'], cut + i + 1, geometry))
                    for i, (a, b) in enumerate(zip(steps_new, steps_first))]
            signal.append(dict(
                root_id=r['root_id'], head=r['head'], stratum=r['stratum'],
                epoch=frozen['nominal_time_epoch'],
                old_age=frozen['old_age'], split=frozen['split'],
                primary=frozen['primary_eligible'],
                shared_controls_up_to_48=pair['shared_controls_up_to_48'],
                delivered_command_gaps_mm=pair['delivered_command_gaps_mm'],
                outcome_new=pair['statuses'][0], outcome_first=pair['statuses'][1],
                gaps=gaps))
    (OUT / 'A2S_SIGNAL_JOURNALS.json').write_text(
        json.dumps(dict(spec='a-sustained-divergence-v1 inputs',
                        horizon=48, records=signal), indent=None) + '\n')

    # ---- item 4: per-shard BUDGET ledger
    totals = Counter()
    ledger = {}
    head_seconds = Counter()
    for (rid, h), head in per_head.items():
        shard_dir = next(name.split('/')[0] for name in members
                         if name.endswith(f'{rid}/ROOT_RESULT.json'))
        head_seconds[shard_dir] += (head['parent_seconds'] + head['load_seconds']
                                    + sum(op['seconds'] for op in head['timed_operations'].values()))
    for shard_key, budget in sorted(budgets.items()):
        n = int(shard_key[1:])
        ledger[shard_key] = dict(
            run_id=budget['run_id'],
            counts=budget['counts'],
            journal_head_seconds=head_seconds[shard_key],
            registered_active_seconds=registered_cost['archives'][n - 1]['active_seconds'],
            active_seconds_source='PROVENANCE: THROUGHPUT_RESULT.json not in vendored PROCESS members',
        )
        totals.update(budget['counts'])
    check('per-shard BUDGET counts sum to COST_REPORT totals',
          dict(totals) == registered_cost['counts'])
    check('8 per-shard active_seconds registered',
          [a['active_seconds'] for a in registered_cost['archives']]
          and len(registered_cost['archives']) == 8)
    (OUT / 'ACTIVE_SECONDS_LEDGER.json').write_text(json.dumps(ledger, indent=1) + '\n')

    # ---- item 5: byte-level receipt is provenance, not recomputable offline
    provenance = dict(
        claim='FULL_BYTE_SHA256_PASS for the eight A2 shard archives',
        receipt='devin/work/r0/DRIVE_A2_READBACK.json on branch codex/devin-r0',
        note=('Archive bytes were verified by R0 at download time against DRIVE_INDEX; '
              'the outer archive members (INPUTS.json/THROUGHPUT_RESULT.json/PROCESS_MANIFEST.json) '
              'are not vendored, so byte-level verification is PROVENANCE-verified, '
              'not independently recomputable in this lane.'),
        in_lane_evidence='devin/evidence/a_runtime/a2s_journals/EVIDENCE.tar.gz')
    (OUT / 'BYTE_RECEIPT_NOTE.json').write_text(json.dumps(provenance, indent=1) + '\n')

    result_path = OUT / 'JOURNAL_RESULT.json'
    result_path.write_text(json.dumps(dict(
        status='JOURNAL_REPRODUCTION_PASS' if all(c for _, c in checks) else 'JOURNAL_REPRODUCTION_FAIL',
        checks=[dict(name=n, passed=c) for n, c in checks],
        scope='raw a2s journal archive -> frozen derivation functions'), indent=1) + '\n')
    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'} {name}")
    print(f"{sum(c for _, c in checks)}/{len(checks)} checks passed")
    return 0 if all(c for _, c in checks) else 2


if __name__ == '__main__':
    sys.exit(main())
