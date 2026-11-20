"""ACT-085: bounded, standard-library-only analysis of named original evidence.

No provider, model, native, Git or old-run writes. Run from project root with -B.
Outputs are write-once and kept exclusively in the delegated report directory.
"""
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'reports/act_continuation_20261029/science085'
PLAN = 'reports/act_eval_resume_20261024/RESTORE_PLAN_001.json'
PLAN_SHA = '12e460c66d6d855a0bab67277dd364dea25e2e2501ddb6772cf5ac3d456b8a43'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(obj):
    return sha(json.dumps(obj, sort_keys=True, allow_nan=False).encode())


def analyze():
    raw = (ROOT / PLAN).read_bytes()
    assert sha(raw) == PLAN_SHA
    p = json.loads(raw)
    c = p['contract']
    contract_sha = digest(c)
    assert contract_sha == p['successor_manifest']['contract_sha256']
    verified = []
    for item in p['metadata']:
        data = (ROOT / item['path']).read_bytes()
        assert len(data) == item['bytes'] and sha(data) == item['sha256'], item['path']
        verified.append(item)
    units = c['units']
    assert len(units) == len({u['id'] for u in units}) == 384
    results = {}
    commits = {}
    missing = []
    recovery_candidates = []
    for item in verified:
        path = ROOT / item['path']
        if '/episodes/' not in item['path'] or path.name != 'COMMIT.json':
            continue
        commit = json.loads(path.read_bytes())
        assert commit['contract_sha256'] == contract_sha
        row = json.loads((path.parent / 'RESULT.json').read_bytes())
        assert commit['row']['id'] == row['id'] == commit['unit']
        assert commit['files']['RESULT.json'] == sha((path.parent / 'RESULT.json').read_bytes())
        assert row['outcome'] == 'FAILURE' and row['steps'] == 1000
        results[row['id']] = row
        commits[row['id']] = item['path']
        provider_path = path.parent / 'PROVIDER.json'
        intent_path = path.parent / 'RESULT_UPLOAD_INTENT.json'
        provider = json.loads(provider_path.read_bytes())
        intent = json.loads(intent_path.read_bytes())
        assert intent['contract_sha256'] == contract_sha and intent['unit']['id'] == row['id']
        assert intent['kind'] == 'RESULT' and intent['path'] == 'EPISODE.tar'
        for key in ('bytes', 'sha256', 'generation'):
            assert provider[key] == intent[key]
        recovery_candidates.append(dict(unit=row['id'], condition=row['condition'],
            provider=provider, provider_receipt_path=provider_path.relative_to(ROOT).as_posix(),
            original_intent_path=intent_path.relative_to(ROOT).as_posix(),
            expected_members=commit['files']))
        for name, expected in commit['files'].items():
            member = path.parent / name
            if member.exists():
                assert sha(member.read_bytes()) == expected
            else:
                missing.append(dict(unit=row['id'], name=name, sha256=expected,
                                    expected_local_path=member.relative_to(ROOT).as_posix()))
    assert set(results) == {u['id'] for u in p['completed_units']}
    assert len(results) == 7
    exposure_raw = (ROOT / 'reports/act_continuation_20261027/EXPOSURE.json').read_bytes()
    exposure = json.loads(exposure_raw)
    historical_unknown = set(p['successor_manifest']['historical_unknown'])
    potential = [u for u in p['successor_manifest']['suffix'] if u['id'] not in results]
    assert potential == exposure['potential_units'] and digest(potential) == exposure['potential_units_canonical_sha256']
    assert len(potential) == 376
    groups = defaultdict(list)
    rows = []
    for u in units:
        status = ('COMMITTED_FAILURE' if u['id'] in results else
                  'HISTORICAL_OPEN_UNKNOWN_NO_REPLAY' if u['id'] in historical_unknown else
                  'POTENTIALLY_EXPOSED_OUTCOME_UNRESOLVED')
        row = dict(u, evidence_status=status, commit_path=commits.get(u['id'], ''))
        rows.append(row)
        groups[(u['condition'], u['model_id'])].append(row)
    group_summary = []
    for (condition, model), group in sorted(groups.items()):
        counts = Counter(r['evidence_status'] for r in group)
        failures = counts['COMMITTED_FAILURE']
        group_summary.append(dict(condition=condition, model_id=model, denominator=len(group),
                                  status_counts=dict(counts), success_rate_logical_bounds=[0, (48-failures)/48]))
    paired = []
    for condition in sorted({u['condition'] for u in units}):
        for root in sorted({u['root'] for u in units}):
            selected = [u for u in units if u['root'] == root and u['condition'] == condition]
            available = [results[u['id']] for u in selected if u['id'] in results]
            if available:
                assert len({r['initial_sha256'] for r in available}) == 1
                assert len({r['initial_pixels_sha256'] for r in available}) == 1
            paired.append(dict(root=root, condition=condition, committed_models=len(available),
                               complete_four_model_vector=len(available) == 4,
                               reported_initial_hashes_match_for_available_models=bool(available),
                               initial_bytes_verified=False))
    counters = Counter()
    for r in results.values():
        counters.update(r['counters'])
    summary = dict(status='OFFLINE_ORIGINAL_EVIDENCE_ANALYZED_NO_SCIENTIFIC_EXECUTION',
                   restore_plan_sha256=PLAN_SHA, contract_sha256=contract_sha,
                   exposure_file_sha256=sha(exposure_raw), verified_original_metadata_files=len(verified),
                   denominator=384, independent_roots=48, unique_committed_roots=1,
                   status_counts=dict(Counter(r['evidence_status'] for r in rows)),
                   historical_counts=p['expected_counts'], groups=group_summary,
                   original_committed_counters=dict(counters),
                   missing_committed_members=missing, paired_initial_checks=paired,
                   original_archive_recovery_candidates=recovery_candidates,
                   committed_coverage_fraction=7/384,
                   overall_success_rate_logical_bounds=[0, 377/384],
                   primary_shifted_dose_contrast=dict(estimand=c['primary_contrast'],
                       complete_root_vectors=1, observed_root_contribution=0,
                       unobserved_root_vectors=47, logical_bounds=[-47/48, 47/48],
                       confirmatory_interval_allowed=False,
                       caveat='Logical missing-outcome bounds only; neither confidence interval nor imputation.'),
                   legal_next_evaluation_case=None, scientific_execution=False,
                   provider_calls=0, model_calls=0, native_calls=0)
    return rows, summary


def main():
    rows, summary = analyze()
    OUT.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    with (OUT / 'MATRIX.csv').open('x', encoding='utf8', newline='') as stream:
        stream.write(buffer.getvalue())
    with (OUT / 'ANALYSIS.json').open('x', encoding='utf8') as stream:
        json.dump(summary, stream, indent=2)
        stream.write('\n')
    print(json.dumps({k: summary[k] for k in ('status', 'verified_original_metadata_files',
          'denominator', 'status_counts', 'legal_next_evaluation_case')}))


if __name__ == '__main__':
    main()
