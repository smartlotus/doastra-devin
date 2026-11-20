"""Offline admission for original N10 imports; no collection or outcome evaluation."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from research.generalization import adapters, contracts

OUTPUT = ROOT / 'reports/n10_execution_20261028/manager038'


def admit(imports, design):
    contracts.validate_design(design)
    if len(imports) != len(design['cohorts']):
        raise ValueError('one import per cohort required')
    if {r['cohort'] for r in imports} != set(design['cohorts']):
        raise ValueError('cohort membership differs')
    all_attempts = []
    manifests = []
    for receipt in imports:
        if (receipt.get('purpose') != 'new_cohort'
                or receipt.get('new_cohort_eligible') is not True
                or receipt.get('schema') != 'generalization-collection-import-v1'):
            raise ValueError('new collection import required; historical data cannot be relabelled')
        if receipt['collection_seed_window'] != design['seed_windows']['collection']:
            raise ValueError('collection window differs from design')
        directory = adapters.local(ROOT / receipt['collection'])
        # Only the scheduling manifest is opened here. Reject held-out jobs before
        # opening the dataset, trajectory bytes or any individual attempt receipt.
        manifest = contracts.read_json(directory / 'manifest.json')
        manifests.append((directory, adapters.sha(directory / 'manifest.json')))
        if not manifest['jobs'] or any(j.get('split') not in ('train', 'validation')
                                       for j in manifest['jobs']):
            raise ValueError('confirmation/unknown job split refused before outcome access')
        for job in manifest['jobs']:
            if job.get('cohort') != receipt['cohort']:
                raise ValueError('source job cohort identity differs')
        for row in receipt['attempt_ledger']:
            if row['split'] not in ('train', 'validation'):
                raise ValueError('confirmation/unknown attempt split refused')
            if not design['seed_windows']['collection'][0] <= row['seed'] <= design['seed_windows']['collection'][1]:
                raise ValueError('attempt seed outside collection window')
            all_attempts.append({**row, 'cohort': receipt['cohort'], 'source': 'simulation_expert'})
    # Include rejected and surplus attempts, not only selected candidates.
    full_audit = contracts.audit_catalog(all_attempts)
    rebuilt = []
    for receipt, (directory, manifest_sha) in zip(imports, manifests):
        if adapters.sha(directory / 'manifest.json') != manifest_sha:
            raise ValueError('manifest changed during admission')
        actual = adapters.import_collection(directory, receipt['cohort'], design['candidate_pool'],
                                            'new_cohort', design['seed_windows']['collection'])
        if actual != receipt:
            raise ValueError('derived import differs from original collection; re-import required')
        rebuilt.append(actual)
    catalog = adapters.assemble_catalog(rebuilt, design)
    return {'schema': 'n10-complete-attempt-admission-v1',
            'status': 'INPUT_ADMISSION_ONLY_NOT_LAUNCHABLE', 'execution_enabled': False,
            'design_digest': contracts.digest(design),
            'imports_digest': contracts.digest(imports), 'all_attempts': full_audit,
            'catalog': catalog, 'catalog_digest': contracts.digest(catalog),
            'limits': ['No global seed reservation or statistical independence proof.',
                       'No training, simulation, holdout evaluation or scientific support claim.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--design', required=True)
    parser.add_argument('--imports', nargs='+', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out).resolve()
    if not out.is_relative_to(OUTPUT.resolve()):
        raise ValueError('output outside assigned report directory')
    if out.exists():
        raise FileExistsError(out)
    result = admit([contracts.read_json(p) for p in args.imports], contracts.read_json(args.design))
    contracts.write_new(out, result)


if __name__ == '__main__':
    main()
